"""Chapter 27: Semantic Turn-Taking, Voice Activity Projection (VAP), Barge-In & State Machines."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import torch
import torch.nn as nn

from speech_ai.phase2_asr.whisper_runner import sinusoidal_positional_encoding


class AgentState(StrEnum):
    """Explicit conversational turn-taking state for live full-duplex or half-duplex agents."""

    IDLE = "idle"
    USER_SPEAKING = "user_speaking"
    HOLD_PAUSE = "hold_pause"
    ENDPOINT_COMMIT = "endpoint_commit"
    AGENT_THINKING = "agent_thinking"
    AGENT_SPEAKING = "agent_speaking"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class TurnEvent:
    """Recorded transition event from the live turn-taking state machine."""

    time_ms: float
    prev_state: str
    next_state: str
    action: str
    turn_id: int
    reason: str


class VoiceActivityProjector(nn.Module):
    """Causal VAP-inspired multi-horizon turn-taking predictor (Ekstedt & Skantze, 2022).

    Given dual-speaker causal acoustic/semantic frame features ``[B, T, D]``, predicts future
    binary voice activity probabilities across ``n_horizons=4`` future bins per speaker
    (default: ``0-200 ms``, ``200-600 ms``, ``600-1200 ms``, ``1200-2000 ms`` -> ``8`` logits).
    Derives a scalar ``p_eot`` (probability the user yields and agent speaks next) plus
    binary-bin Shannon entropy for hesitation / uncertainty gating.
    """

    def __init__(
        self,
        d_model: int = 32,
        n_heads: int = 4,
        num_layers: int = 1,
        n_horizons: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_horizons = n_horizons
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2 * n_horizons)  # [user bins..., agent bins...]

    def forward(self, frame_feats: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict causal future VA probabilities ``[B, T, 2*H]`` and ``p_eot [B, T]``."""
        t_len = frame_feats.shape[1]
        pos = sinusoidal_positional_encoding(t_len, self.d_model).to(
            device=frame_feats.device, dtype=frame_feats.dtype
        )
        causal_mask = torch.triu(
            torch.full((t_len, t_len), float("-inf"), device=frame_feats.device), diagonal=1
        )
        h = self.norm(self.encoder(frame_feats + pos, mask=causal_mask))
        logits = self.head(h)
        probs = torch.sigmoid(logits)
        usr_probs = probs[..., : self.n_horizons]
        agt_probs = probs[..., self.n_horizons :]
        # Simple turn-yield score: high future agent activity + low future user continuation
        p_eot = 0.5 * (agt_probs.mean(dim=-1) + (1.0 - usr_probs.mean(dim=-1)))
        eps = 1e-6
        p_c = probs.clamp(eps, 1.0 - eps)
        entropy_bits = -(p_c * torch.log2(p_c) + (1.0 - p_c) * torch.log2(1.0 - p_c)).sum(dim=-1)
        return {
            "logits": logits,
            "user_future_probs": usr_probs,
            "agent_future_probs": agt_probs,
            "p_eot": p_eot,
            "entropy_bits": entropy_bits,
        }


class TurnTakingStateMachine:
    """Event-driven endpointing, backchannel gating, and barge-in cancellation state machine.

    Uses monotonic ``turn_id`` epochs so late audio chunks or tool results originating from a
    cancelled response are deterministically rejected rather than speaking stale output.
    """

    def __init__(
        self,
        min_silence_ms: float = 350.0,
        hold_extension_ms: float = 450.0,
        eot_threshold: float = 0.65,
        backchannel_max_ms: float = 250.0,
        barge_in_min_ms: float = 300.0,
    ) -> None:
        self.min_silence_ms = min_silence_ms
        self.hold_extension_ms = hold_extension_ms
        self.eot_threshold = eot_threshold
        self.backchannel_max_ms = backchannel_max_ms
        self.barge_in_min_ms = barge_in_min_ms

        self.state: AgentState = AgentState.IDLE
        self.turn_id: int = 0
        self.active_speech_ms: float = 0.0
        self.silence_ms: float = 0.0
        self.events: list[TurnEvent] = []

    def _transition(self, time_ms: float, next_state: AgentState, action: str, reason: str) -> TurnEvent:
        prev = self.state.value
        self.state = next_state
        ev = TurnEvent(
            time_ms=round(time_ms, 2),
            prev_state=prev,
            next_state=next_state.value,
            action=action,
            turn_id=self.turn_id,
            reason=reason,
        )
        self.events.append(ev)
        return ev

    def step(
        self,
        time_ms: float,
        frame_ms: float,
        user_speaking: bool,
        p_eot: float = 0.5,
    ) -> TurnEvent | None:
        """Advance state machine by one frame tick (e.g., ``20 ms`` or ``50 ms``)."""
        if user_speaking:
            self.silence_ms = 0.0
            self.active_speech_ms += frame_ms
            if self.state == AgentState.IDLE:
                self.turn_id += 1
                return self._transition(time_ms, AgentState.USER_SPEAKING, "open_asr_stream", "user_onset")
            if self.state == AgentState.HOLD_PAUSE:
                return self._transition(time_ms, AgentState.USER_SPEAKING, "continue_asr_stream", "user_resumed")
            if self.state in {AgentState.AGENT_SPEAKING, AgentState.AGENT_THINKING}:
                if self.active_speech_ms >= self.barge_in_min_ms:
                    self.turn_id += 1
                    return self._transition(
                        time_ms,
                        AgentState.INTERRUPTED,
                        "cancel_tts_flush_queue",
                        f"barge_in_{int(self.active_speech_ms)}ms",
                    )
            elif self.state == AgentState.INTERRUPTED:
                return self._transition(time_ms, AgentState.USER_SPEAKING, "open_asr_stream", "post_interrupt_listen")
            return None

        # User is silent on this frame
        prev_speech = self.active_speech_ms
        self.active_speech_ms = 0.0
        self.silence_ms += frame_ms

        if self.state == AgentState.USER_SPEAKING:
            return self._transition(time_ms, AgentState.HOLD_PAUSE, "await_endpoint", f"silence_start_p_eot={p_eot:.2f}")

        if self.state == AgentState.HOLD_PAUSE:
            needed_ms = self.min_silence_ms if p_eot >= self.eot_threshold else (self.min_silence_ms + self.hold_extension_ms)
            if self.silence_ms >= needed_ms:
                return self._transition(
                    time_ms,
                    AgentState.ENDPOINT_COMMIT,
                    "commit_utterance_start_llm",
                    f"silence={int(self.silence_ms)}ms>=need={int(needed_ms)}ms",
                )
            return None

        if self.state in {AgentState.AGENT_SPEAKING, AgentState.AGENT_THINKING} and 0 < prev_speech <= self.backchannel_max_ms:
            self.events.append(
                TurnEvent(
                    time_ms=round(time_ms, 2),
                    prev_state=self.state.value,
                    next_state=self.state.value,
                    action="ignore_backchannel",
                    turn_id=self.turn_id,
                    reason=f"short_overlap_{int(prev_speech)}ms",
                )
            )
            return self.events[-1]

        return None

    def mark_agent_thinking(self, time_ms: float) -> TurnEvent:
        self.silence_ms = 0.0
        return self._transition(time_ms, AgentState.AGENT_THINKING, "dispatch_llm", "endpoint_committed")

    def mark_agent_speaking(self, time_ms: float) -> TurnEvent:
        self.silence_ms = 0.0
        return self._transition(time_ms, AgentState.AGENT_SPEAKING, "start_tts_playout", "first_audio_ready")

    def mark_agent_done(self, time_ms: float) -> TurnEvent:
        self.silence_ms = 0.0
        self.active_speech_ms = 0.0
        return self._transition(time_ms, AgentState.IDLE, "return_idle", "tts_finished")

    def accept_chunk(self, chunk_turn_id: int) -> bool:
        """Accept audio/tool output only if it belongs to the current uncancelled turn epoch."""
        return chunk_turn_id == self.turn_id


@dataclass(frozen=True)
class SpeculativeToolScheduler:
    """Compare blocking serial tool invocation vs. speculative parallel tool + filler audio."""

    llm_tool_decision_ms: float = 120.0
    tool_exec_ms: float = 480.0
    filler_tts_ms: float = 140.0
    filler_audio_ms: float = 900.0
    llm_final_ttft_ms: float = 150.0
    tts_ttfb_ms: float = 60.0

    def compare(self) -> dict[str, float]:
        serial_ttfb_ms = (
            self.llm_tool_decision_ms + self.tool_exec_ms + self.llm_final_ttft_ms + self.tts_ttfb_ms
        )
        # User hears short acknowledgement at llm_tool_decision + filler_tts while tool runs concurrently
        speculative_first_audio_ms = self.llm_tool_decision_ms + self.filler_tts_ms
        tool_ready_after_filler_ms = max(
            0.0, self.tool_exec_ms + self.llm_final_ttft_ms + self.tts_ttfb_ms - (self.filler_tts_ms + self.filler_audio_ms)
        )
        return {
            "serial_ttfb_ms": round(serial_ttfb_ms, 2),
            "speculative_first_audio_ms": round(speculative_first_audio_ms, 2),
            "dead_air_after_filler_ms": round(tool_ready_after_filler_ms, 2),
            "perceived_ttfb_saved_ms": round(serial_ttfb_ms - speculative_first_audio_ms, 2),
        }
