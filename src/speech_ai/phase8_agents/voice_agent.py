"""Chapter 28: Live Audio Transport (WebRTC/Opus/WS/SIP), Jitter Buffer, Memory & Orchestrator."""

from __future__ import annotations

from dataclasses import dataclass

from speech_ai.phase8_agents.turn_taking import TurnTakingStateMachine


@dataclass(frozen=True)
class TransportProfile:
    """Protocol transport and codec profile for live conversational voice agents."""

    name: str
    protocol: str
    codec: str
    packetization_ms: float
    header_overhead_bytes: int
    audio_bitrate_kbps: float
    head_of_line_blocking: bool
    nat_traversal: str
    typical_use: str

    @property
    def packets_per_sec(self) -> float:
        return 1000.0 / self.packetization_ms

    @property
    def wire_bitrate_kbps(self) -> float:
        payload_bytes_per_pkt = (self.audio_bitrate_kbps * 1000.0 / 8.0) / self.packets_per_sec
        return ((payload_bytes_per_pkt + self.header_overhead_bytes) * 8.0 * self.packets_per_sec) / 1000.0


def compare_transport_protocols() -> list[dict[str, object]]:
    """Compare WebRTC (RFC 8825 + Opus RFC 6716), WebSocket (RFC 6455), and SIP/RTP (RFC 3261/3550)."""
    profiles = [
        TransportProfile(
            name="WebRTC (SRTP/UDP + Opus)",
            protocol="UDP + ICE/DTLS/SRTP",
            codec="Opus (20 ms, DTX/FEC)",
            packetization_ms=20.0,
            header_overhead_bytes=40,  # IP(20)+UDP(8)+RTP(12)
            audio_bitrate_kbps=24.0,
            head_of_line_blocking=False,
            nat_traversal="STUN/TURN (ICE)",
            typical_use="Browser & mobile live voice agents",
        ),
        TransportProfile(
            name="WebSocket (TCP/TLS + PCM/Opus)",
            protocol="TCP + TLS + WS",
            codec="PCM16 (16 kHz mono)",
            packetization_ms=40.0,
            header_overhead_bytes=66,  # IP(20)+TCP(20)+TLS(~20)+WS(6)
            audio_bitrate_kbps=256.0,
            head_of_line_blocking=True,
            nat_traversal="Standard HTTPS/443",
            typical_use="Server-to-server & simple prototypes",
        ),
        TransportProfile(
            name="SIP / PSTN Trunk (RTP + G.711)",
            protocol="SIP + RTP/UDP",
            codec="G.711 mu-law (8 kHz)",
            packetization_ms=20.0,
            header_overhead_bytes=40,
            audio_bitrate_kbps=64.0,
            head_of_line_blocking=False,
            nat_traversal="SBC / SIP Trunk",
            typical_use="Phone calls & contact centers",
        ),
    ]
    return [
        {
            "name": p.name,
            "protocol": p.protocol,
            "codec": p.codec,
            "packetization_ms": p.packetization_ms,
            "audio_kbps": p.audio_bitrate_kbps,
            "wire_kbps": round(p.wire_bitrate_kbps, 2),
            "head_of_line_blocking": p.head_of_line_blocking,
            "typical_use": p.typical_use,
        }
        for p in profiles
    ]


class AdaptiveJitterBuffer:
    """Simulated playout jitter buffer implementing RFC 3550 EWMA jitter estimation."""

    def __init__(self, target_delay_ms: float = 40.0, packet_ms: float = 20.0) -> None:
        self.target_delay_ms = target_delay_ms
        self.packet_ms = packet_ms
        self._buf: dict[int, tuple[float, str]] = {}
        self._next_seq: int = 0
        self._prev_transit: float | None = None
        self.jitter_ms: float = 0.0
        self.late_drops: int = 0
        self.plc_concealments: int = 0
        self.reordered_packets: int = 0
        self.played_packets: int = 0
        self._max_seen_seq: int = -1

    def push(self, seq: int, send_ms: float, arrival_ms: float, payload: str = "audio") -> str:
        """Accept an incoming RTP packet and update RFC 3550 interarrival jitter ``J``."""
        transit = arrival_ms - send_ms
        if self._prev_transit is not None:
            d = abs(transit - self._prev_transit)
            self.jitter_ms += (d - self.jitter_ms) / 16.0
        self._prev_transit = transit

        if seq < self._next_seq:
            self.late_drops += 1
            return "late_drop"
        if seq < self._max_seen_seq:
            self.reordered_packets += 1
        self._max_seen_seq = max(self._max_seen_seq, seq)
        self._buf[seq] = (arrival_ms, payload)
        return "buffered"

    def pop_next(self) -> tuple[int, str, bool]:
        """Return ``(seq, payload, is_plc)`` for the next playout slot."""
        seq = self._next_seq
        self._next_seq += 1
        if seq in self._buf:
            _, payload = self._buf.pop(seq)
            self.played_packets += 1
            return seq, payload, False
        self.plc_concealments += 1
        return seq, "<PLC>", True

    def stats(self) -> dict[str, float | int]:
        return {
            "played_packets": self.played_packets,
            "plc_concealments": self.plc_concealments,
            "late_drops": self.late_drops,
            "reordered_packets": self.reordered_packets,
            "rfc3550_jitter_ms": round(self.jitter_ms, 3),
        }


class ConversationMemoryWindow:
    """Token-budgeted dialogue memory keeping system prompt + summary + recent exact turns."""

    def __init__(self, system_prompt: str, max_tokens: int = 120) -> None:
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.summary_lines: list[str] = []
        self.turns: list[tuple[str, str]] = []
        self.compacted_turns: int = 0

    @staticmethod
    def _est_tokens(text: str) -> int:
        # Transparent word-count proxy (~1.0 token/word) for deterministic budget tests
        return len(text.split())

    def current_tokens(self) -> int:
        total = self._est_tokens(self.system_prompt)
        total += sum(self._est_tokens(s) for s in self.summary_lines)
        total += sum(self._est_tokens(content) + 2 for _, content in self.turns)
        return total

    def add_turn(self, role: str, text: str) -> None:
        self.turns.append((role, text))
        while self.turns and self.current_tokens() > self.max_tokens:
            old_role, old_text = self.turns.pop(0)
            snippet = " ".join(old_text.split()[:4])
            self.summary_lines.append(f"{old_role}:{snippet}")
            self.compacted_turns += 1
            # Keep summary bounded if call grows very long
            if len(self.summary_lines) > 4:
                self.summary_lines.pop(0)


@dataclass(frozen=True)
class VoiceAgentLatencyBudget:
    """Full end-to-end mouth-to-ear latency accounting for a live conversational turn."""

    packetization_ms: float = 20.0
    uplink_network_ms: float = 25.0
    jitter_buffer_ms: float = 40.0
    endpoint_wait_ms: float = 350.0
    asr_final_ms: float = 70.0
    llm_ttft_ms: float = 180.0
    tts_ttfb_ms: float = 95.0
    downlink_network_ms: float = 25.0
    playback_buffer_ms: float = 20.0

    @property
    def total_mouth_to_ear_ms(self) -> float:
        return (
            self.packetization_ms
            + self.uplink_network_ms
            + self.jitter_buffer_ms
            + self.endpoint_wait_ms
            + self.asr_final_ms
            + self.llm_ttft_ms
            + self.tts_ttfb_ms
            + self.downlink_network_ms
            + self.playback_buffer_ms
        )

    def breakdown(self) -> dict[str, float]:
        return {
            "packetization_ms": self.packetization_ms,
            "uplink_network_ms": self.uplink_network_ms,
            "jitter_buffer_ms": self.jitter_buffer_ms,
            "endpoint_wait_ms": self.endpoint_wait_ms,
            "asr_final_ms": self.asr_final_ms,
            "llm_ttft_ms": self.llm_ttft_ms,
            "tts_ttfb_ms": self.tts_ttfb_ms,
            "downlink_network_ms": self.downlink_network_ms,
            "playback_buffer_ms": self.playback_buffer_ms,
            "total_mouth_to_ear_ms": self.total_mouth_to_ear_ms,
        }


class VoiceAgentOrchestrator:
    """Deterministic simulator linking TurnTakingStateMachine, memory, and stale-chunk gating."""

    def __init__(self, system_prompt: str = "You are a helpful multilingual voice assistant.") -> None:
        self.fsm = TurnTakingStateMachine()
        self.memory = ConversationMemoryWindow(system_prompt=system_prompt, max_tokens=60)
        self.dropped_stale_chunks: int = 0
        self.played_chunks: list[tuple[int, str]] = []

    def emit_tts_chunk(self, chunk_turn_id: int, label: str) -> bool:
        if self.fsm.accept_chunk(chunk_turn_id):
            self.played_chunks.append((chunk_turn_id, label))
            return True
        self.dropped_stale_chunks += 1
        return False

    def simulate_demo_call(self) -> dict[str, object]:
        """Run a 3-scenario dialogue: normal turn, short backchannel, and true barge-in."""
        frame_ms = 50.0
        t = 0.0

        # 1. User speaks 400 ms, pauses 400 ms with high p_eot -> commits turn 1
        for _ in range(8):
            self.fsm.step(t, frame_ms, user_speaking=True, p_eot=0.1)
            t += frame_ms
        for _ in range(8):
            self.fsm.step(t, frame_ms, user_speaking=False, p_eot=0.85)
            t += frame_ms
        self.memory.add_turn("user", "What is the weather in Hyderabad today")
        self.fsm.mark_agent_thinking(t)
        t += 150.0
        self.fsm.mark_agent_speaking(t)
        turn_1 = self.fsm.turn_id
        self.emit_tts_chunk(turn_1, "It is sunny")

        # 2. Short 150 ms backchannel ("mm-hmm") while agent speaks -> MUST NOT interrupt
        for _ in range(3):
            self.fsm.step(t, frame_ms, user_speaking=True, p_eot=0.1)
            t += frame_ms
        self.fsm.step(t, frame_ms, user_speaking=False, p_eot=0.2)
        t += frame_ms
        self.emit_tts_chunk(turn_1, "and thirty degrees")

        # 3. Sustained 350 ms barge-in -> cancels turn 1, increments turn_id to 2, drops stale chunk!
        for _ in range(7):
            self.fsm.step(t, frame_ms, user_speaking=True, p_eot=0.1)
            t += frame_ms
        stale_accepted = self.emit_tts_chunk(turn_1, "late stale chunk from turn 1")
        self.memory.add_turn("user", "Actually switch to Telugu please")

        return {
            "final_state": self.fsm.state.value,
            "current_turn_id": self.fsm.turn_id,
            "stale_accepted": stale_accepted,
            "dropped_stale_chunks": self.dropped_stale_chunks,
            "played_chunks": self.played_chunks,
            "event_count": len(self.fsm.events),
            "memory_tokens": self.memory.current_tokens(),
        }
