"""Chapter 23: Full-Duplex Speech-LLMs (Kyutai Moshi Temporal/Depth LM & Mimi Split-RVQ)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from speech_ai.phase2_asr.whisper_runner import sinusoidal_positional_encoding


@dataclass(frozen=True)
class DuplexBudget:
    """Bitrate and real-time latency accounting for Mimi / Moshi full-duplex streams."""

    sample_rate: int = 24000
    frame_rate_hz: float = 12.5
    n_semantic_q: int = 1
    n_acoustic_q: int = 7
    codebook_size: int = 2048
    acoustic_delay_frames: int = 1

    @property
    def frame_step_ms(self) -> float:
        return 1000.0 / self.frame_rate_hz

    @property
    def bits_per_token(self) -> float:
        return math.log2(self.codebook_size)

    @property
    def semantic_bps(self) -> float:
        return self.frame_rate_hz * self.n_semantic_q * self.bits_per_token

    @property
    def acoustic_bps(self) -> float:
        return self.frame_rate_hz * self.n_acoustic_q * self.bits_per_token

    @property
    def total_bps(self) -> float:
        return self.semantic_bps + self.acoustic_bps

    @property
    def total_kbps(self) -> float:
        return self.total_bps / 1000.0

    @property
    def theoretical_duplex_latency_ms(self) -> float:
        """Causal codec frame step + acoustic delay lookahead in milliseconds."""
        return self.frame_step_ms * (1 + self.acoustic_delay_frames)


def align_text_audio_delay(
    audio_codes: torch.Tensor,
    delay_frames: int = 1,
    pad_id: int = 0,
) -> torch.Tensor:
    """Delay acoustic codebooks ``Q1..Q_{K-1}`` relative to semantic stream ``Q0`` / text.

    Matches Moshi's multi-stream delay pattern: acoustic tokens shift right by ``delay_frames`` so
    the LM commits Inner Monologue text and Q0 semantic identity before filling acoustic detail.
    """
    if delay_frames <= 0:
        return audio_codes.clone()
    out = audio_codes.clone()
    if out.shape[1] > 1:
        shifted = out[:, 1:, :-delay_frames] if delay_frames < out.shape[2] else out[:, 1:, :0]
        pad = torch.full(
            (out.shape[0], out.shape[1] - 1, min(delay_frames, out.shape[2])),
            pad_id,
            dtype=out.dtype,
            device=out.device,
        )
        out[:, 1:, :] = torch.cat([pad, shifted], dim=2)
    return out


class MimiStyleSplitRVQ(nn.Module):
    """Mimi-style Causal Split Residual Vector Quantizer (Défossez et al., 2024).

    Splits quantization into:
      - Codebook ``0`` (semantic branch distilled toward SSL representations), plus
      - Codebooks ``1 .. n_acoustic_q`` (residual acoustic branch capturing timbre & prosody).
    At ``12.5 Hz`` (``80 ms`` frames), ``1 + 7 = 8`` codebooks of size ``2048`` (``11 bits``)
    yield ``12.5 * 8 * 11 = 1,100 bps`` (``1.1 kbps``).
    """

    def __init__(
        self,
        in_dim: int = 32,
        latent_dim: int = 32,
        codebook_size: int = 2048,
        n_acoustic_q: int = 7,
        frame_rate_hz: float = 12.5,
        causal_kernel: int = 3,
        commit_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.codebook_size = codebook_size
        self.n_acoustic_q = n_acoustic_q
        self.frame_rate_hz = frame_rate_hz
        self.causal_kernel = causal_kernel
        self.commit_weight = commit_weight

        self.causal_conv = nn.Conv1d(in_dim, latent_dim, kernel_size=causal_kernel, padding=0)
        self.semantic_proj = nn.Linear(latent_dim, latent_dim)
        self.acoustic_proj = nn.Linear(latent_dim, latent_dim)

        self.semantic_cb = nn.Embedding(codebook_size, latent_dim)
        self.acoustic_cbs = nn.ModuleList([nn.Embedding(codebook_size, latent_dim) for _ in range(n_acoustic_q)])
        nn.init.uniform_(self.semantic_cb.weight, -0.5 / latent_dim, 0.5 / latent_dim)
        for cb in self.acoustic_cbs:
            nn.init.uniform_(cb.weight, -0.5 / latent_dim, 0.5 / latent_dim)

    def bitrate_breakdown(self, frame_rate_hz: float | None = None) -> dict[str, float]:
        """Compute exact semantic, acoustic, and combined bitrates in bps/kbps."""
        fr = float(self.frame_rate_hz if frame_rate_hz is None else frame_rate_hz)
        budget = DuplexBudget(
            frame_rate_hz=fr,
            n_semantic_q=1,
            n_acoustic_q=self.n_acoustic_q,
            codebook_size=self.codebook_size,
        )
        return {
            "frame_rate_hz": fr,
            "frame_step_ms": budget.frame_step_ms,
            "bits_per_code": budget.bits_per_token,
            "semantic_bps": budget.semantic_bps,
            "acoustic_bps": budget.acoustic_bps,
            "total_bps": budget.total_bps,
            "total_kbps": budget.total_kbps,
        }

    @staticmethod
    def _nearest_code(vec_bt: torch.Tensor, cb: nn.Embedding) -> tuple[torch.Tensor, torch.Tensor]:
        flat = vec_bt.reshape(-1, cb.embedding_dim)
        dist = (
            flat.pow(2).sum(dim=1, keepdim=True)
            + cb.weight.pow(2).sum(dim=1).unsqueeze(0)
            - 2.0 * (flat @ cb.weight.t())
        )
        idx = dist.argmin(dim=1).view(vec_bt.shape[0], vec_bt.shape[1])
        return idx, cb(idx)

    def forward(
        self,
        z: torch.Tensor,
        ssl_teacher: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Quantize causal latent ``z [B, in_dim, T]`` via Split-RVQ branches."""
        h = F.pad(z, (self.causal_kernel - 1, 0))
        h = self.causal_conv(h).transpose(1, 2)  # [B, T, D]

        z_sem_in = self.semantic_proj(h)
        sem_idx, q_sem = self._nearest_code(z_sem_in, self.semantic_cb)
        commit_sem = self.commit_weight * F.mse_loss(z_sem_in, q_sem.detach()) + F.mse_loss(z_sem_in.detach(), q_sem)
        z_sem_q = z_sem_in + (q_sem - z_sem_in).detach()

        residual = self.acoustic_proj(h)
        ac_sum = torch.zeros_like(residual)
        ac_codes: list[torch.Tensor] = []
        commit_ac = h.new_zeros(())
        for cb in self.acoustic_cbs:
            idx, q_stage = self._nearest_code(residual, cb)
            commit_ac = commit_ac + self.commit_weight * F.mse_loss(residual, q_stage.detach()) + F.mse_loss(residual.detach(), q_stage)
            ac_sum = ac_sum + q_stage
            residual = residual - q_stage.detach()
            ac_codes.append(idx)

        z_ac_in = self.acoustic_proj(h)
        z_ac_q = z_ac_in + (ac_sum - z_ac_in).detach()
        z_q = (z_sem_q + z_ac_q).transpose(1, 2)  # [B, D, T]

        distill_loss = h.new_zeros(())
        if ssl_teacher is not None:
            # Mimi aligns Q0 semantic branch with SSL teacher via cosine similarity
            distill_loss = (1.0 - F.cosine_similarity(z_sem_in, ssl_teacher, dim=-1)).mean()

        semantic_codes = sem_idx.unsqueeze(1)  # [B, 1, T]
        acoustic_codes = torch.stack(ac_codes, dim=1) if ac_codes else h.new_zeros((h.shape[0], 0, h.shape[1]), dtype=torch.long)
        all_codes = torch.cat([semantic_codes, acoustic_codes], dim=1)

        return {
            "z_q": z_q,
            "semantic_codes": semantic_codes,
            "acoustic_codes": acoustic_codes,
            "all_codes": all_codes,
            "commit_loss": commit_sem + commit_ac,
            "distill_loss": distill_loss,
        }


class DualStreamTemporalDepthLM(nn.Module):
    """Moshi-style Full-Duplex Dual-Stream Temporal + Depth Transformer LM (Défossez et al., 2024).

    Models simultaneous user audio and system speech + Inner Monologue text tokens across
    ``80 ms`` (``12.5 Hz``) temporal frames with zero turn-taking VAD gating:
      1. Causal **Temporal Transformer** processes frame-summed user audio, system audio, and
         system Inner Monologue text embeddings, outputting ``h_temporal [B, T, D_t]`` and
         ``text_logits [B, T, text_vocab_size]``.
      2. Causal **Depth Transformer** autoregressively predicts ``K`` codebook distributions per
         frame across sub-steps conditioned on ``h_temporal[:, t]`` and prior codebooks ``q < k``.
    """

    def __init__(
        self,
        text_vocab_size: int = 64,
        audio_vocab_size: int = 128,
        n_codebooks: int = 4,
        d_temporal: int = 64,
        d_depth: int = 32,
        n_heads: int = 4,
        num_temporal_layers: int = 2,
        num_depth_layers: int = 1,
    ) -> None:
        super().__init__()
        self.text_vocab_size = text_vocab_size
        self.audio_vocab_size = audio_vocab_size
        self.n_codebooks = n_codebooks
        self.d_temporal = d_temporal
        self.d_depth = d_depth

        self.text_emb = nn.Embedding(text_vocab_size, d_temporal)
        self.sys_audio_embs = nn.ModuleList([nn.Embedding(audio_vocab_size, d_temporal) for _ in range(n_codebooks)])
        self.usr_audio_embs = nn.ModuleList([nn.Embedding(audio_vocab_size, d_temporal) for _ in range(n_codebooks)])

        temp_layer = nn.TransformerEncoderLayer(
            d_model=d_temporal,
            nhead=n_heads,
            dim_feedforward=2 * d_temporal,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.temporal_tf = nn.TransformerEncoder(temp_layer, num_layers=num_temporal_layers)
        self.text_head = nn.Linear(d_temporal, text_vocab_size)

        self.temporal_to_depth = nn.Linear(d_temporal, d_depth)
        self.depth_text_proj = nn.Linear(d_temporal, d_depth)
        self.depth_code_embs = nn.ModuleList([nn.Embedding(audio_vocab_size, d_depth) for _ in range(n_codebooks)])
        depth_layer = nn.TransformerEncoderLayer(
            d_model=d_depth,
            nhead=n_heads,
            dim_feedforward=2 * d_depth,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.depth_tf = nn.TransformerEncoder(depth_layer, num_layers=num_depth_layers)
        self.audio_heads = nn.ModuleList([nn.Linear(d_depth, audio_vocab_size) for _ in range(n_codebooks)])

    def forward(
        self,
        system_text_ids: torch.Tensor,
        system_audio_codes: torch.Tensor,
        user_audio_codes: torch.Tensor,
        bos_text_id: int = 0,
        pad_audio_id: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Run strictly causal dual-stream Temporal + sub-step Depth Transformers.

        To prevent same-frame target leakage during teacher-forced forward passes, the Temporal
        Transformer shifts ``system_text_ids`` and ``system_audio_codes`` right by one frame
        (prepending ``bos_text_id`` / ``pad_audio_id`` at ``t=0``), while observing current
        ``user_audio_codes[:, :, <=t]``. Consequently:
          - ``text_logits[:, t]`` depends only on ``system_{text,audio}[:, <t]`` and
            ``user_audio[:, :, <=t]`` (strictly invariant to target tokens at frame ``t``).
          - ``audio_logits[:, q, t]`` predicts codebook ``q`` from ``h_temporal[:, t]``,
            Inner Monologue ``system_text_ids[:, t]``, and prior same-frame codebooks
            ``system_audio_codes[:, <q, t]`` (invariant to target codebooks ``q' >= q``).
        """
        bsz, k_cb, t_len = system_audio_codes.shape
        if k_cb != self.n_codebooks or user_audio_codes.shape != system_audio_codes.shape:
            raise ValueError(
                f"Expected audio shapes [B, {self.n_codebooks}, {t_len}], "
                f"got system={system_audio_codes.shape}, user={user_audio_codes.shape}"
            )

        if t_len > 1:
            bos_col = torch.full((bsz, 1), bos_text_id, dtype=system_text_ids.dtype, device=system_text_ids.device)
            prev_text_ids = torch.cat([bos_col, system_text_ids[:, :-1]], dim=1)
            pad_col = torch.full((bsz, k_cb, 1), pad_audio_id, dtype=system_audio_codes.dtype, device=system_audio_codes.device)
            prev_sys_audio = torch.cat([pad_col, system_audio_codes[:, :, :-1]], dim=2)
        else:
            prev_text_ids = torch.full_like(system_text_ids, bos_text_id)
            prev_sys_audio = torch.full_like(system_audio_codes, pad_audio_id)

        prev_t_vec = self.text_emb(prev_text_ids)
        sys_sum = sum(self.sys_audio_embs[q](prev_sys_audio[:, q, :]) for q in range(self.n_codebooks))
        usr_sum = sum(self.usr_audio_embs[q](user_audio_codes[:, q, :]) for q in range(self.n_codebooks))

        frame_in = prev_t_vec + sys_sum + usr_sum
        pos_t = sinusoidal_positional_encoding(t_len, self.d_temporal).to(device=frame_in.device, dtype=frame_in.dtype)
        causal_t = torch.triu(torch.full((t_len, t_len), float("-inf"), device=frame_in.device), diagonal=1)
        h_temporal = self.temporal_tf(frame_in + pos_t, mask=causal_t)  # [B, T, d_temporal]
        text_logits = self.text_head(h_temporal)  # [B, T, text_vocab_size]

        # Depth Transformer processes each [B, T] frame independently over K sub-steps:
        # [temporal_ctx + inner_monologue_text(t), sys_q0(t), ..., sys_q_{K-2}(t)] -> predict q=0..K-1.
        flat_n = bsz * t_len
        h_depth_ctx = self.temporal_to_depth(h_temporal.reshape(flat_n, 1, self.d_temporal))
        cur_t_vec = self.text_emb(system_text_ids)
        inner_mono_tok = self.depth_text_proj(cur_t_vec.reshape(flat_n, 1, self.d_temporal))

        sub_steps: list[torch.Tensor] = [h_depth_ctx + inner_mono_tok]
        for q in range(self.n_codebooks - 1):
            q_flat = system_audio_codes[:, q, :].reshape(flat_n, 1)
            sub_steps.append(self.depth_code_embs[q](q_flat))
        depth_seq = torch.cat(sub_steps, dim=1)  # [B*T, K, d_depth]
        pos_d = sinusoidal_positional_encoding(self.n_codebooks, self.d_depth).to(device=depth_seq.device, dtype=depth_seq.dtype)
        causal_d = torch.triu(
            torch.full((self.n_codebooks, self.n_codebooks), float("-inf"), device=depth_seq.device),
            diagonal=1,
        )
        h_depth = self.depth_tf(depth_seq + pos_d, mask=causal_d)  # [B*T, K, d_depth]

        audio_logits_list = [
            self.audio_heads[q](h_depth[:, q, :]).view(bsz, t_len, self.audio_vocab_size)
            for q in range(self.n_codebooks)
        ]
        audio_logits = torch.stack(audio_logits_list, dim=1)  # [B, K, T, audio_vocab_size]

        return {
            "h_temporal": h_temporal,
            "text_logits": text_logits,
            "audio_logits": audio_logits,
        }
