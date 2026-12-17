"""Chapter 9: Conformer, RNN-T lattice & streaming ASR, chunked decoding, and forced alignment."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from speech_ai.phase2_asr.ctc import ctc_prefix_extend
from speech_ai.phase2_asr.whisper_runner import MultiHeadAttention

NEG_INF = -1e30


class ConformerConvModule(nn.Module):
    """Conformer depthwise convolution module with causal streaming option (Gulati et al., 2020)."""

    def __init__(self, d_model: int, kernel_size: int = 15, causal: bool = False) -> None:
        super().__init__()
        self.causal = causal
        self.kernel_size = kernel_size
        self.ln = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        pad = 0 if causal else (kernel_size - 1) // 2
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=pad,
            groups=d_model,
        )
        # Causal streaming must normalize strictly per frame (LayerNorm over D) so
        # sequence-level GroupNorm(1, D) stats cannot leak future-frame variance backward.
        self.norm: nn.Module = nn.LayerNorm(d_model) if causal else nn.GroupNorm(num_groups=1, num_channels=d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Conformer Conv residual branch on tensor of shape ``(B, T, D)``."""
        residual = x
        h = self.ln(x).transpose(1, 2)  # (B, D, T)
        h = F.glu(self.pw1(h), dim=1)
        if self.causal:
            h = F.pad(h, (self.kernel_size - 1, 0))
        h = self.dw(h)
        if self.causal:
            h = F.silu(self.norm(h.transpose(1, 2)).transpose(1, 2))
        else:
            h = F.silu(self.norm(h))
        h = self.pw2(h).transpose(1, 2)
        return residual + h


class ConformerBlock(nn.Module):
    """Macaron-style Conformer block: 1/2 FFN + MHSA + Conv + 1/2 FFN + LayerNorm."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        kernel_size: int = 15,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.causal = causal
        self.ffn1_ln = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.attn_ln = nn.LayerNorm(d_model)
        self.mhsa = MultiHeadAttention(d_model, n_heads)
        self.conv = ConformerConvModule(d_model, kernel_size=kernel_size, causal=causal)
        self.ffn2_ln = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.final_ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(self.ffn1_ln(x))
        attn_in = self.attn_ln(x)
        mask = None
        if self.causal:
            t_len = x.shape[1]
            mask = torch.triu(
                torch.ones(t_len, t_len, dtype=torch.bool, device=x.device),
                diagonal=1,
            )[None, None, :, :]
        attn_out, _ = self.mhsa(attn_in, attn_in, attn_in, attn_mask=mask)
        x = x + attn_out
        x = self.conv(x)
        x = x + 0.5 * self.ffn2(self.ffn2_ln(x))
        return self.final_ln(x)


class RNNTPredictor(nn.Module):
    """Autoregressive prediction network P(y_u | y_<u) for RNN-Transducer."""

    def __init__(self, vocab_size: int, emb_dim: int = 64, hidden_dim: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True)

    def forward(
        self,
        targets: torch.Tensor,
        blank_id: int = 0,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Prepend blank SOS and run LSTM over ``(B, U)`` targets -> ``(B, U+1, H)``."""
        bsz = targets.shape[0]
        sos = torch.full((bsz, 1), blank_id, dtype=torch.long, device=targets.device)
        seq = torch.cat([sos, targets], dim=1) if targets.shape[1] > 0 else sos
        out, new_state = self.lstm(self.emb(seq), state)
        return out, new_state


class RNNTJointNetwork(nn.Module):
    """Combines acoustic frame f_t and prediction state g_u into (B, T, U+1, vocab) logits."""

    def __init__(self, enc_dim: int, pred_dim: int, joint_dim: int, vocab_size: int) -> None:
        super().__init__()
        self.enc_proj = nn.Linear(enc_dim, joint_dim)
        self.pred_proj = nn.Linear(pred_dim, joint_dim)
        self.out_proj = nn.Linear(joint_dim, vocab_size)

    def forward(self, enc_out: torch.Tensor, pred_out: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.enc_proj(enc_out)[:, :, None, :] + self.pred_proj(pred_out)[:, None, :, :])
        return self.out_proj(z)


def rnnt_loss_from_scratch(
    logits: torch.Tensor,
    targets: torch.Tensor,
    logit_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank_id: int = 0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Pure-PyTorch batched RNN-T 2D lattice forward log-probability loss (Graves, 2012).

    Args:
        logits: Joint logits ``(B, T, U+1, V)``.
        targets: Target token indices ``(B, U)``.
        logit_lengths: Acoustic lengths ``(B,)``.
        target_lengths: Target lengths ``(B,)``.
        blank_id: Index reserved for blank transition ``(t, u) -> (t+1, u)``.
    """
    log_probs = F.log_softmax(logits, dim=-1)
    bsz = logits.shape[0]
    losses: list[torch.Tensor] = []

    for b in range(bsz):
        t_len = int(logit_lengths[b].item())
        u_len = int(target_lengths[b].item())
        tgt = targets[b, :u_len]
        lp = log_probs[b, :t_len, : u_len + 1, :]  # (T, U+1, V)

        alpha_grid: list[list[torch.Tensor]] = []
        row0: list[torch.Tensor] = [lp.new_zeros(())]
        for u in range(1, u_len + 1):
            emit_tok = int(tgt[u - 1].item())
            row0.append(row0[u - 1] + lp[0, u - 1, emit_tok])
        alpha_grid.append(row0)

        for t in range(1, t_len):
            row: list[torch.Tensor] = [alpha_grid[t - 1][0] + lp[t - 1, 0, blank_id]]
            for u in range(1, u_len + 1):
                emit_tok = int(tgt[u - 1].item())
                from_top = alpha_grid[t - 1][u] + lp[t - 1, u, blank_id]
                from_left = row[u - 1] + lp[t, u - 1, emit_tok]
                row.append(torch.logaddexp(from_top, from_left))
            alpha_grid.append(row)

        total_log_p = alpha_grid[t_len - 1][u_len] + lp[t_len - 1, u_len, blank_id]
        losses.append(-total_log_p)

    vec = torch.stack(losses)
    if reduction == "none":
        return vec
    if reduction == "sum":
        return torch.sum(vec)
    if reduction == "mean":
        return torch.mean(vec)
    raise ValueError(f"Unsupported reduction '{reduction}'")


@torch.no_grad()
def rnnt_greedy_decode(
    enc_out: torch.Tensor,
    predictor: RNNTPredictor,
    joint: RNNTJointNetwork,
    blank_id: int = 0,
    max_symbols_per_step: int = 4,
) -> list[int]:
    """Decode single utterance ``enc_out`` ``(1, T, D)`` greedily along the 2D lattice."""
    t_len = enc_out.shape[1]
    prev_tok = torch.tensor([[blank_id]], dtype=torch.long, device=enc_out.device)
    pred_out, state = predictor.lstm(predictor.emb(prev_tok), None)
    emitted: list[int] = []

    for t in range(t_len):
        f_t = enc_out[:, t : t + 1, :]
        for _ in range(max_symbols_per_step):
            logits = joint(f_t, pred_out[:, -1:, :])[0, 0, 0]
            tok = int(torch.argmax(logits, dim=-1).item())
            if tok == blank_id:
                break
            emitted.append(tok)
            inp = predictor.emb(torch.tensor([[tok]], dtype=torch.long, device=enc_out.device))
            pred_out, state = predictor.lstm(inp, state)
    return emitted


class ChunkedStreamingASR:
    """Simulates low-latency chunked causal Conformer/CTC streaming + endpointing."""

    def __init__(
        self,
        chunk_frames: int = 16,
        left_context_frames: int = 32,
        frame_step_ms: float = 10.0,
        blank_id: int = 0,
    ) -> None:
        self.chunk_frames = chunk_frames
        self.left_context_frames = left_context_frames
        self.frame_step_ms = frame_step_ms
        self.blank_id = blank_id

    @torch.no_grad()
    def stream_features(
        self,
        conformer: ConformerBlock,
        proj: nn.Linear,
        feats: torch.Tensor,
    ) -> list[dict[str, object]]:
        """Process ``(1, T, D)`` features chunk-by-chunk returning progressive partial emissions."""
        total_t = feats.shape[1]
        emissions: list[dict[str, object]] = []
        committed: list[int] = []
        prev_raw: int | None = None

        for start in range(0, total_t, self.chunk_frames):
            end = min(total_t, start + self.chunk_frames)
            ctx_start = max(0, start - self.left_context_frames)
            window = feats[:, ctx_start:end, :]
            enc = conformer(window)
            tail = enc[:, -(end - start) :, :]
            log_p = F.log_softmax(proj(tail)[0], dim=-1)
            chunk_ids = torch.argmax(log_p, dim=-1).tolist()
            for tok in chunk_ids:
                if tok != prev_raw and tok != self.blank_id:
                    committed.append(tok)
                prev_raw = tok
            emissions.append(
                {
                    "chunk_end_frame": end,
                    "latency_ms": round((end - start) * self.frame_step_ms, 2),
                    "partial_tokens": list(committed),
                }
            )
        return emissions


@dataclass(frozen=True)
class AlignmentSegment:
    token_id: int
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    confidence: float


def ctc_forced_align(
    log_probs: torch.Tensor,
    targets: list[int] | torch.Tensor,
    blank_id: int = 0,
    frame_duration_sec: float = 0.02,
) -> list[AlignmentSegment]:
    """Compute forced frame-level timestamps via Viterbi backtracking on the CTC lattice."""
    if log_probs.ndim != 2:
        raise ValueError(f"Expected 2D (T, V) log_probs, got {log_probs.shape}")
    lp = log_probs.detach().cpu()
    t_steps = lp.shape[0]
    ext = ctc_prefix_extend(targets, blank_id=blank_id)
    s_len = len(ext)
    if s_len == 1:
        return []

    dp = torch.full((t_steps, s_len), NEG_INF, dtype=torch.float64)
    back = torch.zeros((t_steps, s_len), dtype=torch.long)
    dp[0, 0] = float(lp[0, ext[0]])
    dp[0, 1] = float(lp[0, ext[1]])

    for t in range(1, t_steps):
        for s in range(s_len):
            candidates = [(dp[t - 1, s], s)]
            if s >= 1:
                candidates.append((dp[t - 1, s - 1], s - 1))
            if s >= 2 and ext[s] != blank_id and ext[s] != ext[s - 2]:
                candidates.append((dp[t - 1, s - 2], s - 2))
            best_val, best_prev = max(candidates, key=lambda x: x[0])
            dp[t, s] = best_val + float(lp[t, ext[s]])
            back[t, s] = best_prev

    last_state = s_len - 1 if dp[-1, s_len - 1] >= dp[-1, s_len - 2] else s_len - 2
    state_path = [0] * t_steps
    state_path[-1] = last_state
    for t in range(t_steps - 1, 0, -1):
        state_path[t - 1] = int(back[t, state_path[t]].item())

    # Group contiguous frames belonging to odd (non-blank) lattice positions
    segments: list[AlignmentSegment] = []
    probs = torch.exp(lp)
    cur_state: int | None = None
    seg_start = 0

    def _flush(st_idx: int, start_f: int, end_f: int) -> None:
        if st_idx % 2 == 1:
            tok = ext[st_idx]
            conf = float(probs[start_f : end_f + 1, tok].mean().item())
            segments.append(
                AlignmentSegment(
                    token_id=tok,
                    start_frame=start_f,
                    end_frame=end_f,
                    start_sec=round(start_f * frame_duration_sec, 4),
                    end_sec=round((end_f + 1) * frame_duration_sec, 4),
                    confidence=round(conf, 4),
                )
            )

    for t, st in enumerate(state_path):
        if cur_state is None:
            cur_state = st
            seg_start = t
        elif st != cur_state:
            _flush(cur_state, seg_start, t - 1)
            cur_state = st
            seg_start = t
    if cur_state is not None:
        _flush(cur_state, seg_start, t_steps - 1)
    return segments
