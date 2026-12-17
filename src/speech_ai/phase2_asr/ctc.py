"""Chapter 4: Speech recognition fundamentals — GMM-HMM Viterbi alignment and from-scratch CTC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e30


@dataclass
class DiagonalGMM:
    """Simple diagonal-covariance Gaussian Mixture emission model per HMM state.

    Attributes:
        means: Shape ``(num_states, num_mixtures, feat_dim)``.
        vars_: Positive variances of shape ``(num_states, num_mixtures, feat_dim)``.
        weights: Mixture weights summing to 1 along ``num_mixtures``.
    """

    means: np.ndarray
    vars_: np.ndarray
    weights: np.ndarray

    def log_emission(self, features: np.ndarray) -> np.ndarray:
        """Compute frame log-likelihoods ``log P(x_t | state=s)`` of shape ``(T, num_states)``."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D (T, D) feature matrix, got {x.shape}")
        # x: (T, 1, 1, D), means/vars_: (1, S, M, D)
        diff = x[:, None, None, :] - self.means[None, :, :, :]
        inv_var = 1.0 / np.maximum(self.vars_[None, :, :, :], 1e-8)
        log_det = np.sum(np.log(2.0 * np.pi * np.maximum(self.vars_[None, :, :, :], 1e-8)), axis=-1)
        quad = np.sum((diff**2) * inv_var, axis=-1)
        log_comp = -0.5 * (log_det + quad) + np.log(np.maximum(self.weights[None, :, :], 1e-12))
        m_max = np.max(log_comp, axis=-1, keepdims=True)
        log_prob = m_max[..., 0] + np.log(np.sum(np.exp(log_comp - m_max), axis=-1))
        return log_prob.astype(np.float64)


def viterbi_hmm_decode(
    log_emission: np.ndarray,
    log_transition: np.ndarray,
    log_init: np.ndarray,
) -> tuple[list[int], float]:
    """Decode the highest-probability HMM state path using log-domain Viterbi DP."""
    emit = np.asarray(log_emission, dtype=np.float64)
    trans = np.asarray(log_transition, dtype=np.float64)
    init = np.asarray(log_init, dtype=np.float64)
    t_steps, n_states = emit.shape
    if t_steps == 0:
        return [], 0.0

    dp = np.full((t_steps, n_states), -np.inf, dtype=np.float64)
    back = np.zeros((t_steps, n_states), dtype=np.int64)
    dp[0] = init + emit[0]

    for t in range(1, t_steps):
        scores = dp[t - 1, :, None] + trans  # (prev_s, curr_s)
        best_prev = np.argmax(scores, axis=0)
        dp[t] = scores[best_prev, np.arange(n_states)] + emit[t]
        back[t] = best_prev

    best_last = int(np.argmax(dp[-1]))
    best_score = float(dp[-1, best_last])
    path = [0] * t_steps
    path[-1] = best_last
    for t in range(t_steps - 1, 0, -1):
        path[t - 1] = int(back[t, path[t]])
    return path, best_score


def ctc_collapse(sequence: list[int] | np.ndarray, blank_id: int = 0) -> list[int]:
    """Apply CTC B(pi) collapsing: merge adjacent repeats, then remove blank tokens."""
    collapsed: list[int] = []
    prev: int | None = None
    for tok_raw in sequence:
        tok = int(tok_raw)
        if tok != prev and tok != blank_id:
            collapsed.append(tok)
        prev = tok
    return collapsed


def ctc_prefix_extend(targets: list[int] | torch.Tensor, blank_id: int = 0) -> list[int]:
    """Expand length-U label sequence into length 2U+1 blank-interleaved state sequence."""
    seq = targets.tolist() if isinstance(targets, torch.Tensor) else list(targets)
    extended: list[int] = [blank_id]
    for tok in seq:
        extended.append(int(tok))
        extended.append(blank_id)
    return extended


def ctc_forward_log_probs(
    log_probs: torch.Tensor,
    targets: list[int] | torch.Tensor,
    blank_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute forward log-probabilities alpha[t, s] over extended CTC lattice (T, 2U+1).

    Args:
        log_probs: Single utterance log-probabilities of shape ``(T, vocab_size)``.
        targets: Target token indices of length ``U``.
        blank_id: Index reserved for CTC blank epsilon.

    Returns:
        Tuple ``(alpha, total_log_prob)``.
    """
    if log_probs.ndim != 2:
        raise ValueError(f"Expected 2D (T, V) log_probs for single sequence, got {log_probs.shape}")
    t_steps = log_probs.shape[0]
    ext = ctc_prefix_extend(targets, blank_id=blank_id)
    s_len = len(ext)
    device, dtype = log_probs.device, log_probs.dtype

    neg_inf = log_probs.new_full((), NEG_INF)
    alpha_rows: list[torch.Tensor] = []

    row0 = [log_probs[0, ext[0]]]
    if s_len > 1:
        row0.append(log_probs[0, ext[1]])
        row0.extend([neg_inf] * (s_len - 2))
    alpha_rows.append(torch.stack(row0))

    for t in range(1, t_steps):
        prev = alpha_rows[t - 1]
        cur_cells: list[torch.Tensor] = []
        for s in range(s_len):
            acc = prev[s]
            if s >= 1:
                acc = torch.logaddexp(acc, prev[s - 1])
            if s >= 2 and ext[s] != blank_id and ext[s] != ext[s - 2]:
                acc = torch.logaddexp(acc, prev[s - 2])
            cur_cells.append(acc + log_probs[t, ext[s]])
        alpha_rows.append(torch.stack(cur_cells))

    alpha = torch.stack(alpha_rows, dim=0).to(device=device, dtype=dtype)
    if s_len == 1:
        total = alpha[-1, 0]
    else:
        total = torch.logaddexp(alpha[-1, s_len - 1], alpha[-1, s_len - 2])
    return alpha, total


def ctc_loss_from_scratch(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank_id: int = 0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Pure-PyTorch batched CTC loss matching ``torch.nn.functional.ctc_loss`` numerically.

    Args:
        log_probs: Shape ``(T, B, V)`` log-softmax probabilities.
        targets: Concatenated 1D target labels or 2D ``(B, U_max)`` padded targets.
        input_lengths: Shape ``(B,)``.
        target_lengths: Shape ``(B,)``.
        blank_id: Index of blank token.
        reduction: ``"mean"`` (normalizes by target_length before averaging batch, like PyTorch),
            ``"sum"``, or ``"none"``.
    """
    if log_probs.ndim != 3:
        raise ValueError(f"Expected (T, B, V) log_probs, got {log_probs.shape}")
    _, batch_size, _ = log_probs.shape
    losses: list[torch.Tensor] = []

    offset = 0
    for b in range(batch_size):
        t_len = int(input_lengths[b].item())
        u_len = int(target_lengths[b].item())
        if targets.ndim == 2:
            tgt = targets[b, :u_len]
        else:
            tgt = targets[offset : offset + u_len]
            offset += u_len

        _, total_log_p = ctc_forward_log_probs(log_probs[:t_len, b, :], tgt, blank_id=blank_id)
        losses.append(-total_log_p)

    loss_vec = torch.stack(losses)
    if reduction == "none":
        return loss_vec
    if reduction == "sum":
        return torch.sum(loss_vec)
    if reduction == "mean":
        denom = target_lengths.to(dtype=loss_vec.dtype).clamp(min=1.0)
        return torch.mean(loss_vec / denom)
    raise ValueError(f"Unsupported reduction '{reduction}'")


def ctc_greedy_decode(
    log_probs: torch.Tensor | np.ndarray,
    blank_id: int = 0,
) -> list[int]:
    """Run argmax at every frame followed by CTC collapsing."""
    if isinstance(log_probs, torch.Tensor):
        best_path = torch.argmax(log_probs, dim=-1).detach().cpu().tolist()
    else:
        best_path = np.argmax(log_probs, axis=-1).tolist()
    return ctc_collapse(best_path, blank_id=blank_id)


class TinyCTCEncoder(nn.Module):
    """Lightweight Conv1d + BiGRU CTC acoustic model for synthetic Chapter 4 demos."""

    def __init__(self, n_mels: int = 40, hidden_dim: int = 64, vocab_size: int = 32) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_mels, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.rnn = nn.GRU(
            hidden_dim,
            hidden_dim // 2,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
        )
        self.proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, n_mels, T)`` log-Mel spectrogram into ``(T', B, vocab_size)`` log-probs."""
        feat = self.conv(log_mel).transpose(1, 2)  # (B, T', H)
        enc, _ = self.rnn(feat)
        logits = self.proj(enc).transpose(0, 1)  # (T', B, V)
        return F.log_softmax(logits, dim=-1)
