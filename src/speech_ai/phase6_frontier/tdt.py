"""Chapter 21: Token-and-Duration Transducers (TDT) for frame-skipping streaming ASR (Xu et al., 2023)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from speech_ai.phase2_asr.streaming import RNNTPredictor


@dataclass(frozen=True)
class TDTDecodeResult:
    """Output summary from frame-skipping greedy TDT decoding."""

    tokens: list[int]
    durations: list[int]
    steps_taken: int
    total_frames: int
    frames_skipped: int
    speedup_ratio: float


class TDTJointNetwork(nn.Module):
    """Factored TDT Joint Network predicting independent token and duration logits (Xu et al., 2023).

    Given encoder frames ``[B, T, D_enc]`` and prediction network states ``[B, U+1, D_pred]``,
    predicts:
      - ``token_logits`` of shape ``[B, T, U+1, vocab_size]``
      - ``duration_logits`` of shape ``[B, T, U+1, d_max + 1]`` for durations ``{0, ..., d_max}``
    such that ``P(v, d | t, u) = P_T(v | t, u) * P_D(d | t, u)``.
    """

    def __init__(
        self,
        enc_dim: int,
        pred_dim: int,
        joint_dim: int,
        vocab_size: int,
        d_max: int = 4,
    ) -> None:
        super().__init__()
        if d_max < 0:
            raise ValueError(f"d_max must be >= 0, got {d_max}")
        self.d_max = d_max
        self.enc_proj = nn.Linear(enc_dim, joint_dim)
        self.pred_proj = nn.Linear(pred_dim, joint_dim)
        self.token_head = nn.Linear(joint_dim, vocab_size)
        self.duration_head = nn.Linear(joint_dim, d_max + 1)

    def forward(
        self,
        enc_out: torch.Tensor,
        pred_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse ``enc_out`` ``[B, T, D_e]`` and ``pred_out`` ``[B, U+1, D_p]`` into factored heads."""
        z = torch.tanh(self.enc_proj(enc_out)[:, :, None, :] + self.pred_proj(pred_out)[:, None, :, :])
        return self.token_head(z), self.duration_head(z)


def tdt_loss_from_scratch(
    token_logits: torch.Tensor,
    duration_logits: torch.Tensor,
    targets: torch.Tensor,
    logit_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank_id: int = 0,
    sigma: float = 0.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Pure-PyTorch 2D log-space TDT dynamic programming loss (Xu et al., 2023).

    Rules enforced at every lattice cell ``(t, u)``:
      1. Non-blank emissions ``(y_u, d)`` allow ``d >= 0``, transitioning ``(t, u) -> (t + d, u + 1)``.
      2. When ``d_max >= 1``, blank emissions disallow ``d = 0`` (forcing ``d >= 1`` so ``t`` strictly
         advances ``(t, u) -> (t + d, u)`` without infinite self-loops).
      3. When ``d_max == 0`` (degenerate single-duration limit), non-blanks use ``d = 0`` and blank
         transitions step by ``d = 1``, reducing mathematically to classic RNN-T loss.
    """
    if token_logits.shape[:3] != duration_logits.shape[:3]:
        raise ValueError(
            f"Shape mismatch: token_logits {token_logits.shape[:3]} vs duration_logits {duration_logits.shape[:3]}"
        )
    if duration_logits.ndim != 4 or duration_logits.shape[-1] < 1:
        raise ValueError(f"duration_logits must have shape [B, T, U+1, D_max+1], got {duration_logits.shape}")

    log_p_t = F.log_softmax(token_logits, dim=-1) - float(sigma)
    log_p_d = F.log_softmax(duration_logits, dim=-1)
    d_max = duration_logits.shape[-1] - 1
    bsz = token_logits.shape[0]
    losses: list[torch.Tensor] = []

    for b in range(bsz):
        t_len = int(logit_lengths[b].item())
        u_len = int(target_lengths[b].item())
        tgt = targets[b, :u_len]
        lp_t = log_p_t[b, :t_len, : u_len + 1, :]
        lp_d = log_p_d[b, :t_len, : u_len + 1, :]

        incoming: list[list[list[torch.Tensor]]] = [
            [[] for _ in range(u_len + 1)] for _ in range(t_len)
        ]
        incoming[0][0].append(lp_t.new_zeros(()))
        terminal_terms: list[torch.Tensor] = []

        for t in range(t_len):
            for u in range(u_len + 1):
                if not incoming[t][u]:
                    continue
                alpha_tu = (
                    incoming[t][u][0]
                    if len(incoming[t][u]) == 1
                    else torch.logsumexp(torch.stack(incoming[t][u]), dim=0)
                )

                # 1. Non-blank transition: (t, u) -> (t + d, u + 1), d in {0, ..., d_max}
                if u < u_len:
                    emit_tok = int(tgt[u].item())
                    tok_lp = lp_t[t, u, emit_tok]
                    for d in range(d_max + 1):
                        trans_lp = alpha_tu + tok_lp + lp_d[t, u, d]
                        next_t = t + d
                        if next_t < t_len:
                            incoming[next_t][u + 1].append(trans_lp)
                        elif u + 1 == u_len:
                            terminal_terms.append(trans_lp)

                # 2. Blank transition: d = 0 forbidden; advance time t -> t + d for d >= 1
                blank_lp = lp_t[t, u, blank_id]
                if d_max == 0:
                    # RNN-T compatibility limit: d=0 disallowed for blank, step t -> t + 1 with 0 dur offset
                    trans_lp = alpha_tu + blank_lp + lp_d[t, u, 0]
                    if t + 1 < t_len:
                        incoming[t + 1][u].append(trans_lp)
                    elif u == u_len:
                        terminal_terms.append(trans_lp)
                else:
                    for d in range(1, d_max + 1):
                        trans_lp = alpha_tu + blank_lp + lp_d[t, u, d]
                        next_t = t + d
                        if next_t < t_len:
                            incoming[next_t][u].append(trans_lp)
                        elif u == u_len:
                            terminal_terms.append(trans_lp)

        if not terminal_terms:
            raise RuntimeError("No valid terminating path found in TDT lattice.")
        total_log_p = (
            terminal_terms[0]
            if len(terminal_terms) == 1
            else torch.logsumexp(torch.stack(terminal_terms), dim=0)
        )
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
def tdt_greedy_decode(
    enc_out: torch.Tensor,
    predictor: RNNTPredictor,
    joint: TDTJointNetwork,
    blank_id: int = 0,
    max_symbols_per_step: int = 4,
) -> TDTDecodeResult:
    """Frame-skipping greedy TDT inference on single utterance ``enc_out`` ``[1, T, D]``."""
    t_len = enc_out.shape[1]
    prev_tok = torch.tensor([[blank_id]], dtype=torch.long, device=enc_out.device)
    pred_out, state = predictor.lstm(predictor.emb(prev_tok), None)

    emitted: list[int] = []
    durations: list[int] = []
    steps_taken = 0
    visited_frames: set[int] = set()
    t = 0

    while t < t_len:
        visited_frames.add(t)
        f_t = enc_out[:, t : t + 1, :]
        emitted_at_t = 0
        while emitted_at_t < max_symbols_per_step:
            tok_logits, dur_logits = joint(f_t, pred_out[:, -1:, :])
            steps_taken += 1
            tok = int(torch.argmax(tok_logits[0, 0, 0], dim=-1).item())
            d_max = dur_logits.shape[-1] - 1

            if tok == blank_id:
                if d_max == 0:
                    step_d = 1
                else:
                    # Exclude d=0 on blank emissions so decoding matches training loss rules.
                    step_d = int(torch.argmax(dur_logits[0, 0, 0, 1:], dim=-1).item()) + 1
                durations.append(step_d)
                t += step_d
                break

            dur = int(torch.argmax(dur_logits[0, 0, 0], dim=-1).item())

            emitted.append(tok)
            durations.append(dur)
            inp = predictor.emb(torch.tensor([[tok]], dtype=torch.long, device=enc_out.device))
            pred_out, state = predictor.lstm(inp, state)
            emitted_at_t += 1
            if dur > 0:
                t += dur
                break
        else:
            # Guard against degenerate d=0 emission loops by advancing one frame.
            t += 1

    frames_skipped = max(0, t_len - len(visited_frames))
    rnnt_evals = t_len + len(emitted)
    speedup_ratio = float(rnnt_evals) / float(max(1, steps_taken))
    return TDTDecodeResult(
        tokens=emitted,
        durations=durations,
        steps_taken=steps_taken,
        total_frames=t_len,
        frames_skipped=frames_skipped,
        speedup_ratio=round(speedup_ratio, 4),
    )
