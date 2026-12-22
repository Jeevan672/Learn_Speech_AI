"""Chapter 26: Speech-to-Speech Translation (S2ST) & kNN Voice Conversion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from speech_ai.phase2_asr.whisper_runner import sinusoidal_positional_encoding


@dataclass(frozen=True)
class CascadedS2STBudget:
    """Latency and error-compounding model comparing Cascaded (ASR->MT->TTS) vs. Direct S2ST."""

    asr_ms: float = 220.0
    mt_ms: float = 90.0
    tts_ms: float = 160.0
    direct_s2st_ms: float = 240.0
    asr_err_rate: float = 0.08
    mt_err_rate: float = 0.10
    tts_err_rate: float = 0.04

    @property
    def cascaded_latency_ms(self) -> float:
        return self.asr_ms + self.mt_ms + self.tts_ms

    @property
    def latency_saving_ms(self) -> float:
        return self.cascaded_latency_ms - self.direct_s2st_ms

    @property
    def cascaded_clean_prob(self) -> float:
        """Probability all three independent stages succeed without error propagation."""
        return (1.0 - self.asr_err_rate) * (1.0 - self.mt_err_rate) * (1.0 - self.tts_err_rate)

    @property
    def cascaded_compounded_error_rate(self) -> float:
        return 1.0 - self.cascaded_clean_prob


class DiscreteUnitS2ST(nn.Module):
    """Minimal encoder-decoder S2ST mapping source acoustic frames directly to target discrete units.

    Follows Lee et al. (2021) textless speech-to-speech translation: bypasses intermediate text
    by decoding target-language SSL/semantic unit IDs directly from source acoustic frames via
    encoder self-attention + causal decoder cross-attention.
    """

    def __init__(
        self,
        in_dim: int = 32,
        d_model: int = 32,
        target_unit_vocab: int = 64,
        n_heads: int = 4,
        num_layers: int = 1,
        bos_id: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.target_unit_vocab = target_unit_vocab
        self.bos_id = bos_id

        self.src_proj = nn.Linear(in_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model, dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.tgt_emb = nn.Embedding(target_unit_vocab, d_model)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model, dropout=0.0, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.unit_head = nn.Linear(d_model, target_unit_vocab)

    def encode(self, src_features: torch.Tensor) -> torch.Tensor:
        t_s = src_features.shape[1]
        pos = sinusoidal_positional_encoding(t_s, self.d_model).to(
            device=src_features.device, dtype=src_features.dtype
        )
        return self.encoder(self.src_proj(src_features) + pos)

    def forward(
        self,
        src_features: torch.Tensor,
        tgt_unit_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Teacher-forced forward predicting ``tgt_unit_ids [B, U]`` from ``src_features [B, T, D]``."""
        mem = self.encode(src_features)
        bsz, u_len = tgt_unit_ids.shape
        bos = torch.full((bsz, 1), self.bos_id, dtype=tgt_unit_ids.dtype, device=tgt_unit_ids.device)
        dec_in_ids = torch.cat([bos, tgt_unit_ids[:, :-1]], dim=1)
        pos_d = sinusoidal_positional_encoding(u_len, self.d_model).to(device=mem.device, dtype=mem.dtype)
        causal = torch.triu(torch.full((u_len, u_len), float("-inf"), device=mem.device), diagonal=1)
        dec_out = self.decoder(self.tgt_emb(dec_in_ids) + pos_d, mem, tgt_mask=causal)
        logits = self.unit_head(dec_out)
        loss = F.cross_entropy(logits.reshape(-1, self.target_unit_vocab), tgt_unit_ids.reshape(-1))
        return {"logits": logits, "memory": mem, "loss": loss}

    @torch.no_grad()
    def greedy_translate(self, src_features: torch.Tensor, max_units: int = 12) -> torch.Tensor:
        """Autoregressively decode discrete target-language speech units ``[B, max_units]``."""
        mem = self.encode(src_features)
        bsz = src_features.shape[0]
        cur = torch.full((bsz, 1), self.bos_id, dtype=torch.long, device=mem.device)
        for _ in range(max_units):
            u_cur = cur.shape[1]
            pos_d = sinusoidal_positional_encoding(u_cur, self.d_model).to(device=mem.device, dtype=mem.dtype)
            causal = torch.triu(torch.full((u_cur, u_cur), float("-inf"), device=mem.device), diagonal=1)
            dec_out = self.decoder(self.tgt_emb(cur) + pos_d, mem, tgt_mask=causal)
            next_tok = self.unit_head(dec_out[:, -1:, :]).argmax(dim=-1)
            cur = torch.cat([cur, next_tok], dim=1)
        return cur[:, 1:]


def knn_voice_conversion(
    src_feats: np.ndarray,
    target_pool: np.ndarray,
    k: int = 4,
) -> dict[str, np.ndarray | float]:
    """Training-free kNN-VC feature conversion (Baas et al., 2023).

    For each source SSL frame ``(T_src, D)``, finds the top-``k`` closest frames in the target
    speaker's matching pool ``(N_tgt, D)`` by cosine similarity and replaces it with their
    unweighted mean—preserving source timing/content while mapping timbre to the target speaker.
    """
    src = np.asarray(src_feats, dtype=np.float64)
    pool = np.asarray(target_pool, dtype=np.float64)
    if src.ndim != 2 or pool.ndim != 2 or src.shape[1] != pool.shape[1]:
        raise ValueError(f"Expected matching 2D (T, D) and (N, D) arrays, got {src.shape} and {pool.shape}")
    if src.shape[0] == 0 or pool.shape[0] == 0:
        raise ValueError("Source features and target pool must both be non-empty.")
    if k < 1 or k > pool.shape[0]:
        raise ValueError(f"k must be in [1, {pool.shape[0]}], got {k}")

    src_n = src / np.maximum(np.linalg.norm(src, axis=1, keepdims=True), 1e-12)
    pool_n = pool / np.maximum(np.linalg.norm(pool, axis=1, keepdims=True), 1e-12)
    sim = src_n @ pool_n.T  # (T_src, N_tgt)

    # Sort descending by cosine similarity (deterministic tie-break via mergesort)
    top_idx = np.argsort(-sim, axis=1, kind="mergesort")[:, :k]
    converted = pool[top_idx].mean(axis=1)
    top_sims = np.take_along_axis(sim, top_idx, axis=1)
    return {
        "converted": converted.astype(np.float32),
        "neighbor_indices": top_idx.astype(np.int64),
        "mean_cosine_sim": round(float(np.mean(top_sims)), 4),
    }


def compute_prosody_preservation(
    src_f0_hz: np.ndarray,
    out_f0_hz: np.ndarray,
    src_energy: np.ndarray | None = None,
    out_energy: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate pitch-contour (voiced log-F0 Pearson r) and energy correlation preservation."""
    f1 = np.asarray(src_f0_hz, dtype=np.float64)
    f2 = np.asarray(out_f0_hz, dtype=np.float64)
    n = min(f1.size, f2.size)
    if n == 0:
        raise ValueError("Pitch arrays must be non-empty.")
    f1, f2 = f1[:n], f2[:n]
    voiced = (f1 > 0.0) & (f2 > 0.0)
    if int(voiced.sum()) >= 2:
        lf1 = np.log(f1[voiced])
        lf2 = np.log(f2[voiced])
        if np.std(lf1) > 1e-9 and np.std(lf2) > 1e-9:
            f0_corr = float(np.corrcoef(lf1, lf2)[0, 1])
        else:
            f0_corr = 0.0
        semitone_rmse = float(np.sqrt(np.mean((12.0 * np.log2(f1[voiced] / f2[voiced])) ** 2)))
    else:
        f0_corr = 0.0
        semitone_rmse = 0.0

    energy_corr = 0.0
    if src_energy is not None and out_energy is not None:
        e1 = np.asarray(src_energy, dtype=np.float64)
        e2 = np.asarray(out_energy, dtype=np.float64)
        m = min(e1.size, e2.size)
        if m >= 2 and np.std(e1[:m]) > 1e-9 and np.std(e2[:m]) > 1e-9:
            energy_corr = float(np.corrcoef(e1[:m], e2[:m])[0, 1])

    return {
        "voiced_frames": float(int(voiced.sum())),
        "log_f0_pearson_r": round(f0_corr, 4),
        "semitone_rmse": round(semitone_rmse, 4),
        "energy_pearson_r": round(energy_corr, 4),
    }
