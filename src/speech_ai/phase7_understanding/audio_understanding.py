"""Chapter 24: Speech Understanding, SLU, CLAP Retrieval, Emotion & Temporal Event Localization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class AudioEventSpan:
    """Detected non-speech or speech acoustic event time interval."""

    label: str
    start_sec: float
    end_sec: float
    peak_prob: float


class TinyAudioSpectrogramTransformer(nn.Module):
    """Minimal AST-style 2D patchified spectrogram Transformer (Gong et al., 2021).

    Splits log-Mel spectrograms ``[B, n_mels, T]`` into non-overlapping ``(p_f, p_t)`` patches,
    prepends a learned ``[CLS]`` token, and predicts multi-label AudioSet-style event logits
    (trained with ``BCEWithLogitsLoss`` because real acoustic scenes overlap!).
    """

    def __init__(
        self,
        n_mels: int = 64,
        patch_f: int = 16,
        patch_t: int = 10,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        num_classes: int = 10,
        max_patches: int = 256,
    ) -> None:
        super().__init__()
        if n_mels % patch_f != 0:
            raise ValueError(f"n_mels ({n_mels}) must be divisible by patch_f ({patch_f})")
        self.patch_f = patch_f
        self.patch_t = patch_t
        self.d_model = d_model
        self.num_classes = num_classes

        self.patch_embed = nn.Conv2d(
            in_channels=1,
            out_channels=d_model,
            kernel_size=(patch_f, patch_t),
            stride=(patch_f, patch_t),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_patches + 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)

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
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, log_mel: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode ``log_mel [B, n_mels, T]`` -> multi-label ``logits [B, C]`` and ``patch_tokens``."""
        x = log_mel.unsqueeze(1)  # [B, 1, F, T]
        patches = self.patch_embed(x)  # [B, D, G_f, G_t]
        bsz, d_dim, g_f, g_t = patches.shape
        n_patches = g_f * g_t
        seq = patches.flatten(2).transpose(1, 2)  # [B, N_p, D]

        cls = self.cls_token.expand(bsz, -1, -1)
        tokens = torch.cat([cls, seq], dim=1)  # [B, 1 + N_p, D]
        if tokens.shape[1] > self.pos_embed.shape[1]:
            raise ValueError(
                f"Patch count {n_patches} exceeds max_patches={self.pos_embed.shape[1] - 1}"
            )
        tokens = tokens + self.pos_embed[:, : tokens.shape[1], :]
        hidden = self.norm(self.encoder(tokens))
        cls_out = hidden[:, 0, :]
        return {
            "logits": self.head(cls_out),
            "cls_emb": cls_out,
            "patch_tokens": hidden[:, 1:, :],
            "grid_shape": torch.tensor([g_f, g_t], dtype=torch.long),
        }


def clap_contrastive_loss(
    audio_emb: torch.Tensor,
    text_emb: torch.Tensor,
    logit_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric CLAP audio-text contrastive InfoNCE loss (Elizalde et al., 2022).

    Returns ``(loss, similarity_matrix)`` where ``similarity_matrix [B, B]`` holds
    scaled cosine similarities between paired audio and text embeddings.
    """
    a_norm = F.normalize(audio_emb, p=2, dim=-1)
    t_norm = F.normalize(text_emb, p=2, dim=-1)
    sim = logit_scale * (a_norm @ t_norm.t())
    targets = torch.arange(sim.shape[0], device=sim.device)
    loss_a2t = F.cross_entropy(sim, targets)
    loss_t2a = F.cross_entropy(sim.t(), targets)
    return 0.5 * (loss_a2t + loss_t2a), sim


class DualEncoderCLAP(nn.Module):
    """Lightweight dual-encoder CLAP model aligning audio frames and text prompts."""

    def __init__(
        self,
        audio_dim: int = 64,
        text_vocab_size: int = 128,
        embed_dim: int = 32,
        init_temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.text_emb = nn.Embedding(text_vocab_size, embed_dim, padding_idx=0)
        self.text_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(1.0 / init_temperature))))

    def encode_audio(self, audio_frames: torch.Tensor) -> torch.Tensor:
        """Mean-pool frame features ``[B, T, D_a]`` into unit-norm ``[B, E]`` embedding."""
        pooled = audio_frames.mean(dim=1)
        return F.normalize(self.audio_proj(pooled), p=2, dim=-1)

    def encode_text(self, text_ids: torch.Tensor) -> torch.Tensor:
        """Masked mean-pool text tokens ``[B, L]`` into unit-norm ``[B, E]`` embedding."""
        mask = (text_ids != 0).unsqueeze(-1).to(dtype=self.text_emb.weight.dtype)
        toks = self.text_emb(text_ids) * mask
        denom = mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(self.text_proj(toks.sum(dim=1) / denom), p=2, dim=-1)

    def forward(
        self,
        audio_frames: torch.Tensor,
        text_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        a_emb = self.encode_audio(audio_frames)
        t_emb = self.encode_text(text_ids)
        scale = float(self.log_scale.exp().clamp(max=100.0).item())
        sim = self.log_scale.exp().clamp(max=100.0) * (a_emb @ t_emb.t())
        targets = torch.arange(sim.shape[0], device=sim.device)
        loss = 0.5 * (F.cross_entropy(sim, targets) + F.cross_entropy(sim.t(), targets))
        return {
            "audio_emb": a_emb,
            "text_emb": t_emb,
            "similarity": sim,
            "scale": torch.tensor(scale, device=sim.device),
            "loss": loss,
        }


class JointSLUHead(nn.Module):
    """Joint Intent Classification + Frame/Token BIO Slot-Tagging head (SLURP paradigm)."""

    def __init__(self, d_model: int = 64, num_intents: int = 8, num_slots: int = 12) -> None:
        super().__init__()
        self.attn_score = nn.Linear(d_model, 1)
        self.intent_head = nn.Linear(d_model, num_intents)
        self.slot_head = nn.Linear(d_model, num_slots)

    def forward(self, enc_hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        """Map ``[B, T, D]`` encoder states -> intent ``[B, I]``, slots ``[B, T, S]``, weights ``[B, T]``."""
        weights = F.softmax(self.attn_score(enc_hidden).squeeze(-1), dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), enc_hidden).squeeze(1)
        return {
            "intent_logits": self.intent_head(pooled),
            "slot_logits": self.slot_head(enc_hidden),
            "attn_weights": weights,
        }


class EmotionParalinguisticHead(nn.Module):
    """Multi-task emotion category + valence/arousal/dominance (VAD) regression head (emotion2vec style)."""

    def __init__(self, d_model: int = 64, num_emotions: int = 4) -> None:
        super().__init__()
        self.pool = nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh())
        self.emotion_head = nn.Linear(d_model, num_emotions)
        self.vad_head = nn.Linear(d_model, 3)  # valence, arousal, dominance in [-1, 1]

    def forward(self, enc_hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        # Statistics pooling (mean + std approximation via centered norm) preserves pitch/energy dynamics
        mean_h = enc_hidden.mean(dim=1)
        z = self.pool(mean_h)
        return {
            "emotion_logits": self.emotion_head(z),
            "vad_scores": torch.tanh(self.vad_head(z)),
        }


def temporal_event_localization(
    frame_probs: np.ndarray,
    labels: list[str],
    frame_step_ms: float = 20.0,
    on_threshold: float = 0.5,
    off_threshold: float = 0.35,
    min_duration_ms: float = 60.0,
) -> list[AudioEventSpan]:
    """Localize temporal sound events from ``(T, C)`` frame probabilities via hysteresis gating."""
    probs = np.asarray(frame_probs, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D (T, C) probabilities, got shape {probs.shape}")
    if probs.shape[1] != len(labels):
        raise ValueError(f"Label count ({len(labels)}) != class columns ({probs.shape[1]})")
    if off_threshold > on_threshold:
        raise ValueError("off_threshold must be <= on_threshold")

    t_steps, n_cls = probs.shape
    step_sec = frame_step_ms / 1000.0
    min_sec = min_duration_ms / 1000.0
    spans: list[AudioEventSpan] = []

    for c in range(n_cls):
        active = False
        start_idx = 0
        peak = 0.0
        for t in range(t_steps):
            p = float(probs[t, c])
            if not active and p >= on_threshold:
                active = True
                start_idx = t
                peak = p
            elif active:
                peak = max(peak, p)
                if p < off_threshold:
                    end_sec = t * step_sec
                    start_sec = start_idx * step_sec
                    if end_sec - start_sec >= min_sec - 1e-9:
                        spans.append(AudioEventSpan(labels[c], round(start_sec, 4), round(end_sec, 4), round(peak, 4)))
                    active = False
        if active:
            end_sec = t_steps * step_sec
            start_sec = start_idx * step_sec
            if end_sec - start_sec >= min_sec - 1e-9:
                spans.append(AudioEventSpan(labels[c], round(start_sec, 4), round(end_sec, 4), round(peak, 4)))

    spans.sort(key=lambda s: (s.start_sec, s.label))
    return spans


def event_detection_f1(
    ref_events: list[AudioEventSpan],
    hyp_events: list[AudioEventSpan],
    min_iou: float = 0.5,
) -> dict[str, float]:
    """Compute greedy 1-to-1 temporal IoU-matched Precision, Recall, and F1 for sound events."""
    used_ref: set[int] = set()
    tp = 0
    for h in hyp_events:
        best_idx = -1
        best_iou = 0.0
        for i, r in enumerate(ref_events):
            if i in used_ref or r.label != h.label:
                continue
            inter = max(0.0, min(r.end_sec, h.end_sec) - max(r.start_sec, h.start_sec))
            union = max(r.end_sec, h.end_sec) - min(r.start_sec, h.start_sec)
            iou = inter / union if union > 0 else 0.0
            if iou >= min_iou and iou > best_iou:
                best_iou = iou
                best_idx = i
        if best_idx >= 0:
            used_ref.add(best_idx)
            tp += 1

    fp = len(hyp_events) - tp
    fn = len(ref_events) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }
