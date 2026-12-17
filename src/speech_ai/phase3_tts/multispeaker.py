"""Chapter 15: Multi-speaker embeddings, Global Style Tokens (GST), zero-shot cross-lingual voice cloning, and consent checks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class VoiceCloningSafetyCheck:
    """Explicit speaker-consent & provenance metadata required before zero-shot cloning."""

    speaker_id: str
    consent_verified: bool
    watermark_enabled: bool
    source_language: str
    target_language: str


def verify_voice_cloning_consent(
    speaker_id: str,
    consent_verified: bool,
    watermark_enabled: bool = True,
    source_language: str = "en",
    target_language: str = "te",
) -> VoiceCloningSafetyCheck:
    """Enforce explicit speaker consent gating before cloning a voice across English/Hindi/Telugu."""
    if not consent_verified:
        raise PermissionError(f"Zero-shot cloning blocked: verified consent required for speaker '{speaker_id}'.")
    return VoiceCloningSafetyCheck(
        speaker_id=speaker_id,
        consent_verified=True,
        watermark_enabled=watermark_enabled,
        source_language=source_language,
        target_language=target_language,
    )


class SpeakerEncoder(nn.Module):
    """Compact SV2TTS / ECAPA-inspired speaker encoder using Attentive Statistics Pooling -> L2 unit sphere."""

    def __init__(self, n_mels: int = 80, channels: int = 64, spk_dim: int = 64) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_mels, channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, dilation=2, padding=2),
            nn.ReLU(),
        )
        self.attn_score = nn.Sequential(nn.Conv1d(channels, channels // 2, 1), nn.Tanh(), nn.Conv1d(channels // 2, 1, 1))
        self.proj = nn.Linear(channels * 2, spk_dim)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Encode reference Mel ``(B, n_mels, T)`` into unit-norm speaker embedding ``(B, spk_dim)``."""
        h = self.conv(mel)  # (B, C, T)
        w = F.softmax(self.attn_score(h), dim=-1)  # (B, 1, T)
        mean = (h * w).sum(dim=-1)
        var = (((h - mean.unsqueeze(-1)) ** 2) * w).sum(dim=-1).clamp(min=1e-6)
        std = torch.sqrt(var)
        stats = torch.cat([mean, std], dim=-1)
        return F.normalize(self.proj(stats), p=2, dim=-1)


def cosine_speaker_similarity(emb_a: torch.Tensor, emb_b: torch.Tensor) -> torch.Tensor:
    """Compute pairwise cosine similarity between L2 speaker embeddings (for cloning consistency eval)."""
    return F.cosine_similarity(emb_a, emb_b, dim=-1)


class GlobalStyleTokens(nn.Module):
    """Wang et al. (2018) GST: reference prosody encoder attending over K unsupervised style tokens."""

    def __init__(self, n_mels: int = 80, d_style: int = 64, n_tokens: int = 8, n_heads: int = 4) -> None:
        super().__init__()
        self.ref_conv = nn.Sequential(
            nn.Conv1d(n_mels, d_style, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(d_style, d_style, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.gru = nn.GRU(d_style, d_style, batch_first=True)
        self.style_bank = nn.Parameter(torch.randn(n_tokens, d_style) * 0.1)
        self.mha = nn.MultiheadAttention(embed_dim=d_style, num_heads=n_heads, batch_first=True)

    def forward(self, ref_mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(style_embedding (B, d_style), token_weights (B, n_tokens))``."""
        h = self.ref_conv(ref_mel).transpose(1, 2)
        _, hn = self.gru(h)
        query = hn.transpose(0, 1)  # (B, 1, D)
        keys = torch.tanh(self.style_bank).unsqueeze(0).expand(query.shape[0], -1, -1)
        style_out, attn_w = self.mha(query, keys, keys)
        return style_out.squeeze(1), attn_w.squeeze(1)

    def mix_styles(self, weights: torch.Tensor) -> torch.Tensor:
        """Manually interpolate ``weights (B, n_tokens)`` over the GST bank for direct prosody control."""
        w = F.softmax(weights, dim=-1) if weights.min() < 0 or not torch.allclose(weights.sum(-1), torch.ones_like(weights.sum(-1))) else weights
        return w @ torch.tanh(self.style_bank)


class SpeakerConditionedDecoder(nn.Module):
    """Zero-shot FiLM-conditioned acoustic decoder combining text features, speaker timbre, & GST style."""

    def __init__(self, vocab_size: int, d_model: int = 64, n_mels: int = 80) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.gamma_proj = nn.Linear(d_model * 2, d_model)
        self.beta_proj = nn.Linear(d_model * 2, d_model)
        self.decoder = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, n_mels, kernel_size=3, padding=1),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        spk_emb: torch.Tensor,
        style_emb: torch.Tensor,
        lang_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Synthesize Mel frames ``(B, n_mels, N)`` conditioned via FiLM ``(1 + gamma) * h + beta``."""
        h = self.emb(tokens)  # (B, N, D)
        if lang_emb is not None:
            h = h + lang_emb.unsqueeze(1)
        cond = torch.cat([spk_emb, style_emb], dim=-1)
        gamma = self.gamma_proj(cond).unsqueeze(1)
        beta = self.beta_proj(cond).unsqueeze(1)
        h_mod = (1.0 + gamma) * h + beta
        return self.decoder(h_mod.transpose(1, 2))
