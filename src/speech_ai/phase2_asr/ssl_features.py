"""Chapter 6: Self-supervised speech representations — Wav2Vec 2.0, HuBERT, XLS-R."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvFeatureEncoder(nn.Module):
    """7-layer-style 1D CNN waveform feature encoder downsampling 16 kHz audio by 320x (50 Hz).

    Default stride stack ``(5, 2, 2, 2, 2, 2, 2)`` multiplies to ``320`` samples, matching
    Wav2Vec 2.0 / HuBERT's exact ``20 ms`` latent frame stride at ``16,000 Hz``.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        strides: tuple[int, ...] = (5, 2, 2, 2, 2, 2, 2),
        kernels: tuple[int, ...] = (10, 3, 3, 3, 3, 2, 2),
    ) -> None:
        super().__init__()
        if len(strides) != len(kernels):
            raise ValueError("strides and kernels must have identical length")
        layers: list[nn.Module] = []
        in_ch = 1
        for idx, (k, s) in enumerate(zip(kernels, strides, strict=True)):
            layers.append(nn.Conv1d(in_ch, hidden_dim, kernel_size=k, stride=s, bias=False))
            if idx == 0:
                layers.append(nn.GroupNorm(num_groups=hidden_dim, num_channels=hidden_dim, affine=True))
            layers.append(nn.GELU())
            in_ch = hidden_dim
        self.net = nn.Sequential(*layers)
        self.total_stride = int(np.prod(strides))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, samples)`` waveform into ``(B, T_frames, hidden_dim)`` latents."""
        if wav.ndim == 2:
            x = wav[:, None, :]
        elif wav.ndim == 3:
            x = wav
        else:
            raise ValueError(f"Expected 2D or 3D audio tensor, got {wav.shape}")
        return self.net(x).transpose(1, 2)


def compute_mask_indices(
    batch_size: int,
    seq_len: int,
    mask_prob: float = 0.065,
    mask_length: int = 10,
    min_masks: int = 1,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Sample Wav2Vec 2.0 / HuBERT contiguous time-span masks of shape ``(B, T)`` (bool)."""
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    generator = rng or np.random.default_rng(0)
    mask = np.zeros((batch_size, seq_len), dtype=bool)
    eff_len = min(mask_length, max(1, seq_len // 2))
    num_starts = max(min_masks, int(round(mask_prob * seq_len)))

    for b in range(batch_size):
        starts = generator.choice(max(1, seq_len - eff_len + 1), size=num_starts, replace=True)
        for st in starts:
            mask[b, st : min(seq_len, st + eff_len)] = True
    return torch.from_numpy(mask)


def gumbel_vector_quantizer(
    logits: torch.Tensor,
    num_groups: int = 2,
    num_vars: int = 320,
    temperature: float = 1.0,
    hard: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Wav2Vec 2.0 product-quantizer soft/hard selection and codebook diversity loss.

    Args:
        logits: Quantizer logits of shape ``(N, num_groups * num_vars)``.
        num_groups: Number of product-quantizer codebooks ``G``.
        num_vars: Entries per codebook ``V``.
        temperature: Gumbel-Softmax temperature.
        hard: Use straight-through argmax selection during forward pass.

    Returns:
        Tuple ``(probs_one_hot, soft_probs, diversity_loss)``.
    """
    n_items, feat_dim = logits.shape
    if feat_dim != num_groups * num_vars:
        raise ValueError(f"Expected last dim {num_groups * num_vars}, got {feat_dim}")
    reshaped = logits.view(n_items, num_groups, num_vars)
    probs = F.gumbel_softmax(reshaped, tau=temperature, hard=hard, dim=-1)
    soft_probs = F.softmax(reshaped, dim=-1)
    avg_probs = soft_probs.mean(dim=0)  # (G, V)
    entropy = -torch.sum(avg_probs * torch.log(avg_probs.clamp(min=1e-7)), dim=-1)
    max_entropy = float(np.log(num_vars))
    diversity_loss = (max_entropy - entropy.mean()) / max(max_entropy, 1e-6)
    return probs, soft_probs, diversity_loss


def infonce_contrastive_loss(
    predicted: torch.Tensor,
    positive_targets: torch.Tensor,
    distractors: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Compute InfoNCE contrastive objective used in CPC & Wav2Vec 2.0.

    Args:
        predicted: Context vectors ``(M, D)`` at masked positions.
        positive_targets: True quantized targets ``(M, D)``.
        distractors: Sampled negative targets ``(M, K, D)``.
        temperature: Cosine similarity logit temperature ``kappa``.
    """
    pred_n = F.normalize(predicted, dim=-1)
    pos_n = F.normalize(positive_targets, dim=-1)
    neg_n = F.normalize(distractors, dim=-1)

    pos_sim = torch.sum(pred_n * pos_n, dim=-1, keepdim=True)  # (M, 1)
    neg_sim = torch.bmm(neg_n, pred_n.unsqueeze(-1)).squeeze(-1)  # (M, K)
    logits = torch.cat([pos_sim, neg_sim], dim=-1) / max(temperature, 1e-6)
    labels = torch.zeros(predicted.shape[0], dtype=torch.long, device=predicted.device)
    return F.cross_entropy(logits, labels)


def fit_kmeans_units(
    features: np.ndarray,
    num_clusters: int = 32,
    n_iters: int = 15,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Lloyd k-means discovering discrete acoustic units (HuBERT Phase 1)."""
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D (N, D) feature matrix, got {x.shape}")
    n_samples = x.shape[0]
    k = min(num_clusters, n_samples)
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n_samples, size=k, replace=False)
    centroids = x[init_idx].copy()
    labels = np.zeros(n_samples, dtype=np.int64)

    for _ in range(n_iters):
        dists = (
            np.sum(x**2, axis=1, keepdims=True)
            - 2.0 * (x @ centroids.T)
            + np.sum(centroids**2, axis=1)[None, :]
        )
        labels = np.argmin(dists, axis=1)
        for c in range(k):
            members = x[labels == c]
            if len(members) > 0:
                centroids[c] = members.mean(axis=0)
    return centroids, labels


def hubert_masked_ce_loss(
    logits: torch.Tensor,
    target_units: torch.Tensor,
    mask_indices: torch.Tensor,
) -> torch.Tensor:
    """Compute HuBERT cross-entropy restricted strictly to masked frame indices."""
    masked_logits = logits[mask_indices]
    masked_targets = target_units[mask_indices]
    if masked_logits.numel() == 0:
        return logits.new_zeros(())
    return F.cross_entropy(masked_logits, masked_targets)


class TinySSLEncoder(nn.Module):
    """Minimal Wav2Vec 2.0 / HuBERT style raw-waveform SSL encoder for Chapter 6 labs."""

    def __init__(
        self,
        hidden_dim: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        num_units: int = 32,
    ) -> None:
        super().__init__()
        self.feature_encoder = ConvFeatureEncoder(hidden_dim=hidden_dim)
        self.mask_emb = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.pos_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=15, padding=7, groups=4)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_dim,
                    nhead=n_heads,
                    dim_feedforward=2 * hidden_dim,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.unit_head = nn.Linear(hidden_dim, num_units)

    def forward(
        self,
        wav: torch.Tensor,
        mask_indices: torch.Tensor | None = None,
        return_all_layers: bool = False,
    ) -> dict[str, Any]:
        """Extract CNN latents, Transformer contextual hidden states, and unit logits."""
        cnn_feats = self.feature_encoder(wav)
        x = cnn_feats.clone()
        if mask_indices is not None:
            x[mask_indices] = self.mask_emb.to(dtype=x.dtype, device=x.device)

        x = x + F.gelu(self.pos_conv(x.transpose(1, 2)).transpose(1, 2))
        layer_states: list[torch.Tensor] = []
        for layer in self.layers:
            x = layer(x)
            if return_all_layers:
                layer_states.append(x)
        logits = self.unit_head(x)
        return {
            "cnn_features": cnn_feats,
            "last_hidden_state": x,
            "layer_states": layer_states,
            "unit_logits": logits,
        }


def load_hf_ssl_representations(
    audio: np.ndarray,
    sample_rate: int = 16000,
    model_id: str = "facebook/wav2vec2-base-960h",
    layer_index: int = -1,
) -> np.ndarray:
    """Extract hidden representations from a Hugging Face Wav2Vec2/HuBERT/XLS-R checkpoint."""
    try:
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise ImportError(
            "load_hf_ssl_representations requires optional 'asr' packages. "
            "Install with: uv sync --extra asr"
        ) from exc

    extractor = transformers.AutoFeatureExtractor.from_pretrained(model_id)
    model = transformers.AutoModel.from_pretrained(model_id, output_hidden_states=True)
    model.eval()
    inputs = extractor(audio, sampling_rate=sample_rate, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    hidden_states = outputs.hidden_states[layer_index][0]
    return hidden_states.cpu().numpy()
