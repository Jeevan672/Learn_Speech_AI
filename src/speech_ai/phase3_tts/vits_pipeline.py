"""Chapter 13: Glow-TTS & VITS — Invertible Normalizing Flows, Monotonic Alignment Search (MAS), and End-to-End CVAE."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from speech_ai.phase3_tts.vocoder import TinyHiFiGANGenerator


@torch.no_grad()
def monotonic_alignment_search(log_prob_matrix: np.ndarray | torch.Tensor) -> np.ndarray:
    """Glow-TTS / VITS Monotonic Alignment Search (MAS) finding optimal binary monotonic path.

    Given ``log_prob_matrix`` of shape ``(N_text, T_mel)`` where entry ``(i, j)`` is
    ``log N(z_j; mu_i, sigma_i^2)``, finds binary matrix ``A in {0, 1}^{N x T}`` maximizing
    ``sum_{i,j} A_{i,j} * log_prob[i, j]`` subject to monotonic stepping from ``(0, 0)`` to ``(N-1, T-1)``.
    """
    val = log_prob_matrix.detach().cpu().numpy() if isinstance(log_prob_matrix, torch.Tensor) else np.asarray(log_prob_matrix)
    n_text, t_mel = val.shape
    if n_text == 0 or t_mel == 0:
        raise ValueError("log_prob_matrix must be non-empty")

    q = np.full((n_text, t_mel), -1e12, dtype=np.float64)
    q[0, 0] = float(val[0, 0])
    for j in range(1, t_mel):
        q[0, j] = q[0, j - 1] + float(val[0, j])

    for i in range(1, n_text):
        for j in range(i, t_mel):
            prev_stay = q[i, j - 1]
            prev_step = q[i - 1, j - 1]
            q[i, j] = max(prev_stay, prev_step) + float(val[i, j])

    # Backtrack from (N-1, T-1) cleanly
    path = np.zeros((n_text, t_mel), dtype=np.float32)
    idx = n_text - 1
    for j in range(t_mel - 1, -1, -1):
        path[idx, j] = 1.0
        if idx > 0 and j > 0:
            if q[idx - 1, j - 1] >= q[idx, j - 1]:
                idx -= 1
    return path


def gaussian_alignment_log_probs(
    z: torch.Tensor,
    mu_p: torch.Tensor,
    log_sigma_p: torch.Tensor,
) -> torch.Tensor:
    """Compute pairwise log Gaussian likelihood ``(B, N_text, T_mel)`` across text & latent frames."""
    # z: (B, C, T), mu_p/log_sigma_p: (B, C, N)
    c_dim = z.shape[1]
    sigma_sq = torch.exp(2.0 * log_sigma_p).clamp(min=1e-6)  # (B, C, N)
    inv_var = 1.0 / sigma_sq
    # Expand across N and T: term = -0.5 * sum_c [(z - mu)^2 / sigma^2 + 2 log_sigma + log(2pi)]
    diff_sq = (z.unsqueeze(2) - mu_p.unsqueeze(3)) ** 2  # (B, C, N, T)
    weighted = (diff_sq * inv_var.unsqueeze(3)).sum(dim=1)  # (B, N, T)
    log_det = (2.0 * log_sigma_p).sum(dim=1).unsqueeze(2)  # (B, N, 1)
    const = float(c_dim * math.log(2.0 * math.pi))
    return -0.5 * (const + log_det + weighted)


class AffineCouplingFlow(nn.Module):
    """Exact invertible affine coupling layer transforming posterior latents ``z <-> f(z)``."""

    def __init__(self, channels: int = 32, hidden_channels: int = 32) -> None:
        super().__init__()
        if channels % 2 != 0:
            raise ValueError("AffineCouplingFlow requires even channel dimension")
        half = channels // 2
        self.half = half
        self.net = nn.Sequential(
            nn.Conv1d(half, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_channels, half * 2, kernel_size=1),
        )
        # Zero-init last layer gives identity initialization at step 0
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, reverse: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply coupling ``y = f(x)`` (``reverse=False``) or exact inverse ``x = f^-1(y)``."""
        x0, x1 = torch.split(x, [self.half, self.half], dim=1)
        stats = self.net(x0)
        t, logs = torch.split(stats, [self.half, self.half], dim=1)
        logs = torch.tanh(logs) * 2.0  # Bounded scaling guarantees invertibility
        if not reverse:
            y1 = x1 * torch.exp(logs) + t
            log_det = logs.sum(dim=(1, 2))
            return torch.cat([x0, y1], dim=1), log_det
        y1 = (x1 - t) * torch.exp(-logs)
        return torch.cat([x0, y1], dim=1), -logs.sum(dim=(1, 2))


def kl_divergence_flow(
    z_p: torch.Tensor,
    log_det: torch.Tensor,
    mu_p: torch.Tensor,
    log_sigma_p: torch.Tensor,
    log_sigma_q: torch.Tensor,
) -> torch.Tensor:
    """Compute flow-augmented VITS KL divergence ``D_KL(q(z|y) || p(f(z)|c, A))`` averaged over batch."""
    kl_elem = (
        log_sigma_p
        - log_sigma_q
        - 0.5
        + 0.5 * ((z_p - mu_p) ** 2) * torch.exp(-2.0 * log_sigma_p)
    )
    return (kl_elem.sum(dim=(1, 2)) - log_det).mean() / max(float(z_p.shape[2]), 1.0)


class TinyVITS(nn.Module):
    """Compact end-to-end VITS integrating Text Prior, Posterior Encoder, MAS, Coupling Flow, and HiFi-GAN."""

    def __init__(self, vocab_size: int, n_mels: int = 80, latent_channels: int = 32, upsample_rates: tuple[int, ...] = (5, 4, 4)) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.text_emb = nn.Embedding(vocab_size, latent_channels)
        self.text_enc = nn.Sequential(
            nn.Conv1d(latent_channels, latent_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.prior_stats = nn.Conv1d(latent_channels, latent_channels * 2, kernel_size=1)
        self.dur_head = nn.Sequential(nn.Conv1d(latent_channels, latent_channels, 3, padding=1), nn.ReLU(), nn.Conv1d(latent_channels, 1, 1))

        self.post_enc = nn.Sequential(nn.Conv1d(n_mels, latent_channels, kernel_size=3, padding=1), nn.ReLU())
        self.post_stats = nn.Conv1d(latent_channels, latent_channels * 2, kernel_size=1)
        self.flow = AffineCouplingFlow(channels=latent_channels, hidden_channels=latent_channels)
        self.decoder = TinyHiFiGANGenerator(n_mels=latent_channels, upsample_rates=upsample_rates, upsample_initial_channel=64)

    def forward(self, tokens: torch.Tensor, mel: torch.Tensor) -> dict[str, torch.Tensor]:
        h_text = self.text_enc(self.text_emb(tokens).transpose(1, 2))
        mu_p_text, log_sigma_p_text = torch.split(self.prior_stats(h_text), self.latent_channels, dim=1)
        log_dur_pred = self.dur_head(h_text).squeeze(1)

        h_post = self.post_enc(mel)
        mu_q, log_sigma_q = torch.split(self.post_stats(h_post), self.latent_channels, dim=1)
        z = mu_q + torch.exp(log_sigma_q) * torch.randn_like(mu_q)
        z_p, log_det = self.flow(z, reverse=False)

        with torch.no_grad():
            pair_lp = gaussian_alignment_log_probs(z_p, mu_p_text, log_sigma_p_text)  # (B, N, T)
            attn_list = [torch.from_numpy(monotonic_alignment_search(pair_lp[b])).to(z.device) for b in range(z.shape[0])]
            attn = torch.stack(attn_list, dim=0)  # (B, N, T)

        mu_p = torch.bmm(mu_p_text, attn)  # (B, C, T)
        log_sigma_p = torch.bmm(log_sigma_p_text, attn)
        dur_target = attn.sum(dim=2)  # (B, N)
        kl_loss = kl_divergence_flow(z_p, log_det, mu_p, log_sigma_p, log_sigma_q)
        dur_loss = F.mse_loss(log_dur_pred, torch.log(dur_target + 1e-6))
        wav_hat = self.decoder(z)
        return {
            "waveform": wav_hat,
            "alignment": attn,
            "durations": dur_target,
            "kl_loss": kl_loss,
            "dur_loss": dur_loss,
        }

    @torch.no_grad()
    def infer(self, tokens: torch.Tensor, noise_scale: float = 0.667, length_scale: float = 1.0) -> torch.Tensor:
        """Parallel text-to-waveform inference via predicted durations and inverse normalizing flow."""
        h_text = self.text_enc(self.text_emb(tokens).transpose(1, 2))
        mu_p_text, log_sigma_p_text = torch.split(self.prior_stats(h_text), self.latent_channels, dim=1)
        log_dur = self.dur_head(h_text).squeeze(1)
        durs = torch.ceil(torch.exp(log_dur) * length_scale).long().clamp(min=1)
        mu_exp = torch.repeat_interleave(mu_p_text[0], durs[0], dim=1).unsqueeze(0)
        ls_exp = torch.repeat_interleave(log_sigma_p_text[0], durs[0], dim=1).unsqueeze(0)
        z_p = mu_exp + torch.exp(ls_exp) * torch.randn_like(mu_exp) * noise_scale
        z, _ = self.flow(z_p, reverse=True)
        return self.decoder(z)
