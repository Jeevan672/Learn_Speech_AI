"""Chapter 14: Modern generative TTS — SoundStream/EnCodec RVQ, VALL-E Codec LM, and Optimal-Transport Flow Matching."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualVectorQuantizer(nn.Module):
    """Multi-stage Residual Vector Quantizer (SoundStream / EnCodec) with straight-through gradients."""

    def __init__(self, n_quantizers: int = 4, codebook_size: int = 64, dim: int = 32, commit_weight: float = 0.25) -> None:
        super().__init__()
        self.n_quantizers = n_quantizers
        self.codebook_size = codebook_size
        self.dim = dim
        self.commit_weight = commit_weight
        self.codebooks = nn.ModuleList([nn.Embedding(codebook_size, dim) for _ in range(n_quantizers)])
        for cb in self.codebooks:
            nn.init.uniform_(cb.weight, -0.5 / dim, 0.5 / dim)

    def bitrate_bps(self, frame_rate_hz: float = 75.0) -> float:
        """Exact discrete token bitrate ``frame_rate * N_q * log2(V)`` in bits per second."""
        return float(frame_rate_hz * self.n_quantizers * math.log2(self.codebook_size))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize ``z`` ``(B, C, T)`` into ``(z_q, codes (B, N_q, T), commitment_loss)``."""
        z_bt = z.transpose(1, 2)  # (B, T, C)
        residual = z_bt
        quantized_sum = torch.zeros_like(z_bt)
        all_codes: list[torch.Tensor] = []
        commit_loss = z.new_zeros(())

        for cb in self.codebooks:
            flat = residual.reshape(-1, self.dim)
            # Squared Euclidean distance ||r - e||^2 = ||r||^2 + ||e||^2 - 2 r·e
            dist = (
                flat.pow(2).sum(dim=1, keepdim=True)
                + cb.weight.pow(2).sum(dim=1).unsqueeze(0)
                - 2.0 * (flat @ cb.weight.t())
            )
            indices = dist.argmin(dim=1).view(z_bt.shape[0], z_bt.shape[1])
            q_stage = cb(indices)
            commit_loss = commit_loss + self.commit_weight * F.mse_loss(residual, q_stage.detach())
            quantized_sum = quantized_sum + q_stage
            residual = residual - q_stage.detach()
            all_codes.append(indices)

        # Straight-through estimator preserves gradients cleanly into encoder
        z_q = z_bt + (quantized_sum - z_bt).detach()
        codes = torch.stack(all_codes, dim=1)  # (B, N_q, T)
        return z_q.transpose(1, 2), codes, commit_loss

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """Reconstruct quantized latents ``(B, C, T)`` by summing embeddings across RVQ stages."""
        out = None
        for q, cb in enumerate(self.codebooks):
            stage = cb(codes[:, q, :])
            out = stage if out is None else out + stage
        assert out is not None
        return out.transpose(1, 2)


class TinyNeuralCodec(nn.Module):
    """Compact SEANet-style Conv Encoder -> RVQ -> ConvTranspose Decoder neural audio codec."""

    def __init__(self, n_quantizers: int = 4, codebook_size: int = 64, dim: int = 32, stride: int = 80) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, dim, kernel_size=9, padding=4),
            nn.ELU(),
            nn.Conv1d(dim, dim, kernel_size=stride * 2, stride=stride, padding=stride // 2),
        )
        self.rvq = ResidualVectorQuantizer(n_quantizers=n_quantizers, codebook_size=codebook_size, dim=dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(dim, dim, kernel_size=stride * 2, stride=stride, padding=stride // 2),
            nn.ELU(),
            nn.Conv1d(dim, 1, kernel_size=9, padding=4),
            nn.Tanh(),
        )

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(wav)
        z_q, codes, commit_loss = self.rvq(z)
        wav_hat = self.decoder(z_q)
        return wav_hat, codes, commit_loss


class CodecLanguageModel(nn.Module):
    """VALL-E style AR Stage-0 predictor + NAR residual stage refiner conditioned on text & prompt codes."""

    def __init__(self, text_vocab: int, code_vocab: int = 64, n_quantizers: int = 4, d_model: int = 64) -> None:
        super().__init__()
        self.code_vocab = code_vocab
        self.n_quantizers = n_quantizers
        self.text_emb = nn.Embedding(text_vocab, d_model)
        self.code_embs = nn.ModuleList([nn.Embedding(code_vocab, d_model) for _ in range(n_quantizers)])
        self.ar_layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model, nhead=4, dim_feedforward=128, batch_first=True) for _ in range(2)])
        self.ar_head = nn.Linear(d_model, code_vocab)
        self.nar_stage_emb = nn.Embedding(n_quantizers, d_model)
        self.nar_head = nn.Linear(d_model, code_vocab)

    def forward_ar(self, text_ids: torch.Tensor, prev_q0_codes: torch.Tensor) -> torch.Tensor:
        """Predict next Stage-0 RVQ code distribution causally over acoustic tokens."""
        t_feat = self.text_emb(text_ids)
        a_feat = self.code_embs[0](prev_q0_codes)
        seq = torch.cat([t_feat, a_feat], dim=1)
        l_tot = seq.shape[1]
        causal = torch.triu(torch.full((l_tot, l_tot), float("-inf"), device=seq.device), diagonal=1)
        h = seq
        for layer in self.ar_layers:
            h = layer(h, src_mask=causal)
        return self.ar_head(h[:, text_ids.shape[1] :, :])

    def forward_nar_stage(self, text_ids: torch.Tensor, coarse_codes: torch.Tensor, target_stage: int) -> torch.Tensor:
        """Predict fine RVQ stage ``target_stage >= 1`` in parallel conditioned on summed coarser codes."""
        t_feat = self.text_emb(text_ids)
        a_sum = sum(self.code_embs[q](coarse_codes[:, q, :]) for q in range(target_stage))
        stage_vec = self.nar_stage_emb(torch.full((1,), target_stage, device=text_ids.device)).unsqueeze(1)
        seq = torch.cat([t_feat, a_sum + stage_vec], dim=1)
        h = seq
        for layer in self.ar_layers:
            h = layer(h)
        return self.nar_head(h[:, text_ids.shape[1] :, :])


class ConditionalFlowMatcher(nn.Module):
    """Optimal-Transport Conditional Flow Matching (Lipman et al. 2022 / Matcha-TTS / F5-TTS)."""

    def __init__(self, mel_dim: int = 80, cond_dim: int = 64, sigma_min: float = 1e-4) -> None:
        super().__init__()
        self.sigma_min = sigma_min
        self.time_mlp = nn.Sequential(nn.Linear(1, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.net = nn.Sequential(
            nn.Conv1d(mel_dim + cond_dim, cond_dim * 2, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(cond_dim * 2, mel_dim, kernel_size=3, padding=1),
        )

    def ot_interpolate(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute OT conditional state ``x_t`` and exact linear target vector field ``u_t``."""
        t_view = t.view(-1, 1, 1)
        x_t = (1.0 - (1.0 - self.sigma_min) * t_view) * x0 + t_view * x1
        target_u = x1 - (1.0 - self.sigma_min) * x0
        return x_t, target_u

    def forward(self, x_t: torch.Tensor, cond: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict velocity field ``v_theta(x_t, t | cond)`` matching ``x_t`` shape ``(B, n_mels, T)``."""
        t_emb = self.time_mlp(t.view(-1, 1)).unsqueeze(2).expand(-1, -1, x_t.shape[2])
        return self.net(torch.cat([x_t, cond + t_emb], dim=1))

    def compute_loss(self, x1: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Compute simulation-free CFM regression loss over random ``t ~ Uniform(0, 1)``."""
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)
        x_t, target_u = self.ot_interpolate(x0, x1, t)
        pred_v = self(x_t, cond, t)
        return F.mse_loss(pred_v, target_u)

    @torch.no_grad()
    def sample_ode(self, cond: torch.Tensor, n_steps: int = 8, seed: int | None = None) -> torch.Tensor:
        """Integrate ``dx/dt = v_theta(x, t | cond)`` from ``t=0`` noise to ``t=1`` clean Mel via Euler/Midpoint."""
        b, _, t_frames = cond.shape
        gen = torch.Generator(device=cond.device)
        if seed is not None:
            gen.manual_seed(seed)
        x = torch.randn((b, self.net[0].in_channels - cond.shape[1], t_frames), generator=gen, device=cond.device, dtype=cond.dtype)
        dt = 1.0 / float(n_steps)
        for step in range(n_steps):
            t_cur = torch.full((b,), step * dt, device=cond.device, dtype=cond.dtype)
            t_mid = torch.full((b,), (step + 0.5) * dt, device=cond.device, dtype=cond.dtype)
            k1 = self(x, cond, t_cur)
            k2 = self(x + 0.5 * dt * k1, cond, t_mid)
            x = x + dt * k2
        return x
