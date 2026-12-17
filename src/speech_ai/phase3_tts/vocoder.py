"""Chapter 12: Phase retrieval & neural vocoders (Griffin-Lim, WaveNet, HiFi-GAN, MPD, Vocos)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from speech_ai.phase1_dsp.spectral import istft_from_scratch, mel_filterbank, stft_from_scratch


def mel_to_linear_stft_approx(
    mel_spec: np.ndarray,
    sample_rate: int = 16_000,
    n_fft: int = 512,
    is_log_mel: bool = True,
) -> np.ndarray:
    """Invert a (n_mels, T) Mel spectrogram approximately back to linear STFT magnitude via NNLS/pinv."""
    arr = np.asarray(mel_spec, dtype=np.float64)
    n_mels = arr.shape[0]
    fb = mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels).astype(np.float64)  # (n_mels, F)
    mel_mag = np.exp(arr) if is_log_mel else np.maximum(arr, 0.0)
    # Regularized pseudo-inverse recovers coarse linear spectral envelopes cleanly
    pinv = fb.T @ np.linalg.inv(fb @ fb.T + 1e-4 * np.eye(n_mels))
    lin_mag = np.maximum(pinv @ mel_mag, 0.0)
    return lin_mag.astype(np.float32)


def griffin_lim_vocoder(
    magnitude: np.ndarray,
    n_iter: int = 32,
    hop_length: int = 128,
    n_fft: int | None = None,
    seed: int = 0,
    return_history: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[float]]:
    """Griffin & Lim (1984) iterative alternating-projections phase reconstruction from magnitude STFT."""
    mag = np.maximum(np.asarray(magnitude, dtype=np.float64), 0.0)
    n_freq, n_frames = mag.shape
    fft_size = (n_freq - 1) * 2 if n_fft is None else n_fft

    rng = np.random.default_rng(seed)
    angles = np.exp(2j * np.pi * rng.random((n_freq, n_frames)))
    spec = mag * angles
    mag_norm = float(np.linalg.norm(mag) + 1e-10)
    conv_history: list[float] = []

    y = istft_from_scratch(spec, hop_length=hop_length)
    for _ in range(n_iter):
        re_spec = stft_from_scratch(y, n_fft=fft_size, hop_length=hop_length)
        t_min = min(re_spec.shape[1], n_frames)
        sc = float(np.linalg.norm(mag[:, :t_min] - np.abs(re_spec[:, :t_min])) / mag_norm)
        conv_history.append(sc)
        phase = re_spec[:, :t_min] / np.maximum(np.abs(re_spec[:, :t_min]), 1e-10)
        spec_updated = mag[:, :t_min] * phase
        y = istft_from_scratch(spec_updated, hop_length=hop_length)

    wav = y.astype(np.float32)
    return (wav, conv_history) if return_history else wav


class WaveNetResidualBlock(nn.Module):
    """Dilated causal gated tanh-sigmoid residual block conditioned on upsampled Mel frames."""

    def __init__(self, channels: int = 32, cond_channels: int = 80, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv_filter = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.conv_gate = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.cond_filter = nn.Conv1d(cond_channels, channels, kernel_size=1)
        self.cond_gate = nn.Conv1d(cond_channels, channels, kernel_size=1)
        self.res_proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.skip_proj = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xp = F.pad(x, (self.left_pad, 0))
        z = torch.tanh(self.conv_filter(xp) + self.cond_filter(cond)) * torch.sigmoid(
            self.conv_gate(xp) + self.cond_gate(cond)
        )
        return x + self.res_proj(z), self.skip_proj(z)


class TinyWaveNet(nn.Module):
    """Compact WaveNet autoregressive waveform predictor with exponential dilation stack."""

    def __init__(self, n_mels: int = 80, channels: int = 32, n_blocks: int = 4) -> None:
        super().__init__()
        self.in_conv = nn.Conv1d(1, channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [WaveNetResidualBlock(channels=channels, cond_channels=n_mels, dilation=2**i) for i in range(n_blocks)]
        )
        self.out_head = nn.Sequential(nn.ReLU(), nn.Conv1d(channels, channels, 1), nn.ReLU(), nn.Conv1d(channels, 1, 1), nn.Tanh())

    def forward(self, wav: torch.Tensor, upsampled_mel: torch.Tensor) -> torch.Tensor:
        """``wav`` shape ``(B, 1, N)``, ``upsampled_mel`` shape ``(B, n_mels, N)``."""
        h = self.in_conv(wav)
        skip_sum = torch.zeros_like(h)
        for blk in self.blocks:
            h, skip = blk(h, upsampled_mel)
            skip_sum = skip_sum + skip
        return self.out_head(skip_sum)


class HiFiGANResBlock(nn.Module):
    """HiFi-GAN residual block pairing multiple dilations for rich periodic harmonic synthesis."""

    def __init__(self, channels: int, kernel_size: int = 3, dilations: tuple[int, ...] = (1, 3, 5)) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                nn.Conv1d(channels, channels, kernel_size, dilation=d, padding=(kernel_size * d - d) // 2)
                for d in dilations
            ]
        )
        self.convs2 = nn.ModuleList(
            [nn.Conv1d(channels, channels, kernel_size, dilation=1, padding=(kernel_size - 1) // 2) for _ in dilations]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2, strict=True):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = x + xt
        return x


class TinyHiFiGANGenerator(nn.Module):
    """HiFi-GAN generator: Transposed-Conv upsampling + Multi-Receptive Field Fusion (MRF)."""

    def __init__(
        self,
        n_mels: int = 80,
        upsample_rates: tuple[int, ...] = (5, 4, 4),
        upsample_initial_channel: int = 64,
    ) -> None:
        super().__init__()
        self.conv_pre = nn.Conv1d(n_mels, upsample_initial_channel, kernel_size=7, padding=3)
        self.ups = nn.ModuleList()
        self.mrfs = nn.ModuleList()
        ch = upsample_initial_channel
        for rate in upsample_rates:
            next_ch = max(ch // 2, 16)
            self.ups.append(
                nn.ConvTranspose1d(
                    ch,
                    next_ch,
                    kernel_size=rate * 2,
                    stride=rate,
                    padding=(rate + 1) // 2,
                    output_padding=rate % 2,
                )
            )
            self.mrfs.append(
                nn.ModuleList(
                    [
                        HiFiGANResBlock(next_ch, kernel_size=3, dilations=(1, 3, 5)),
                        HiFiGANResBlock(next_ch, kernel_size=7, dilations=(1, 3, 5)),
                    ]
                )
            )
            ch = next_ch
        self.conv_post = nn.Conv1d(ch, 1, kernel_size=7, padding=3)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Upsample ``(B, n_mels, T)`` -> waveform ``(B, 1, T * prod(upsample_rates))``."""
        x = self.conv_pre(mel)
        for up, mrf_blocks in zip(self.ups, self.mrfs, strict=True):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            xs = sum(blk(x) for blk in mrf_blocks) / float(len(mrf_blocks))
            x = xs
        return torch.tanh(self.conv_post(F.leaky_relu(x, 0.1)))


class PeriodDiscriminator2D(nn.Module):
    """Single prime-period discriminator folding 1D waveforms into 2D harmonic phase grids."""

    def __init__(self, period: int, channels: int = 16) -> None:
        super().__init__()
        self.period = period
        self.convs = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0)),
            nn.LeakyReLU(0.1),
            nn.Conv2d(channels, channels * 2, kernel_size=(5, 1), stride=(3, 1), padding=(2, 0)),
            nn.LeakyReLU(0.1),
        )
        self.post = nn.Conv2d(channels * 2, 1, kernel_size=(3, 1), padding=(1, 0))

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        b, c, t = wav.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            wav = F.pad(wav, (0, n_pad), mode="reflect")
            t = t + n_pad
        x = wav.view(b, c, t // self.period, self.period)
        feats: list[torch.Tensor] = []
        for layer in self.convs:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                feats.append(x)
        score = self.post(x)
        return torch.flatten(score, 1, -1), feats


class MultiPeriodDiscriminator(nn.Module):
    """HiFi-GAN MPD stack inspecting prime periods ``(2, 3, 5, 7, 11)`` for pitch-period naturalness."""

    def __init__(self, periods: tuple[int, ...] = (2, 3, 5, 7, 11)) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList([PeriodDiscriminator2D(p) for p in periods])

    def forward(self, wav_real: torch.Tensor, wav_fake: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        scores_real, scores_fake = [], []
        for d in self.discriminators:
            sr, _ = d(wav_real)
            sf, _ = d(wav_fake)
            scores_real.append(sr)
            scores_fake.append(sf)
        return scores_real, scores_fake


def multi_resolution_stft_loss(
    wav_pred: torch.Tensor,
    wav_target: torch.Tensor,
    fft_sizes: tuple[int, ...] = (128, 256, 512),
    hop_sizes: tuple[int, ...] = (32, 64, 128),
) -> torch.Tensor:
    """Spectral convergence + log-magnitude L1 loss averaged across multiple STFT resolutions."""
    y_hat = wav_pred.squeeze(1)
    y = wav_target.squeeze(1)
    total = y.new_zeros(())
    for n_fft, hop in zip(fft_sizes, hop_sizes, strict=True):
        win = torch.hann_window(n_fft, device=y.device, dtype=y.dtype)
        s_hat = torch.stft(y_hat, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs() + 1e-7
        s_true = torch.stft(y, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs() + 1e-7
        sc = torch.linalg.norm(s_true - s_hat, dim=(-2, -1)) / (torch.linalg.norm(s_true, dim=(-2, -1)) + 1e-7)
        mag_l1 = F.l1_loss(torch.log(s_hat), torch.log(s_true))
        total = total + sc.mean() + mag_l1
    return total / float(len(fft_sizes))


class TinyVocosHead(nn.Module):
    """Vocos-style Fourier vocoder predicting complex STFT bins -> single-step ``torch.istft``."""

    def __init__(self, n_mels: int = 80, n_fft: int = 320, hop_length: int = 80, channels: int = 64) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        n_bins = n_fft // 2 + 1
        self.backbone = nn.Sequential(
            nn.Conv1d(n_mels, channels, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=7, padding=3, groups=channels),
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.GELU(),
        )
        self.spec_proj = nn.Conv1d(channels, n_bins * 2, kernel_size=1)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        h = self.backbone(mel)
        raw = self.spec_proj(h)  # (B, 2*F, T)
        n_bins = self.n_fft // 2 + 1
        log_mag, phase = torch.split(raw, [n_bins, n_bins], dim=1)
        mag = torch.exp(log_mag.clamp(max=6.0))
        spec = mag * (torch.cos(phase) + 1j * torch.sin(phase))
        win = torch.hann_window(self.n_fft, device=mel.device, dtype=mel.dtype)
        return torch.istft(spec, n_fft=self.n_fft, hop_length=self.hop_length, window=win).unsqueeze(1)
