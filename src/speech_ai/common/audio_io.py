"""Standardized WAV I/O (via soundfile), waveform inspection, and synthetic speech/DSP builders."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal as sp_signal


@dataclass(frozen=True)
class WaveformStats:
    """Summary inspection metrics for an audio waveform."""

    sample_rate: int
    num_samples: int
    num_channels: int
    duration_sec: float
    peak_abs: float
    peak_dbfs: float
    rms: float
    rms_dbfs: float
    dc_offset: float
    clipped_samples: int
    zero_crossing_rate: float


def load_audio(
    path: str | Path,
    target_sr: int | None = None,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Load WAV/FLAC audio via soundfile as float32 in [-1, 1] (optionally mono & resampled)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if mono and data.shape[1] > 1:
        audio = data.mean(axis=1)
    elif mono:
        audio = data[:, 0]
    else:
        audio = data

    if target_sr is not None and target_sr != sr:
        gcd = math.gcd(sr, target_sr)
        up = target_sr // gcd
        down = sr // gcd
        axis = 0
        audio = sp_signal.resample_poly(audio, up=up, down=down, axis=axis).astype(np.float32)
        sr = target_sr

    return np.ascontiguousarray(audio, dtype=np.float32), int(sr)


def save_wav(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int,
    subtype: str = "PCM_16",
) -> Path:
    """Write a waveform to disk using soundfile (never deprecated torchaudio backends)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    sf.write(str(out_path), arr, int(sample_rate), subtype=subtype)
    return out_path


def inspect_waveform(audio: np.ndarray, sample_rate: int) -> WaveformStats:
    """Compute time-domain summary statistics for a waveform array."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        num_channels = 1
        mono = arr
    elif arr.ndim == 2:
        # Handle (samples, channels)
        num_channels = arr.shape[1]
        mono = arr.mean(axis=1)
    else:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

    n = int(mono.shape[0])
    if n == 0:
        raise ValueError("Cannot inspect empty waveform")

    peak_abs = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono**2)))
    eps = 1e-12
    peak_dbfs = float(20.0 * np.log10(max(peak_abs, eps)))
    rms_dbfs = float(20.0 * np.log10(max(rms, eps)))
    dc_offset = float(np.mean(mono))
    clipped = int(np.sum(np.abs(mono) >= 0.9999))

    signs = mono >= 0.0
    zcr = float(np.mean(signs[1:] != signs[:-1])) if n > 1 else 0.0

    return WaveformStats(
        sample_rate=int(sample_rate),
        num_samples=n,
        num_channels=num_channels,
        duration_sec=float(n / sample_rate),
        peak_abs=peak_abs,
        peak_dbfs=peak_dbfs,
        rms=rms,
        rms_dbfs=rms_dbfs,
        dc_offset=dc_offset,
        clipped_samples=clipped,
        zero_crossing_rate=zcr,
    )


def generate_sine(
    freq_hz: float,
    duration_sec: float,
    sample_rate: int = 16000,
    amplitude: float = 0.5,
    phase_rad: float = 0.0,
) -> np.ndarray:
    """Synthesize a pure discrete-time sinusoid."""
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    x = amplitude * np.sin(2.0 * np.pi * freq_hz * t + phase_rad)
    return x.astype(np.float32)


def generate_multitone(
    freqs_hz: list[float] | tuple[float, ...],
    weights: list[float] | tuple[float, ...] | None = None,
    duration_sec: float = 1.0,
    sample_rate: int = 16000,
    amplitude: float = 0.5,
) -> np.ndarray:
    """Synthesize a normalized superposition of sinusoids."""
    if not freqs_hz:
        raise ValueError("freqs_hz must not be empty")
    if weights is None:
        weights = [1.0] * len(freqs_hz)
    if len(weights) != len(freqs_hz):
        raise ValueError("weights length must match freqs_hz length")
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    x = np.zeros(n, dtype=np.float64)
    for f, w in zip(freqs_hz, weights, strict=True):
        x += w * np.sin(2.0 * np.pi * f * t)
    peak = np.max(np.abs(x))
    if peak > 0:
        x = amplitude * (x / peak)
    return x.astype(np.float32)


def generate_chirp(
    f0_hz: float,
    f1_hz: float,
    duration_sec: float = 1.0,
    sample_rate: int = 16000,
    amplitude: float = 0.5,
) -> np.ndarray:
    """Synthesize a linear frequency sweep useful for testing STFT resolution."""
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    x = amplitude * sp_signal.chirp(t, f0=f0_hz, f1=f1_hz, t1=duration_sec, method="linear")
    return x.astype(np.float32)


def generate_formant_vowel(
    f0_hz: float = 120.0,
    formants_hz: tuple[float, float, float] = (730.0, 1090.0, 2440.0),
    bandwidths_hz: tuple[float, float, float] = (70.0, 110.0, 170.0),
    duration_sec: float = 0.5,
    sample_rate: int = 16000,
    amplitude: float = 0.7,
) -> np.ndarray:
    """Synthesize a voiced vowel-like signal via glottal harmonics + cascade formant resonators.

    Source-filter speech production model: periodic glottal excitation filtered by vocal-tract
    all-pole resonances (e.g., /a/ at F1=730 Hz, F2=1090 Hz, F3=2440 Hz).
    """
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate

    # Band-limited glottal-like harmonic source with -12 dB/octave spectral tilt
    excitation = np.zeros(n, dtype=np.float64)
    max_harmonic = int((sample_rate / 2.0 - 100.0) // f0_hz)
    for k in range(1, max(2, max_harmonic)):
        excitation += (1.0 / (k**1.2)) * np.sin(2.0 * np.pi * k * f0_hz * t)

    # Cascade 2nd-order vocal-tract formant resonators
    y = excitation
    for fc, bw in zip(formants_hz, bandwidths_hz, strict=True):
        if fc >= sample_rate / 2.0:
            continue
        r = np.exp(-np.pi * bw / sample_rate)
        theta = 2.0 * np.pi * fc / sample_rate
        a = np.array([1.0, -2.0 * r * np.cos(theta), r * r], dtype=np.float64)
        b = np.array([1.0 - r], dtype=np.float64)
        y = sp_signal.lfilter(b, a, y)

    # Smooth onset/offset envelope (15 ms raised cosine)
    ramp = min(int(0.015 * sample_rate), n // 4)
    if ramp > 1:
        win = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp) / ramp))
        y[:ramp] *= win
        y[-ramp:] *= win[::-1]

    peak = np.max(np.abs(y))
    if peak > 0:
        y = amplitude * (y / peak)
    return y.astype(np.float32)


def add_awgn(
    audio: np.ndarray,
    snr_db: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add additive white Gaussian noise at a specified SNR in dB."""
    generator = rng or np.random.default_rng(42)
    sig = np.asarray(audio, dtype=np.float64)
    sig_power = float(np.mean(sig**2))
    if sig_power <= 0:
        raise ValueError("Signal power must be positive to compute SNR")
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = generator.normal(0.0, np.sqrt(noise_power), size=sig.shape)
    return (sig + noise).astype(np.float32)


def pcm_quantize(
    audio: np.ndarray,
    bits: int = 16,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Uniform mid-tread linear PCM quantization in [-1, 1].

    Returns:
        quantized_float: reconstructed float32 signal in [-1, 1]
        pcm_int: signed integer PCM codes
        measured_sqnr_db: actual signal-to-quantization-noise ratio in dB
        theoretical_sqnr_db: full-scale sinusoid rule of thumb (6.02 * N + 1.76 dB)
    """
    if bits not in (8, 16, 24):
        raise ValueError(f"Unsupported PCM bit depth {bits}; choose 8, 16, or 24")
    x = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    levels = 2 ** (bits - 1)
    q_int = np.clip(np.round(x * (levels - 1)), -levels, levels - 1).astype(np.int32)
    q_float = (q_int / float(levels - 1)).astype(np.float32)

    err = x - q_float
    sig_p = float(np.mean(x**2))
    err_p = float(np.mean(err**2))
    measured_sqnr = float(10.0 * np.log10(sig_p / max(err_p, 1e-16)))
    theoretical_sqnr = 6.02 * bits + 1.76
    return q_float, q_int, measured_sqnr, theoretical_sqnr
