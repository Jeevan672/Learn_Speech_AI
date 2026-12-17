"""Chapter 1: Sampling, Nyquist/aliasing, amplitude/dB, PCM bit depths, and framing."""

from __future__ import annotations

import numpy as np

from speech_ai.common.audio_io import pcm_quantize


def nyquist_frequency(sample_rate: int) -> float:
    """Return the Nyquist frequency f_s / 2 for a sampling rate in Hz."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    return sample_rate / 2.0


def aliased_frequency(freq_hz: float, sample_rate: int) -> float:
    """Compute the apparent folded frequency in [0, f_s/2] after uniform sampling."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    nyq = sample_rate / 2.0
    folded = abs(((abs(freq_hz) + nyq) % sample_rate) - nyq)
    return float(folded)


def amplitude_to_db(
    amplitude: np.ndarray | float,
    ref: float = 1.0,
    floor_db: float = -120.0,
) -> np.ndarray | float:
    """Convert linear amplitude magnitude to decibels: 20 * log10(|x| / ref)."""
    eps = ref * (10.0 ** (floor_db / 20.0))
    arr = np.asarray(amplitude, dtype=np.float64)
    db = 20.0 * np.log10(np.maximum(np.abs(arr), eps) / ref)
    return float(db) if np.ndim(amplitude) == 0 else db.astype(np.float32)


def db_to_amplitude(db: np.ndarray | float, ref: float = 1.0) -> np.ndarray | float:
    """Convert decibels back to linear amplitude."""
    arr = np.asarray(db, dtype=np.float64)
    amp = ref * (10.0 ** (arr / 20.0))
    return float(amp) if np.ndim(db) == 0 else amp.astype(np.float32)


def frame_signal(
    audio: np.ndarray,
    frame_length: int,
    hop_length: int,
    pad_end: bool = True,
) -> np.ndarray:
    """Slice a 1D waveform into overlapping frames of shape ``(num_frames, frame_length)``."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError(f"Expected 1D audio array, got shape {x.shape}")
    if frame_length <= 0 or hop_length <= 0:
        raise ValueError("frame_length and hop_length must be positive")

    n = x.shape[0]
    if n == 0:
        return np.zeros((0, frame_length), dtype=np.float32)

    if pad_end:
        if n <= frame_length:
            num_frames = 1
        else:
            num_frames = 1 + int(np.ceil((n - frame_length) / hop_length))
        total_len = (num_frames - 1) * hop_length + frame_length
        if total_len > n:
            x = np.pad(x, (0, total_len - n), mode="constant")
    else:
        if n < frame_length:
            return np.zeros((0, frame_length), dtype=np.float32)
        num_frames = 1 + (n - frame_length) // hop_length

    stride = x.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x,
        shape=(num_frames, frame_length),
        strides=(hop_length * stride, stride),
    )
    return np.ascontiguousarray(frames, dtype=np.float32)


def short_time_energy(
    audio: np.ndarray,
    frame_length: int = 400,
    hop_length: int = 160,
) -> np.ndarray:
    """Compute per-frame mean squared energy E_m = (1/N) * sum(x_m[n]^2)."""
    frames = frame_signal(audio, frame_length=frame_length, hop_length=hop_length)
    if frames.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    return np.mean(frames.astype(np.float64) ** 2, axis=1).astype(np.float32)


def short_time_zcr(
    audio: np.ndarray,
    frame_length: int = 400,
    hop_length: int = 160,
) -> np.ndarray:
    """Compute per-frame zero-crossing rate in [0, 1]."""
    frames = frame_signal(audio, frame_length=frame_length, hop_length=hop_length)
    if frames.shape[0] == 0 or frame_length < 2:
        return np.zeros(frames.shape[0], dtype=np.float32)
    signs = frames >= 0.0
    crossings = np.abs(signs[:, 1:].astype(np.int8) - signs[:, :-1].astype(np.int8))
    return (np.sum(crossings, axis=1) / float(frame_length - 1)).astype(np.float32)


def compare_pcm_bit_depths(
    audio: np.ndarray,
    bit_depths: tuple[int, ...] = (8, 16, 24),
) -> list[dict[str, float | int]]:
    """Quantize audio across PCM bit depths and compare measured vs. theoretical SQNR."""
    results: list[dict[str, float | int]] = []
    for bits in bit_depths:
        _, _, measured_sqnr, theoretical_sqnr = pcm_quantize(audio, bits=bits)
        results.append(
            {
                "bits": bits,
                "levels": 2**bits,
                "measured_sqnr_db": round(measured_sqnr, 2),
                "theoretical_sqnr_db": round(theoretical_sqnr, 2),
            }
        )
    return results


def mulaw_encode(audio: np.ndarray, mu: int = 255) -> np.ndarray:
    """Apply ITU-T G.711 continuous mu-law companding to [-1, 1] audio."""
    x = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    compressed = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    return compressed.astype(np.float32)


def mulaw_decode(encoded: np.ndarray, mu: int = 255) -> np.ndarray:
    """Invert ITU-T G.711 continuous mu-law companding back to linear [-1, 1]."""
    y = np.clip(np.asarray(encoded, dtype=np.float64), -1.0, 1.0)
    expanded = np.sign(y) * (((1.0 + mu) ** np.abs(y) - 1.0) / float(mu))
    return expanded.astype(np.float32)


def quantize_mulaw_8bit(audio: np.ndarray, mu: int = 255) -> tuple[np.ndarray, float]:
    """Quantize audio with 8-bit mu-law companding and report reconstructed SQNR (dB)."""
    x = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    comp = mulaw_encode(x, mu=mu).astype(np.float64)
    q_comp = np.round((comp + 1.0) * 127.5) / 127.5 - 1.0
    recon = mulaw_decode(q_comp, mu=mu).astype(np.float64)
    sig_p = float(np.mean(x**2))
    err_p = float(np.mean((x - recon) ** 2))
    sqnr = float(10.0 * np.log10(max(sig_p, 1e-16) / max(err_p, 1e-16)))
    return recon.astype(np.float32), sqnr


def normalize_audio(
    audio: np.ndarray,
    target_dbfs: float = -20.0,
    mode: str = "rms",
    max_gain_db: float = 30.0,
) -> np.ndarray:
    """Normalize audio safely by RMS or peak level with bounded gain to avoid amplifying silence."""
    x = np.asarray(audio, dtype=np.float64)
    if x.size == 0:
        return x.astype(np.float32)

    if mode == "rms":
        level = float(np.sqrt(np.mean(x**2)))
    elif mode == "peak":
        level = float(np.max(np.abs(x)))
    else:
        raise ValueError(f"Unsupported mode '{mode}'; expected 'rms' or 'peak'")

    if level < 1e-8:
        return x.astype(np.float32)

    target_lin = 10.0 ** (target_dbfs / 20.0)
    gain = min(target_lin / level, 10.0 ** (max_gain_db / 20.0))
    return np.clip(x * gain, -1.0, 1.0).astype(np.float32)


def autocorrelation_f0(
    audio: np.ndarray,
    sample_rate: int = 16000,
    fmin_hz: float = 60.0,
    fmax_hz: float = 400.0,
    frame_length: int = 640,
    hop_length: int = 160,
    voiced_threshold: float = 0.35,
) -> np.ndarray:
    """Estimate per-frame fundamental frequency F0 (Hz; 0.0 when unvoiced) via normalized autocorrelation."""
    frames = frame_signal(audio, frame_length=frame_length, hop_length=hop_length)
    if frames.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)

    lag_min = max(1, int(np.floor(sample_rate / fmax_hz)))
    lag_max = min(frame_length - 1, int(np.ceil(sample_rate / fmin_hz)))
    f0 = np.zeros(frames.shape[0], dtype=np.float32)

    for i, frame in enumerate(frames):
        f = frame.astype(np.float64) - np.mean(frame)
        energy = float(np.dot(f, f))
        if energy < 1e-8:
            continue
        # Full linear autocorrelation via FFT, normalized by zero-lag energy
        n_fft = 1 << int(np.ceil(np.log2(2 * frame_length)))
        spec = np.fft.rfft(f, n=n_fft)
        acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:frame_length]
        norm_acf = acf / energy

        search = norm_acf[lag_min : lag_max + 1]
        if search.size == 0:
            continue
        best_rel = int(np.argmax(search))
        peak_val = float(search[best_rel])
        if peak_val >= voiced_threshold:
            best_lag = lag_min + best_rel
            f0[i] = float(sample_rate / best_lag)

    return f0

