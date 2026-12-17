"""Chapter 2: DFT, FFT, windowing, STFT/ISTFT, Mel scale, Mel filterbanks, and MFCC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import dct

from speech_ai.phase1_dsp.waveforms import frame_signal


def get_window(name: str, length: int, periodic: bool = True) -> np.ndarray:
    """Construct standard DSP analysis windows directly from their cosine definitions."""
    if length <= 0:
        raise ValueError(f"Window length must be positive, got {length}")
    if length == 1:
        return np.ones(1, dtype=np.float32)

    denom = float(length) if periodic else float(length - 1)
    n = np.arange(length, dtype=np.float64)
    key = name.lower()

    if key in ("rect", "rectangular", "boxcar"):
        w = np.ones(length, dtype=np.float64)
    elif key == "hann":
        w = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / denom)
    elif key == "hamming":
        w = 0.54 - 0.46 * np.cos(2.0 * np.pi * n / denom)
    elif key == "blackman":
        w = (
            0.42
            - 0.5 * np.cos(2.0 * np.pi * n / denom)
            + 0.08 * np.cos(4.0 * np.pi * n / denom)
        )
    else:
        raise ValueError(f"Unsupported window '{name}'; choose rect, hann, hamming, or blackman")

    return w.astype(np.float32)


def dft_naive(x: np.ndarray) -> np.ndarray:
    """Compute exact O(N^2) Discrete Fourier Transform from first principles."""
    arr = np.asarray(x, dtype=np.complex128)
    n = arr.shape[0]
    idx = np.arange(n, dtype=np.float64)
    k = idx[:, None]
    exponent = -2j * np.pi * k * idx[None, :] / float(n)
    return np.exp(exponent) @ arr


def fft_radix2(x: np.ndarray) -> np.ndarray:
    """Compute O(N log N) Cooley-Tukey radix-2 FFT recursively for power-of-2 length inputs."""
    arr = np.asarray(x, dtype=np.complex128)
    n = arr.shape[0]
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"fft_radix2 requires a positive power-of-2 length, got {n}")
    if n == 1:
        return arr

    even = fft_radix2(arr[0::2])
    odd = fft_radix2(arr[1::2])
    twiddle = np.exp(-2j * np.pi * np.arange(n // 2) / float(n)) * odd
    return np.concatenate([even + twiddle, even - twiddle])


def real_cepstrum(audio: np.ndarray, n_fft: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Compute real cepstrum c[n] = IFFT(log |X[k]|) and low-quefrency vocal-tract envelope."""
    x = np.asarray(audio, dtype=np.float64)
    if x.shape[0] < n_fft:
        x = np.pad(x, (0, n_fft - x.shape[0]))
    else:
        x = x[:n_fft]
    win = get_window("hann", n_fft, periodic=True).astype(np.float64)
    log_mag = np.log(np.maximum(np.abs(np.fft.fft(x * win)), 1e-10))
    ceps = np.real(np.fft.ifft(log_mag))

    # Keep first 24 quefrency bins symmetrically (liftered formant envelope)
    cutoff = min(24, n_fft // 4)
    lifter_mask = np.zeros(n_fft, dtype=np.float64)
    lifter_mask[:cutoff] = 1.0
    lifter_mask[-cutoff + 1 :] = 1.0
    envelope_log = np.real(np.fft.fft(ceps * lifter_mask))[: n_fft // 2 + 1]
    return ceps.astype(np.float32), envelope_log.astype(np.float32)


def compute_deltas(features: np.ndarray, width: int = 9) -> np.ndarray:
    """Compute Furui (1986) linear-regression delta features along the time axis (axis=1)."""
    if width < 3 or width % 2 == 0:
        raise ValueError(f"width must be an odd integer >= 3, got {width}")
    data = np.asarray(features, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D (freq, frames) feature array, got {data.shape}")

    half = width // 2
    padded = np.pad(data, ((0, 0), (half, half)), mode="edge")
    weights = np.arange(-half, half + 1, dtype=np.float64)
    denom = float(np.sum(weights**2))
    out = np.zeros_like(data)
    for t in range(data.shape[1]):
        out[:, t] = np.sum(padded[:, t : t + width] * weights[None, :], axis=1) / denom
    return out.astype(np.float32)


def rfft_spectrum(
    audio: np.ndarray,
    sample_rate: int,
    window: str | None = "hann",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute one-sided magnitude and dB power spectrum of a signal."""
    x = np.asarray(audio, dtype=np.float64)
    if window is not None:
        w = get_window(window, x.shape[0], periodic=True).astype(np.float64)
        scale = np.sum(w) / 2.0
        xw = x * w
    else:
        scale = x.shape[0] / 2.0
        xw = x

    spec = np.fft.rfft(xw)
    freqs = np.fft.rfftfreq(x.shape[0], d=1.0 / sample_rate)
    mag = np.abs(spec) / max(scale, 1e-12)
    power_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    return freqs.astype(np.float32), mag.astype(np.float32), power_db.astype(np.float32)


def _pad_window_to_fft(win: np.ndarray, n_fft: int) -> np.ndarray:
    """Center-pad an analysis window of length <= n_fft to length n_fft."""
    if win.shape[0] > n_fft:
        raise ValueError(f"win_length ({win.shape[0]}) cannot exceed n_fft ({n_fft})")
    if win.shape[0] == n_fft:
        return win
    pad_left = (n_fft - win.shape[0]) // 2
    pad_right = n_fft - win.shape[0] - pad_left
    return np.pad(win, (pad_left, pad_right), mode="constant")


def stft_from_scratch(
    audio: np.ndarray,
    n_fft: int = 512,
    hop_length: int = 160,
    win_length: int | None = None,
    window: str = "hann",
    center: bool = True,
    pad_mode: str = "constant",
) -> np.ndarray:
    """Compute complex Short-Time Fourier Transform of shape ``(n_fft // 2 + 1, n_frames)``.

    Matches ``librosa.stft`` conventions (``center=True``, ``pad_mode='constant'``, periodic Hann).
    """
    x = np.asarray(audio, dtype=np.float32)
    wlen = n_fft if win_length is None else win_length
    win = _pad_window_to_fft(get_window(window, wlen, periodic=True), n_fft)

    if center:
        x = np.pad(x, n_fft // 2, mode=pad_mode)

    frames = frame_signal(x, frame_length=n_fft, hop_length=hop_length, pad_end=False)
    if frames.shape[0] == 0:
        return np.zeros((n_fft // 2 + 1, 0), dtype=np.complex64)

    windowed = frames.astype(np.float64) * win.astype(np.float64)[None, :]
    spec = np.fft.rfft(windowed, n=n_fft, axis=1)
    return spec.T.astype(np.complex64)


def istft_from_scratch(
    stft_matrix: np.ndarray,
    hop_length: int = 160,
    win_length: int | None = None,
    window: str = "hann",
    center: bool = True,
    length: int | None = None,
) -> np.ndarray:
    """Reconstruct a time-domain waveform from an STFT via overlap-add (COLA normalization)."""
    spec = np.asarray(stft_matrix, dtype=np.complex128)
    n_freq, n_frames = spec.shape
    n_fft = (n_freq - 1) * 2
    wlen = n_fft if win_length is None else win_length
    win = _pad_window_to_fft(get_window(window, wlen, periodic=True), n_fft).astype(np.float64)

    expected_len = n_fft + hop_length * max(0, n_frames - 1)
    y = np.zeros(expected_len, dtype=np.float64)
    norm = np.zeros(expected_len, dtype=np.float64)

    frames = np.fft.irfft(spec.T, n=n_fft, axis=1)
    win_sq = win * win
    for idx in range(n_frames):
        start = idx * hop_length
        y[start : start + n_fft] += frames[idx] * win
        norm[start : start + n_fft] += win_sq

    valid = norm > 1e-8
    y[valid] /= norm[valid]

    if center:
        pad = n_fft // 2
        end = expected_len - pad if length is None else pad + length
        y = y[pad:end]
    elif length is not None:
        y = y[:length]

    return y.astype(np.float32)


def hz_to_mel(freq_hz: np.ndarray | float, htk: bool = False) -> np.ndarray | float:
    """Convert frequency in Hz to Mel scale (HTK O'Shaughnessy or Slaney piecewise)."""
    f = np.asarray(freq_hz, dtype=np.float64)
    if htk:
        m = 2595.0 * np.log10(1.0 + f / 700.0)
    else:
        f_min = 0.0
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = np.log(6.4) / 27.0
        m = np.where(
            f >= min_log_hz,
            min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep,
            (f - f_min) / f_sp,
        )
    return float(m) if np.ndim(freq_hz) == 0 else m.astype(np.float64)


def mel_to_hz(mel: np.ndarray | float, htk: bool = False) -> np.ndarray | float:
    """Convert Mel scale back to Hz (HTK or Slaney piecewise)."""
    m = np.asarray(mel, dtype=np.float64)
    if htk:
        f = 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    else:
        f_min = 0.0
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = (min_log_hz - f_min) / f_sp
        logstep = np.log(6.4) / 27.0
        f = np.where(
            m >= min_log_mel,
            min_log_hz * np.exp(logstep * (m - min_log_mel)),
            f_min + f_sp * m,
        )
    return float(f) if np.ndim(mel) == 0 else f.astype(np.float64)


def mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float | None = None,
    htk: bool = False,
    norm: str | None = "slaney",
) -> np.ndarray:
    """Build triangular Mel filterbank matrix of shape ``(n_mels, n_fft // 2 + 1)``."""
    upper = sample_rate / 2.0 if fmax is None else float(fmax)
    if upper > sample_rate / 2.0:
        raise ValueError(f"fmax ({upper}) exceeds Nyquist ({sample_rate / 2.0})")

    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
    mel_min = hz_to_mel(fmin, htk=htk)
    mel_max = hz_to_mel(upper, htk=htk)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points, htk=htk)
    fdiff = np.diff(hz_points)

    ramps = hz_points[:, None] - fft_freqs[None, :]
    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)

    for i in range(n_mels):
        lower_slope = -ramps[i] / max(fdiff[i], 1e-12)
        upper_slope = ramps[i + 2] / max(fdiff[i + 1], 1e-12)
        weights[i] = np.maximum(0.0, np.minimum(lower_slope, upper_slope))

    if norm == "slaney":
        enorm = 2.0 / np.maximum(hz_points[2 : n_mels + 2] - hz_points[:n_mels], 1e-12)
        weights *= enorm[:, None]
    elif norm is not None:
        raise ValueError(f"Unsupported filterbank norm '{norm}'; expected 'slaney' or None")

    return weights.astype(np.float32)


def log_mel_spectrogram(
    audio: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 512,
    hop_length: int = 160,
    win_length: int | None = 400,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float | None = None,
    htk: bool = False,
    power: float = 2.0,
    top_db: float | None = 80.0,
) -> np.ndarray:
    """Compute log-Mel spectrogram in dB of shape ``(n_mels, n_frames)``."""
    spec = stft_from_scratch(
        audio,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window="hann",
        center=True,
    )
    mag_pow = np.abs(spec).astype(np.float64) ** power
    fb = mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        htk=htk,
        norm="slaney",
    ).astype(np.float64)
    mel_spec = fb @ mag_pow
    log_mel = 10.0 * np.log10(np.maximum(mel_spec, 1e-10))
    if top_db is not None and log_mel.size > 0:
        log_mel = np.maximum(log_mel, float(np.max(log_mel)) - top_db)
    return log_mel.astype(np.float32)


def mfcc_from_scratch(
    audio: np.ndarray,
    sample_rate: int = 16000,
    n_mfcc: int = 13,
    n_mels: int = 40,
    n_fft: int = 512,
    hop_length: int = 160,
    win_length: int | None = 400,
    htk: bool = False,
    lifter: int = 0,
) -> np.ndarray:
    """Compute MFCCs using log-Mel dB followed by orthonormal Type-II DCT."""
    log_mel = log_mel_spectrogram(
        audio,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        htk=htk,
        power=2.0,
        top_db=80.0,
    )
    ceps = dct(log_mel.astype(np.float64), type=2, axis=0, norm="ortho")[:n_mfcc]
    if lifter > 0:
        n = np.arange(n_mfcc, dtype=np.float64)[:, None]
        lift = 1.0 + (lifter / 2.0) * np.sin(np.pi * n / float(lifter))
        ceps *= lift
    return ceps.astype(np.float32)


@dataclass(frozen=True)
class SpectrogramAnalysis:
    """Structured output of the Chapter 2 spectrogram analyser."""

    sample_rate: int
    n_fft: int
    hop_length: int
    time_resolution_ms: float
    freq_resolution_hz: float
    num_frames: int
    peak_freq_hz: float
    spectral_centroid_hz: float
    spectral_bandwidth_hz: float
    spectral_rolloff_hz: float
    spectral_flatness: float
    power_db: np.ndarray
    log_mel_db: np.ndarray
    mfcc: np.ndarray


def analyze_spectrogram(
    audio: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 512,
    hop_length: int = 160,
    win_length: int | None = 400,
    n_mels: int = 80,
    n_mfcc: int = 13,
    rolloff_percent: float = 0.85,
) -> SpectrogramAnalysis:
    """Run Chapter 2 spectral, Mel, and MFCC analysis on an audio clip."""
    stft = stft_from_scratch(
        audio,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window="hann",
        center=True,
    )
    mag = np.abs(stft).astype(np.float64)
    power = mag**2
    power_db = (10.0 * np.log10(np.maximum(power, 1e-10))).astype(np.float32)

    freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
    mean_mag = np.mean(mag, axis=1)
    mean_pow = np.mean(power, axis=1)

    peak_freq = float(freqs[int(np.argmax(mean_mag))]) if mean_mag.size else 0.0
    mag_sum = float(np.sum(mean_mag)) + 1e-12
    centroid = float(np.sum(freqs * mean_mag) / mag_sum)
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * mean_mag) / mag_sum))

    cum_pow = np.cumsum(mean_pow)
    total_pow = float(cum_pow[-1]) if cum_pow.size else 0.0
    if total_pow > 0:
        idx = int(np.searchsorted(cum_pow, rolloff_percent * total_pow))
        rolloff = float(freqs[min(idx, len(freqs) - 1)])
    else:
        rolloff = 0.0

    geom_mean = float(np.exp(np.mean(np.log(np.maximum(mean_pow, 1e-12)))))
    arith_mean = float(np.mean(mean_pow)) + 1e-12
    flatness = float(geom_mean / arith_mean)

    log_mel = log_mel_spectrogram(
        audio,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
    )
    mfcc = mfcc_from_scratch(
        audio,
        sample_rate=sample_rate,
        n_mfcc=n_mfcc,
        n_mels=min(40, n_mels),
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
    )

    return SpectrogramAnalysis(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        time_resolution_ms=1000.0 * hop_length / sample_rate,
        freq_resolution_hz=sample_rate / float(n_fft),
        num_frames=int(stft.shape[1]),
        peak_freq_hz=peak_freq,
        spectral_centroid_hz=centroid,
        spectral_bandwidth_hz=bandwidth,
        spectral_rolloff_hz=rolloff,
        spectral_flatness=flatness,
        power_db=power_db,
        log_mel_db=log_mel,
        mfcc=mfcc,
    )
