"""Chapter 3: Filtering, denoising, VAD, resampling, segmentation, and augmentation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import signal as sp_signal

from speech_ai.common.audio_io import add_awgn
from speech_ai.phase1_dsp.spectral import istft_from_scratch, log_mel_spectrogram, stft_from_scratch
from speech_ai.phase1_dsp.waveforms import short_time_energy, short_time_zcr


def pre_emphasis(audio: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """Apply first-order high-pass pre-emphasis y[n] = x[n] - coeff * x[n - 1]."""
    x = np.asarray(audio, dtype=np.float32)
    if x.size == 0:
        return x
    y = np.empty_like(x)
    y[0] = x[0]
    y[1:] = x[1:] - coeff * x[:-1]
    return y


def butterworth_filter(
    audio: np.ndarray,
    sample_rate: int,
    cutoff_hz: float | tuple[float, float],
    btype: str = "bandpass",
    order: int = 4,
    zero_phase: bool = True,
) -> np.ndarray:
    """Filter audio with a numerically stable SOS Butterworth filter."""
    nyq = sample_rate / 2.0
    if isinstance(cutoff_hz, tuple):
        wn: float | list[float] = [cutoff_hz[0] / nyq, cutoff_hz[1] / nyq]
        if not (0.0 < wn[0] < wn[1] < 1.0):
            raise ValueError(f"Bandpass cutoffs {cutoff_hz} must satisfy 0 < low < high < {nyq}")
    else:
        wn = float(cutoff_hz) / nyq
        if not (0.0 < wn < 1.0):
            raise ValueError(f"Cutoff {cutoff_hz} must lie in (0, {nyq})")

    sos = sp_signal.butter(order, wn, btype=btype, output="sos")
    x = np.asarray(audio, dtype=np.float64)
    y = sp_signal.sosfiltfilt(sos, x) if zero_phase else sp_signal.sosfilt(sos, x)
    return y.astype(np.float32)


def spectral_subtraction_denoise(
    audio: np.ndarray,
    sample_rate: int = 16000,
    noise_frames: int = 6,
    oversubtract: float = 1.5,
    spectral_floor: float = 0.05,
    n_fft: int = 512,
    hop_length: int = 160,
) -> np.ndarray:
    """Boll (1979) magnitude spectral subtraction with spectral floor and overlap-add ISTFT."""
    x = np.asarray(audio, dtype=np.float32)
    stft = stft_from_scratch(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=min(400, n_fft),
        window="hann",
        center=True,
    )
    if stft.shape[1] == 0:
        return x

    mag = np.abs(stft).astype(np.float64)
    phase = np.angle(stft).astype(np.float64)
    n_est = min(noise_frames, mag.shape[1])
    noise_profile = np.mean(mag[:, :n_est], axis=1, keepdims=True)

    clean_mag = np.maximum(
        mag - oversubtract * noise_profile,
        spectral_floor * noise_profile,
    )
    clean_stft = clean_mag * np.exp(1j * phase)
    return istft_from_scratch(
        clean_stft,
        hop_length=hop_length,
        win_length=min(400, n_fft),
        window="hann",
        center=True,
        length=x.shape[0],
    )


def wiener_denoise(
    audio: np.ndarray,
    sample_rate: int = 16000,
    noise_frames: int = 6,
    smoothing: float = 0.92,
    gain_floor: float = 0.1,
    n_fft: int = 512,
    hop_length: int = 160,
) -> np.ndarray:
    """Decision-directed Ephraim-Malah / Lim-Oppenheim Wiener spectral filter."""
    x = np.asarray(audio, dtype=np.float32)
    stft = stft_from_scratch(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=min(400, n_fft),
        window="hann",
        center=True,
    )
    if stft.shape[1] == 0:
        return x

    power = (np.abs(stft).astype(np.float64)) ** 2
    phase = np.angle(stft).astype(np.float64)
    n_est = min(noise_frames, power.shape[1])
    noise_psd = np.maximum(np.mean(power[:, :n_est], axis=1), 1e-12)

    clean_mag = np.zeros_like(power)
    prev_gain = np.ones(power.shape[0], dtype=np.float64)
    prev_post_snr = np.ones(power.shape[0], dtype=np.float64)

    for t in range(power.shape[1]):
        post_snr = np.maximum(power[:, t] / noise_psd, 1e-6)
        prior_snr = smoothing * (prev_gain**2) * prev_post_snr + (1.0 - smoothing) * np.maximum(
            post_snr - 1.0, 0.0
        )
        gain = np.maximum(prior_snr / (1.0 + prior_snr), gain_floor)
        clean_mag[:, t] = gain * np.sqrt(power[:, t])
        prev_gain = gain
        prev_post_snr = post_snr

    clean_stft = clean_mag * np.exp(1j * phase)
    return istft_from_scratch(
        clean_stft,
        hop_length=hop_length,
        win_length=min(400, n_fft),
        window="hann",
        center=True,
        length=x.shape[0],
    )


def simulate_reverb(
    audio: np.ndarray,
    sample_rate: int = 16000,
    rt60_sec: float = 0.35,
    direct_to_reverb_db: float = 6.0,
    seed: int = 42,
) -> np.ndarray:
    """Convolve audio with a synthetic exponentially decaying room impulse response (RIR)."""
    x = np.asarray(audio, dtype=np.float64)
    if x.size == 0:
        return x.astype(np.float32)

    rir_len = max(32, int(round(rt60_sec * sample_rate)))
    rng = np.random.default_rng(seed)
    t = np.arange(rir_len, dtype=np.float64) / float(sample_rate)
    decay = np.exp(-6.9078 * t / max(rt60_sec, 1e-3))  # -60 dB at t = rt60_sec
    tail = rng.normal(0.0, 1.0, size=rir_len) * decay
    tail[0] = 0.0
    tail_norm = np.sqrt(np.sum(tail**2)) + 1e-12
    tail_scale = 10.0 ** (-direct_to_reverb_db / 20.0)
    rir = tail / tail_norm * tail_scale
    rir[0] = 1.0

    y = sp_signal.fftconvolve(x, rir, mode="full")[: x.shape[0]]
    peak = np.max(np.abs(y))
    if peak > 1.0:
        y = y / peak * 0.95
    return y.astype(np.float32)


class CausalButterworthStream:
    """Stateful causal IIR Butterworth filter preserving filter state zi across audio chunks."""

    def __init__(
        self,
        sample_rate: int,
        cutoff_hz: float | tuple[float, float],
        btype: str = "bandpass",
        order: int = 4,
    ) -> None:
        nyq = sample_rate / 2.0
        if isinstance(cutoff_hz, tuple):
            wn: float | list[float] = [cutoff_hz[0] / nyq, cutoff_hz[1] / nyq]
        else:
            wn = float(cutoff_hz) / nyq
        self.sos = sp_signal.butter(order, wn, btype=btype, output="sos")
        self.zi = sp_signal.sosfilt_zi(self.sos) * 0.0

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        y, self.zi = sp_signal.sosfilt(self.sos, np.asarray(chunk, dtype=np.float64), zi=self.zi)
        return y.astype(np.float32)


def vad_energy_zcr(
    audio: np.ndarray,
    sample_rate: int = 16000,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    energy_threshold_db: float = -30.0,
    max_zcr_for_voiced: float = 0.45,
    hangover_frames: int = 5,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Detect speech frames via relative frame energy (dB) + ZCR guard + hangover smoothing."""
    frame_len = max(16, int(round(frame_ms * sample_rate / 1000.0)))
    hop_len = max(8, int(round(hop_ms * sample_rate / 1000.0)))

    energy = short_time_energy(audio, frame_length=frame_len, hop_length=hop_len)
    zcr = short_time_zcr(audio, frame_length=frame_len, hop_length=hop_len)
    if energy.size == 0:
        return np.zeros(0, dtype=bool), []

    peak_e = max(float(np.max(energy)), 1e-12)
    rel_db = 10.0 * np.log10(np.maximum(energy, 1e-12) / peak_e)
    raw_mask = (rel_db >= energy_threshold_db) & (zcr <= max_zcr_for_voiced)

    # Hangover bridge across brief intra-word dips
    mask = raw_mask.copy()
    hang = 0
    for i in range(len(raw_mask)):
        if raw_mask[i]:
            hang = hangover_frames
        elif hang > 0:
            mask[i] = True
            hang -= 1

    segments: list[tuple[float, float]] = []
    in_seg = False
    start_idx = 0
    for idx, active in enumerate(mask):
        if active and not in_seg:
            in_seg = True
            start_idx = idx
        elif not active and in_seg:
            in_seg = False
            t0 = start_idx * hop_len / float(sample_rate)
            t1 = min(len(audio) / float(sample_rate), (idx * hop_len + frame_len) / float(sample_rate))
            segments.append((t0, t1))
    if in_seg:
        t0 = start_idx * hop_len / float(sample_rate)
        t1 = len(audio) / float(sample_rate)
        segments.append((t0, t1))

    return mask, segments


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D audio with rational polyphase anti-aliasing filter."""
    if orig_sr == target_sr:
        return np.asarray(audio, dtype=np.float32)
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("Sample rates must be positive")
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    y = sp_signal.resample_poly(np.asarray(audio, dtype=np.float64), up=up, down=down)
    return y.astype(np.float32)


def segment_audio(
    audio: np.ndarray,
    sample_rate: int,
    segments_sec: list[tuple[float, float]],
    min_duration_sec: float = 0.08,
    pad_sec: float = 0.02,
) -> list[np.ndarray]:
    """Slice waveform into speech chunks according to (start_sec, end_sec) boundaries."""
    x = np.asarray(audio, dtype=np.float32)
    n = x.shape[0]
    chunks: list[np.ndarray] = []
    for t0, t1 in segments_sec:
        if t1 - t0 < min_duration_sec:
            continue
        i0 = max(0, int(round((t0 - pad_sec) * sample_rate)))
        i1 = min(n, int(round((t1 + pad_sec) * sample_rate)))
        if i1 > i0:
            chunks.append(x[i0:i1])
    return chunks


def spec_augment(
    mel_spec: np.ndarray,
    freq_mask_param: int = 12,
    time_mask_param: int = 20,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply SpecAugment frequency and time masking (Park et al., 2019) to ``(n_mels, n_frames)``."""
    generator = rng or np.random.default_rng(0)
    out = np.array(mel_spec, dtype=np.float32, copy=True)
    n_mels, n_frames = out.shape
    fill_val = float(np.mean(out)) if out.size else 0.0

    for _ in range(num_freq_masks):
        f = int(generator.integers(0, min(freq_mask_param, n_mels) + 1))
        if f > 0 and n_mels - f > 0:
            f0 = int(generator.integers(0, n_mels - f + 1))
            out[f0 : f0 + f, :] = fill_val

    for _ in range(num_time_masks):
        t = int(generator.integers(0, min(time_mask_param, n_frames) + 1))
        if t > 0 and n_frames - t > 0:
            t0 = int(generator.integers(0, n_frames - t + 1))
            out[:, t0 : t0 + t] = fill_val

    return out


class AudioAugmenter:
    """Composable waveform and spectrogram augmentation helper."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def gain_jitter(self, audio: np.ndarray, min_db: float = -6.0, max_db: float = 6.0) -> np.ndarray:
        db = float(self.rng.uniform(min_db, max_db))
        scale = 10.0 ** (db / 20.0)
        return np.clip(np.asarray(audio, dtype=np.float32) * scale, -1.0, 1.0)

    def speed_perturb(self, audio: np.ndarray, factor: float = 1.05) -> np.ndarray:
        """Simple speed perturbation via linear interpolation (changes duration & pitch)."""
        x = np.asarray(audio, dtype=np.float64)
        if x.size < 2 or factor <= 0:
            return x.astype(np.float32)
        new_len = max(1, int(round(x.size / factor)))
        old_idx = np.linspace(0.0, x.size - 1, num=new_len)
        return np.interp(old_idx, np.arange(x.size), x).astype(np.float32)

    def add_noise(self, audio: np.ndarray, snr_db: float = 15.0) -> np.ndarray:
        return add_awgn(audio, snr_db=snr_db, rng=self.rng)

    def augment_mel(self, mel_spec: np.ndarray) -> np.ndarray:
        return spec_augment(mel_spec, rng=self.rng)


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for the Chapter 3 end-to-end audio preprocessing pipeline."""

    target_sr: int = 16000
    pre_emphasis_coeff: float = 0.97
    bandpass_hz: tuple[float, float] = (80.0, 7600.0)
    denoise: bool = True
    energy_threshold_db: float = -30.0
    n_mels: int = 80
    augment: bool = False


@dataclass(frozen=True)
class PreprocessResult:
    """Outputs produced by ``preprocess_audio``."""

    sample_rate: int
    cleaned_audio: np.ndarray
    vad_mask: np.ndarray
    segments_sec: list[tuple[float, float]]
    segment_waveforms: list[np.ndarray]
    segment_log_mels: list[np.ndarray]


def preprocess_audio(
    audio: np.ndarray,
    orig_sr: int,
    config: PreprocessConfig | None = None,
) -> PreprocessResult:
    """Execute the full Chapter 3 preprocessing pipeline: resample -> filter -> denoise -> VAD -> Mel."""
    cfg = config or PreprocessConfig()
    resampled = resample_audio(audio, orig_sr=orig_sr, target_sr=cfg.target_sr)
    filtered = butterworth_filter(
        resampled,
        sample_rate=cfg.target_sr,
        cutoff_hz=cfg.bandpass_hz,
        btype="bandpass",
    )
    if cfg.denoise:
        filtered = spectral_subtraction_denoise(filtered, sample_rate=cfg.target_sr)
    emphasized = pre_emphasis(filtered, coeff=cfg.pre_emphasis_coeff)

    vad_mask, segments = vad_energy_zcr(
        filtered,
        sample_rate=cfg.target_sr,
        energy_threshold_db=cfg.energy_threshold_db,
    )
    chunks = segment_audio(emphasized, sample_rate=cfg.target_sr, segments_sec=segments)
    if not chunks and emphasized.size > 0:
        chunks = [emphasized]

    augmenter = AudioAugmenter(seed=42) if cfg.augment else None
    mels: list[np.ndarray] = []
    for chunk in chunks:
        mel = log_mel_spectrogram(chunk, sample_rate=cfg.target_sr, n_mels=cfg.n_mels)
        if augmenter is not None:
            mel = augmenter.augment_mel(mel)
        mels.append(mel)

    return PreprocessResult(
        sample_rate=cfg.target_sr,
        cleaned_audio=filtered,
        vad_mask=vad_mask,
        segments_sec=segments,
        segment_waveforms=chunks,
        segment_log_mels=mels,
    )
