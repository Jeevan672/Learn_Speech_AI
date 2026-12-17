"""Offline DSP tests & numerical parity checks against Librosa and SciPy (Part I, Chapters 1-3)."""

from __future__ import annotations

import librosa
import numpy as np
import pytest

from speech_ai.common.audio_io import (
    add_awgn,
    generate_chirp,
    generate_formant_vowel,
    generate_multitone,
    generate_sine,
)
from speech_ai.common.metrics import signal_to_noise_ratio
from speech_ai.phase1_dsp import (
    AudioAugmenter,
    CausalButterworthStream,
    PreprocessConfig,
    aliased_frequency,
    amplitude_to_db,
    analyze_spectrogram,
    autocorrelation_f0,
    butterworth_filter,
    compare_pcm_bit_depths,
    compute_deltas,
    db_to_amplitude,
    dft_naive,
    fft_radix2,
    get_window,
    hz_to_mel,
    istft_from_scratch,
    log_mel_spectrogram,
    mel_filterbank,
    mel_to_hz,
    mfcc_from_scratch,
    mulaw_decode,
    mulaw_encode,
    normalize_audio,
    nyquist_frequency,
    pre_emphasis,
    preprocess_audio,
    quantize_mulaw_8bit,
    real_cepstrum,
    resample_audio,
    rfft_spectrum,
    short_time_energy,
    short_time_zcr,
    simulate_reverb,
    spec_augment,
    spectral_subtraction_denoise,
    stft_from_scratch,
    vad_energy_zcr,
    wiener_denoise,
)


def test_ch1_nyquist_aliasing_and_db_conversions() -> None:
    assert nyquist_frequency(16000) == 8000.0
    assert aliased_frequency(4000.0, 16000) == 4000.0
    assert aliased_frequency(12000.0, 16000) == 4000.0
    assert aliased_frequency(13500.0, 16000) == 2500.0

    # Verify actual sampled sine at 12 kHz matches -4 kHz at fs=16 kHz
    s4 = generate_sine(4000.0, 0.05, sample_rate=16000, amplitude=0.7)
    s12 = generate_sine(12000.0, 0.05, sample_rate=16000, amplitude=0.7)
    assert np.max(np.abs(s12 + s4)) < 1e-5

    assert abs(amplitude_to_db(0.5) - (-6.0206)) < 1e-3
    assert abs(db_to_amplitude(-6.0206) - 0.5) < 1e-4


def test_ch1_short_time_energy_and_zcr_separate_silence_and_noise() -> None:
    sr = 16000
    silence = np.zeros(sr // 4, dtype=np.float32)
    voiced = generate_formant_vowel(f0_hz=120.0, duration_sec=0.25, sample_rate=sr)
    rng = np.random.default_rng(1)
    hiss = (0.1 * rng.normal(size=sr // 4)).astype(np.float32)

    combined = np.concatenate([silence, voiced, hiss])
    e = short_time_energy(combined, frame_length=400, hop_length=160)
    zcr = short_time_zcr(combined, frame_length=400, hop_length=160)

    n_each = len(e) // 3
    assert np.mean(e[n_each : 2 * n_each]) > np.mean(e[:n_each]) + 0.01
    assert np.mean(zcr[2 * n_each :]) > np.mean(zcr[n_each : 2 * n_each]) * 2.0


def test_ch2_dft_and_stft_parity_with_numpy_and_librosa() -> None:
    sr = 16000
    x = generate_multitone([440.0, 1760.0], [0.7, 0.3], duration_sec=0.5, sample_rate=sr)

    # Naive O(N^2) DFT vs np.fft.fft
    x_short = x[:128]
    assert np.allclose(dft_naive(x_short), np.fft.fft(x_short), atol=1e-9)

    # Peak frequency check in rfft_spectrum
    freqs, mag, _ = rfft_spectrum(x, sample_rate=sr, window="hann")
    peak_hz = float(freqs[int(np.argmax(mag))])
    assert abs(peak_hz - 440.0) < 5.0

    # STFT parity vs librosa.stft
    stft_ours = stft_from_scratch(x, n_fft=512, hop_length=160, win_length=512, window="hann", center=True)
    stft_ref = librosa.stft(x, n_fft=512, hop_length=160, win_length=512, window="hann", center=True)
    assert stft_ours.shape == stft_ref.shape
    assert np.allclose(np.abs(stft_ours), np.abs(stft_ref), atol=1e-4)

    # Overlap-add ISTFT reconstruction roundtrip
    recon = istft_from_scratch(stft_ours, hop_length=160, win_length=512, window="hann", center=True, length=len(x))
    assert np.max(np.abs(recon - x)) < 1e-4


def test_ch2_mel_and_mfcc_parity_with_librosa() -> None:
    sr = 16000
    assert abs(hz_to_mel(mel_to_hz(15.0, htk=False), htk=False) - 15.0) < 1e-6
    assert abs(hz_to_mel(mel_to_hz(1000.0, htk=True), htk=True) - 1000.0) < 1e-6

    fb_ours = mel_filterbank(sr, n_fft=512, n_mels=80, htk=False, norm="slaney")
    fb_lib = librosa.filters.mel(sr=sr, n_fft=512, n_mels=80, htk=False, norm="slaney")
    assert np.allclose(fb_ours, fb_lib, atol=1e-6)

    sig = generate_chirp(200.0, 6500.0, duration_sec=0.6, sample_rate=sr)
    mfcc_ours = mfcc_from_scratch(sig, sample_rate=sr, n_mfcc=13, n_mels=40, n_fft=512, hop_length=160, win_length=512)
    mfcc_lib = librosa.feature.mfcc(y=sig, sr=sr, n_mfcc=13, n_mels=40, n_fft=512, hop_length=160, win_length=512, htk=False)
    assert mfcc_ours.shape == mfcc_lib.shape
    assert np.allclose(mfcc_ours, mfcc_lib, atol=1e-3)

    analysis = analyze_spectrogram(sig, sample_rate=sr)
    assert analysis.time_resolution_ms == pytest.approx(10.0)
    assert analysis.freq_resolution_hz == pytest.approx(31.25)
    assert analysis.log_mel_db.shape[0] == 80
    assert analysis.mfcc.shape[0] == 13


def test_ch2_window_functions() -> None:
    w = get_window("blackman", 64, periodic=True)
    assert w.shape == (64,)
    assert w[0] < 1e-5
    assert np.max(w) <= 1.0 + 1e-6


def test_ch3_filtering_denoising_vad_resampling_and_augmentation() -> None:
    sr = 16000
    # 1. Butterworth lowpass removes 5 kHz tone while preserving 300 Hz tone
    mixed = generate_multitone([300.0, 5000.0], [0.5, 0.5], duration_sec=0.4, sample_rate=sr)
    filtered = butterworth_filter(mixed, sample_rate=sr, cutoff_hz=1500.0, btype="lowpass", order=6)
    freqs, mag_filt, _ = rfft_spectrum(filtered, sr)
    mag_5k = float(mag_filt[int(np.argmin(np.abs(freqs - 5000.0)))])
    mag_300 = float(mag_filt[int(np.argmin(np.abs(freqs - 300.0)))])
    assert mag_300 > mag_5k * 20.0

    # 2. Spectral subtraction improves SNR on stationary noise
    silence = np.zeros(int(0.25 * sr), dtype=np.float32)
    vowel = generate_formant_vowel(duration_sec=0.5, sample_rate=sr)
    clean = np.concatenate([silence, vowel, silence])
    noisy = add_awgn(clean, snr_db=8.0, rng=np.random.default_rng(10))
    denoised = spectral_subtraction_denoise(noisy, sample_rate=sr)
    assert signal_to_noise_ratio(clean, denoised) > signal_to_noise_ratio(clean, noisy) + 1.5

    # 3. VAD detects the two separated speech islands cleanly
    two_utt = np.concatenate([silence, vowel, silence, vowel, silence])
    _, segments = vad_energy_zcr(two_utt, sample_rate=sr, energy_threshold_db=-25.0)
    assert len(segments) == 2

    # 4. Pre-emphasis, resampling, and SpecAugment
    emph = pre_emphasis(vowel, coeff=0.97)
    assert emph.shape == vowel.shape
    up = resample_audio(vowel, orig_sr=16000, target_sr=24000)
    assert abs(len(up) - int(len(vowel) * 1.5)) <= 2

    mel = log_mel_spectrogram(vowel, sample_rate=sr)
    aug = AudioAugmenter(seed=9)
    mel_masked = spec_augment(mel, freq_mask_param=10, time_mask_param=10, rng=aug.rng)
    assert mel_masked.shape == mel.shape
    assert np.any(mel_masked != mel)

    # 5. End-to-end Chapter 3 preprocessing pipeline
    res = preprocess_audio(
        add_awgn(two_utt, snr_db=14.0, rng=np.random.default_rng(3)),
        orig_sr=sr,
        config=PreprocessConfig(target_sr=16000, denoise=True, augment=True),
    )
    assert len(res.segment_waveforms) >= 1
    assert len(res.segment_log_mels) == len(res.segment_waveforms)


def test_ch1_mulaw_normalization_and_autocorrelation_f0() -> None:
    sr = 16000
    # Quiet speech at -30 dBFS: 8-bit mu-law must beat 8-bit linear PCM SQNR
    quiet = generate_sine(300.0, 0.5, sample_rate=sr, amplitude=0.03)
    lin8_row = compare_pcm_bit_depths(quiet, bit_depths=(8,))[0]
    recon_mu, sqnr_mu8 = quantize_mulaw_8bit(quiet)
    assert recon_mu.shape == quiet.shape
    assert sqnr_mu8 > float(lin8_row["measured_sqnr_db"]) + 10.0

    # Roundtrip exact inverse check
    enc = mulaw_encode(quiet)
    dec = mulaw_decode(enc)
    assert np.allclose(dec, quiet, atol=1e-5)

    # RMS normalization with bounded gain
    normed = normalize_audio(quiet, target_dbfs=-20.0, mode="rms")
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(normed**2)))
    assert abs(rms_db - (-20.0)) < 0.25

    # Autocorrelation F0 detection on synthetic vowel at 135 Hz
    vowel = generate_formant_vowel(f0_hz=135.0, duration_sec=0.4, sample_rate=sr)
    f0 = autocorrelation_f0(vowel, sample_rate=sr)
    voiced = f0[f0 > 0]
    assert len(voiced) > 0
    assert abs(float(np.median(voiced)) - 135.0) < 6.0


def test_ch2_radix2_fft_cepstrum_and_delta_parity() -> None:
    sr = 16000
    vowel = generate_formant_vowel(f0_hz=120.0, duration_sec=0.3, sample_rate=sr)

    # Cooley-Tukey radix-2 FFT parity against np.fft.fft
    x256 = vowel[:256]
    assert np.allclose(fft_radix2(x256), np.fft.fft(x256), atol=1e-10)

    # Real cepstrum and liftered envelope shapes
    ceps, env = real_cepstrum(vowel, n_fft=512)
    assert ceps.shape == (512,)
    assert env.shape == (257,)

    # Furui delta parity against librosa.feature.delta
    mfcc = mfcc_from_scratch(vowel, sample_rate=sr, n_mfcc=13, n_mels=40)
    delta_ours = compute_deltas(mfcc, width=9)
    delta_lib = librosa.feature.delta(mfcc, width=9, order=1, mode="nearest")
    assert delta_ours.shape == delta_lib.shape
    assert np.allclose(delta_ours, delta_lib, atol=1e-4)


def test_ch3_wiener_reverb_and_causal_streaming() -> None:
    sr = 16000
    silence = np.zeros(int(0.25 * sr), dtype=np.float32)
    vowel = generate_formant_vowel(duration_sec=0.45, sample_rate=sr)
    clean = np.concatenate([silence, vowel, silence])
    noisy = add_awgn(clean, snr_db=8.0, rng=np.random.default_rng(77))

    enhanced = wiener_denoise(noisy, sample_rate=sr)
    assert signal_to_noise_ratio(clean, enhanced) > signal_to_noise_ratio(clean, noisy) + 2.0

    reverbed = simulate_reverb(vowel, sample_rate=sr, rt60_sec=0.3)
    assert reverbed.shape == vowel.shape

    # Stateful causal chunk processing must match single-shot causal filtering
    stream = CausalButterworthStream(sample_rate=sr, cutoff_hz=(100.0, 4000.0), btype="bandpass")
    half = len(vowel) // 2
    chunked = np.concatenate([stream.process_chunk(vowel[:half]), stream.process_chunk(vowel[half:])])
    one_shot = butterworth_filter(vowel, sample_rate=sr, cutoff_hz=(100.0, 4000.0), zero_phase=False)
    assert np.allclose(chunked, one_shot, atol=1e-5)
