"""Tests for speech_ai.common (audio_io via soundfile, device, metrics, citations)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from speech_ai.common.audio_io import (
    add_awgn,
    generate_formant_vowel,
    generate_sine,
    inspect_waveform,
    load_audio,
    pcm_quantize,
    save_wav,
)
from speech_ai.common.citations import citations_for_chapter, format_citation, load_citations
from speech_ai.common.device import device_report, run_with_cpu_fallback, select_device
from speech_ai.common.metrics import (
    character_error_rate,
    latency_percentiles,
    real_time_factor,
    signal_to_noise_ratio,
    word_error_rate,
)


def test_soundfile_wav_roundtrip_and_resample(tmp_path: Path) -> None:
    sr = 24000
    tone = generate_sine(440.0, duration_sec=0.25, sample_rate=sr, amplitude=0.5)
    wav_path = save_wav(tmp_path / "tone.wav", tone, sr)
    assert wav_path.exists()

    loaded, out_sr = load_audio(wav_path)
    assert out_sr == sr
    assert loaded.shape == tone.shape
    assert np.max(np.abs(loaded - tone)) < 1e-4

    resampled, new_sr = load_audio(wav_path, target_sr=16000)
    assert new_sr == 16000
    assert abs(len(resampled) - int(0.25 * 16000)) <= 2


def test_inspect_waveform_and_pcm_quantization() -> None:
    sine = generate_sine(1000.0, duration_sec=0.5, sample_rate=16000, amplitude=0.95)
    stats = inspect_waveform(sine, 16000)
    assert stats.sample_rate == 16000
    assert abs(stats.duration_sec - 0.5) < 1e-6
    assert stats.clipped_samples == 0
    assert abs(stats.dc_offset) < 1e-3

    _, _, sqnr8, theo8 = pcm_quantize(sine, bits=8)
    _, _, sqnr16, theo16 = pcm_quantize(sine, bits=16)
    assert abs(sqnr8 - theo8) < 2.5
    assert abs(sqnr16 - theo16) < 2.5
    assert sqnr16 > sqnr8 + 40.0


def test_awgn_snr_matches_target() -> None:
    vowel = generate_formant_vowel(duration_sec=0.5, sample_rate=16000)
    noisy = add_awgn(vowel, snr_db=10.0, rng=np.random.default_rng(0))
    measured_snr = signal_to_noise_ratio(vowel, noisy)
    assert abs(measured_snr - 10.0) < 0.75


def test_metrics_wer_cer_rtf_percentiles() -> None:
    assert word_error_rate("hello speech world", "hello speech world") == 0.0
    assert pytest.approx(word_error_rate("hello speech world", "hello world"), rel=1e-6) == 1.0 / 3.0
    assert pytest.approx(character_error_rate("cat", "cut"), rel=1e-6) == 1.0 / 3.0
    assert pytest.approx(real_time_factor(0.25, 1.0), rel=1e-6) == 0.25
    pct = latency_percentiles([10.0, 20.0, 30.0, 40.0, 50.0])
    assert pct["p50_ms"] == 30.0
    assert pct["p95_ms"] >= pct["p50_ms"]


def test_device_and_cpu_fallback() -> None:
    dev = select_device()
    assert isinstance(dev, torch.device)
    rep = device_report()
    assert "selected_device" in rep

    def simulated_mps_fail(x: torch.Tensor) -> torch.Tensor:
        if x.device.type != "cpu":
            raise RuntimeError("aten::_ctc_loss not currently implemented for MPS")
        return x + 1.0

    # Even if MPS raises, fallback runs on CPU cleanly
    out = run_with_cpu_fallback(simulated_mps_fail, torch.tensor([1.0]))
    assert out.item() == 2.0


def test_citations_registry_lookup() -> None:
    citations = load_citations()
    assert "aalto-speech-book" in citations
    assert len(citations_for_chapter(2)) >= 4
    formatted = format_citation("whisper-2022")
    assert "https://arxiv.org/abs/2212.04356" in formatted
