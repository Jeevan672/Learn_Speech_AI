#!/usr/bin/env python3
"""Chapter 3 Lab — Audio Preprocessing Pipeline (Filtering, Denoising, VAD, Resampling, SpecAugment).

Run offline demo:
    uv run python labs/part_01/chapter_03_pipeline.py --demo

Preprocess a real recording:
    uv run python labs/part_01/chapter_03_pipeline.py --audio path/to/clip.wav
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.common.audio_io import add_awgn, generate_formant_vowel, load_audio
from speech_ai.common.metrics import signal_to_noise_ratio
from speech_ai.phase1_dsp.pipeline import (
    AudioAugmenter,
    CausalButterworthStream,
    PreprocessConfig,
    butterworth_filter,
    preprocess_audio,
    resample_audio,
    simulate_reverb,
    spectral_subtraction_denoise,
    wiener_denoise,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[
        bool, typer.Option(help="Run synthetic noisy multi-utterance pipeline demo.")
    ] = True,
    audio: Annotated[
        Path | None, typer.Option(help="Optional WAV/FLAC path to preprocess.")
    ] = None,
    augment: Annotated[
        bool, typer.Option(help="Also demonstrate SpecAugment & waveform augmentations.")
    ] = True,
) -> None:
    """Chapter 3 audio preprocessing and augmentation pipeline lab."""
    if audio is not None:
        wav, orig_sr = load_audio(audio)
        clean_ref = None
        label = str(audio)
    elif demo:
        orig_sr = 24000
        silence = np.zeros(int(0.25 * orig_sr), dtype=np.float32)
        u1 = generate_formant_vowel(f0_hz=120.0, duration_sec=0.45, sample_rate=orig_sr)
        u2 = generate_formant_vowel(f0_hz=155.0, formants_hz=(270.0, 2290.0, 3010.0), duration_sec=0.40, sample_rate=orig_sr)
        clean_24k = np.concatenate([silence, u1, silence, u2, silence])
        wav = add_awgn(clean_24k, snr_db=12.0, rng=np.random.default_rng(7))
        clean_ref = resample_audio(clean_24k, orig_sr=orig_sr, target_sr=16000)
        label = "Synthetic 2-utterance noisy speech (24 kHz -> 16 kHz)"
    else:
        raise typer.BadParameter("Pass --demo or --audio <path>.")

    cfg = PreprocessConfig(target_sr=16000, denoise=True, augment=False)
    result = preprocess_audio(wav, orig_sr=orig_sr, config=cfg)

    table = Table(title=f"Preprocessing Pipeline — {label}")
    table.add_column("Stage / Output", style="cyan")
    table.add_column("Details", style="white")
    table.add_row("Input sample rate -> Target", f"{orig_sr} Hz -> {result.sample_rate} Hz")
    table.add_row("VAD active frames", f"{int(np.sum(result.vad_mask))} / {len(result.vad_mask)}")
    table.add_row("Detected segments (sec)", ", ".join(f"[{a:.2f}, {b:.2f}]" for a, b in result.segments_sec) or "none")
    table.add_row("Segment count", str(len(result.segment_waveforms)))
    if result.segment_log_mels:
        table.add_row("First segment log-Mel shape", str(result.segment_log_mels[0].shape))

    if clean_ref is not None:
        noisy_16k = resample_audio(wav, orig_sr=orig_sr, target_sr=16000)
        denoised_sub = spectral_subtraction_denoise(noisy_16k, sample_rate=16000)
        denoised_wiener = wiener_denoise(noisy_16k, sample_rate=16000)
        min_len = min(len(clean_ref), len(noisy_16k), len(denoised_sub), len(denoised_wiener))
        snr_before = signal_to_noise_ratio(clean_ref[:min_len], noisy_16k[:min_len])
        snr_sub = signal_to_noise_ratio(clean_ref[:min_len], denoised_sub[:min_len])
        snr_wiener = signal_to_noise_ratio(clean_ref[:min_len], denoised_wiener[:min_len])
        table.add_row("SNR noisy -> Spectral Sub -> Wiener", f"{snr_before:.2f} -> {snr_sub:.2f} -> {snr_wiener:.2f} dB")

        # Causal chunked IIR vs single-shot zero-phase / causal check
        stream = CausalButterworthStream(sample_rate=16000, cutoff_hz=(80.0, 7600.0))
        mid = len(noisy_16k) // 2
        streamed = np.concatenate([stream.process_chunk(noisy_16k[:mid]), stream.process_chunk(noisy_16k[mid:])])
        causal_ref = butterworth_filter(noisy_16k, 16000, (80.0, 7600.0), zero_phase=False)
        table.add_row("Causal streaming filter parity error", f"{float(np.max(np.abs(streamed - causal_ref))):.2e}")

        reverb_wav = simulate_reverb(clean_ref, sample_rate=16000, rt60_sec=0.35)
        table.add_row("Simulated room reverb RT60=0.35s", f"samples={len(reverb_wav)}")

    if augment and result.segment_log_mels:
        aug = AudioAugmenter(seed=123)
        mel = result.segment_log_mels[0]
        mel_aug = aug.augment_mel(mel)
        diff_ratio = float(np.mean(mel_aug != mel))
        table.add_row("SpecAugment masked fraction", f"{diff_ratio * 100:.1f}%")

    console.print(table)

    # EXERCISE(student): Vary `snr_db` down to 3 dB and tune `oversubtract` and
    # `energy_threshold_db` to verify VAD keeps both utterances without capturing pure noise.


if __name__ == "__main__":
    app()
