#!/usr/bin/env python3
"""Chapter 2 Lab — Spectrogram, Mel Filterbank, and MFCC Analyser.

Run offline demo:
    uv run python labs/part_01/chapter_02_spectrogram.py --demo

Analyse an audio file:
    uv run python labs/part_01/chapter_02_spectrogram.py --audio path/to/clip.wav
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import librosa
import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.common.audio_io import generate_formant_vowel, load_audio
from speech_ai.phase1_dsp.spectral import (
    analyze_spectrogram,
    compute_deltas,
    dft_naive,
    fft_radix2,
    mel_filterbank,
    mfcc_from_scratch,
    real_cepstrum,
    stft_from_scratch,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[
        bool, typer.Option(help="Run synthetic vowel/chirp spectrogram & parity demo.")
    ] = True,
    audio: Annotated[
        Path | None, typer.Option(help="Optional WAV/FLAC path to analyse.")
    ] = None,
    n_fft: Annotated[int, typer.Option(help="FFT size.")] = 512,
    hop_length: Annotated[int, typer.Option(help="STFT hop length in samples.")] = 160,
    n_mels: Annotated[int, typer.Option(help="Number of Mel filterbank channels.")] = 80,
) -> None:
    """Chapter 2 spectrogram, Mel scale, and MFCC analyser."""
    if audio is not None:
        wav, sr = load_audio(audio, target_sr=16000)
        label = str(audio)
    elif demo:
        sr = 16000
        vowel_a = generate_formant_vowel(f0_hz=120.0, formants_hz=(730.0, 1090.0, 2440.0), duration_sec=0.4, sample_rate=sr)
        vowel_i = generate_formant_vowel(f0_hz=120.0, formants_hz=(270.0, 2290.0, 3010.0), duration_sec=0.4, sample_rate=sr)
        wav = np.concatenate([vowel_a, vowel_i])
        label = "Synthetic /a/ -> /i/ (16 kHz)"
    else:
        raise typer.BadParameter("Pass --demo or --audio <path>.")

    analysis = analyze_spectrogram(wav, sample_rate=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)

    table = Table(title=f"Spectrogram Analyser — {label}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Time Resolution (dt)", f"{analysis.time_resolution_ms:.2f} ms")
    table.add_row("Freq Resolution (df)", f"{analysis.freq_resolution_hz:.2f} Hz")
    table.add_row("STFT Shape", str(analysis.power_db.shape))
    table.add_row("Log-Mel Shape", str(analysis.log_mel_db.shape))
    table.add_row("MFCC Shape", str(analysis.mfcc.shape))
    table.add_row("Dominant Peak Freq", f"{analysis.peak_freq_hz:.1f} Hz")
    table.add_row("Spectral Centroid", f"{analysis.spectral_centroid_hz:.1f} Hz")
    table.add_row("Spectral Bandwidth", f"{analysis.spectral_bandwidth_hz:.1f} Hz")
    table.add_row("Spectral Rolloff (85%)", f"{analysis.spectral_rolloff_hz:.1f} Hz")
    table.add_row("Spectral Flatness", f"{analysis.spectral_flatness:.5f}")
    console.print(table)

    # Parity check against NumPy & Librosa
    short_x = wav[:256]
    dft_err = float(np.max(np.abs(dft_naive(short_x) - np.fft.fft(short_x))))
    fft_err = float(np.max(np.abs(fft_radix2(short_x) - np.fft.fft(short_x))))
    stft_ours = stft_from_scratch(wav, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
    stft_ref = librosa.stft(wav, n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window="hann", center=True)
    stft_err = float(np.max(np.abs(np.abs(stft_ours) - np.abs(stft_ref))))

    mel_ours = mel_filterbank(sr, n_fft=n_fft, n_mels=n_mels)
    mel_ref = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels)
    mel_err = float(np.max(np.abs(mel_ours - mel_ref)))

    mfcc_ours = mfcc_from_scratch(wav, sample_rate=sr, n_mfcc=13, n_mels=40, n_fft=n_fft, hop_length=hop_length, win_length=n_fft)
    mfcc_ref = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=13, n_mels=40, n_fft=n_fft, hop_length=hop_length, win_length=n_fft, htk=False)
    mfcc_err = float(np.max(np.abs(mfcc_ours - mfcc_ref)))

    delta_ours = compute_deltas(mfcc_ours, width=9)
    delta_ref = librosa.feature.delta(mfcc_ours, width=9, order=1, mode="nearest")
    delta_err = float(np.max(np.abs(delta_ours - delta_ref)))

    ceps, env = real_cepstrum(wav, n_fft=512)
    lag_min = int(sr / 300.0)
    lag_max = int(sr / 70.0)
    q_peak = lag_min + int(np.argmax(ceps[lag_min : lag_max + 1]))

    parity = Table(title="From-Scratch vs. NumPy/Librosa Parity Check")
    parity.add_column("Operator", style="cyan")
    parity.add_column("Max Abs Error", justify="right")
    parity.add_row("Naive O(N^2) DFT (N=256) vs np.fft.fft", f"{dft_err:.2e}")
    parity.add_row("Cooley-Tukey Radix-2 FFT (N=256) vs np.fft.fft", f"{fft_err:.2e}")
    parity.add_row("|STFT| vs librosa.stft", f"{stft_err:.2e}")
    parity.add_row("Mel Filterbank vs librosa.filters.mel", f"{mel_err:.2e}")
    parity.add_row("MFCC (13xT) vs librosa.feature.mfcc", f"{mfcc_err:.2e}")
    parity.add_row("Furui Delta MFCC vs librosa.feature.delta", f"{delta_err:.2e}")
    console.print(parity)
    console.print(
        f"[green]Real Cepstrum Quefrency F0 Estimate:[/green] q*={q_peak} samples -> "
        f"{sr / q_peak:.1f} Hz (envelope bins={len(env)})"
    )

    # EXERCISE(student): Compare `n_fft=256` vs `n_fft=2048` on a chirp signal to observe
    # time-frequency resolution trade-offs, and test HTK vs Slaney Mel scaling.


if __name__ == "__main__":
    app()
