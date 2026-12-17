#!/usr/bin/env python3
"""Chapter 1 Lab — Sampling, Amplitude, Frequency, PCM, and Waveforms.

Run offline demo:
    uv run python labs/part_01/chapter_01_waveforms.py --demo

Inspect any WAV/FLAC file:
    uv run python labs/part_01/chapter_01_waveforms.py --audio path/to/clip.wav
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.common.audio_io import (
    generate_formant_vowel,
    generate_sine,
    inspect_waveform,
    load_audio,
    save_wav,
)
from speech_ai.phase1_dsp.waveforms import (
    aliased_frequency,
    autocorrelation_f0,
    compare_pcm_bit_depths,
    nyquist_frequency,
    quantize_mulaw_8bit,
    short_time_energy,
    short_time_zcr,
)

app = typer.Typer(add_completion=False)
console = Console()


def _print_stats(label: str, stats: object) -> None:
    table = Table(title=f"Waveform Inspection — {label}")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="white")
    for field_name in (
        "sample_rate",
        "num_samples",
        "num_channels",
        "duration_sec",
        "peak_abs",
        "peak_dbfs",
        "rms",
        "rms_dbfs",
        "dc_offset",
        "clipped_samples",
        "zero_crossing_rate",
    ):
        val = getattr(stats, field_name)
        fmt = f"{val:.4f}" if isinstance(val, float) else str(val)
        table.add_row(field_name, fmt)
    console.print(table)


@app.command()
def main(
    demo: Annotated[
        bool, typer.Option(help="Run synthetic sampling, aliasing, and PCM demo.")
    ] = True,
    audio: Annotated[
        Path | None, typer.Option(help="Optional WAV/FLAC path to load and inspect.")
    ] = None,
    save_demo_wav: Annotated[
        Path | None, typer.Option(help="Save synthetic vowel WAV to path.")
    ] = None,
) -> None:
    """Chapter 1 interactive waveform & PCM quantization lab."""
    if audio is not None:
        wav, sr = load_audio(audio)
        stats = inspect_waveform(wav, sr)
        _print_stats(str(audio), stats)
        return

    if not demo:
        raise typer.BadParameter("Pass --demo or --audio <path>.")

    sr = 16000
    vowel = generate_formant_vowel(f0_hz=125.0, duration_sec=0.6, sample_rate=sr)
    stats = inspect_waveform(vowel, sr)
    _print_stats("Synthetic Vowel /a/ (16 kHz)", stats)

    # 1. Nyquist & Aliasing table
    alias_table = Table(title=f"Nyquist & Aliasing at fs={sr} Hz (Nyquist={nyquist_frequency(sr):.0f} Hz)")
    alias_table.add_column("True Tone (Hz)", justify="right")
    alias_table.add_column("Aliased Apparent Freq (Hz)", justify="right")
    alias_table.add_column("Status")
    for f in (440.0, 4000.0, 8000.0, 12000.0, 13500.0):
        apparent = aliased_frequency(f, sr)
        status = "Unaliased" if f < nyquist_frequency(sr) else "ALIASED"
        alias_table.add_row(f"{f:.0f}", f"{apparent:.1f}", status)
    console.print(alias_table)

    # 2. PCM Bit-Depth & Mu-Law Comparison
    sine_tone = generate_sine(freq_hz=1000.0, duration_sec=0.5, sample_rate=sr, amplitude=0.95)
    pcm_rows = compare_pcm_bit_depths(sine_tone, bit_depths=(8, 16, 24))
    pcm_table = Table(title="PCM Bit-Depth Quantization (Measured vs. 6.02N + 1.76 dB)")
    pcm_table.add_column("Bit Depth", justify="right")
    pcm_table.add_column("Levels", justify="right")
    pcm_table.add_column("Measured SQNR (dB)", justify="right")
    pcm_table.add_column("Theoretical SQNR (dB)", justify="right")
    for row in pcm_rows:
        pcm_table.add_row(
            str(row["bits"]),
            str(row["levels"]),
            f"{row['measured_sqnr_db']:.2f}",
            f"{row['theoretical_sqnr_db']:.2f}",
        )
    console.print(pcm_table)

    quiet_speech = generate_formant_vowel(f0_hz=135.0, duration_sec=0.4, sample_rate=sr, amplitude=0.03)
    lin_quiet = compare_pcm_bit_depths(quiet_speech, bit_depths=(8,))[0]
    _, sqnr_mulaw = quantize_mulaw_8bit(quiet_speech)
    console.print(
        f"[cyan]Quiet (-30 dBFS) 8-bit SQNR:[/cyan] Linear PCM={lin_quiet['measured_sqnr_db']:.2f} dB "
        f"vs. G.711 mu-law={sqnr_mulaw:.2f} dB"
    )

    # 3. Frame Energy, ZCR & Autocorrelation F0 Pitch
    energy = short_time_energy(vowel, frame_length=400, hop_length=160)
    zcr = short_time_zcr(vowel, frame_length=400, hop_length=160)
    f0 = autocorrelation_f0(vowel, sample_rate=sr)
    voiced_f0 = f0[f0 > 0]
    med_f0 = float(np.median(voiced_f0)) if voiced_f0.size else 0.0
    console.print(
        f"[green]Frames:[/green] {len(energy)} (25 ms win / 10 ms hop) | "
        f"Mean Energy={np.mean(energy):.5f} | Mean ZCR={np.mean(zcr):.4f} | "
        f"Estimated F0={med_f0:.1f} Hz (target 125.0 Hz)"
    )

    if save_demo_wav is not None:
        out = save_wav(save_demo_wav, vowel, sr)
        console.print(f"Saved synthetic vowel via soundfile -> {out}")

    # EXERCISE(student): Pass a real speech WAV via `--audio`, inspect `dc_offset` and
    # `clipped_samples`, and compare `measured_sqnr_db` when amplitude drops from 0.95 to 0.05.


if __name__ == "__main__":
    app()
