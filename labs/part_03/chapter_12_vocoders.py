#!/usr/bin/env python3
"""Chapter 12 Lab — Vocoders: Griffin-Lim Phase Recovery, WaveNet, HiFi-GAN & Vocos iSTFT.

Run offline demo:
    uv run python labs/part_03/chapter_12_vocoders.py --demo
"""

from __future__ import annotations

import time
from typing import Annotated

import numpy as np
import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.common.audio_io import generate_formant_vowel
from speech_ai.phase1_dsp.spectral import stft_from_scratch
from speech_ai.phase3_tts.vocoder import (
    MultiPeriodDiscriminator,
    TinyHiFiGANGenerator,
    TinyVocosHead,
    TinyWaveNet,
    griffin_lim_vocoder,
    multi_resolution_stft_loss,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Compare Griffin-Lim, WaveNet, HiFi-GAN, and Vocos")] = True,
) -> None:
    """Benchmark phase reconstruction, receptive-field neural vocoding, MPD, and Fourier Vocos."""
    if not demo:
        raise typer.Exit()

    sr = 16_000
    wav_ref = generate_formant_vowel(f0_hz=145.0, formants_hz=(730.0, 1090.0, 2440.0), duration_sec=0.25, sample_rate=sr)
    mag = np.abs(stft_from_scratch(wav_ref, n_fft=512, hop_length=160))
    wav_gl, hist = griffin_lim_vocoder(mag, n_iter=24, hop_length=160, n_fft=512, return_history=True)

    mel = torch.randn(1, 80, 25)  # 25 frames @ 160-sample hop -> 4000 samples (0.25 s)
    hifi = TinyHiFiGANGenerator(n_mels=80, upsample_rates=(5, 4, 4), upsample_initial_channel=64).eval()
    vocos = TinyVocosHead(n_mels=80, n_fft=320, hop_length=160, channels=64).eval()
    wn = TinyWaveNet(n_mels=80, channels=32, n_blocks=4).eval()
    mpd = MultiPeriodDiscriminator(periods=(2, 3, 5, 7, 11)).eval()

    t0 = time.perf_counter()
    with torch.no_grad():
        wav_hifi = hifi(mel)
    dt_hifi = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    with torch.no_grad():
        wav_vocos = vocos(mel)
    dt_vocos = (time.perf_counter() - t1) * 1000.0

    with torch.no_grad():
        real_t = torch.from_numpy(wav_ref[: wav_hifi.shape[2]]).view(1, 1, -1)
        scores_r, scores_f = mpd(real_t, wav_hifi)
        mr_loss = multi_resolution_stft_loss(wav_hifi, real_t)
        wn_out = wn(real_t, mel.repeat_interleave(80, dim=2))

    tbl = Table(title="Chapter 12 — Vocoder Architecture & Speed Benchmark (0.25 s @ 16 kHz)")
    tbl.add_column("Vocoder", style="cyan")
    tbl.add_column("Output / Loss / Timing", style="white")
    tbl.add_row("Griffin-Lim (24 iter)", f"len={len(wav_gl)} | SpecConv {hist[0]:.4f} -> {hist[-1]:.4f}")
    tbl.add_row("WaveNet (4 dilated blocks)", f"shape={tuple(wn_out.shape)} | causal receptive-field pass")
    tbl.add_row("HiFi-GAN (80x up + MPD)", f"shape={tuple(wav_hifi.shape)} | {dt_hifi:.2f} ms | MR-STFT={float(mr_loss):.3f} | {len(scores_r)} MPD scales")
    tbl.add_row("Vocos (Fourier iSTFT)", f"shape={tuple(wav_vocos.shape)} | {dt_vocos:.2f} ms | direct complex STFT bins")
    console.print(tbl)


if __name__ == "__main__":
    app()
