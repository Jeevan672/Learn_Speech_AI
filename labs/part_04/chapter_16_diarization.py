#!/usr/bin/env python3
"""Chapter 16 Lab — Speaker Diarization, Spectral Clustering, Permutation-Invariant DER & Forced Word Alignment.

Run offline demo:
    uv run python labs/part_04/chapter_16_diarization.py --demo
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.common.audio_io import generate_formant_vowel
from speech_ai.phase4_prod.diarization import (
    DiarizationTurn,
    compute_der,
    diarize_audio,
    forced_align_words,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run diarization, DER & forced alignment demo")] = True,
) -> None:
    """Demonstrate 2-speaker conversation diarization, Hungarian DER scoring, and word alignment."""
    if not demo:
        raise typer.Exit()

    sr = 16000
    spk_a1 = generate_formant_vowel(118.0, formants_hz=(700.0, 1100.0, 2400.0), duration_sec=0.45, sample_rate=sr)
    sil = np.zeros(int(0.35 * sr), dtype=np.float32)
    spk_b = generate_formant_vowel(232.0, formants_hz=(360.0, 2250.0, 2950.0), duration_sec=0.45, sample_rate=sr)
    spk_a2 = generate_formant_vowel(118.0, formants_hz=(700.0, 1100.0, 2400.0), duration_sec=0.45, sample_rate=sr)
    convo = np.concatenate([spk_a1, sil, spk_b, sil, spk_a2]).astype(np.float32)

    turns = diarize_audio(convo, sample_rate=sr, num_speakers=2)
    ref_turns = [
        DiarizationTurn(0.0, 0.45, "Alice", 1.0),
        DiarizationTurn(0.80, 1.25, "Bob", 1.0),
        DiarizationTurn(1.60, 2.05, "Alice", 1.0),
    ]
    der_stats = compute_der(ref_turns, turns)

    table = Table(title="Chapter 16 — Diarized Turns & Hungarian DER")
    table.add_column("Start (s)", justify="right")
    table.add_column("End (s)", justify="right")
    table.add_column("Cluster", style="cyan")
    table.add_column("Mapped Ref", style="green")
    mapping = der_stats["speaker_mapping"]  # type: ignore[assignment]
    for t in turns:
        table.add_row(f"{t.start_sec:.2f}", f"{t.end_sec:.2f}", t.speaker_id, str(mapping.get(t.speaker_id, "?")))
    console.print(table)
    console.print(f"[bold]DER Summary:[/bold] {der_stats}")

    # Forced alignment demo ("hi ai")
    probs = torch.full((12, 4), 1e-4, dtype=torch.float32)
    for idx, tok in enumerate([0, 1, 1, 2, 0, 0, 3, 2, 2, 0, 0, 0]):
        probs[idx, tok] = 0.99
    log_probs = torch.log(probs / probs.sum(dim=-1, keepdim=True))
    words = forced_align_words(
        log_probs=log_probs,
        transcript="hi ai",
        vocab={"h": 1, "i": 2, "a": 3},
        diarization_turns=[DiarizationTurn(0.0, 0.10, "SPEAKER_00", 1.0), DiarizationTurn(0.10, 0.25, "SPEAKER_01", 1.0)],
        frame_duration_sec=0.02,
    )
    console.print("[bold]Forced Word Attribution:[/bold]", words)


if __name__ == "__main__":
    app()
