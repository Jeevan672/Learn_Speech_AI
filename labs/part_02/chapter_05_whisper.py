#!/usr/bin/env python3
"""Chapter 5 Lab — Scaled Attention, Speech Transformers, and Whisper Architecture.

Run offline demo:
    uv run python labs/part_02/chapter_05_whisper.py --demo

Run live Hugging Face Whisper (requires `uv sync --extra asr`):
    uv run python labs/part_02/chapter_05_whisper.py --audio path/to/speech.wav
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.common.audio_io import load_audio
from speech_ai.phase2_asr.whisper_runner import (
    WHISPER_SPECIAL_TOKENS,
    TinyWhisperTransformer,
    sinusoidal_positional_encoding,
    transcribe_with_whisper,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    audio: Annotated[Path | None, typer.Option("--audio", help="Optional WAV/FLAC path for Whisper")] = None,
    demo: Annotated[bool, typer.Option("--demo", help="Run offline TinyWhisperTransformer lab")] = False,
) -> None:
    """Inspect Whisper Conv1d stem, sinusoidal PE, cross-attention alignment, or transcribe audio."""
    if audio is not None and not demo:
        wav, sr = load_audio(audio, target_sr=16000)
        res = transcribe_with_whisper(wav, sample_rate=sr)
        console.print(res)
        return

    torch.manual_seed(0)
    pe = sinusoidal_positional_encoding(1500, 128)
    model = TinyWhisperTransformer(n_mels=80, d_model=64, n_heads=4, num_layers=2, vocab_size=32)
    mel = torch.randn(1, 80, 100)  # 1 sec @ 10 ms hop
    gen_tokens, cross_attn = model.greedy_generate(mel, bos_id=1, eos_id=2, max_steps=6)

    table = Table(title="Chapter 5 — Whisper Architecture & Cross-Attention Summary")
    table.add_column("Component", style="cyan")
    table.add_column("Details", style="white")
    table.add_row("Sinusoidal PE shape (30s Enc)", str(tuple(pe.shape)))
    table.add_row("Conv1d stem 100 -> Enc frames", f"{mel.shape[-1]} -> {cross_attn.shape[-1]}")
    table.add_row("Generated token trace", str(gen_tokens))
    table.add_row("Cross-attention shape (B,H,U,T')", str(tuple(cross_attn.shape)))
    table.add_row("Attention row sum check", f"{float(cross_attn.sum(dim=-1).mean().item()):.6f}")
    table.add_row("Whisper EN/HI/TA/TE token IDs", f"{WHISPER_SPECIAL_TOKENS['<|en|>']} / {WHISPER_SPECIAL_TOKENS['<|hi|>']} / {WHISPER_SPECIAL_TOKENS['<|ta|>']} / {WHISPER_SPECIAL_TOKENS['<|te|>']}")
    console.print(table)


if __name__ == "__main__":
    app()
