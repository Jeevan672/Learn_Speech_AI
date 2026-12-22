#!/usr/bin/env python3
"""Chapter 25 Lab — Audio-Language Models: Modality Projectors, Q-Former & Token Budgets.

Run offline demo:
    uv run python labs/part_07/chapter_25_speech_llm.py --demo
"""

from __future__ import annotations

from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase7_understanding import (
    AudioModalityProjector,
    TinyAudioLanguageModel,
    WindowedQFormerProjector,
    audio_llm_token_budget,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run modality adapter, Q-Former, and masked SFT demo")] = True,
) -> None:
    """Verify audio subsampling ratios, Q-Former compression, and prompt-masked Speech-LLM loss."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(25)
    audio_h = torch.randn(2, 43, 32)
    conv_proj = AudioModalityProjector(d_audio=32, d_llm=32, adapter_type="conv_subsample", stride=4)
    qformer = WindowedQFormerProjector(d_audio=32, d_llm=32, window_frames=10, num_queries=2)
    lm = TinyAudioLanguageModel(d_audio=32, d_llm=32, vocab_size=64, adapter_type="conv_subsample", stride=4)
    out = lm(audio_h, torch.randint(0, 64, (2, 6)), torch.randint(0, 64, (2, 5)))

    b1 = audio_llm_token_budget(30.0, 50.0, 1, 24)
    b4 = audio_llm_token_budget(30.0, 50.0, 4, 24)
    b8 = audio_llm_token_budget(30.0, 50.0, 8, 24)

    table = Table(title="Chapter 25 — Audio-Language Models & Speech LLMs")
    table.add_column("Metric / Adapter", style="cyan")
    table.add_column("Measured Value", style="white")
    table.add_row("Conv Subsampler (T=43, s=4)", str(tuple(conv_proj(audio_h).shape)))
    table.add_row("Windowed Q-Former (W=10, Q=2)", str(tuple(qformer(audio_h).shape)))
    table.add_row("TinyAudioLM Masked Targets", f"{int(out['valid_target_tokens'].item())} (expected 2*5=10)")
    table.add_row("TinyAudioLM SFT Loss", f"{out['loss'].item():.4f}")
    table.add_row("30s @ 50Hz Prefill (s=1)", f"{int(b1['total_prefill_raw'])} toks (1.00x)")
    table.add_row("30s @ 12.5Hz Prefill (s=4)", f"{int(b4['total_prefill_subsampled'])} toks ({b4['attention_cost_ratio']:.2f}x smaller N^2)")
    table.add_row("30s @ 6.25Hz Prefill (s=8)", f"{int(b8['total_prefill_subsampled'])} toks ({b8['attention_cost_ratio']:.2f}x smaller N^2)")
    console.print(table)


if __name__ == "__main__":
    app()
