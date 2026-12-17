#!/usr/bin/env python3
"""Chapter 20 Lab — End-to-End Quantized Multilingual Voice AI Capstone.

Run offline demo:
    uv run python labs/part_04/chapter_20_capstone.py --demo
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.common.audio_io import add_awgn, generate_formant_vowel
from speech_ai.phase4_prod.capstone import EndToEndVoiceCapstone, VoicePipelineConfig

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Execute full end-to-end Voice AI capstone pipeline")] = True,
) -> None:
    """Run DSP -> Diarization -> ASR -> Multilingual EN/HI/TE G2P -> INT8 FastSpeech2 + HiFi-GAN."""
    if not demo:
        raise typer.Exit()

    sr = 16000
    spk_a = generate_formant_vowel(120.0, formants_hz=(700.0, 1100.0, 2400.0), duration_sec=0.45, sample_rate=sr)
    sil = np.zeros(int(0.30 * sr), dtype=np.float32)
    spk_b = generate_formant_vowel(230.0, formants_hz=(360.0, 2250.0, 2950.0), duration_sec=0.45, sample_rate=sr)
    noisy_input = add_awgn(np.concatenate([spk_a, sil, spk_b]), snr_db=22.0, rng=np.random.default_rng(20))

    capstone = EndToEndVoiceCapstone(VoicePipelineConfig(num_speakers=2, quantize_tts_int8=True))
    trace = capstone.process_turn(noisy_input, response_text="speech ai नमस्ते నమస్కారం")

    table = Table(title="Chapter 20 — End-to-End Voice AI Stage Latencies")
    table.add_column("Pipeline Stage", style="cyan")
    table.add_column("Measured Value", justify="right")
    for k, v in trace.stage_latencies_ms.items():
        table.add_row(k, f"{v:.3f}")
    table.add_row("total_rtf", f"{trace.total_rtf:.4f}")
    table.add_row("tts_int8_compression", f"{trace.quantization_stats['compression_ratio']:.2f}x")
    table.add_row("response_wav_samples", f"{trace.synthesized_waveform.size:,}")
    console.print(table)
    console.print(f"[bold]Diarized Turns:[/bold] {trace.diarization_turns}")
    console.print(f"[bold]Multilingual EN/HI/TE Phonemes:[/bold] {' '.join(trace.response_phonemes[:24])}")


if __name__ == "__main__":
    app()
