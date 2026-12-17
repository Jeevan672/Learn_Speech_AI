#!/usr/bin/env python3
"""Chapter 7 Lab — Tokenizers, CTC Prefix Beam Search, LM Rescoring, and LoRA Adaptation.

Run offline demo:
    uv run python labs/part_02/chapter_07_finetune_decode.py --demo
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase2_asr.ctc import ctc_greedy_decode
from speech_ai.phase2_asr.finetune import (
    BigramCharLM,
    BytePairEncoder,
    CharacterTokenizer,
    count_trainable_parameters,
    ctc_prefix_beam_search,
    inject_lora,
)
from speech_ai.phase2_asr.whisper_runner import TinyWhisperTransformer

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run BPE, CTC beam+LM rescoring, and LoRA demo")] = True,
) -> None:
    """Compare tokenizers, demonstrate beam+LM rescue over greedy CTC, and inspect LoRA counts."""
    if not demo:
        raise typer.Exit()

    bpe = BytePairEncoder()
    bpe.train(["speech model decode", "speech beam search", "speech model training"] * 3, target_vocab_size=36)
    bpe_pieces = bpe.encode_pieces("speech search")

    ctok = CharacterTokenizer("ab")
    a_id, b_id = ctok.token_to_id["a"], ctok.token_to_id["b"]
    probs = np.full((3, ctok.vocab_size), 1e-4, dtype=np.float64)
    probs[0, a_id], probs[0, b_id] = 0.44, 0.46  # Slight greedy confusion toward 'b'
    probs[1, ctok.blank_id] = 0.85
    probs[2, a_id], probs[2, b_id] = 0.35, 0.55
    probs /= probs.sum(axis=-1, keepdims=True)
    lp = np.log(probs)

    greedy_text = ctok.decode(ctc_greedy_decode(lp, blank_id=ctok.blank_id))
    lm = BigramCharLM(["ab ab ab ab"] * 8, tokenizer=ctok)
    beam_hyps = ctc_prefix_beam_search(lp, beam_width=5, blank_id=ctok.blank_id, lm_scorer=lm, lm_weight=1.0)
    beam_text = ctok.decode(list(beam_hyps[0].tokens))

    whisper_tiny = TinyWhisperTransformer(n_mels=80, d_model=64, n_heads=4, num_layers=2, vocab_size=64)
    before_stats = count_trainable_parameters(whisper_tiny)
    injected = inject_lora(whisper_tiny, target_names=("q_proj", "v_proj"), rank=4, alpha=8.0)
    after_stats = count_trainable_parameters(whisper_tiny)

    table = Table(title="Chapter 7 — Tokenizers, Prefix Beam Search & LoRA")
    table.add_column("Stage", style="cyan")
    table.add_column("Result", style="white")
    table.add_row("From-scratch BPE pieces ('speech search')", str(bpe_pieces))
    table.add_row("Greedy CTC on ambiguous emissions", f"'{greedy_text}' (picked wrong frame path)")
    table.add_row("CTC Prefix Beam + LM rescue", f"'{beam_text}' (score={beam_hyps[0].score:.3f})")
    table.add_row("LoRA adapted projections", f"{injected} Linear layers frozen+adapted")
    table.add_row("Trainable params (Full vs LoRA)", f"{before_stats['trainable']} -> {after_stats['trainable']} ({after_stats['trainable_pct']}%)")
    console.print(table)


if __name__ == "__main__":
    app()
