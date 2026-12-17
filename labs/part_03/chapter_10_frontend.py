#!/usr/bin/env python3
"""Chapter 10 Lab — English Normalization, ARPAbet G2P, Hindi Schwa Deletion & Telugu Akṣara Phonology.

Run offline demo:
    uv run python labs/part_03/chapter_10_frontend.py --demo
"""

from __future__ import annotations

from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase3_tts.text_frontend import (
    PhonemeVocabulary,
    english_text_to_phonemes,
    hindi_word_to_phonemes,
    multilingual_text_to_phonemes,
    normalize_english_text,
    telugu_word_to_phonemes,
)

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run EN/HI/TE text normalization & G2P comparison")] = True,
) -> None:
    """Demonstrate multilingual TTS text normalization, Hindi schwa deletion, and Telugu G2P."""
    if not demo:
        raise typer.Exit()

    raw_en = "Dr. Rao paid $25 at 98.5% in 16 kHz."
    norm_en = normalize_english_text(raw_en)
    en_phones = english_text_to_phonemes("Speech AI synthesis")

    tbl = Table(title="Chapter 10 — Multilingual Pure-Python TTS Frontend")
    tbl.add_column("Language / Stage", style="cyan")
    tbl.add_column("Input", style="white")
    tbl.add_column("Phoneme / Output Sequence", style="green")

    tbl.add_row("EN Normalization", raw_en, norm_en)
    tbl.add_row("EN ARPAbet G2P", "Speech AI synthesis", " ".join(en_phones))
    tbl.add_row("HI Schwa Kept (final del)", "कमल (kamal)", " ".join(hindi_word_to_phonemes("कमल")))
    tbl.add_row("HI Schwa Deleted (medial)", "कमला (kamlaa)", " ".join(hindi_word_to_phonemes("कमला")))
    tbl.add_row("HI Raw Literal (no rules)", "कमला (un-deleted)", " ".join(hindi_word_to_phonemes("कमला", apply_schwa_deletion=False)))
    tbl.add_row("TE Short Vowel Kept", "పలు (palu, many)", " ".join(telugu_word_to_phonemes("పలు")))
    tbl.add_row("TE Long Vowel Quantity", "పాలు (paalu, milk)", " ".join(telugu_word_to_phonemes("పాలు")))
    tbl.add_row("TE Virama Geminate", "అక్క (akka)", " ".join(telugu_word_to_phonemes("అక్క")))

    mixed = "meeting అయింది नमस्ते"
    mixed_p = multilingual_text_to_phonemes(mixed)
    vocab = PhonemeVocabulary()
    ids = vocab.encode(mixed_p, add_eos=True)
    tbl.add_row("Mixed te-hi-en Dispatch", mixed, f"{len(mixed_p)} tokens -> IDs {ids[:8]}...")
    console.print(tbl)


if __name__ == "__main__":
    app()
