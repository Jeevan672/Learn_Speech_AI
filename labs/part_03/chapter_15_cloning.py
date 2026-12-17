#!/usr/bin/env python3
"""Chapter 15 Lab — Speaker Embeddings, Global Style Tokens (GST), Zero-Shot EN/HI/TE Cloning & Consent.

Run offline demo:
    uv run python labs/part_03/chapter_15_cloning.py --demo
"""

from __future__ import annotations

from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table

from speech_ai.phase2_asr.multilingual import verify_checkpoint_languages
from speech_ai.phase3_tts.multispeaker import (
    GlobalStyleTokens,
    SpeakerConditionedDecoder,
    SpeakerEncoder,
    cosine_speaker_similarity,
    verify_voice_cloning_consent,
)
from speech_ai.phase3_tts.text_frontend import PhonemeVocabulary, multilingual_text_to_phonemes

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    demo: Annotated[bool, typer.Option("--demo", help="Run cross-lingual zero-shot cloning & safety audit")] = True,
) -> None:
    """Demonstrate consent-gated EN->TE/HI cloning, L2 speaker similarity, and GST style control."""
    if not demo:
        raise typer.Exit()

    torch.manual_seed(15)
    safety = verify_voice_cloning_consent(
        speaker_id="spk_en_demo_01",
        consent_verified=True,
        watermark_enabled=True,
        source_language="en",
        target_language="te",
    )

    vocab = PhonemeVocabulary()
    te_tokens = torch.tensor([vocab.encode(multilingual_text_to_phonemes("నమస్కారం"))], dtype=torch.long)
    hi_tokens = torch.tensor([vocab.encode(multilingual_text_to_phonemes("नमस्ते"))], dtype=torch.long)

    spk_enc = SpeakerEncoder(n_mels=80, channels=64, spk_dim=64).eval()
    gst = GlobalStyleTokens(n_mels=80, d_style=64, n_tokens=8, n_heads=4).eval()
    dec = SpeakerConditionedDecoder(vocab_size=max(len(vocab), 64), d_model=64, n_mels=80).eval()

    prompt_a = torch.randn(1, 80, 24)
    prompt_b = torch.randn(1, 80, 24) * 2.0 + 1.5
    with torch.no_grad():
        emb_a = spk_enc(prompt_a)
        emb_b = spk_enc(prompt_b)
        sim_self = float(cosine_speaker_similarity(emb_a, emb_a))
        sim_cross = float(cosine_speaker_similarity(emb_a, emb_b))
        style_emb, gst_w = gst(prompt_a)
        mel_te = dec(te_tokens, emb_a, style_emb)
        mel_hi = dec(hi_tokens, emb_a, style_emb)

    qwen_tts_audit = verify_checkpoint_languages("Qwen/Qwen3-TTS-example", ("en", "hi", "te"))

    tbl = Table(title="Chapter 15 — Zero-Shot Multi-Speaker & Cross-Lingual Cloning (EN/HI/TE)")
    tbl.add_column("Check / Synthesis Step", style="cyan")
    tbl.add_column("Result", style="white")
    tbl.add_row("Consent & Watermark Gate", f"speaker={safety.speaker_id} | consent={safety.consent_verified} | watermark={safety.watermark_enabled}")
    tbl.add_row("Qwen3-TTS Checkpoint Audit", f"covered={qwen_tts_audit['covered']} | missing={qwen_tts_audit['missing']} (use Indic-TTS/IndicF5)")
    tbl.add_row("Speaker Embedding Cosine Sim", f"self={sim_self:.4f} | diff_speaker={sim_cross:.4f} (norm={float(emb_a.norm()):.4f})")
    tbl.add_row("GST Attention Style Weights", f"sum={float(gst_w.sum()):.4f} over {gst_w.shape[-1]} basis tokens")
    tbl.add_row("Cross-Lingual Clone (EN -> TE / HI)", f"TE mel={tuple(mel_te.shape)} | HI mel={tuple(mel_hi.shape)}")
    console.print(tbl)


if __name__ == "__main__":
    app()
