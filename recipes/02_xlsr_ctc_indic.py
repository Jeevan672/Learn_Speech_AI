#!/usr/bin/env python3
"""Recipe 02 — XLS-R CTC Fine-Tuning (Frozen CNN + Indic-Safe SpecAugment + Beam LM).

Usage:
    # Offline CI-safe dry-run using TinySSLEncoder + frozen 7-layer CNN + CTC:
    python recipes/02_xlsr_ctc_indic.py --dry-run --max-steps 3 --lang te

    # Live real-speech XLS-R fine-tuning (requires `uv sync --extra asr`):
    python recipes/02_xlsr_ctc_indic.py --lang hi --max-steps 100
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recipes._common import (  # noqa: E402
    DEFAULT_RECIPE_OUTPUT_ROOT,
    TrainingProfile,
    save_recipe_artifacts,
    select_training_profile,
    synthetic_indic_asr_batch,
)
from speech_ai.common.device import run_with_cpu_fallback  # noqa: E402
from speech_ai.common.metrics import character_error_rate, word_error_rate  # noqa: E402
from speech_ai.phase1_dsp.pipeline import spec_augment  # noqa: E402
from speech_ai.phase2_asr.ctc import ctc_greedy_decode  # noqa: E402
from speech_ai.phase2_asr.finetune import (  # noqa: E402
    BigramCharLM,
    CharacterTokenizer,
    count_trainable_parameters,
    ctc_prefix_beam_search,
)
from speech_ai.phase2_asr.multilingual import verify_checkpoint_languages  # noqa: E402
from speech_ai.phase2_asr.ssl_features import TinySSLEncoder, compute_mask_indices  # noqa: E402
from speech_ai.phase4_prod.repro import ExperimentConfig, set_global_seed  # noqa: E402
from speech_ai.phase5_indic.datasets_catalog import build_fleurs_load_kwargs  # noqa: E402

INDIC_SAFE_MAX_TIME_MASK = 8  # <= 10 frames preserves short/long Telugu & Hindi vowels and geminates


def _ctc_loss_step(
    logits: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank_id: int = 0,
) -> torch.Tensor:
    """Compute CTC loss with MPS->CPU fallback helper."""
    log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)  # (T, B, V)
    return run_with_cpu_fallback(
        F.ctc_loss,
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank=blank_id,
        zero_infinity=True,
    )


def _run_dry_run(
    lang: str,
    max_steps: int,
    max_time_mask: int,
    profile: TrainingProfile,
    output_dir: Path,
) -> dict[str, Any]:
    """Offline XLS-R CTC convergence loop over synthetic speech using TinySSLEncoder."""
    if max_time_mask > 10:
        raise ValueError(f"Indic-safe SpecAugment requires max_time_mask <= 10 frames, got {max_time_mask}")

    set_global_seed(42)
    samples = synthetic_indic_asr_batch(lang=lang)
    refs_nfc = [unicodedata.normalize("NFC", s["text"]) for s in samples]
    vocab_chars = sorted({ch for txt in refs_nfc for ch in txt if ch != " "})
    tokenizer = CharacterTokenizer(vocab_chars)
    lm = BigramCharLM(refs_nfc, tokenizer=tokenizer, smoothing=0.25)

    ssl = TinySSLEncoder(hidden_dim=64, n_heads=4, num_layers=2, num_units=32)
    # Freeze 7-layer CNN feature encoder as standard in Wav2Vec 2.0 / XLS-R fine-tuning
    for p in ssl.feature_encoder.parameters():
        p.requires_grad_(False)
    ctc_head = nn.Linear(64, tokenizer.vocab_size)
    full_module = nn.ModuleDict({"ssl": ssl, "ctc_head": ctc_head})
    param_stats = count_trainable_parameters(full_module)

    wavs = torch.stack([torch.from_numpy(s["audio"]) for s in samples], dim=0)  # (B, 16000)
    encoded_targets = [tokenizer.encode(txt) for txt in refs_nfc]
    max_u = max(len(t) for t in encoded_targets)
    tgt_pad = torch.zeros((len(samples), max_u), dtype=torch.long)
    tgt_lens = torch.tensor([len(t) for t in encoded_targets], dtype=torch.long)
    for i, t in enumerate(encoded_targets):
        tgt_pad[i, : len(t)] = torch.tensor(t, dtype=torch.long)

    # Audit Indic-safe SpecAugment on a sample feature array (n_channels, T_frames)
    with torch.no_grad():
        sample_cnn = ssl.feature_encoder(wavs[:1]).squeeze(0).T.numpy()
    aug_sample = spec_augment(
        sample_cnn,
        freq_mask_param=6,
        time_mask_param=max_time_mask,
        num_freq_masks=1,
        num_time_masks=2,
        rng=np.random.default_rng(42),
    )

    optimizer = torch.optim.AdamW([p for p in full_module.parameters() if p.requires_grad], lr=5e-3)
    losses: list[float] = []
    full_module.train()
    for step in range(max_steps):
        optimizer.zero_grad()
        with torch.no_grad():
            cnn_seq = ssl.feature_encoder(wavs)
        t_frames = cnn_seq.shape[1]
        # Mask <= max_time_mask frames safely along time axis
        mask_idx = compute_mask_indices(
            batch_size=wavs.shape[0],
            seq_len=t_frames,
            mask_prob=min(0.15, max_time_mask / max(float(t_frames), 1.0)),
            mask_length=min(4, max_time_mask),
            rng=np.random.default_rng(42 + step),
        )
        out = ssl(wavs, mask_indices=mask_idx)
        logits = ctc_head(out["last_hidden_state"])  # (B, T, V)
        inp_lens = torch.full((wavs.shape[0],), t_frames, dtype=torch.long)
        loss = _ctc_loss_step(logits, tgt_pad, inp_lens, tgt_lens, blank_id=tokenizer.blank_id)
        loss.backward()
        optimizer.step()
        losses.append(round(float(loss.item()), 4))
        print(f"[Recipe 02 dry-run] step {step + 1}/{max_steps} | ctc_loss={losses[-1]:.4f}")

    full_module.eval()
    greedy_hyps: list[str] = []
    beam_hyps: list[str] = []
    with torch.no_grad():
        logits_eval = ctc_head(ssl(wavs)["last_hidden_state"])
        log_probs_eval = F.log_softmax(logits_eval, dim=-1)
        for i in range(wavs.shape[0]):
            g_ids = ctc_greedy_decode(log_probs_eval[i], blank_id=tokenizer.blank_id)
            greedy_hyps.append(tokenizer.decode(g_ids))
            beams = ctc_prefix_beam_search(
                log_probs_eval[i],
                beam_width=6,
                blank_id=tokenizer.blank_id,
                lm_scorer=lm,
                lm_weight=0.35,
                length_bonus=0.05,
            )
            beam_hyps.append(tokenizer.decode(list(beams[0].tokens)) if beams else "")

    greedy_wer = round(float(np.mean([word_error_rate(r, h) for r, h in zip(refs_nfc, greedy_hyps, strict=True)])), 4)
    greedy_cer = round(float(np.mean([character_error_rate(r, h) for r, h in zip(refs_nfc, greedy_hyps, strict=True)])), 4)
    beam_wer = round(float(np.mean([word_error_rate(r, h) for r, h in zip(refs_nfc, beam_hyps, strict=True)])), 4)
    beam_cer = round(float(np.mean([character_error_rate(r, h) for r, h in zip(refs_nfc, beam_hyps, strict=True)])), 4)

    ckpt_audit = verify_checkpoint_languages("facebook/wav2vec2-xls-r-300m", required_languages=("en", lang))
    cfg = ExperimentConfig(
        experiment_name=f"xlsr_300m_ctc_{lang}",
        seed=42,
        model_type="wav2vec2_xlsr_ctc",
        dataset_name="google/fleurs",
        languages=("en", lang),
        learning_rate=3e-4,
        batch_size=profile.per_device_batch_size,
        lora_rank=0,
        notes=f"frozen_cnn=True, specaugment_max_t={max_time_mask}",
    )

    metrics = {
        "recipe": "02_xlsr_ctc_indic",
        "mode": "dry-run",
        "lang": lang,
        "checkpoint": "facebook/wav2vec2-xls-r-300m",
        "checkpoint_audit": ckpt_audit,
        "fleurs_load_kwargs": build_fleurs_load_kwargs(lang=lang, split="train", streaming=True),
        "config_hash": cfg.config_hash(),
        "training_profile": profile.to_dict(),
        "cnn_frozen": not any(p.requires_grad for p in ssl.feature_encoder.parameters()),
        "param_stats": param_stats,
        "specaugment_max_time_mask": max_time_mask,
        "aug_sample_shape": list(aug_sample.shape),
        "losses": losses,
        "greedy_eval": {"wer": greedy_wer, "cer": greedy_cer},
        "beam_lm_eval": {"wer": beam_wer, "cer": beam_cer},
    }
    report = "\n".join(
        [
            f"# Recipe 02 Report — XLS-R CTC ({lang}, dry-run)",
            "",
            f"- **Config Hash:** `{cfg.config_hash()}`",
            f"- **CNN Feature Encoder Frozen:** `{metrics['cnn_frozen']}` (`max_time_mask={max_time_mask} <= 10`)",
            f"- **Trainable Params:** `{param_stats['trainable']:,} / {param_stats['total']:,}` (`{param_stats['trainable_pct']}%`)",
            f"- **CTC Losses:** `{losses}`",
            f"- **Greedy CTC:** `WER={greedy_wer}`, `CER={greedy_cer}`",
            f"- **Prefix Beam + BigramCharLM (`lm_weight=0.35`):** `WER={beam_wer}`, `CER={beam_cer}`",
        ]
    ) + "\n"
    paths = save_recipe_artifacts("xlsr_ctc_indic", metrics=metrics, markdown_report=report, output_dir=output_dir)
    metrics["artifacts"] = paths
    return metrics


def _run_live_xlsr(
    lang: str,
    max_steps: int,
    max_time_mask: int,
    profile: TrainingProfile,
    output_dir: Path,
) -> dict[str, Any]:
    """Real HF XLS-R 300M CTC fine-tuning with frozen CNN feature extractor on Google FLEURS."""
    if max_time_mask > 10:
        raise ValueError(f"Indic-safe SpecAugment requires max_time_mask <= 10 frames, got {max_time_mask}")
    try:
        transformers = importlib.import_module("transformers")
        datasets_mod = importlib.import_module("datasets")
    except ImportError as exc:
        raise ImportError(
            "Live XLS-R fine-tuning requires `uv sync --extra asr`. Pass `--dry-run` for offline mode."
        ) from exc

    set_global_seed(42)
    fleurs_kwargs = build_fleurs_load_kwargs(lang=lang, split="train", streaming=True)
    train_stream = datasets_mod.load_dataset(**fleurs_kwargs)
    rows = [dict(x) for _, x in zip(range(max(8, max_steps * profile.per_device_batch_size)), train_stream, strict=False)]

    texts = [unicodedata.normalize("NFC", str(r["transcription"]).strip()) for r in rows]
    tokenizer = CharacterTokenizer(sorted({c for txt in texts for c in txt if c != " "}))
    lm = BigramCharLM(texts, tokenizer=tokenizer)

    feat_ext = transformers.Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-xls-r-300m")
    model = transformers.Wav2Vec2ForCTC.from_pretrained(
        "facebook/wav2vec2-xls-r-300m",
        vocab_size=tokenizer.vocab_size,
        pad_token_id=tokenizer.blank_id,
        ctc_loss_reduction="mean",
        mask_time_length=max_time_mask,
    )
    model.freeze_feature_encoder()
    dev = torch.device(profile.device)
    model.to(dev)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    model.train()
    losses: list[float] = []
    for step in range(max_steps):
        row = rows[step % len(rows)]
        wav = np.asarray(row["audio"]["array"], dtype=np.float32)
        inputs = feat_ext(wav, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
        labels = torch.tensor([tokenizer.encode(texts[step % len(rows)])], dtype=torch.long, device=dev)
        logits = model(inputs).logits
        inp_lens = torch.tensor([logits.shape[1]], dtype=torch.long, device=dev)
        tgt_lens = torch.tensor([labels.shape[1]], dtype=torch.long, device=dev)
        loss = _ctc_loss_step(logits, labels, inp_lens, tgt_lens, blank_id=tokenizer.blank_id)
        (loss / profile.grad_accum_steps).backward()
        if (step + 1) % profile.grad_accum_steps == 0 or step + 1 == max_steps:
            optimizer.step()
            optimizer.zero_grad()
        losses.append(round(float(loss.item()), 4))

    model.eval()
    greedy_hyps, beam_hyps = [], []
    with torch.no_grad():
        for row in rows[:4]:
            wav = np.asarray(row["audio"]["array"], dtype=np.float32)
            inputs = feat_ext(wav, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
            lp = F.log_softmax(model(inputs).logits[0], dim=-1)
            greedy_hyps.append(tokenizer.decode(ctc_greedy_decode(lp, blank_id=tokenizer.blank_id)))
            beams = ctc_prefix_beam_search(lp, beam_width=6, blank_id=tokenizer.blank_id, lm_scorer=lm, lm_weight=0.35)
            beam_hyps.append(tokenizer.decode(list(beams[0].tokens)) if beams else "")

    eval_refs = texts[:4]
    metrics = {
        "recipe": "02_xlsr_ctc_indic",
        "mode": "live",
        "lang": lang,
        "losses": losses,
        "greedy_cer": round(float(np.mean([character_error_rate(r, h) for r, h in zip(eval_refs, greedy_hyps, strict=True)])), 4),
        "beam_lm_cer": round(float(np.mean([character_error_rate(r, h) for r, h in zip(eval_refs, beam_hyps, strict=True)])), 4),
    }
    paths = save_recipe_artifacts("xlsr_ctc_indic", metrics=metrics, markdown_report=f"# Recipe 02 Live ({lang})\n", output_dir=output_dir)
    metrics["artifacts"] = paths
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="XLS-R 300M CTC Fine-Tuning for Indic ASR")
    parser.add_argument("--dry-run", action="store_true", help="Run zero-network offline synthetic loop")
    parser.add_argument("--max-steps", type=int, default=3, help="Number of optimization steps")
    parser.add_argument("--lang", choices=["hi", "te"], default="te", help="Target Indic language (hi or te)")
    parser.add_argument("--max-time-mask", type=int, default=INDIC_SAFE_MAX_TIME_MASK, help="Max SpecAugment time mask frames (<= 10)")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU profile")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RECIPE_OUTPUT_ROOT / "xlsr_ctc_indic")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    profile = select_training_profile(force_cpu=args.force_cpu)
    if args.dry_run:
        res = _run_dry_run(args.lang, args.max_steps, args.max_time_mask, profile, args.output_dir)
    else:
        res = _run_live_xlsr(args.lang, args.max_steps, args.max_time_mask, profile, args.output_dir)
    print(json.dumps({"status": "ok", "mode": res["mode"], "artifacts": res["artifacts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
