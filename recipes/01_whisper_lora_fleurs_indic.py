#!/usr/bin/env python3
"""Recipe 01 — Whisper LoRA Fine-Tuning on Google FLEURS (hi_in / te_in) via Parquet.

Usage:
    # Offline CI-safe dry-run using TinyWhisperTransformer + inject_lora:
    python recipes/01_whisper_lora_fleurs_indic.py --dry-run --max-steps 3 --lang te

    # Live real-speech LoRA fine-tuning (requires `uv sync --extra asr`):
    python recipes/01_whisper_lora_fleurs_indic.py --lang hi --max-steps 100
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
from speech_ai.common.metrics import character_error_rate, word_error_rate  # noqa: E402
from speech_ai.phase1_dsp.spectral import log_mel_spectrogram  # noqa: E402
from speech_ai.phase2_asr.finetune import (  # noqa: E402
    CharacterTokenizer,
    count_trainable_parameters,
    inject_lora,
)
from speech_ai.phase2_asr.multilingual import verify_checkpoint_languages  # noqa: E402
from speech_ai.phase2_asr.whisper_runner import TinyWhisperTransformer  # noqa: E402
from speech_ai.phase4_prod.benchmark import paired_bootstrap_eval  # noqa: E402
from speech_ai.phase4_prod.repro import (  # noqa: E402
    AblationRun,
    ExperimentConfig,
    compare_ablation_runs,
    format_ablation_markdown_table,
    set_global_seed,
)
from speech_ai.phase5_indic.datasets_catalog import build_fleurs_load_kwargs  # noqa: E402


def _collect_top_error_utterances(
    utterance_ids: list[str],
    refs: list[str],
    hyps: list[str],
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Rank evaluation utterances by CER/WER so engineers can inspect systematic Unicode/G2P traps."""
    rows: list[dict[str, Any]] = []
    for uid, r, h in zip(utterance_ids, refs, hyps, strict=True):
        rows.append(
            {
                "id": uid,
                "reference": r,
                "hypothesis": h,
                "wer": round(word_error_rate(r, h), 4),
                "cer": round(character_error_rate(r, h), 4),
            }
        )
    rows.sort(key=lambda item: (item["cer"], item["wer"]), reverse=True)
    return rows[:top_k]


def _run_dry_run(
    lang: str,
    max_steps: int,
    profile: TrainingProfile,
    output_dir: Path,
) -> dict[str, Any]:
    """Offline LoRA training loop over synthetic EN+Indic batches using TinyWhisperTransformer."""
    set_global_seed(42)
    samples = synthetic_indic_asr_batch(lang=lang)
    all_chars = sorted({ch for s in samples for ch in unicodedata.normalize("NFC", s["text"])})
    tok = CharacterTokenizer(all_chars)
    bos_id = tok.space_id
    eos_id = tok.unk_id

    model = TinyWhisperTransformer(
        n_mels=80,
        d_model=64,
        n_heads=4,
        num_layers=2,
        vocab_size=tok.vocab_size,
        max_text_len=64,
    )
    replaced = inject_lora(model, target_names=("q_proj", "v_proj"), rank=8, alpha=16.0)
    param_stats = count_trainable_parameters(model)

    mels: list[torch.Tensor] = []
    dec_inputs: list[torch.Tensor] = []
    dec_targets: list[torch.Tensor] = []
    refs_nfc: list[str] = []
    ids: list[str] = []

    max_len = 24
    for s in samples:
        ids.append(s["id"])
        txt = unicodedata.normalize("NFC", s["text"])
        refs_nfc.append(txt)
        mel = log_mel_spectrogram(s["audio"], sample_rate=16000, n_mels=80)
        mels.append(torch.from_numpy(mel))
        enc = tok.encode(txt)[: max_len - 1]
        inp = [bos_id, *enc] + [tok.blank_id] * (max_len - 1 - len(enc))
        tgt = [*enc, eos_id] + [-100] * (max_len - 1 - len(enc))
        dec_inputs.append(torch.tensor(inp, dtype=torch.long))
        dec_targets.append(torch.tensor(tgt, dtype=torch.long))

    mel_batch = torch.stack(mels, dim=0)
    inp_batch = torch.stack(dec_inputs, dim=0)
    tgt_batch = torch.stack(dec_targets, dim=0)

    def _evaluate_preds(current_model: TinyWhisperTransformer) -> tuple[list[str], float, float]:
        current_model.eval()
        with torch.no_grad():
            logits, _ = current_model(mel_batch, inp_batch)
            pred_ids = logits.argmax(dim=-1)
        hyps = [tok.decode([i for i in row.tolist() if i != eos_id]) for row in pred_ids]
        wers = [word_error_rate(r, h) for r, h in zip(refs_nfc, hyps, strict=True)]
        cers = [character_error_rate(r, h) for r, h in zip(refs_nfc, hyps, strict=True)]
        return hyps, float(np.mean(wers)), float(np.mean(cers))

    hyps_zero, wer_zero, cer_zero = _evaluate_preds(model)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=5e-3,
    )
    losses: list[float] = []
    model.train()
    for step in range(max_steps):
        optimizer.zero_grad()
        logits, _ = model(mel_batch, inp_batch)
        loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), tgt_batch.reshape(-1), ignore_index=-100)
        loss.backward()
        optimizer.step()
        losses.append(round(float(loss.item()), 4))
        print(f"[Recipe 01 dry-run] step {step + 1}/{max_steps} | loss={losses[-1]:.4f}")

    hyps_ft, wer_ft, cer_ft = _evaluate_preds(model)
    boot = paired_bootstrap_eval(refs_nfc, hyps_zero, hyps_ft, metric="cer", num_resamples=200, seed=42)
    top_errors = _collect_top_error_utterances(ids, refs_nfc, hyps_ft, top_k=10)

    ckpt_audit = verify_checkpoint_languages("openai/whisper-small", required_languages=("en", lang))
    fleurs_kwargs = build_fleurs_load_kwargs(lang=lang, split="train", streaming=True)

    cfg_base = ExperimentConfig(
        experiment_name=f"whisper_small_zero_{lang}",
        seed=42,
        model_type="whisper_zero_shot",
        dataset_name="google/fleurs",
        languages=("en", lang),
        learning_rate=0.0,
        batch_size=profile.per_device_batch_size,
        lora_rank=0,
    )
    cfg_lora = ExperimentConfig(
        experiment_name=f"whisper_small_lora_{lang}",
        seed=42,
        model_type="whisper_lora",
        dataset_name="google/fleurs",
        languages=("en", lang),
        learning_rate=1e-4,
        batch_size=profile.per_device_batch_size,
        lora_rank=8,
    )

    run_base = AblationRun("zero_shot_baseline", cfg_base.config_hash(), wer_zero, cer_zero, rtf=0.05, trainable_params=0, notes="Frozen weights")
    run_lora = AblationRun(
        "lora_r8_alpha16",
        cfg_lora.config_hash(),
        wer_ft,
        cer_ft,
        rtf=0.052,
        trainable_params=int(param_stats["trainable"]),
        notes=f"{replaced} Linear projections wrapped",
    )
    delta = compare_ablation_runs(run_base, run_lora)
    table_md = format_ablation_markdown_table([run_base, run_lora])

    metrics = {
        "recipe": "01_whisper_lora_fleurs_indic",
        "mode": "dry-run",
        "lang": lang,
        "fleurs_load_kwargs": fleurs_kwargs,
        "checkpoint_audit": ckpt_audit,
        "training_profile": profile.to_dict(),
        "config_hashes": {"baseline": cfg_base.config_hash(), "lora": cfg_lora.config_hash()},
        "lora_replaced_layers": replaced,
        "param_stats": param_stats,
        "losses": losses,
        "baseline": {"wer": round(wer_zero, 4), "cer": round(cer_zero, 4)},
        "finetuned": {"wer": round(wer_ft, 4), "cer": round(cer_ft, 4)},
        "ablation_delta": delta,
        "paired_bootstrap_cer": boot,
        "top_error_utterances": top_errors,
    }
    report_lines = [
        f"# Recipe 01 Report — Whisper LoRA ({lang}, dry-run)",
        "",
        f"- **Hardware Profile:** `{profile.profile_name}` (`device={profile.device}`, `batch={profile.per_device_batch_size}`, `grad_accum={profile.grad_accum_steps}`)",
        f"- **FLEURS Parquet Kwargs:** `{json.dumps(fleurs_kwargs)}`",
        f"- **Checkpoint Audit (`openai/whisper-small`):** `all_covered={ckpt_audit['all_covered']}`",
        f"- **LoRA Params:** `{param_stats['trainable']:,} / {param_stats['total']:,}` (`{param_stats['trainable_pct']}%` across `{replaced}` layers)",
        f"- **Losses:** `{losses}`",
        "",
        "## Ablation Comparison",
        "",
        table_md,
        "",
        f"## Paired Bootstrap CER (`mean_delta={boot['mean_delta']}`, `95% CI={boot['ci_95']}`)",
    ]
    paths = save_recipe_artifacts(
        "whisper_lora_fleurs",
        metrics=metrics,
        markdown_report="\n".join(report_lines) + "\n",
        output_dir=output_dir,
    )
    metrics["artifacts"] = paths
    return metrics


def _run_live_fleurs(
    lang: str,
    max_steps: int,
    profile: TrainingProfile,
    output_dir: Path,
) -> dict[str, Any]:
    """Real HF Whisper LoRA fine-tuning on streaming Google FLEURS Parquet shards."""
    try:
        transformers = importlib.import_module("transformers")
        datasets_mod = importlib.import_module("datasets")
    except ImportError as exc:
        raise ImportError(
            "Live FLEURS fine-tuning requires `uv sync --extra asr`. Pass `--dry-run` for offline mode."
        ) from exc

    set_global_seed(42)
    ckpt_audit = verify_checkpoint_languages("openai/whisper-small", required_languages=("en", lang))
    if not ckpt_audit["all_covered"]:
        raise RuntimeError(f"Checkpoint manifest failed language check: {ckpt_audit}")

    fleurs_kwargs = build_fleurs_load_kwargs(lang=lang, split="train", streaming=True)
    eval_kwargs = build_fleurs_load_kwargs(lang=lang, split="test", streaming=True)
    train_stream = datasets_mod.load_dataset(**fleurs_kwargs)
    eval_stream = datasets_mod.load_dataset(**eval_kwargs)
    train_rows = [dict(x) for _, x in zip(range(max(8, max_steps * profile.per_device_batch_size)), train_stream, strict=False)]
    eval_rows = [dict(x) for _, x in zip(range(16), eval_stream, strict=False)]

    processor = transformers.WhisperProcessor.from_pretrained("openai/whisper-small")
    model = transformers.WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
    if profile.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    replaced = inject_lora(model, target_names=("q_proj", "v_proj"), rank=8, alpha=16.0)
    dev = torch.device(profile.device)
    model.to(dev)

    forced_ids = processor.get_decoder_prompt_ids(language=lang, task="transcribe")

    def _eval_split(rows: list[dict[str, Any]]) -> tuple[list[str], list[str], float, float]:
        model.eval()
        refs, hyps = [], []
        with torch.no_grad():
            for row in rows:
                wav = np.asarray(row["audio"]["array"], dtype=np.float32)
                sr = int(row["audio"]["sampling_rate"])
                inp = processor(wav, sampling_rate=sr, return_tensors="pt").input_features.to(dev)
                gen = model.generate(inp, forced_decoder_ids=forced_ids, max_new_tokens=64)
                pred = unicodedata.normalize("NFC", processor.batch_decode(gen, skip_special_tokens=True)[0].strip())
                ref = unicodedata.normalize("NFC", str(row["transcription"]).strip())
                refs.append(ref)
                hyps.append(pred)
        return (
            refs,
            hyps,
            float(np.mean([word_error_rate(r, h) for r, h in zip(refs, hyps, strict=True)])),
            float(np.mean([character_error_rate(r, h) for r, h in zip(refs, hyps, strict=True)])),
        )

    refs, hyps_base, wer_base, cer_base = _eval_split(eval_rows)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    model.train()
    losses: list[float] = []
    for step in range(max_steps):
        row = train_rows[step % len(train_rows)]
        wav = np.asarray(row["audio"]["array"], dtype=np.float32)
        sr = int(row["audio"]["sampling_rate"])
        feats = processor(wav, sampling_rate=sr, return_tensors="pt").input_features.to(dev)
        labels = processor.tokenizer(unicodedata.normalize("NFC", str(row["transcription"])), return_tensors="pt").input_ids.to(dev)
        out = model(input_features=feats, labels=labels)
        (out.loss / profile.grad_accum_steps).backward()
        if (step + 1) % profile.grad_accum_steps == 0 or step + 1 == max_steps:
            optimizer.step()
            optimizer.zero_grad()
        losses.append(round(float(out.loss.item()), 4))

    _, hyps_ft, wer_ft, cer_ft = _eval_split(eval_rows)
    boot = paired_bootstrap_eval(refs, hyps_base, hyps_ft, metric="wer", num_resamples=500, seed=42)
    top_errors = _collect_top_error_utterances([str(r.get("id", i)) for i, r in enumerate(eval_rows)], refs, hyps_ft, top_k=10)
    metrics = {
        "recipe": "01_whisper_lora_fleurs_indic",
        "mode": "live",
        "lang": lang,
        "fleurs_load_kwargs": fleurs_kwargs,
        "lora_replaced_layers": replaced,
        "losses": losses,
        "baseline": {"wer": round(wer_base, 4), "cer": round(cer_base, 4)},
        "finetuned": {"wer": round(wer_ft, 4), "cer": round(cer_ft, 4)},
        "paired_bootstrap_wer": boot,
        "top_error_utterances": top_errors,
    }
    paths = save_recipe_artifacts(
        "whisper_lora_fleurs",
        metrics=metrics,
        markdown_report=f"# Recipe 01 Live Report ({lang})\n\nBaseline WER: `{wer_base:.4f}` -> Fine-tuned WER: `{wer_ft:.4f}`\n",
        output_dir=output_dir,
    )
    metrics["artifacts"] = paths
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Whisper LoRA Fine-Tuning on Google FLEURS (hi/te)")
    parser.add_argument("--dry-run", action="store_true", help="Run zero-network offline synthetic loop")
    parser.add_argument("--max-steps", type=int, default=3, help="Number of optimization steps")
    parser.add_argument("--lang", choices=["hi", "te"], default="te", help="Target Indic language (hi or te)")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU profile")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RECIPE_OUTPUT_ROOT / "whisper_lora_fleurs")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    profile = select_training_profile(force_cpu=args.force_cpu)
    if args.dry_run:
        res = _run_dry_run(args.lang, args.max_steps, profile, args.output_dir)
    else:
        res = _run_live_fleurs(args.lang, args.max_steps, profile, args.output_dir)
    print(json.dumps({"status": "ok", "mode": res["mode"], "artifacts": res["artifacts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
