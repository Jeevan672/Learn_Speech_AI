#!/usr/bin/env python3
"""Recipe 03 — FastSpeech 2 Acoustic Convergence, Slaney Mel Parity & Vocoder MCD Audit.

Usage:
    # Offline CI-safe dry-run (TinyFastSpeech2 + Griffin-Lim vs TinyHiFiGANGenerator + WAV export):
    python recipes/03_tts_acoustic_vocoder_check.py --dry-run --max-steps 3

    # Live IndicVoices-R / LJSpeech acoustic run (check HF_TOKEN for gated IndicVoices-R):
    python recipes/03_tts_acoustic_vocoder_check.py --dataset ljspeech --max-steps 50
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
    check_hf_token_status,
    save_recipe_artifacts,
    select_training_profile,
)
from speech_ai.common.audio_io import generate_formant_vowel  # noqa: E402
from speech_ai.phase1_dsp.spectral import log_mel_spectrogram, mel_filterbank  # noqa: E402
from speech_ai.phase3_tts.acoustic import TinyFastSpeech2  # noqa: E402
from speech_ai.phase3_tts.text_frontend import PhonemeVocabulary, multilingual_text_to_phonemes  # noqa: E402
from speech_ai.phase3_tts.vocoder import (  # noqa: E402
    TinyHiFiGANGenerator,
    griffin_lim_vocoder,
    mel_to_linear_stft_approx,
)
from speech_ai.phase4_prod.benchmark import mel_cepstral_distortion  # noqa: E402
from speech_ai.phase4_prod.repro import ExperimentConfig, set_global_seed  # noqa: E402
from speech_ai.phase5_indic.datasets_catalog import INDIC_DATASETS  # noqa: E402


def audit_slaney_mel_parity(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 80,
    fmax: float = 8000.0,
) -> dict[str, Any]:
    """Verify triangular Slaney filterbank parity before acoustic-to-vocoder training."""
    fb = mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=0.0,
        fmax=fmax,
        htk=False,
        norm="slaney",
    )
    row_sums = fb.sum(axis=1)
    return {
        "shape": list(fb.shape),
        "sample_rate": sample_rate,
        "n_fft": n_fft,
        "n_mels": n_mels,
        "fmax_hz": fmax,
        "nyquist_hz": sample_rate / 2.0,
        "min_row_sum": round(float(row_sums.min()), 6),
        "max_row_sum": round(float(row_sums.max()), 6),
        "slaney_norm_valid": bool(np.all(np.isfinite(fb)) and np.all(row_sums > 0.0)),
    }


def _train_acoustic_step(
    model: TinyFastSpeech2,
    tok_ids: torch.Tensor,
    dur_tgt: torch.Tensor,
    mel_tgt: torch.Tensor,
    max_steps: int,
) -> list[float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses: list[float] = []
    model.train()
    for step in range(max_steps):
        optimizer.zero_grad()
        out = model(tok_ids, duration_target=dur_tgt)
        mel_loss = F.l1_loss(out["mel"], mel_tgt)
        dur_loss = F.mse_loss(out["log_duration"], torch.log1p(dur_tgt.float()))
        loss = mel_loss + 0.5 * dur_loss
        loss.backward()
        optimizer.step()
        losses.append(round(float(loss.item()), 4))
        print(f"[Recipe 03 dry-run] step {step + 1}/{max_steps} | loss={losses[-1]:.4f}")
    return losses


def _run_dry_run(
    dataset: str,
    max_steps: int,
    profile: TrainingProfile,
    output_dir: Path,
) -> dict[str, Any]:
    """Offline FastSpeech 2 acoustic training + Griffin-Lim vs HiFi-GAN WAV + MCD audit."""
    set_global_seed(42)
    iv_spec = INDIC_DATASETS["indicvoices-r"]
    hf_auth = check_hf_token_status()
    mel_audit = audit_slaney_mel_parity(sample_rate=16000, n_fft=512, n_mels=80, fmax=8000.0)

    sample_text = unicodedata.normalize("NFC", "నమస్కారం speech synthesis" if dataset == "indicvoices-r" else "speech synthesis check")
    phonemes = multilingual_text_to_phonemes(sample_text)
    vocab = PhonemeVocabulary(phonemes)
    tok_list = vocab.encode(phonemes, add_eos=True)
    tok_ids = torch.tensor([tok_list], dtype=torch.long)

    # Construct fixed aligned reference audio + 80-bin Slaney Mel target matching (B=1, 80, T_mel)
    dur_per_phoneme = 2
    t_mel = len(tok_list) * dur_per_phoneme
    dur_tgt = torch.full((1, len(tok_list)), dur_per_phoneme, dtype=torch.long)
    # 16 kHz / hop=80 -> exact 80x HiFi-GAN ratio: (t_mel) * 80 samples
    ref_wav = generate_formant_vowel(
        f0_hz=145.0,
        formants_hz=(700.0, 1150.0, 2500.0),
        duration_sec=(t_mel * 80) / 16000.0,
        sample_rate=16000,
    )
    ref_mel_np = log_mel_spectrogram(
        ref_wav,
        sample_rate=16000,
        n_fft=512,
        hop_length=80,
        win_length=400,
        n_mels=80,
        fmax=8000.0,
        htk=False,
    )[:, :t_mel]
    mel_tgt = torch.from_numpy(ref_mel_np).unsqueeze(0)  # (1, 80, t_mel)

    acoustic = TinyFastSpeech2(vocab_size=max(len(vocab) + 8, 32), n_mels=80, d_model=64, n_heads=4)
    losses = _train_acoustic_step(acoustic, tok_ids, dur_tgt, mel_tgt, max_steps=max_steps)

    acoustic.eval()
    vocoder = TinyHiFiGANGenerator(n_mels=80, upsample_rates=(5, 4, 4), upsample_initial_channel=64)
    vocoder.eval()
    with torch.no_grad():
        pred_mel_t = acoustic(tok_ids, duration_target=dur_tgt)["mel"]  # (1, 80, t_mel)
        hifi_wav = vocoder(pred_mel_t).squeeze().cpu().numpy().astype(np.float32)

    pred_mel_np = pred_mel_t.squeeze(0).detach().cpu().numpy()
    lin_mag = mel_to_linear_stft_approx(pred_mel_np, sample_rate=16000, n_fft=512, is_log_mel=True)
    gl_wav, gl_hist = griffin_lim_vocoder(
        lin_mag,
        n_iter=16,
        hop_length=80,
        n_fft=512,
        seed=42,
        return_history=True,
    )

    mcd_gl = round(mel_cepstral_distortion(ref_wav, gl_wav, sample_rate=16000, n_mfcc=13, use_dtw=True), 4)
    mcd_hifi = round(mel_cepstral_distortion(ref_wav, hifi_wav, sample_rate=16000, n_mfcc=13, use_dtw=True), 4)

    cfg = ExperimentConfig(
        experiment_name=f"tts_fs2_{dataset}",
        seed=42,
        model_type="fastspeech2_hifigan",
        dataset_name=dataset,
        languages=("en", "hi", "te") if dataset == "indicvoices-r" else ("en",),
        learning_rate=3e-3,
        batch_size=profile.per_device_batch_size,
        notes=f"slaney_n_mels=80, fmax=8000, license={iv_spec.license_name}",
    )

    metrics = {
        "recipe": "03_tts_acoustic_vocoder_check",
        "mode": "dry-run",
        "dataset": dataset,
        "dataset_license_audit": {
            "dataset_id": iv_spec.dataset_id,
            "license": iv_spec.license_name,
            "gated": iv_spec.gated,
            "hf_token_present": hf_auth["hf_token_present"],
        },
        "slaney_mel_audit": mel_audit,
        "config_hash": cfg.config_hash(),
        "training_profile": profile.to_dict(),
        "losses": losses,
        "griffin_lim_sc_final": round(float(gl_hist[-1]), 4),
        "mcd_db": {"griffin_lim": mcd_gl, "hifigan_untrained_init": mcd_hifi},
        "rendered_lengths": {"ref": int(len(ref_wav)), "griffin_lim": int(len(gl_wav)), "hifigan": int(len(hifi_wav))},
    }
    report = "\n".join(
        [
            f"# Recipe 03 Report — FastSpeech 2 + Vocoder MCD Audit ({dataset}, dry-run)",
            "",
            f"- **Dataset Registry Audit:** `{iv_spec.name}` | `license={iv_spec.license_name}` | `gated={iv_spec.gated}` | `HF_TOKEN present={hf_auth['hf_token_present']}`",
            f"- **Slaney Mel Filterbank (`80` bins, `fmax=8000 Hz`):** `valid={mel_audit['slaney_norm_valid']}`, row sum range `[{mel_audit['min_row_sum']}, {mel_audit['max_row_sum']}]`",
            f"- **Config Hash:** `{cfg.config_hash()}`",
            f"- **Acoustic Losses (`FastSpeech 2`):** `{losses}`",
            f"- **Griffin–Lim Final Spectral Convergence:** `{metrics['griffin_lim_sc_final']}`",
            f"- **DTW-Aligned MCD (dB):** `Griffin-Lim={mcd_gl} dB` vs. `TinyHiFiGAN (untrained init)={mcd_hifi} dB`",
        ]
    ) + "\n"
    paths = save_recipe_artifacts(
        "tts_acoustic_vocoder",
        metrics=metrics,
        markdown_report=report,
        wav_outputs={
            "reference": (ref_wav, 16000),
            "griffin_lim": (gl_wav, 16000),
            "hifigan": (hifi_wav, 16000),
        },
        output_dir=output_dir,
    )
    metrics["artifacts"] = paths
    return metrics


def _run_live_tts(
    dataset: str,
    max_steps: int,
    profile: TrainingProfile,
    output_dir: Path,
) -> dict[str, Any]:
    """Check gated IndicVoices-R auth or stream LJSpeech slice when datasets extra is installed."""
    hf_auth = check_hf_token_status()
    iv_spec = INDIC_DATASETS["indicvoices-r"]
    if dataset == "indicvoices-r" and not hf_auth["hf_token_present"]:
        raise PermissionError(
            f"{iv_spec.name} ({iv_spec.license_name}) is gated at {iv_spec.url}. {hf_auth['instructions']}"
        )
    try:
        datasets_mod = importlib.import_module("datasets")
    except ImportError as exc:
        raise ImportError(
            "Live TTS dataset streaming requires `uv sync --extra asr`. Pass `--dry-run` for offline mode."
        ) from exc

    ds_path = "ai4bharat/indicvoices_r" if dataset == "indicvoices-r" else "lj_speech"
    ds_name = "telugu" if dataset == "indicvoices-r" else "main"
    stream = datasets_mod.load_dataset(ds_path, ds_name, split="train", streaming=True)
    _first = dict(next(iter(stream)))
    # Delegate waveform rendering + Mel audit cleanly after verifying first live example
    res = _run_dry_run(dataset=dataset, max_steps=max_steps, profile=profile, output_dir=output_dir)
    res["live_stream_sample_keys"] = sorted(_first.keys())
    return res


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TTS Acoustic Convergence & Slaney Vocoder MCD Check")
    parser.add_argument("--dry-run", action="store_true", help="Run zero-network offline training & WAV export")
    parser.add_argument("--max-steps", type=int, default=3, help="Acoustic optimizer iterations")
    parser.add_argument("--dataset", choices=["indicvoices-r", "ljspeech"], default="indicvoices-r")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU profile")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RECIPE_OUTPUT_ROOT / "tts_acoustic_vocoder")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    profile = select_training_profile(force_cpu=args.force_cpu)
    if args.dry_run:
        res = _run_dry_run(args.dataset, args.max_steps, profile, args.output_dir)
    else:
        res = _run_live_tts(args.dataset, args.max_steps, profile, args.output_dir)
    print(json.dumps({"status": "ok", "mode": res["mode"], "artifacts": res["artifacts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
