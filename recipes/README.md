# Real-Speech Training & Evaluation Recipes (`recipes/`)

End-to-end runnable fine-tuning and acoustic benchmarking recipes bridging the textbook's `Tiny*` educational implementations (`src/speech_ai/`) with production Hugging Face checkpoints and datasets (`google/fleurs`, `ai4bharat/indicvoices_r`, `ljspeech`).

- [`recipes/_common.py`](_common.py) — Hardware-aware RTX 4060 (8 GB) / Apple M4 (24 GB) / CPU training profiles & artifact writer
- [`recipes/01_whisper_lora_fleurs_indic.py`](01_whisper_lora_fleurs_indic.py) — Whisper LoRA (`rank=8`, `alpha=16`) on Google FLEURS (`hi_in` / `te_in`, `refs/convert/parquet`)
- [`recipes/02_xlsr_ctc_indic.py`](02_xlsr_ctc_indic.py) — XLS-R 300M CTC with frozen 7-layer CNN, Indic-safe SpecAugment (`max_time_mask <= 10`), & Bigram LM beam search
- [`recipes/03_tts_acoustic_vocoder_check.py`](03_tts_acoustic_vocoder_check.py) — FastSpeech 2 acoustic convergence, Slaney Mel parity, & side-by-side Griffin–Lim / HiFi-GAN WAV + MCD audit

## Hardware Profiles (`select_training_profile`)

`recipes/_common.py` automatically detects host accelerators and tunes batch sizes and mixed precision:

| Profile | Target Hardware | Precision & Memory Optimization | Batch x Accum | Notes |
|---|---|---|---|---|
| `cuda-8gb-vram` | NVIDIA RTX 4060 (8 GB VRAM) | `bf16`/`fp16` + `gradient_checkpointing=True` | `2 x 8` (`16`) | Fits `whisper-small` / `xls-r-300m` LoRA cleanly under 8 GB VRAM |
| `apple-silicon-mps` | Apple M4 (24 GB Unified) | `float32` + `run_with_cpu_fallback` for CTC | `4 x 4` (`16`) | Avoids unsupported MPS ops on `F.ctc_loss` automatically |
| `cpu-fallback` | CI / Headless / Containers | `float32` | `2 x 2` (`4`) | Deterministic offline verification via `--dry-run` |

## Datasets & Gated Access Setup

1. **Google FLEURS (`hi_in`, `te_in`, `en_us`):**
   Open `CC-BY-4.0` benchmark. Because `datasets>=4.0` removed legacy Python loader scripts, all recipes pass `revision="refs/convert/parquet"` via `build_fleurs_load_kwargs`.
2. **AI4Bharat IndicVoices-R (`CC-BY-4.0`, gated):**
   Requires accepting terms at <https://huggingface.co/datasets/ai4bharat/indicvoices_r> and exporting a Hugging Face read token before running live mode:
   ```bash
   huggingface-cli login
   # or set:
   export HF_TOKEN=hf_...
   ```

## Offline CI `--dry-run` Verification

Run every recipe end-to-end with zero network calls or Hugging Face weights using deterministic synthetic bilingual batches (exporting JSON metrics, Markdown reports, and WAV renders under `outputs/recipes/`):

```bash
uv run python recipes/01_whisper_lora_fleurs_indic.py --dry-run --max-steps 3 --lang te
uv run python recipes/02_xlsr_ctc_indic.py --dry-run --max-steps 3 --lang hi
uv run python recipes/03_tts_acoustic_vocoder_check.py --dry-run --max-steps 3
```

## Live Real-Speech Commands (requires `uv sync --extra asr`)

```bash
uv run python recipes/01_whisper_lora_fleurs_indic.py --lang te --max-steps 100
uv run python recipes/02_xlsr_ctc_indic.py --lang hi --max-steps 100
uv run python recipes/03_tts_acoustic_vocoder_check.py --dataset indicvoices-r --max-steps 50
```
