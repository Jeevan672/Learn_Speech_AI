# Speech AI From Scratch — An Open Engineering Textbook

A complete, source-verified **20-chapter engineering textbook** and from-scratch codebase for learning **Speech AI across every modality**: physical acoustics, step-by-step mathematical derivations, raw NumPy/PyTorch implementations parity-tested against `SciPy`, `librosa`, and `torch`, interactive browser Web Audio labs, executed Jupyter visualizations, editorial HTML+SVG architecture diagrams, and offline `pytest` verification.

## Textbook Organization (Parts I–V · Chapters 1–20)

| Part | Chapters | Focus | Core Stack |
|---|---|---|---|
| **Part I** | 1–3 | Audio & Signal-Processing Foundations | Python, NumPy, SciPy, Librosa, SoundFile, Web Audio API |
| **Part II** | 4–9 | Automatic Speech Recognition (ASR) | CTC, Whisper, Wav2Vec 2.0, HuBERT, XLS-R, Conformer, RNN-T |
| **Part III** | 10–15 | Text-to-Speech Synthesis (TTS) | Text Frontend/G2P, Tacotron 2, FastSpeech 2, HiFi-GAN, VITS, Codecs & Flow Matching |
| **Part IV** | 16–20 | Production & Voice AI Systems | Diarization, Forced Alignment, WER/CER/MCD/RTF Benchmarks, INT8 & FastAPI Serving |
| **Part V** | 1–20 *(Cross-Cutting)* | Multilingual & Indian-Language Systems | `en`, `hi`, `te` — LID, `te-en`/`hi-en` Code-Switching, NFC Hygiene, Checkpoint & Dataset Audits |

## Quickstart (`uv` + Python 3.12)

```bash
# Install core + dev dependencies (Parts I–V offline modules, notebooks, site builder, pytest)
uv sync --extra dev

# Verify code quality, offline test suite, and verified citation registry
uv run ruff check src labs tests scripts
uv run pytest -v
uv run python scripts/verify_references.py --offline

# Run any offline CLI lab across Parts I–V (--demo works without external weights/downloads)
uv run python labs/part_01/chapter_01_waveforms.py --demo
uv run python labs/part_02/chapter_09_streaming.py --demo
uv run python labs/part_03/chapter_15_cloning.py --demo
uv run python labs/part_04/chapter_20_capstone.py --demo
uv run python labs/part_05_indic/indic_track_demo.py --demo

# Build & preview the static textbook website (ready for GitHub Pages / Cloudflare Pages / Netlify)
uv run python scripts/build_site.py
uv run python -m http.server -d site 8080
```

> **macOS Apple Silicon Note:** On macOS, `uv` may apply the `hidden` (`UF_HIDDEN`) file flag to `.venv`, causing Python's `site.py` to skip `.pth` editable-install files. If `uv run python` raises `ModuleNotFoundError: No module named 'speech_ai'`, run `chflags -R nohidden .venv`. All Part IV quantization utilities also protect against `arm64` missing `fbgemm` backends (`check_quantization_backends`).

Optional domain extras can be added anytime:

```bash
uv sync --extra dev --extra asr
uv sync --extra dev --extra tts
uv sync --extra dev --extra prod
uv sync --extra dev --extra indic
```

## Complete Repository Map

- [docs/REFERENCES.md](docs/REFERENCES.md) — Verified primary papers, textbooks, official library docs, and dataset licenses ([citations.json](docs/citations.json)).
- [docs/PROGRESS.md](docs/PROGRESS.md) — Complete syllabus tracker across Parts I–V and Chapters 1–20.
- [docs/part_05_indic_guide.md](docs/part_05_indic_guide.md) — Consolidated English (`en`), Hindi (`hi`), and Telugu (`te`) guide & dataset manifest.
- [docs/chapter_19_report_template.md](docs/chapter_19_report_template.md) — Structured experimental & ablation report template.
- `docs/chapters/` — Chapters 1–20 with intuitive explanations, collapsible mathematical proofs, inline editorial SVG figures, labs, exercises, and worked quizzes.
- `src/speech_ai/` — Modular library covering `common/`, `phase1_dsp/`, `phase2_asr/`, `phase3_tts/`, `phase4_prod/`, and `phase5_indic/`.
- `labs/` — Runnable Typer + Rich CLI demonstrations (`part_01/`–`part_04/` and `part_05_indic/`).
- `notebooks/` — Executed visual labs (`01_audio_signal_foundations.ipynb` through `05_indic_multilingual_track.ipynb`).
- `diagrams/` — Self-contained interactive editorial HTML+SVG architecture diagrams (`00`–`08`).
- `tests/` — Offline synthetic-audio, deep-learning, production, Indic Unicode/code-switching, citation, and static-site integrity tests.
- `scripts/` — [verify_references.py](scripts/verify_references.py) & [build_site.py](scripts/build_site.py).
