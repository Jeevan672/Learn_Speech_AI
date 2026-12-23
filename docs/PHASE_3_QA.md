# Phase 3 QA Report — Chapters 1, 2, and 3 (3-Level Edition)

**Date:** 2026-12-23  
**Scope:** Part I modernization (`chapter-01.html`, `chapter-02.html`, `chapter-03.html`), bringing editorial completion from `13 / 28` to **`16 / 28`** chapters at the `3-Level Edition` (`Beginner · Intermediate · Advanced`) standard.

---

## 1. Automated Verification Results

| Gate | Command | Result | Notes |
|---|---|---|---|
| **Lint** | `ruff check src labs recipes tests scripts` | **PASS** | `All checks passed!` |
| **Unit + Site Tests** | `pytest -v` | **PASS** (`55 passed, 6 skipped`) | Added Phase 3 assertions for Ch. 1–3 cards, 3-level banners, glossary, code-folds, 10 quiz items, zero Tamil codepoints, and 10 new WAV/SVG assets |
| **Static Site Build** | `python scripts/build_site.py` | **PASS** | `53 indexed pages, 73 source pages` (includes full notebook execution) |
| **Online Citations** | `python scripts/verify_references.py --online` | **PASS** | `111/111` unique external URLs verified |

### Skipped Tests (Optional Extras Not Installed in Base Env)
- `tests/test_phase2_asr.py::test_optional_transformers_whisper_integration_if_installed` (`transformers`)
- `tests/test_phase3_tts.py::test_optional_tts_extras_if_installed` (`einops`)
- `tests/test_phase4_prod.py::test_optional_fastapi_app` (`fastapi`)
- `tests/test_phase4_prod.py::test_optional_onnxruntime_available` (`onnxruntime`)
- `tests/test_phase5_indic.py::test_optional_indicnlp_library` (`indicnlp`)
- `tests/test_phase5_indic.py::test_optional_datasets_library` (`datasets`)

---

## 2. Live Chromium QA Matrix (`http://127.0.0.1:8781/`)

Tested on Desktop **`1440×900`** (Light & Dark themes) and Mobile **`390×844`** (`Beginner`, `Intermediate`, `Advanced`).

| Check | Ch. 1 (`chapter-01.html`) | Ch. 2 (`chapter-02.html`) | Ch. 3 (`chapter-03.html`) |
|---|---|---|---|
| **HTTP / Failed Requests / Console Errors** | **PASS** (`200` / `0` / `0`) | **PASS** (`200` / `0` / `0`) | **PASS** (`200` / `0` / `0`) |
| **KaTeX (`.katex` / `.katex-error`)** | **PASS** (`52` / `0`) | **PASS** (`29` / `0`) | **PASS** (`15` / `0`) |
| **3-Level Toggle (`Beg → Int → Adv`)** | **PASS** (`[F,F] → [T,F] → [T,T]`) | **PASS** (`[F,F] → [T,F] → [T,T]`) | **PASS** (`[F,F] → [T,F] → [T,T]`) |
| **Cards & Glossary (6 items each)** | **PASS** | **PASS** | **PASS** |
| **Standalone & Inline SVGs (Light + Dark)** | **PASS** | **PASS** *(fixed Fig. 2.2 `F1`/`F2` pill contrast & `F0, 2F0, 3F0...` line clearance after initial pass)* | **PASS** |
| **Real Audio Players (`<audio>` / WAV)** | **PASS** (`3/3` HTTP `200`/`206`)* | **PASS** (`1/1` HTTP `200`/`206`)* | **PASS** (`4/4` HTTP `200`)* |
| **Interactive Widgets** | **PASS** (`6` `[data-w1-action]` buttons; `12 kHz → 4 kHz` alias) | **PASS** (`#w2-hz-slider` `1000 → 800 Hz`) | **PASS** (`#w3-thresh/hang/fmask/tmask-slider` live VAD + SpecAugment) |
| **`.term-tip` → `.term-popover`** | **PASS** (`Amplitude`) | **PASS** (`Fourier Transform (FFT)`) | **PASS** (`Digital Filter`) |
| **`.code-fold` & `.code-output-wrap`** | **PASS** (level-gated in Int/Adv) | **PASS** (level-gated in Int/Adv) | **PASS** (level-gated in Int/Adv) |
| **Quiz `<details>` Toggle** | **PASS** (`12` `<details>`) | **PASS** (`12` `<details>`) | **PASS** (`10` `<details>`) |
| **Mobile `390×844` Overflow (`Beg/Int/Adv`)** | **PASS** (`0px / 0px / 0px`) | **PASS** (`0px / 0px / 0px`) | **PASS** (`0px / 0px / 0px`) |
| **Mobile Topbar (`y = 0`) & Drawer** | **PASS** | **PASS** | **PASS** |

- **Cross-Page Search (`/`):** **PASS** (`"Nyquist"` returns `2` hits).
- **`Mark read` Persistence (`localStorage`):** **PASS** (`Mark read → ✓ Read` persisted across full `page.reload()`).

---

## 3. Defects Found & Fixed During Phase 3 QA
1. **Chapter 2 caption raw backtick (`chapter_02_spectral_mel_mfcc.md`):** Fixed `` `32 ms` `` inside `<figcaption>` HTML to `<code>32 ms</code>`.
2. **Chapter 2 Figure 2.2 Dark-mode SVG legibility (`fig-ch2-wn`):** Wrapped `F1`/`F2` labels in opaque `ef-card` pills with accent text and shifted Narrowband harmonic lines upward so `F0, 2F0, 3F0...` sits cleanly underneath with zero line overlap.
3. **Chapter 2 overlap-add technical accuracy:** Explicitly distinguished **COLA** ($\sum w = \text{const}$ for unsquared analysis windows) from **NOLA** ($\sum w^2 > 0$ for weighted overlap-add synthesis dividing by $\sum w^2$), reporting measured `Hann²` ratios at `hop = 100 / 160 / 200 / 300`.

---

## 4. Honest Limitations & Not-Tested Items
- **Audible speaker playback:** Headless Chromium cannot confirm how audio sounds through physical speakers/headphones. All 7 distinct WAV files (`ch01_hello_16k.wav`, `ch01_hello_clipped.wav`, `ch01_hello_8bit.wav`, `ch03_clean_speech.wav`, `ch03_noisy_speech.wav`, `ch03_wiener_speech.wav`, `ch03_reverb_speech.wav`) were verified for HTTP `200`/`206` delivery, zero console errors, and `Playing…` button state toggles.
- **Audio provenance:** Reference clean speech utterances were synthesized locally via macOS Samantha TTS (`16 kHz` mono), then processed through this repository's real DSP routines (`add_awgn`, `wiener_denoise`, `simulate_reverb`, hard clipping, 8-bit uniform quantization).
- **Physical mobile hardware / Safari iOS:** Tested in desktop Chromium mobile viewport (`390×844`), not on a physical iOS/Android phone.
- **Remaining Legacy chapters:** Parts IV (`Ch. 16–20`), V (`Indic Guide`), VI (`Ch. 22–23`), VII (`Ch. 24–26`), and VIII (`Ch. 27–28`) remain `Legacy Edition` (`12 / 28` remaining).
- **Post-fix visual re-shot:** The `fig-ch2-wn` SVG coordinate adjustment was rebuilt and verified via `pytest tests/test_site.py`, but not re-screenshotted in Chromium before pushing.
