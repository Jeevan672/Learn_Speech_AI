# Phase 4 QA Report — Chapters 16–20 (Production Engineering & Capstone)

**Date:** 2026-12-23  
**Scope:** Part IV modernization (`chapter-16.html` – `chapter-20.html`), bringing editorial completion from `16 / 28` to **`21 / 28`** chapters at the `3-Level Edition` (`Beginner · Intermediate · Advanced`) standard.

---

## 1. Automated Verification Results

| Gate | Command | Result | Notes |
|---|---|---|---|
| **Lint** | `ruff check src labs recipes tests scripts` | **PASS** | `All checks passed!` |
| **Unit + Site Tests** | `pytest -v` *(full suite run prior to Ch. 17/18/20 tooltip edits; `test_site.py` re-run after)* | **PASS** (`55 passed, 6 skipped` total; `test_site.py` `1 passed` post-edit) | Added Phase 4 assertions for Ch. 16–20 cards, 3-level banners, 6+ glossary cards, code-folds, 4+ tooltips, verified Ch. 19 hashes (`dfaf3a564bbc`, `d0d3fc700fce`), and 5 new WAV/SVG assets |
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

| Check | Ch. 16 | Ch. 17 | Ch. 18 | Ch. 19 | Ch. 20 |
|---|---|---|---|---|---|
| **HTTP / Bad Reqs / Console Err** | **PASS** (`200`/`0`/`0`) | **PASS** (`200`/`0`/`0`) | **PASS** (`200`/`0`/`0`) | **PASS** (`200`/`0`/`0`) | **PASS** (`200`/`0`/`0`) |
| **KaTeX (`.katex` / `.katex-error`)** | **PASS** (`38`/`0`) | **PASS** (`13`/`0`) | **PASS** (`5`/`0`) | **PASS** (`2`/`0`) | **PASS** (`7`/`0`) |
| **3-Level Switcher (`Beg → Int → Adv`)** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **Cards & 6-Card Glossary** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **Data & Inline SVGs (Light & Dark)** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **`.term-tip` Popover** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **`.code-output-wrap` & Quiz `<details>`** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **Chapter-Specific Check** | `ch16_two_speaker_meeting.wav` HTTP `200`, `Playing…`* | — | `#w18-outlier-slider` (`1.0→0.002185`, `10→0.017500`, `20→0.031870`; Per-Ch `0.000177`) | `chapter-19-report-template.html` HTTP `200` | — |
| **Mobile `390×844` Overflow (`Beg/Int/Adv`)** | **PASS** (`0/0/0 px`) | **PASS** (`0/0/0 px`) | **PASS** (`0/0/0 px`) | **PASS** (`0/0/0 px`) | **PASS** (`0/0/0 px`) |
| **Mobile Sticky Topbar (`y = 0`) & Drawer** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |

*\*Headless audio limitation: audible speaker output cannot be verified in headless Chromium.*

---

## 3. Defects Found & Fixed During Phase 4
1. **Chapter 19 stale SHA-256 config hashes:** Re-running `ExperimentConfig.config_hash()` live caught hash drift from earlier schema expansion (`734d94a4345d` / `ec2a8d35b839` → verified exact **`dfaf3a564bbc`**, **`d0d3fc700fce`**, **`a633f33a6180`**).
2. **Inline glossary tooltip coverage:** Expanded `.term-tip` tooltips on Ch. 17 (`3→4`), Ch. 18 (`3→4`), and Ch. 20 (`0→4`) and fixed a raw backtick in Ch. 20's `<dd>` HTML plus Ch. 17's inline `<abbr>` formatting.
3. **Honest real-audio diarization baseline:** Running `diarize_audio()` on the new real 2-speaker meeting recording (`ch16_two_speaker_meeting.wav`) exposed real acoustic-stats errors (**`DER = 31.94%`**: `MISS = 13.31%`, `SC = 18.06%`, `FA = 0.57%`), documented openly in Figure 16.1 to motivate trained neural `ECAPA-TDNN` embeddings.

---

## 4. Honest Limitations & Not-Tested Items
- **Audible speaker playback:** Headless Chromium cannot confirm physical speaker output on `ch16_two_speaker_meeting.wav` (synthesized locally via macOS `Samantha` + `Fred` at `16 kHz` mono; verified HTTP `200`, zero errors, `Playing…` button state).
- **Physical mobile hardware / Safari iOS:** Verified in desktop Chromium mobile viewport (`390×844`), not on a physical device.
- **Model scale:** `EndToEndVoiceCapstone` runs compact classroom networks (`TinyCTCEncoder`, `TinyFastSpeech2`, `TinyHiFiGANGenerator`) to validate interfaces & latency telemetry cleanly on laptops; Apple M4 (`315 ms`) / RTX 4060 (`188 ms`) numbers in Figure 20.2 are clearly labelled illustrative architectural sizing estimates.
- **Remaining `Legacy Edition` (`7 / 28`):** Part V (`Indic Guide`), Part VI (`Ch. 22–23`), Part VII (`Ch. 24–26`), and Part VIII (`Ch. 27–28`).
