# Phase 5 QA Report — Part V Indic & Multilingual Track (`en` / `hi` / `te`)

**Date:** 2026-12-23  
**Scope:** Consolidated thematic track (`part-05-indic.html` + `notebooks/phase-05.html`). Not a numbered chapter (`21 / 28` numbered chapters remain `3-Level Edition`, plus **Part V Indic Guide** now **`3-Level Edition`**!).

---

## 1. Automated Verification Results

| Gate | Command | Result | Notes |
|---|---|---|---|
| **Lint** | `ruff check src labs recipes tests scripts` | **PASS** | `All checks passed!` |
| **Phase 5 + Full Suite** | `pytest -v` *(prior to 4th tooltip + `build_site.py` gate fix; `test_site.py` re-run post-fix)* | **PASS** (`54 passed, 1 failed` before `build_site.py` fix; **`test_site.py` `1 passed`** post-fix; `6 skipped`) | All 6 `test_phase5_indic.py` offline tests passed; 2 optional extras skipped |
| **Static Site + Notebook 5** | `python scripts/build_site.py` | **PASS** | `53 indexed pages, 73 source pages` (Notebook 5 executed cleanly with 2 plots) |
| **Online Citations** | `python scripts/verify_references.py --online` | **PASS** | `111/111` unique external URLs verified |

### Dataset & Checkpoint Rechecks (Verified `2026-12-23`)
- **`google/fleurs`:** Open (`CC-BY-4.0`), `en_us` / `hi_in` / `te_in`, requires `revision="refs/convert/parquet"` on `datasets>=4.0`.
- **`ai4bharat/indicvoices_r`:** **Gated** (`huggingface-cli login` + accept terms), `CC-BY-4.0`, **`1,704` hours** across **22 scheduled Indian languages** (`10,496+` speakers) incl. `hi` and `te`.
- **Mozilla Common Voice (MDC):** Moved to **Mozilla Data Collective** on `2025-10-31`; account + terms acceptance + API key required; core Scripted Speech license is **`CC0 1.0 Universal`**.
- **`Qwen3-ASR` / `Qwen3-TTS`:** Official `Qwen3-ASR` covers 52 languages/dialects (local fixture `Qwen/Qwen3-ASR-example` models a partial-coverage check reminding readers to verify exact ISO codes); official **`Qwen3-TTS`** baseline covers 10 languages **omitting `hi` and `te`**.

### Skipped Tests (Optional Extras Not Installed in Base Env)
- `transformers`, `einops`, `fastapi`, `onnxruntime`, `indicnlp`, `datasets` (6 skipped total).

---

## 2. Live Chromium QA Matrix (`http://127.0.0.1:8781/`)

| Check | `part-05-indic.html` | `notebooks/phase-05.html` |
|---|---|---|
| **HTTP / Bad Reqs / Console Err / `.katex-error`** | **PASS** (`200`/`0`/`0`/`0`) | **PASS** (`200`/`0`/`0`/`0`) |
| **`.level-journey-banner` & 3-Level Switcher** | **PASS** (`[F,F] → [T,F] → [T,T]`) | N/A |
| **5 Callout Cards & 6-Card Glossary** | **PASS** | N/A |
| **`.term-tip` Popover** | **PASS** (`"Abugida (Indic Scripts)…"`) | N/A |
| **5 Standalone SVGs + Inline `fig-p5-ind` (Light & Dark)** | **PASS** (crisp Devanagari/Telugu glyphs, zero clip/overlap) | N/A |
| **3 Audio Players (`en`, `hi`, `te`)** | **PASS** (`HTTP 200`, `Playing…`)* | N/A |
| **Executed Code Outputs & Charts** | **PASS** (`.code-output-wrap`) | **PASS** (live stdout + `2/2` matplotlib PNGs) |
| **Mobile `390×844` Overflow (`Beg/Int/Adv`) / Topbar / Drawer** | **PASS** (`0/0/0 px`, `y=0`, drawer OK) | N/A |

---

## 3. Defects Found & Fixed During Phase 5
1. **`scripts/build_site.py` non-chapter gating:** Widened `_apply_accessible_reading_layers` and `.level-journey-banner` injection from `source_file.parent.name == "chapters"` to also cover `part_05_indic_guide.md`.
2. **4th inline glossary tooltip:** Added `Checkpoint Manifest Audit` `.term-tip` to `part_05_indic_guide.md` (`3 → 4`).
3. **Common Voice license precision:** Updated `datasets_catalog.py` to specify `CC0 1.0 Universal (Scripted Speech) / MDC Terms` and `2025-10-31` MDC migration date (`verified 2026-12-23`).

---

## 4. Honest Limitations & Not-Tested Items
- **Audible speaker playback:** Headless Chromium cannot confirm physical speaker sound output on `p5_en_sample.wav`, `p5_hi_sample.wav`, `p5_te_sample.wav` (synthesized locally via macOS `Samantha`, `Lekha`, `Geeta` at `16 kHz` mono — explicitly labelled as synthesized demos, not recorded human speech).
- **Physical mobile device / Safari iOS:** Verified in desktop Chromium mobile viewport (`390×844`), not on physical mobile hardware.
- **Built-in fallback transliterator:** Pure-Python fallback drops inherent `'a'` vowels inside `నమస్కారం → nmskaarm`; optional `indic-nlp-library` provides full linguistic transliteration.
- **Scope:** Focused on `en`, `hi`, `te` only (does not claim to represent all 22+ scheduled Indian languages).
- **Remaining `Legacy Edition` (`7 / 28` numbered chapters):** Part VI (`Ch. 22–23`), Part VII (`Ch. 24–26`), and Part VIII (`Ch. 27–28`).
