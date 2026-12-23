# Phase 1 Final QA Report

**Date:** 2026-12-23  
**Base Commit (Phase 1 Deploy):** `48f27b86873b93ec8f06c492e5cf6d6cfb4f72ed`  
**Local Test Server:** `http://127.0.0.1:8781/` (fresh cache `?cb=p1final`)  
**Viewports Tested:** Desktop `1440×900` · Mobile `390×844`  
**Reading Modes Tested:** `Beginner`, `Intermediate`, `Advanced`  
**Themes Tested:** Light (`default`) and Dark (`data-theme="dark"` spot-checked on Ch. 5 & Ch. 14)

## Scope

All seven Phase 1 `3-Level Edition` chapters:
- Chapter 4 — HMMs, GMMs & CTC
- Chapter 5 — Attention, Transformers & Whisper
- Chapter 6 — Wav2Vec 2.0, HuBERT & XLS-R
- Chapter 9 — Conformer, RNN-T & Streaming ASR
- Chapter 13 — VITS, Normalizing Flows & MAS
- Chapter 14 — RVQ Codecs & Flow Matching
- Chapter 21 — TDT Frame-Skipping Transducers

## Per-Chapter QA Matrix

| Ch. | HTTP / Bad Reqs / Console Err | `.katex` / `.katex-error` | `Beg → Int → Adv` Sections | Desktop `maxScrollX` / Topbar `y` (`+800px`) | Mobile `390×844` `maxScrollX` (`Beg / Int / Adv`) & Topbar `y` (`+1200px`) | Imgs & SVGs (`0`-size) | `table-wrap` & `pre` Mobile Scroll | `.term-tip` & Quiz `<details>` | Widget / Audio / Part A Copy | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| **Ch. 4** | `200` / `0` / `0` | `84` / `0` | PASS (`F,F → T,F → T,T`) | `0px` / `0px` | `0 / 0 / 0px`, `y = 0px` | `3 imgs`, `11 SVGs` (`0`) | PASS | PASS / PASS | `#w4-seq-input` PASS (`"helo"`); `ch04_cat_sample.wav` HTTP `206` + `▶ Hear Word (0.39 s)` → `Playing…` | **PASS** |
| **Ch. 5** | `200` / `0` / `0` | `29` / `0` | PASS (`F,F → T,F → T,T`) | `0px` / `0px` | `0 / 0 / 0px`, `y = 0px` | `1 img`, `10 SVGs` (`0`) | PASS | PASS / PASS | `#w5-attn-matrix` PASS; `ch05_hindi_s2t.wav` HTTP `206` + `▶ Hear Clip (1.2 s)` → `Playing…`; Part A (`non-monotonic source-to-target alignment`) PASS | **PASS** |
| **Ch. 6** | `200` / `0` / `0` | `26` / `0` | PASS (`F,F → T,F → T,T`) | `0px` / `0px` | `0 / 0 / 0px`, `y = 0px` | `1 img`, `1 SVG` (`0`) | PASS | PASS / PASS | `Mark read` persistence + `progress.html` PASS | **PASS** |
| **Ch. 9** | `200` / `0` / `0` | `23` / `0` | PASS (`F,F → T,F → T,T`) | `0px` / `0px` | `0 / 0 / 0px`, `y = 0px` | `1 img`, `1 SVG` (`0`) | PASS | PASS / PASS | `#w9-rnnt-grid` PASS (`(0,0) → (1,1)` + Reset); all 3 Part A phrases (`not automatically causal`, `no autoregressive label-history network`, `multiple non-blank tokens`) PASS | **PASS** |
| **Ch. 13** | `200` / `0` / `0` | `24` / `0` | PASS (`F,F → T,F → T,T`) | `0px` / `0px` | `0 / 0 / 0px`, `y = 0px` | `1 img`, `3 SVGs` (`0`) | PASS | PASS / PASS | `#w13-grid-wrap` PASS (`24` cells live update); Part A (`contains no phase information`) PASS; 1 table pipe bug fixed below | **PASS (fixed post-run)** |
| **Ch. 14** | `200` / `0` / `0` | `18` / `0` | PASS (`F,F → T,F → T,T`) | `0px` / `0px` | `0 / 0 / 0px`, `y = 0px` | `1 img`, `1 SVG` (`0`) | PASS | PASS / PASS | `#w14-steps-slider` PASS (`2 → 16`); Part A (`remaining residual error`, `OT-CFM`) PASS | **PASS** |
| **Ch. 21** | `200` / `0` / `0` | `104` / `0` | PASS (`F,F → T,F → T,T`) | `0px` / `0px` | `0 / 0 / 0px`, `y = 0px` | `0 imgs`, `4 SVGs` (`0`) | PASS | PASS / PASS | Layout, math, tables, quizzes, `.term-tip` all PASS | **PASS** |

## Cross-Chapter Interactive Feature Results

| # | Check | Result | Notes |
|---|---|---|---|
| 1 | Mobile `Menu` drawer (`390×844`) | **PASS** | Opens at `y = 56` (`w = 276, h = 788`), closes on backdrop click, navigates cleanly to `chapter-06.html`. |
| 2 | Audio controls (Ch. 4 & Ch. 5) | **PASS** | Both `.wav` assets return HTTP `206` and `▶ Hear` switches to `Playing…`. Note: `<audio>` fallback download link is hidden by browsers supporting `<audio>` (no separate external download button). |
| 3 | Search modal (`/`) | **PASS** | Opens `#search-input`, `TDT` returns 3 ranked hits (Ch. 21 first), `Escape` closes cleanly. |
| 4 | Glossary `.term-tip` popovers | **PASS** | Opened populated popovers on all 7 chapters. |
| 5 | Dark mode toggle | **PASS (spot-check)** | Verified visually on Ch. 5 (code block + output) and Ch. 14 (SVG + UI). Other 5 chapters not individually screenshotted in Dark mode during this pass. |
| 6 | Personal reading progress (`localStorage`) | **PASS** | Ch. 6 `Mark read` → `✓ Read`, persisted across reload, updated `progress.html` to `1 / 28 chapters read`, reset cleanly to `0 / 28`. |
| 7 | Physical hardware mobile Safari/iOS test | **NOT-TESTED** | Automated verification ran in Chromium `390×844` emulation only. |
| 8 | Optional heavyweight ML extras (`transformers`, `einops`, `fastapi`, `onnxruntime`, `indicnlp`, `datasets`) | **SKIPPED** | Guarded via `pytest.importorskip` in CI/local runs without optional extras installed. |

## Defects Found & Fixed

1. **Ch. 13 Section 1.5 table (`Missing Jacobian -log_det` row):** Unescaped `|` inside `` `-sum log |det J|` `` split the Markdown table column, truncating the cell. Fixed in `docs/chapters/chapter_13_vits_end_to_end.md` using `\( -\sum \log \|\det J\| \)`, and verified in rebuilt HTML and `tests/test_site.py`.
2. **Ch. 13 Section 6 Quiz Q10:** Verified directly in generated HTML source (`site/chapters/chapter-13.html:484`) that the markup is clean (`\(x_1 = (3.5974 - 0.3)e^{-0.5} = \mathbf{2.0000}\); total <code>log_det</code> \(= 0.5 + (-0.5) = \mathbf{0.0}\).`); no source defect found.
3. **Part A technical corrections verified live:**
   - **Ch. 5:** Qualified `"मैंने खाना खाया"` → `"I ate food"` as **non-monotonic source-to-target alignment** (not literal playhead jumping).
   - **Ch. 9:** Clarified Conformer is **not automatically causal/streaming**; replaced `"forgets previous words"` with **no autoregressive label-history network**; added explicit multi-token-at-one-frame mini timeline.
   - **Ch. 13:** Corrected mel-magnitude explanation (**contains no phase information** at all; L1/MSE oversmooths magnitude, forcing vocoder mismatch).
   - **Ch. 14:** Clarified RVQ codebooks quantize **progressively remaining residual error** (not literal "voice"/"words"/"shadows"/"highlights"), and straight trajectories are specific to **OT-CFM linear interpolation** (not all diffusion models).
