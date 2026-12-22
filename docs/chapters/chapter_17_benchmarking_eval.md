# Chapter 17 — ASR & TTS Benchmarking: WER, CER, MCD, UTMOS, RTF & Latency

> **Chapter Goal:** Replace gut-feel *"sounds fine"* judgments with statistically rigorous, automated speech evaluation dashboards—measuring **per-language WER / CER (`en`, `hi`, `te`)**, **Mel-Cepstral Distortion (MCD)** via DTW alignment, **paired bootstrap confidence intervals**, **automatic MOS predictors (UTMOS)**, **Real-Time Factor (RTF)**, and **p50 / p95 / p99 latency distributions** (`labs/part_04/chapter_17_benchmark.py`).  
> **Code Module:** [`src/speech_ai/phase4_prod/benchmark.py`](../../src/speech_ai/phase4_prod/benchmark.py)  
> **Interactive Notebook:** [`notebooks/04_production_speech_ai.ipynb`](../../notebooks/04_production_speech_ai.ipynb)

---

## Learning Objectives

By the end of Chapter 17, you will measure ASR, TTS, and system latency scientifically:

1. Distinguish **WER** vs. **CER** across English, Hindi, and agglutinative Telugu—explaining why **text normalization** and **NFC Unicode matching** must run before edit-distance scoring.
2. Derive and implement **Mel-Cepstral Distortion (MCD, dB)** ([Kubichek, 1993](https://doi.org/10.1109/PACRIM.1993.407206)) using Dynamic Time Warping (DTW) so speed differences do not inflate spectral error unfairly.
3. Prove whether a `0.8%` WER drop is real signal or test-set noise using **Paired Bootstrap Resampling** ([Bisani & Ney, 2004](https://doi.org/10.1109/ICASSP.2004.1326009)).
4. Separate **human perceptual MOS** vs. learned **UTMOS** ([Saeki et al., 2022](https://arxiv.org/abs/2204.02152)) vs. physical DSP metrics, and track **RTF** alongside tail latency (`p95`, `p99`) instead of deceptive mean latency.

> **In Plain English (No Math Needed):**
> Never trust *"it sounds okay to me"* when shipping a voice system — one tiny change can quietly break Hindi, Telugu, or quiet callers. This chapter gives you the **report card**.
> - **Accuracy:** Count total mistakes divided by total spoken words (**corpus WER**) or characters (**CER**) — *not* a naive average that lets one short bad clip drown out a long perfect recording.
> - **Speed & Quality:** Track **RTF** (does it run faster than real-time?), **p95/p99 latency** (worst-case caller waits), and acoustic similarity proxies — plus bootstrap checks so you know if an improvement is real or luck.

---

## 1. Accuracy Metrics: WER, CER & Significance Testing

A single composite WER number hides critical bugs:
- **Corpus WER/CER vs. Unweighted Utterance Mean (`generate_benchmark_summary`):** Never report an unweighted mean of per-utterance error rates as corpus WER/CER! If utterance #1 has `1` word with `1` error (`100%`) and utterance #2 has `99` words with `0` errors (`0%`), the unweighted mean is **`50.0%`**, whereas true corpus WER (`sum(edits) / sum(ref_words)`) is **`1 / 100 = 1.0%`**. [`generate_benchmark_summary`](../../src/speech_ai/phase4_prod/benchmark.py) reports true **corpus-level** `wer` / `cer` alongside `utterance_mean_wer` / `utterance_mean_cer`—and slices metrics per language (`en`, `hi`, `te`) so English traffic doesn't hide Telugu tail errors!
- **Normalizer Parity:** Score `"one hundred dollars"` against `"$100"` *after* canonical spoken-form or written-form normalization—otherwise normalization policy masquerades as acoustic error!

### Paired Bootstrap Resampling (Bisani & Ney, 2004)

Suppose Model A scores `11.4%` WER and Model B scores `10.7%` WER on 400 test utterances. Did Model B genuinely improve, or did 3 noisy clips skew the average?

**Paired Bootstrap Evaluation** ([`paired_bootstrap_eval`](../../src/speech_ai/phase4_prod/benchmark.py)) samples $N$ utterance IDs **with replacement** across $B = 500..2000$ iterations, keeping Model A and Model B paired on the exact same clips, and records $\Delta_b = \text{WER}_B^{(b)} - \text{WER}_A^{(b)}$. Only if the `95%` confidence interval `[2.5%, 97.5%]` sits strictly below `0.0` (e.g. `(-0.012, -0.002)`) should you ship the candidate!

### 1.1 Worked Statistical Trace: 5-Utterance Paired Bootstrap (`paired_bootstrap_eval`)
Test Candidate vs. Baseline on 5 equal-length 5-word utterances:
- Per-utterance Baseline WERs: `[0.20, 0.40, 0.00, 0.40, 0.20]` (`baseline_mean = 0.2400`).
- Per-utterance Candidate WERs: `[0.20, 0.20, 0.00, 0.20, 0.20]` (`candidate_mean = 0.1600`).
- Paired per-clip deltas $d_i = \text{cand}_i - \text{base}_i$: `[0.00, -0.20, 0.00, -0.20, 0.00]`.
- Drawing `5` indices with replacement per resample (`num_resamples = 500, seed = 42`, e.g., `[0, 1, 3, 1, 4] -> Delta_b = mean([0, -0.2, -0.2, -0.2, 0]) = -0.1200`) gives **`mean_delta = -0.0776`**, `p_candidate_better = 0.924`, and **`ci_95 = (-0.16, 0.0)`**. Notice why small test splits hurt confidence: even a `33%` relative WER drop on `N = 5` clips still leaves the upper `97.5%` quantile touching `0.0`—warning you to evaluate `100+` utterances before declaring significance!

---

## 2. Objective Audio Quality: MCD & Learned Neural MOS

How do we benchmark TTS and neural vocoders quickly between listening tests?

- **MFCC-DTW Cepstral Distortion Proxy (`mel_cepstral_distortion`):** Extracts $K$ cepstral coefficients from our Slaney-Mel `mfcc_from_scratch` (dropping energy $c_0$ unless measuring loudness), aligns frame durations via **DTW** (`_dtw_align_cost`) so slight duration shifts don't destroy alignment (rejecting empty audio immediately via `ValueError`), converts `20*log10(|S|)` units to `ln(|S|)`, and applies Kubichek's (1993) Euclidean decibel scaling:

$$\text{MCD} = \frac{10 \sqrt{2}}{\ln 10} \, \frac{1}{T} \sum_{t=1}^{T} \sqrt{\sum_{k=1}^{K} \bigl(c_{t,k}^{\text{ref}} - c_{t,k}^{\text{syn}}\bigr)^2}$$

  Lower distortion means closer spectral timbre (identity `0.0 dB`; note that because this pure-Python helper uses Slaney-Mel `mfcc_from_scratch` rather than SPTK MGC/WORLD spectral envelopes, treat it as a consistent **MFCC-DTW distortion proxy** when comparing systems). Remember that Kubichek's $\frac{10\sqrt{2}}{\ln 10}$ scaling assumes **natural-log (`ln`) magnitude cepstra**, which [`mel_cepstral_distortion`](../../src/speech_ai/phase4_prod/benchmark.py) converts first by $\ln(10) / 20$!
- **Neural MOS Predictors (**UTMOS**, [Saeki et al., 2022](https://arxiv.org/abs/2204.02152)):** Human **Mean Opinion Score (MOS)** on a `1–5` scale remains the true perceptual gold standard, but human crowdsourcing takes days. **UTMOS** feeds frozen SSL representations (`wav2vec 2.0` / `HuBERT`) into a regressor trained on thousands of VoiceMOS Challenge human ratings—correlating far better with human naturalness judgments than raw waveform SNR! *(Our pure-Python `compute_objective_quality_proxy` explicitly models objective distortion only as an offline educational stand-in, never a substitute for true UTMOS or listener MOS.)*

### 2.1 Worked Numerical Trace: `K = 2, T = 3` Natural-Log MCD Calculation
Check Kubichek scaling $\alpha = \frac{10\sqrt{2}}{\ln 10} = \frac{14.1421}{2.3026} = \mathbf{6.1419}$ (and if starting from `20 * log10(|S|)` MFCCs, multiply first by $\frac{\ln 10}{20} = \mathbf{0.115129}$ so `20.0 dB -> 2.3026 = ln(10)`). Given `T = 3` matched `ln`-scale cepstral frames with `K = 2` non-energy bins (`c_1, c_2`):

| Frame $t$ | Reference $c_t^{\text{ref}}$ | Synthesized $c_t^{\text{syn}}$ | Euclidean Distance $\sqrt{\sum_k (c_{t,k}^{\text{ref}} - c_{t,k}^{\text{syn}})^2}$ |
|---|---|---|---|
| **$t = 0$** | `[0.8, 0.6]` | `[0.5, 0.2]` | $\sqrt{0.3^2 + 0.4^2} = \sqrt{0.25} = \mathbf{0.5000}$ |
| **$t = 1$** | `[1.0, 0.0]` | `[0.4, 0.8]` | $\sqrt{0.6^2 + (-0.8)^2} = \sqrt{1.00} = \mathbf{1.0000}$ |
| **$t = 2$** | `[0.3, 0.4]` | `[0.3, 0.4]` | $\sqrt{0.0 + 0.0} = \mathbf{0.0000}$ |

Average frame distance is $(0.5 + 1.0 + 0.0) / 3 = \mathbf{0.5000}$, giving exact **$\text{MCD} = 6.1419 \times 0.5000 = \mathbf{3.0709\text{ dB}}$**!

<details class="quiz-answer">
<summary>Derivation — Why Dropping ln(10) / 20 Inflates librosa MCD by 8.69×</summary>
<div class="quiz-answer-body">
<p>In Kubichek (1993), spectral log-magnitude uses natural logarithm \(\ln |S|\), where \(\text{MCD} = \frac{10\sqrt{2}}{\ln 10} \lVert c^{\text{ref}} - c^{\text{syn}}\rVert_2\). By contrast, standard power spectrograms store \(10\log_{10}(|S|^2) = 20\log_{10}|S| = \frac{20}{\ln 10} \ln|S| \approx 8.6859 \ln|S|\). Feeding raw <code>20 * log10</code> MFCCs without pre-multiplying by \(\frac{\ln 10}{20} = 0.115129\) inflates every cepstral delta and the resulting MCD score by <strong>8.69&times;</strong>!</p>
</div>
</details>

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch17-eval-title fig-ch17-eval-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch17-eval-title">Speech System Evaluation Matrix: Accuracy, Audio Quality, and Serving Latency</title>
  <desc id="fig-ch17-eval-desc">Three benchmark pillars: Accuracy (per-language WER/CER plus paired bootstrap confidence intervals), TTS Quality (DTW-aligned MCD plus neural UTMOS / human listening MOS), and Serving Performance (RTF plus p50, p95, and p99 tail latencies).</desc>
  <rect class="ef-card" x="18" y="20" width="246" height="158" rx="8"/>
  <text class="ef-eyebrow" x="141" y="44" text-anchor="middle">PILLAR 1 · TRANSCRIPTION</text>
  <text class="ef-title" x="141" y="68" text-anchor="middle">ASR Accuracy + Stats</text>
  <text class="ef-body" x="141" y="96" text-anchor="middle">Per-language WER / CER</text>
  <text class="ef-mono" x="141" y="118" text-anchor="middle">en | hi (NFC) | te (CER!)</text>
  <text class="ef-mono" x="141" y="140" text-anchor="middle">Paired Bootstrap 95% CI</text>
  <text class="ef-mono" x="141" y="160" text-anchor="middle">Bisani &amp; Ney (2004)</text>

  <rect class="ef-card-accent" x="287" y="20" width="246" height="158" rx="8"/>
  <text class="ef-eyebrow-accent" x="410" y="44" text-anchor="middle">PILLAR 2 · SYNTHESIS QUALITY</text>
  <text class="ef-title" x="410" y="68" text-anchor="middle">Spectral + Perceptual</text>
  <text class="ef-body" x="410" y="96" text-anchor="middle">DTW-aligned MCD (dB)</text>
  <text class="ef-mono" x="410" y="118" text-anchor="middle">Kubichek (1993) c1..cK</text>
  <text class="ef-mono" x="410" y="140" text-anchor="middle">UTMOS Neural Proxy (Ch.6 SSL)</text>
  <text class="ef-mono" x="410" y="160" text-anchor="middle">+ SECS Spk Sim + Human MOS</text>

  <rect class="ef-card-link" x="556" y="20" width="246" height="158" rx="8"/>
  <text class="ef-eyebrow-link" x="679" y="44" text-anchor="middle">PILLAR 3 · PRODUCTION SLA</text>
  <text class="ef-title" x="679" y="68" text-anchor="middle">Throughput &amp; Tail SLA</text>
  <text class="ef-body" x="679" y="96" text-anchor="middle">Real-Time Factor (RTF)</text>
  <text class="ef-mono" x="679" y="118" text-anchor="middle">t_compute / t_audio &lt;&lt; 1</text>
  <text class="ef-mono" x="679" y="140" text-anchor="middle">p50 vs p95 vs p99 Latency</text>
  <text class="ef-mono" x="679" y="160" text-anchor="middle">TTFB for Streaming Voice</text>
</svg>
<figcaption><strong>Figure 17.1 — The Three-Pillar Speech Benchmark Matrix:</strong> Real releases pass all three gates together: statistically verified accuracy across EN/HI/TE, perceptual+cepstral naturalness, and sub-real-time tail latency.</figcaption>
</figure>

---

## 3. Systems Performance: RTF, Time-to-First-Byte & Tail Percentiles

- **Real-Time Factor (`RTF`):** `RTF = processing_time / audio_duration`. An `RTF = 0.05` renders `10 s` of audio in `0.5 s` (`20x` faster than real time!).
- **Why Mean Latency Lies:** Passing `9` requests finishing in `40.0 ms` plus `1` slow tail outlier at `1400.0 ms` into `latency_percentiles` yields **`mean_ms = 176.0 ms`**, **`p50_ms = 40.0 ms`**, **`p95_ms = 788.0 ms`**, and **`p99_ms = 1277.6 ms`**—meaning 1 in 10 live voice callers suffers an awkward timeout stall invisible to `p50` or average latency!

### 3.1 Component Contract Table (`src/speech_ai/phase4_prod/benchmark.py`)

| Function | Inputs | Returned Fields & Structure | Production Role |
|---|---|---|---|
| **`mel_cepstral_distortion`** | `ref_audio`, `syn_audio`, `n_mfcc=13`, `ignore_c0=True`, `use_dtw=True` | Scalar `float` (dB; raises `ValueError` on empty audio) | MFCC-DTW distortion proxy with `ln(10)/20` conversion + Kubichek `6.1419` scale |
| **`paired_bootstrap_eval`** | `references`, `hyps_baseline`, `hyps_candidate`, `metric` | `'baseline_corpus'`, `'candidate_corpus'`, `'mean_delta'`, `'ci_95'`, `'p_candidate_better'` | Corpus-level Bisani & Ney (2004) non-parametric significance test |
| **`benchmark_audio_pipeline`** | `fn`, `utterances`, `warmup=1` | `'mean_ms'`, `'p50_ms'`, `'p95_ms'`, `'p99_ms'`, `'rtf'`, `'throughput_x_realtime'` | Measures system latency distribution excluding JIT warmup noise |
| **`generate_benchmark_summary`** | `asr_records` (`'lang'`, `'ref'`, `'hyp'`), `tts_metrics`, `system_perf` | `'asr_overall'`, `'asr_by_language'`, `'tts_quality'`, `'system_performance'` | Corpus-weighted `wer`/`cer` plus `utterance_mean_wer`/`cer` per language (`en`/`hi`/`te`) |

---

## 4. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase4_prod/benchmark.py`](../../src/speech_ai/phase4_prod/benchmark.py) and run the interactive dashboard demo:

```bash
uv run python labs/part_04/chapter_17_benchmark.py --demo
```

---

## 5. Guided Exercises

1. **DTW vs. Naive Truncation in MCD:** Stretch or time-shift a synthesized vowel by `15%` (`resample_audio`) and compare DTW-aligned `mel_cepstral_distortion(..., use_dtw=True)` vs. frame-truncated `use_dtw=False`. Explain why naive truncation misdiagnoses slight rate differences as harsh spectral noise!
2. **Checking Significance Boundaries:** Reduce bootstrap sample size $N$ in `paired_bootstrap_eval` from `20` utterances to `4` utterances holding mean improvement fixed; observe the `95%` confidence interval widen across `0.0`.
3. **Per-Language Error Slicing:** Feed matched errors into `generate_benchmark_summary` across English (`en`), Hindi (`hi`), and Telugu (`te`) and confirm how a single missing Telugu case marker shifts `WER` vs. `CER`.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can raw waveform SNR drop catastrophically even when a TTS vocoder sounds natural to human ears?  
   **A:** Phase shifts across voiced frames invert sample signs without changing spectral envelope magnitude; human hearing is mostly phase-insensitive over short windows while sample-wise MSE explodes.
2. **Q:** Why does canonical Mel-Cepstral Distortion skip $c_0$ (`ignore_c0=True`) and align frames with DTW?  
   **A:** $c_0$ reflects overall frame volume rather than vocal timbre, and DTW absorbs minor speaking-rate offsets between reference and synthesis without artificially comparing mismatched phonemes.
3. **Q:** When should a speech engineer trust **paired bootstrap resampling** over comparing raw test-set averages?  
   **A:** Always—especially on modest validation sets (`100–500` utterances), because paired resampling preserves utterance-level difficulty correlations and quantifies whether gains exceed sampling noise (`ci_95` excludes `0.0`).
4. **Q:** Why does **CER** diagnose Telugu (`te`) ASR changes much more faithfully than **WER** alone?  
   **A:** Telugu's rich agglutination produces long multi-morpheme words where a 1-character suffix slip fails the entire word (`WER = 1.0`), masking real acoustic progress visible in `CER`.
5. **Q:** What makes **UTMOS** dramatically stronger than classic DSP metrics like PESQ or raw SNR on modern neural vocoders?  
   **A:** UTMOS adapts frozen self-supervised acoustic representations (`Ch. 6`) trained directly on VoiceMOS human ratings, capturing robotic metallic buzz and unnatural prosody breaks invisible to basic SNR.
6. **Q:** If an asynchronous streaming bot boasts `RTF = 0.2` globally on `10 s` chunks, can a live caller still experience sluggish conversation?  
   **A:** Yes—if batching buffers `10 s` before emitting tokens, **Time-to-First-Byte (TTFB)** still blocks `10 s` even though compute finishes in `2 s` (`RTF = 0.2`). Real-time bots optimize both **TTFB** and **RTF < 1.0**.
7. **Q:** Why do production SLAs track **`p95` / `p99` latency** instead of average response time?  
   **A:** Long outlier tail latencies (`p95`/`p99`) govern worst-case user interruptions, WebSocket timeouts, and queue backlog cascades under burst traffic.
8. **Q:** What silent bug corrupts multilingual WER reporting across Devanagari (`hi`) and Telugu (`te`) texts?  
   **A:** Comparing raw `NFD` vs. `NFC` Unicode strings causes visually identical words (`क़`, `కై`) to count as character errors unless both reference and hypothesis pass canonical normalization (`unicodedata.normalize("NFC", ...)`).
9. **Q:** *(Calculation — Natural-Log MCD)* Three matched `ln`-cepstra frames (`K = 2`) have per-frame Euclidean errors `[0.5, 1.0, 0.0]`. Compute exact MCD in decibels using $\frac{10\sqrt{2}}{\ln 10} = 6.1419$. What would wrongly feeding raw `20 * log10(|S|)` MFCCs without $\ln(10)/20$ scaling multiply that number by?  
   **A:** Mean frame $L_2$ is $(0.5 + 1.0 + 0.0)/3 = 0.5$, yielding $\text{MCD} = 6.1419 \times 0.5 = \mathbf{3.0709\text{ dB}}$. Omitting the `ln(10)/20` conversion factor inflates MCD by $20 / \ln(10) = \mathbf{8.6859\times}$ (`~26.67 dB`).
10. **Q:** *(Calculation — RTF & Tail Latency)* A batch of `10` identical `2.0 s` requests returns `9` latencies at `40.0 ms` and `1` GC-stalled tail at `1400.0 ms`. Compute exact `mean_ms` and total `RTF` across the `20.0 s` audio batch.  
    **A:** Mean latency is $(9 \times 40 + 1400) / 10 = 1760 / 10 = \mathbf{176.0\text{ ms}}$ (`p99 = 1277.6 ms`, over `30x` above `p50 = 40.0 ms`!). Total compute time is `1.76 s` over `20.0 s` audio, giving overall $\text{RTF} = 1.76 / 20.0 = \mathbf{0.0880}$ (`11.36×` real time).

---

## 7. Verified Primary Sources

- [Mel-cepstral distance measure for objective speech quality assessment (Kubichek, 1993)](https://doi.org/10.1109/PACRIM.1993.407206) — Canonical MCD formula (`kubichek-mcd-1993`)
- [Bootstrap estimates for confidence intervals in ASR evaluation (Bisani & Ney, 2004)](https://doi.org/10.1109/ICASSP.2004.1326009) — Paired bootstrap CI test (`bisani-bootstrap-2004`)
- [UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022 (Saeki et al., 2022)](https://arxiv.org/abs/2204.02152) — Automatic neural MOS prediction (`saeki-utmos-2022`)
