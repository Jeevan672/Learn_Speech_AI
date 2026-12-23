# Chapter 17 — Speech AI Evaluation, Benchmarks & Production SLAs

> **Chapter Goal:** Replace *"it sounded great in my demo"* with statistically rigorous, automated scorecards—measuring **corpus WER / CER (`en`, `hi`, `te`)**, **text normalization & Unicode parity**, **DTW-aligned MCD**, **paired bootstrap confidence intervals**, **UTMOS**, **RTF**, **throughput**, and **`p50 / p95 / p99` tail latency SLAs** ([`labs/part_04/chapter_17_benchmark.py`](../../labs/part_04/chapter_17_benchmark.py)).  
> **Code Module:** [`src/speech_ai/phase4_prod/benchmark.py`](../../src/speech_ai/phase4_prod/benchmark.py) · **Notebook:** [`notebooks/04_production_speech_ai.ipynb`](../../notebooks/04_production_speech_ai.ipynb)

---

## Learning Objectives

By the end of Chapter 17, you will be able to:

1. **Beginner:** Explain in plain English why **a cool demo ≠ a reliable system**, what **corpus WER/CER**, **RTF**, **TTFB**, and **`p95/p99` tail latency** actually measure — and what they miss!
2. **Intermediate:** Slice accuracy per language (`en`, `hi`, `te` NFC), separate **mean vs. worst-case caller wait**, define **SLOs/SLAs**, spot **dataset leakage**, and run verified Python benchmark summaries.
3. **Advanced:** Derive **Kubichek MCD (`ln(10)/20` scaling)**, apply **Bisani & Ney paired bootstrap CIs**, and compare **human MOS vs. UTMOS** vs. objective DSP proxies.

---

> **A Real-World Moment:**
> Your boss tries your new voice assistant on a quiet laptop in English and loves it! You ship it Monday morning. By Tuesday afternoon, **1 in 10 callers waits `1.3 seconds` in awkward silence**, Telugu accuracy quietly collapsed, and a 2-word error rate change turned out to be pure luck on a tiny test set.
>
> **How do we know—with real math, not guesswork—whether a Speech AI model is actually ready for users?**

> **Why This Problem Matters:**
> A single headline benchmark score hides silent disasters: English traffic masks Hindi/Telugu failures, mean latency hides GC stalls that ruin live phone calls, and noisy test sets make random variance look like breakthroughs. Production teams ship only when **Accuracy, Quality, and Tail SLA** all pass together!

> **In Plain English (No Math Needed):**
> Think of Chapter 17 as your **Speech AI report card** across three simple questions:
> - **<abbr class="term-tip" tabindex="0" data-term="WER / CER (Corpus)" data-def="Total word (or character) edits summed across the whole dataset divided by total reference words (or characters) — never a naive average of per-clip percentages.">Did it hear right? (WER / CER)</abbr>:** Count total mistakes divided by total spoken words (or characters for agglutinative languages like Telugu!) **after** cleaning text (`NFC`, `$100` vs `"one hundred dollars"`).
> - **<abbr class="term-tip" tabindex="0" data-term="MOS / UTMOS / MCD" data-def="MOS is a 1–5 human naturalness rating; UTMOS predicts it with a neural model; MCD compares spectral envelope closeness in decibels.">Does it sound natural? (MOS / MCD)</abbr>:** Human listening scores (**MOS 1–5**) are gold; automatic proxies (**UTMOS**, **MCD**) catch regressions quickly between human tests.
> - **<abbr class="term-tip" tabindex="0" data-term="RTF & TTFB" data-def="Real-Time Factor = compute time / audio duration (<1 is faster than real time). TTFB = Time-to-First-Byte before the caller hears audio.">Is it fast for the *unluckiest* caller? (RTF, TTFB, p99)</abbr>:** Track **RTF** (faster than real time?), **TTFB** (how long until speech starts?), and **<abbr class="term-tip" tabindex="0" data-term="p95 / p99 Tail Latency" data-def="The 95th and 99th percentile response times — showing what the slowest 5% or 1% of callers actually wait, unlike misleading averages.">p95/p99</abbr>** (worst-case caller waits — **not** misleading averages!).

> **Everyday Analogy *(and Its Limit)*:**
> Think of **benchmarking** like **evaluating a pizza delivery fleet**: *average delivery time* looks fine at `20 min`, even if **1 in 10 orders arrives cold in `75 min`** (`p99`)! *(Limit: even great `WER` and `p99` don't guarantee a happy user—a single wrong digit in a bank OTP or robotic voice tone ruins real-world UX!)*

### Visual Evidence: Why Mean Latency Lies (`p50` vs. `Mean` vs. `p95` vs. `p99`)

<figure class="editorial-illustration">
  <img src="../assets/images/ch17_tail_latency_dist.svg" alt="Bar chart comparing p50 (40 ms), mean (176 ms), p95 (788 ms), and p99 (1277.6 ms) on nine 40 ms requests plus one 1400 ms stall">
  <figcaption><strong>Figure 17.1 — Real Output of <code>latency_percentiles()</code>:</strong> On <code>9</code> fast requests (<code>40 ms</code>) plus <code>1</code> slow garbage-collection stall (<code>1,400 ms</code>), the median looks blazing (<code>40.0 ms</code>) and the mean looks okay (<code>176.0 ms</code>)—yet <strong><code>p99 = 1,277.6 ms</code> (31.9× slower than <code>p50</code>!)</strong>. Voice SLAs must always guard <code>p95/p99</code> and <code>TTFB</code>.</figcaption>
</figure>

### The Three-Pillar Speech Evaluation Matrix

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
<figcaption><strong>Figure 17.2 — Three-Pillar Benchmark Matrix:</strong> Releases pass all three gates together: fair per-language accuracy with confidence intervals, perceptual+cepstral naturalness, and sub-real-time tail latency (plus DER from Ch. 16 for multi-speaker calls!).</figcaption>
</figure>

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Ready to separate corpus WER from utterance means, check SLO/SLA rules, inspect leakage, and run Python benchmarks?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Scoring Conventions, Fairness, SLOs & Python

### 1.1 Corpus WER/CER vs. Unweighted Utterance Mean (and Text Normalization)

Never report an unweighted average of per-clip error rates as **overall WER**! Suppose clip #1 has `1` word with `1` error (`100%`) and clip #2 has `99` words with `0` errors (`0%`):
- **Unweighted utterance mean:** `(1.0 + 0.0) / 2 = 50.0%` (**terribly distorted!**).
- **True corpus WER (`sum(edits) / sum(ref_words)`):** `1 / 100 = 1.0%`.

Always also verify:
- **Normalization parity:** Score `"one hundred dollars"` vs `"$100"` *after* identical normalization, and always apply **`NFC` Unicode normalization** (`Ch. 8`) before scoring Hindi (`hi`) or Telugu (`te`).
- **Slice across languages & accents:** English high-volume traffic hides Telugu (`te`) agglutinative suffix errors (`WER` explodes while `CER` tracks acoustic progress!).
- **Speaker-disjoint splits:** Never let the same speaker appear in both train and test (`Ch. 19`).
- **SLO vs. SLA:** An **SLO** (*Service-Level Objective*, e.g., internal target `p95 TTFB <= 450 ms, WER <= 8%`) guides engineering budgets; an **SLA** (*Service-Level Agreement*) is the contractual uptime/latency promise to customers.
- **Throughput vs. Concurrency:** One GPU might sustain `RTF = 0.05` (`20×` real time) single-stream yet choke on `32` concurrent WebSocket streams if batching queues stall!

### 1.2 Component Contract Table (`src/speech_ai/phase4_prod/benchmark.py`)

| Function | Inputs | Returned Fields & Structure | Production Role |
|---|---|---|---|
| **`mel_cepstral_distortion`** | `ref_audio`, `syn_audio`, `n_mfcc=13`, `ignore_c0=True`, `use_dtw=True` | Scalar `float` (dB; raises `ValueError` on empty audio) | MFCC-DTW proxy with `ln(10)/20` conversion + Kubichek `6.1419` scale |
| **`paired_bootstrap_eval`** | `references`, `hyps_baseline`, `hyps_candidate`, `metric` | `'baseline_corpus'`, `'candidate_corpus'`, `'mean_delta'`, `'ci_95'`, `'p_candidate_better'` | Corpus-level Bisani & Ney (2004) non-parametric significance test |
| **`benchmark_audio_pipeline`** | `fn`, `utterances`, `warmup=1` | `'mean_ms'`, `'p50_ms'`, `'p95_ms'`, `'p99_ms'`, `'rtf'`, `'throughput_x_realtime'` | Measures latency distribution excluding JIT warmup |
| **`generate_benchmark_summary`** | `asr_records` (`'lang'`, `'ref'`, `'hyp'`), `tts_metrics`, `system_perf` | `'asr_overall'`, `'asr_by_language'`, `'tts_quality'`, `'system_performance'` | Corpus `wer`/`cer` + `utterance_mean_wer`/`cer` per language |

### 1.3 Try It in Python (Expected Output Verified)

Compare **corpus vs. utterance mean** across `en`/`hi`/`te` and verify our exact `p50/p95/p99` tail numbers:

```python
from speech_ai.phase4_prod.benchmark import generate_benchmark_summary, latency_percentiles

recs = [
    {"lang": "en", "ref": "hello world", "hyp": "hello world"},
    {"lang": "hi", "ref": "नमस्ते दुनिया", "hyp": "नमस्ते दुनिया"},
    {"lang": "te", "ref": "ఈ మోడల్ బాగుంది", "hyp": "ఈ మోడల్ బాగుంద"},
]
summary = generate_benchmark_summary(recs)
print("overall:", summary["asr_overall"])
print("te slice:", summary["asr_by_language"]["te"])
print("tail:", {k: round(v, 1) for k, v in latency_percentiles([40.0] * 9 + [1400.0]).items()})
```

```output
overall: {'wer': 0.1429, 'cer': 0.0256, 'utterance_mean_wer': 0.1111, 'utterance_mean_cer': 0.0222, 'utterances': 3}
te slice: {'count': 1, 'wer': 0.3333, 'cer': 0.0667, 'utterance_mean_wer': 0.3333, 'utterance_mean_cer': 0.0667}
tail: {'mean_ms': 176.0, 'p50_ms': 40.0, 'p95_ms': 788.0, 'p99_ms': 1277.6}
```

### 1.4 Full CLI Lab

```bash
uv run python labs/part_04/chapter_17_benchmark.py --demo
```

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the formal Kubichek MCD derivation (why dropping ln(10)/20 inflates by 8.69×) and Bisani &amp; Ney paired bootstrap math?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — MCD Math, Paired Bootstrap & Neural MOS

### 2.1 Paired Bootstrap Resampling ([Bisani & Ney, 2004](https://doi.org/10.1109/ICASSP.2004.1326009))

Resample $N$ utterance IDs **with replacement** ($B = 500..2000$ iterations), keeping Baseline and Candidate paired on identical clips, and compute $\Delta_b = \text{WER}_B^{(b)} - \text{WER}_A^{(b)}$. Ship only when the `95%` CI lies strictly below `0.0`!
- **Worked `N = 5` trace:** Baseline `[0.20, 0.40, 0.00, 0.40, 0.20]` vs Candidate `[0.20, 0.20, 0.00, 0.20, 0.20]` gives paired deltas `[0.00, -0.20, 0.00, -0.20, 0.00]`, `mean_delta = -0.0776`, `p_candidate_better = 0.924`, and **`ci_95 = (-0.16, 0.0)`** — warning honestly that even a `33%` drop on 5 clips is statistically inconclusive!

### 2.2 Mel-Cepstral Distortion ([Kubichek, 1993](https://doi.org/10.1109/PACRIM.1993.407206)) & UTMOS ([Saeki et al., 2022](https://arxiv.org/abs/2204.02152))

$$\text{MCD} = \frac{10 \sqrt{2}}{\ln 10} \, \frac{1}{T} \sum_{t=1}^{T} \sqrt{\sum_{k=1}^{K} \bigl(c_{t,k}^{\text{ref}} - c_{t,k}^{\text{syn}}\bigr)^2}$$

- With `ln`-scale cepstra ($\frac{10\sqrt{2}}{\ln 10} = \mathbf{6.1419}$), 3 matched `K = 2` frames with Euclidean errors `[0.5, 1.0, 0.0]` average `0.5`, giving exact **$\text{MCD} = 6.1419 \times 0.5 = \mathbf{3.0709\text{ dB}}$**. *(Note: our pure-Python helper uses Slaney-Mel MFCCs + DTW, serving as a consistent MFCC-DTW proxy; human **MOS 1–5** remains the gold standard, while **UTMOS** predicts it from frozen SSL encoders.)*

<details class="quiz-answer">
<summary>Derivation — Why Dropping ln(10) / 20 Inflates librosa MCD by 8.69×</summary>
<div class="quiz-answer-body">
<p>In Kubichek (1993), spectral log-magnitude uses natural logarithm \(\ln |S|\), where \(\text{MCD} = \frac{10\sqrt{2}}{\ln 10} \lVert c^{\text{ref}} - c^{\text{syn}}\rVert_2\). By contrast, standard power spectrograms store \(10\log_{10}(|S|^2) = 20\log_{10}|S| = \frac{20}{\ln 10} \ln|S| \approx 8.6859 \ln|S|\). Feeding raw <code>20 * log10</code> MFCCs without pre-multiplying by \(\frac{\ln 10}{20} = 0.115129\) inflates every cepstral delta and the resulting MCD score by <strong>8.69&times;</strong>!</p>
</div>
</details>

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Where This Connects Next

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">CI Release Gates</div>
    <strong>Preventing Silent Regressions</strong>
    Block model deploys if Telugu CER regresses or `p95` TTFB crosses your SLO budget.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">TTS Quality Audits (Ch. 12–15)</div>
    <strong>Objective + Human Loops</strong>
    Use DTW-MCD and UTMOS on every nightly run, reserving human MOS panels for final release candidates.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Next Step (Ch. 18)</div>
    <strong>Making It Fast &amp; Small</strong>
    Once you can measure `RTF` and `p99`, Chapter 18 shrinks models with INT8 and dynamic batching!
  </div>
</div>

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>Corpus WER / CER</dt><dd>Sum of edit distances divided by total reference words/characters across the entire test set.</dd></div>
  <div class="glossary-card"><dt>Paired Bootstrap CI</dt><dd>Non-parametric resampling keeping systems paired on identical clips to test statistical significance.</dd></div>
  <div class="glossary-card"><dt>MCD (dB)</dt><dd>Mel-Cepstral Distortion between DTW-aligned natural-log spectral envelopes (lower is closer).</dd></div>
  <div class="glossary-card"><dt>MOS / UTMOS</dt><dd>Human 1–5 naturalness score vs. SSL-based neural predictor trained on VoiceMOS ratings.</dd></div>
  <div class="glossary-card"><dt>RTF vs. TTFB</dt><dd>Compute time divided by audio length vs. wait until the user hears the first audio byte.</dd></div>
  <div class="glossary-card"><dt>SLO / SLA &amp; p99</dt><dd>Internal target vs. customer contract guarding worst-case 99th-percentile tail latency.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Read Figure 17.1:** In 2 plain sentences, explain why a voice team shipping with `"mean latency = 176 ms"` can still have angry callers hanging up!
2. <span class="tier-badge tier-intermediate">Intermediate</span> **DTW vs. Naive Truncation:** Time-stretch a vowel by `15%` and compare `mel_cepstral_distortion(..., use_dtw=True)` vs `use_dtw=False`.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Language Slicing:** Run `generate_benchmark_summary` on mixed `en`/`hi`/`te` records and note how one Telugu suffix error moves `WER` vs `CER`.
4. <span class="tier-badge tier-advanced">Advanced</span> **Sample Size & Significance:** Shrink `paired_bootstrap_eval` from `20` utterances to `4` holding mean delta fixed and observe the `95%` CI cross `0.0`.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can raw waveform SNR drop catastrophically even when a TTS vocoder sounds natural to human ears?  
   **A:** Phase shifts invert sample signs without changing spectral envelope magnitude; ears are mostly phase-insensitive over short windows while sample MSE explodes.
2. **Q:** Why does canonical MCD skip $c_0$ (`ignore_c0=True`) and align frames with DTW?  
   **A:** $c_0$ measures overall loudness rather than timbre, and DTW absorbs minor speaking-rate shifts.
3. **Q:** When should you trust **paired bootstrap resampling** over raw test-set averages?  
   **A:** Always—especially on `100–500` clips, because pairing preserves clip difficulty and checks if the `95%` CI excludes `0.0`.
4. **Q:** Why does **CER** diagnose Telugu (`te`) ASR changes better than **WER** alone?  
   **A:** Telugu's agglutination creates long multi-morpheme words where a 1-character slip fails the entire word (`WER = 1.0`), masking real acoustic gains visible in `CER`.
5. **Q:** What makes **UTMOS** stronger than basic SNR on neural vocoders?  
   **A:** UTMOS uses SSL features trained directly on human VoiceMOS ratings, detecting metallic buzz and prosody flaws invisible to SNR.
6. **Q:** If a bot boasts `RTF = 0.2` on `10 s` chunks, can a live caller still feel sluggish lag?  
   **A:** Yes—waiting to buffer `10 s` forces a `10 s` **TTFB** even though compute only takes `2 s`. Optimize **both** `TTFB` and `RTF < 1`.
7. **Q:** Why do production SLAs track **`p95/p99` latency** instead of averages?  
   **A:** Tail outliers govern worst-case caller stalls, WebSocket timeouts, and queue cascades under burst load.
8. **Q:** What silent bug corrupts multilingual WER reporting across Hindi and Telugu?  
   **A:** Comparing raw `NFD` vs. `NFC` Unicode counts visually identical words (`क़`, `కై`) as character errors unless both sides run `NFC` normalization first.
9. **Q:** *(Calculation — Natural-Log MCD)* Three matched `ln`-cepstra frames (`K = 2`) have Euclidean errors `[0.5, 1.0, 0.0]`. Compute MCD using `6.1419`, and note the inflation factor if omitting `ln(10)/20`.  
   **A:** Mean distance = `0.5` $\implies \text{MCD} = 6.1419 \times 0.5 = \mathbf{3.0709\text{ dB}}$. Omitting `ln(10)/20` inflates MCD by **`8.6859×`** (`~26.67 dB`).
10. **Q:** *(Calculation — RTF & Tail Latency)* `10` requests of `2.0 s` audio return `9 × 40 ms + 1 × 1400 ms`. Compute `mean_ms` and total `RTF`.  
    **A:** `mean_ms = 1760 / 10 = 176.0 ms` (`p99 = 1277.6 ms`). Total compute `1.76 s / 20.0 s` audio gives `RTF = 0.0880` (`11.36×` real time).

---

> **Chapter Summary & Key Takeaways:**
> - **Measure all three pillars:** Corpus `WER/CER` (per language, `NFC`!), perceptual/cepstral quality (`MCD`/`UTMOS`/human `MOS`), and tail SLA (`RTF`, `TTFB`, `p95/p99`).
> - **Don't trust small demos:** Use paired bootstrap CIs before shipping changes.
> - **Next step:** In **Chapter 18**, we make slow models small, batched, and observable using **INT8 quantization, dynamic batching, FastAPI & Prometheus**!

## 7. Further Reading & Verified Research Sources

**Primary Research Papers (Advanced):**
- [Kubichek (1993) — MCD](https://doi.org/10.1109/PACRIM.1993.407206) (`kubichek-mcd-1993`) · [Bisani & Ney (2004) — Paired Bootstrap](https://doi.org/10.1109/ICASSP.2004.1326009) (`bisani-bootstrap-2004`) · [UTMOS (Saeki et al., 2022)](https://arxiv.org/abs/2204.02152) (`saeki-utmos-2022`)
