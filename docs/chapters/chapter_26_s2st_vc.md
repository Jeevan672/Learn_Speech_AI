# Chapter 26 — Speech-to-Speech Translation & Voice Conversion: S2ST, Seamless & kNN-VC

> **Chapter Goal:** Build direct **speech-to-speech translation (`S2ST`)** and **training-free voice conversion (`kNN-VC`)** systems—analyzing **cascaded (`ASR -> MT -> TTS`) error compounding & latency** vs. **direct discrete-unit translation** (`Translatotron`, `Lee et al., 2021`, `SeamlessM4T`), implementing **`kNN-VC`** cosine timbre transfer, and quantifying **prosody & pitch-contour preservation** (`labs/part_07/chapter_26_s2st_vc.py`).  
> **Code Module:** [`src/speech_ai/phase7_understanding/s2st_vc.py`](../../src/speech_ai/phase7_understanding/s2st_vc.py)

---

## Learning Objectives

By the end of Chapter 26, you will understand how direct speech-to-speech systems work:

1. Quantify **cascaded (`ASR -> MT -> TTS`) error propagation and latency** vs. **direct S2ST** (`Translatotron`, [Jia et al., 2019](https://arxiv.org/abs/1904.06037); [SeamlessM4T, Barrault et al., 2023](https://arxiv.org/abs/2308.11596)).
2. Explain why predicting **discrete SSL/semantic units** ([Lee et al., 2021](https://arxiv.org/abs/2107.05604)) dramatically simplifies direct S2ST training compared to regressing raw continuous spectrograms.
3. Implement training-free **kNN-VC** ([Baas et al., 2023](https://arxiv.org/abs/2305.18975)) swapping speaker timbre via nearest-neighbor SSL frame lookup while preserving source timing and cadence.
4. Distinguish cross-lingual **expressive streaming dubbing** ([Seamless, Barrault et al., 2023](https://arxiv.org/abs/2312.05187)) from monolingual voice cloning, and measure **log-$F_0$ Pearson correlation** + **semitone RMSE**.

> **In Plain English (No Math Needed):**
> Want someone speaking Telugu to be heard fluently in English — *in their own voice*? This chapter compares two ways to cross languages and swap voices:
> - **Cascaded (`ASR → Translate → TTS`):** Easy to debug because you can read the intermediate text, but mistakes snowball across three separate hops and add delay.
> - **Direct Speech-to-Speech & kNN-VC:** Skip straight from source audio units to target audio units — and with **kNN-VC**, swap any speaker's voice without retraining by simply matching each sound snippet to the closest-sounding piece from the target speaker's recordings!

---

## 1. Cascaded Pipelines vs. Direct Speech-to-Speech Translation

Suppose you want live **Hindi-to-English** or **Telugu-to-English** voice interpretation preserving the speaker's emotion and timing:

- **Cascaded Pipeline (`ASR -> MT -> TTS`):** Transcribes source speech to text, translates text, then synthesizes target speech. Strong for high-resource languages because each module benefits from huge standalone text/speech corpora—**but** pays three serial latencies, compounds transcription errors into translation errors, and discards **prosody, laughter, hesitation, and unwritten tonal emphasis** at the intermediate text bottleneck!
- **Direct S2ST (`Translatotron` -> Discrete-Unit S2ST -> `Seamless`):** Maps source acoustic features straight into target spectrograms or discrete semantic speech units (`DiscreteUnitS2ST`), unlocking **lower latency**, **zero text dependency** (vital for unwritten dialects!), and **direct prosody preservation**—while requiring careful multilingual paired-audio curation.

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch26-s2st-title fig-ch26-s2st-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch26-s2st-title">Cascaded vs. Direct Discrete-Unit S2ST and kNN Voice Conversion</title>
  <desc id="fig-ch26-s2st-desc">Top row shows cascaded ASR to MT to TTS with error compounding and lost prosody; bottom row shows direct discrete-unit S2ST translating source audio frames to target semantic units decoded with preserved speaker timbre and prosody.</desc>
  <defs>
    <marker id="t26-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="t26-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#t26-arr)" x1="176" y1="54" x2="216" y2="54"/>
  <line class="ef-edge" marker-end="url(#t26-arr)" x1="366" y1="54" x2="406" y2="54"/>
  <line class="ef-edge" marker-end="url(#t26-arr)" x1="556" y1="54" x2="596" y2="54"/>
  <line class="ef-edge-accent" marker-end="url(#t26-arr-acc)" x1="176" y1="142" x2="246" y2="142"/>
  <line class="ef-edge-accent" marker-end="url(#t26-arr-acc)" x1="486" y1="142" x2="556" y2="142"/>
  <rect class="ef-card" x="16" y="24" width="160" height="60" rx="8"/>
  <text class="ef-eyebrow" x="96" y="46" text-anchor="middle">CASCADED</text>
  <text class="ef-title" x="96" y="68" text-anchor="middle">Source Speech</text>
  <rect class="ef-card" x="216" y="24" width="150" height="60" rx="8"/>
  <text class="ef-title" x="291" y="52" text-anchor="middle">ASR (220 ms)</text>
  <text class="ef-mono" x="291" y="70" text-anchor="middle">Drops prosody</text>
  <rect class="ef-card" x="406" y="24" width="150" height="60" rx="8"/>
  <text class="ef-title" x="481" y="52" text-anchor="middle">MT (90 ms)</text>
  <text class="ef-mono" x="481" y="70" text-anchor="middle">Error cascades</text>
  <rect class="ef-card" x="596" y="24" width="208" height="60" rx="8"/>
  <text class="ef-title" x="700" y="52" text-anchor="middle">TTS (160 ms)</text>
  <text class="ef-mono" x="700" y="70" text-anchor="middle">Total: 470 ms | 20.5% err</text>
  <rect class="ef-card-accent" x="16" y="112" width="160" height="60" rx="8"/>
  <text class="ef-eyebrow-accent" x="96" y="134" text-anchor="middle">DIRECT S2ST</text>
  <text class="ef-title" x="96" y="156" text-anchor="middle">SSL / Mel Frames</text>
  <rect class="ef-card-accent" x="246" y="112" width="240" height="60" rx="8"/>
  <text class="ef-title" x="366" y="140" text-anchor="middle">Speech-to-Unit Transformer</text>
  <text class="ef-mono" x="366" y="158" text-anchor="middle">Cross-attn reordering (240 ms)</text>
  <rect class="ef-card-link" x="556" y="112" width="248" height="60" rx="8"/>
  <text class="ef-title" x="680" y="140" text-anchor="middle">Unit Vocoder + Spk Timbre</text>
  <text class="ef-mono" x="680" y="158" text-anchor="middle">kNN-VC / Unit HiFi-GAN</text>
</svg>
<figcaption><strong>Figure 26.1 — Cascaded vs. Direct Speech-to-Speech Translation:</strong> Direct unit-based S2ST eliminates the intermediate text bottleneck, lowering sequential latency while preserving non-verbal prosody and target-language reordering via encoder–decoder cross-attention.</figcaption>
</figure>

---

## 2. Worked Numerical Hand-Traces

### 2.1 Cascaded Latency & Compounded Error Rate (`CascadedS2STBudget`)

Given stage latencies `(220, 90, 160) ms` vs. direct S2ST `240 ms`, and independent stage error rates `(ASR=0.08, MT=0.10, TTS=0.04)`:

- **Total Cascaded Latency:** $220 + 90 + 160 = \mathbf{470.0\text{ ms}}$ (`230.0 ms` slower than `240.0 ms` direct S2ST!).
- **Clean End-to-End Probability:** $(1 - 0.08)(1 - 0.10)(1 - 0.04) = 0.92 \times 0.90 \times 0.96 = \mathbf{0.7949}$.
- **Compounded Error Rate:** $1 - 0.7949 = \mathbf{0.2051}$ (**`20.51%`**) — even though *every* individual module is `>= 90%` accurate! *(Real stages are often correlated on noisy audio, so this independent formula serves as a clear illustrative baseline.)*

### 2.2 Training-Free `kNN-VC` Cosine Retrieval (`k = 2`)

Given 2 source SSL frames and a 4-frame target-speaker feature pool (`knn_voice_conversion`):

$$
X_{\text{src}} = \begin{bmatrix} 1.0 & 0.0 \\ 0.0 & 1.0 \end{bmatrix}, \qquad
P_{\text{tgt}} = \begin{bmatrix} 0.9 & 0.1 \\ 0.8 & 0.2 \\ 0.1 & 0.9 \\ 0.0 & 1.0 \end{bmatrix}
$$

1. **Row 0 (`[1, 0]`):** Highest cosine similarities belong to pool indices **`[0, 1]`** (`[0.9, 0.1]` and `[0.8, 0.2]`). Averaging them yields **`[0.85, 0.15]`**!
2. **Row 1 (`[0, 1]`):** Highest cosine similarities belong to pool indices **`[3, 2]`** (`[0.0, 1.0]` and `[0.1, 0.9]`). Averaging them yields **`[0.05, 0.95]`**!
3. **Overall Mean Top-`k` Cosine Similarity:** **`0.9895`**.

Because `kNN-VC` matches *phonetically similar* frames in the target speaker's own recorded WavLM pool—then passes those swapped vectors to a HiFi-GAN vocoder—it requires **zero speaker-adaptation fine-tuning**!

### 2.3 Prosody Preservation Check (`compute_prosody_preservation`)
Compare source contour `[100, 150, 200, 0] Hz` (last frame unvoiced) vs. an octave-shifted target voice `[200, 300, 400, 0] Hz`:
- Voiced frames evaluated: `3` (unvoiced `0 Hz` frames excluded!).
- **Log-$F_0$ Pearson $r$:** **`1.0000`** (perfect relative intonation contour preservation despite different vocal register!).
- **Semitone RMSE:** $12 \cdot \log_2(2) = \mathbf{12.0000\text{ semitones}}$ (exact 1-octave speaker register shift!).

---

## 3. Layer & Component Contract Table (`phase7_understanding/s2st_vc.py`)

| Module / Function | Input Shapes / Types | Output Shapes / Fields | Key Property |
|---|---|---|---|
| **`CascadedS2STBudget`** | Stage ms + error rates | `cascaded_latency_ms`, `cascaded_compounded_error_rate` | Illustrates serial latency + error compounding |
| **`DiscreteUnitS2ST`** | `src [B, T, D]`, `tgt_units [B, U]` | `logits [B, U, V_u]`, `memory`, `loss` | Encoder–decoder cross-attention handles non-monotonic word order (`Ch. 5`) |
| **`knn_voice_conversion`** | `src (T, D)`, `pool (N, D)`, `k` | `converted (T, D)`, `neighbor_indices`, `mean_cosine_sim` | Deterministic cosine top-`k` replacement |
| **`compute_prosody_preservation`** | `src_f0`, `out_f0`, optional energy | `voiced_frames`, `log_f0_pearson_r`, `semitone_rmse` | Register-invariant contour correlation + pitch shift RMSE |

---

## 4. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase7_understanding/s2st_vc.py`](../../src/speech_ai/phase7_understanding/s2st_vc.py) and run the lab demo:

```bash
uv run python labs/part_07/chapter_26_s2st_vc.py --demo
```

---

## 5. Guided Exercises

1. **Error-Budget Sensitivity:** Reduce `asr_err_rate` in `CascadedS2STBudget` from `0.08` down to `0.02` while leaving `mt_err_rate = 0.10` and `tts_err_rate = 0.04`. Notice why MT becomes the dominant bottleneck!
2. **Choice of `k` in `kNN-VC`:** Compare `k = 1` vs. `k = 4` vs. `k = 8` on noisy random feature pools—explain why too-small `k` sounds grainy while too-large `k` over-smooths consonants.
3. **Direct Unit Translation Overfit Sanity Test:** Train `DiscreteUnitS2ST` for `25` steps on a fixed reversed sequence pair `(src, tgt_units)` and verify cross-attention greedy decoding reconstructs `tgt_units`.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can direct S2ST beat cascaded `ASR -> MT -> TTS` for unwritten languages or expressive dialogue?  
   **A:** Direct S2ST bypasses intermediate text (supporting oral-only languages) and avoids discarding prosodic emphasis, emotion, and timing cues at the ASR text boundary.
2. **Q:** Why did discrete-unit S2ST ([Lee et al., 2021](https://arxiv.org/abs/2107.05604)) outperform continuous spectrogram regression (`Translatotron` v1)?  
   **A:** Cross-entropy over discrete SSL semantic clusters avoids blurry MSE averaging across multiple valid acoustic realizations and speaker pitches.
3. **Q:** Why can `kNN-VC` convert an unseen speaker's voice without training a speaker encoder or fine-tuning?  
   **A:** Self-supervised features like WavLM already cluster phonetically identical frames across speakers; replacing each source frame with the target speaker's nearest SSL neighbors preserves content while directly transplanting target acoustic timbre.
4. **Q:** Why does `kNN-VC` fail on very short target reference clips (`< 5 s`)?  
   **A:** A tiny matching pool lacks phonetic coverage of rare consonants and vowels, forcing nearest-neighbor lookup to pick mismatched target phonemes and slurring articulation.
5. **Q:** Why does **log-$F_0$ Pearson correlation** stay `1.0` even when a male voice (`100–200 Hz`) is converted to a female voice (`200–400 Hz`)?  
   **A:** Pearson correlation is invariant to additive shifts in log-pitch ($\ln(2f) = \ln f + \ln 2$), measuring *relative intonation contour* separately from *absolute pitch register*.
6. **Q:** How does *SeamlessExpressive* ([Barrault et al., 2023](https://arxiv.org/abs/2312.05187)) handle cross-lingual word reordering during *streaming* interpretation?  
   **A:** It uses **EMMA** (Efficient Monotonic Multihead Attention) wait-k style streaming policies that wait briefly for sufficient source context before committing translated units.
7. **Q:** What is the core safety requirement whenever deploying voice-conversion or cross-lingual voice-cloning systems?  
   **A:** Explicit speaker consent verification, provenance watermarking, and abuse monitoring—mirroring Chapter 15's safeguards (`consent.py`).
8. **Q:** Why does **speech-to-speech translation** fundamentally require non-monotonic cross-attention rather than strict monotonic CTC (`Ch. 4`–`5`)?  
   **A:** Languages differ in clause order (e.g., verb-final Hindi/Telugu `SOV` -> English `SVO`); target translated audio must reorder content relative to source audio time.
9. **Q:** *(Calculation — Compounded Cascaded Error)* Compute clean end-to-end probability and compounded error rate if `ASR = 0.05`, `MT = 0.12`, and `TTS = 0.03` (independent stage assumption).  
   **A:** Clean $= 0.95 \times 0.88 \times 0.97 = \mathbf{0.8109}$, giving compounded error rate $1 - 0.8109 = \mathbf{0.1891}$ (`18.91%`).
10. **Q:** *(Calculation — Register Shift in Semitones)* A speaker's fundamental frequency doubles from `120 Hz` to `240 Hz` across every voiced frame. What is the exact semitone RMSE?  
    **A:** $12 \cdot \log_2(240 / 120) = 12 \cdot \log_2(2) = \mathbf{12.0\text{ semitones}}$ (one octave).

---

## 7. Verified Primary Sources

- [Jia et al. (2019) — Direct speech-to-speech translation with a sequence-to-sequence model (Translatotron)](https://arxiv.org/abs/1904.06037) (`translatotron-2019`)
- [Lee et al. (2021) — Direct speech-to-speech translation with discrete units](https://arxiv.org/abs/2107.05604) (`lee-discrete-s2st-2021`)
- [Barrault et al. (2023) — SeamlessM4T: Massively Multilingual & Multimodal Machine Translation](https://arxiv.org/abs/2308.11596) (`seamlessm4t-2023`)
- [Barrault et al. (2023) — Seamless: Multilingual Expressive and Streaming Speech Translation](https://arxiv.org/abs/2312.05187) (`seamless-2023`)
- [Baas, van Niekerk, & Kamper (2023) — Voice Conversion With Just Nearest Neighbors (kNN-VC)](https://arxiv.org/abs/2305.18975) (`knn-vc-2023`)
