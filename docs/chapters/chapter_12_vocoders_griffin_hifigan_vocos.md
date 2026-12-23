# Chapter 12 — Vocoders: From Griffin–Lim Phase Retrieval to WaveNet, HiFi-GAN & Vocos

> **Chapter Goal:** Complete the classic 3-stage TTS pipeline (**Ch. 10 Text → Ch. 11 Mel → Ch. 12 Audio!**) by understanding the **missing-phase problem**—hear **real zero-phase buzz vs. 32-iteration Griffin–Lim** side by side on actual speech, compare **WaveNet**, **WaveGlow**, **HiFi-GAN (`MRF + MPD`)**, and Fourier-domain **Vocos**, and inspect exact odd-stride `ConvTranspose1d` arithmetic ([`labs/part_03/chapter_12_vocoders.py`](../../labs/part_03/chapter_12_vocoders.py)).  
> **Code Module:** [`src/speech_ai/phase3_tts/vocoder.py`](../../src/speech_ai/phase3_tts/vocoder.py) · **Diagram:** [`diagrams/08-hifigan.html`](../../diagrams/08-hifigan.html) · **Notebook:** [`notebooks/03_tts_text_to_speech.ipynb`](../../notebooks/03_tts_text_to_speech.ipynb)

---

## Learning Objectives

By the end of Chapter 12, you will be able to:

1. **Beginner:** Explain in plain English why **you can't hear a Mel spectrogram directly**, hear the real difference between **zero phase (buzzy!)** and **Griffin–Lim phase recovery**, and trace the evolution from **Griffin–Lim → WaveNet → HiFi-GAN → Vocos**.
2. **Intermediate:** Inspect the measured **32-iteration Spectral Convergence curve**, verify **odd-stride `ConvTranspose1d` arithmetic** (`(4, 4, 5)` → `80×`), trace **`PeriodDiscriminator2D` reflect padding**, and benchmark `TinyHiFiGANGenerator` vs. `TinyVocosHead`.
3. **Advanced:** Explain why zero phase causes hop-rate impulse clicks, why coprime periods `[2, 3, 5, 7, 11]` catch periodic glottal flaws, and why **Vocos** eliminates transposed-conv checkerboard aliasing.

---

> **A Real-World Moment:**
> Press play on the three real clips below — all generated from the exact same sentence (*"Speech synthesis turns text into sound."*). Clip 1 is the original speech. Clip 2 keeps the **100% exact STFT magnitude** but sets **phase = 0 everywhere**. Clip 3 runs our repository's **real `griffin_lim_vocoder(n_iter=32)`** from random phase!

<div class="audio-demo-card">
  <div class="audio-demo-head">
    <strong>1. Original Speech (Reference Waveform)</strong>
    <span class="audio-demo-meta">16 kHz · mono · 2.59 s (81 KB)</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch12_orig_speech.wav">▶ Original</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch12_orig_speech.wav">Download <a href="../assets/audio/ch12_orig_speech.wav">ch12_orig_speech.wav</a>.</audio>
  <div class="audio-demo-head" style="margin-top:0.75rem;">
    <strong>2. Same Magnitude, Zero Phase (<code>istft_from_scratch</code>, φ = 0)</strong>
    <span class="audio-demo-meta">2.59 s (81 KB) — hear the robotic buzz!</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch12_zero_phase.wav">▶ Zero Phase</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch12_zero_phase.wav">Download <a href="../assets/audio/ch12_zero_phase.wav">ch12_zero_phase.wav</a>.</audio>
  <div class="audio-demo-head" style="margin-top:0.75rem;">
    <strong>3. Real <code>griffin_lim_vocoder(n_iter=32)</code> (SC: 0.6235 → 0.1736)</strong>
    <span class="audio-demo-meta">2.58 s (80 KB) — buzz mostly gone, slight metallic echo</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch12_griffin_lim.wav">▶ Griffin–Lim</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch12_griffin_lim.wav">Download <a href="../assets/audio/ch12_griffin_lim.wav">ch12_griffin_lim.wav</a>.</audio>
</div>

> **Why This Problem Matters:**
> Remember Chapter 11: acoustic models like FastSpeech 2 only paint an `80`-bin **magnitude** Mel spectrogram—which **discards all phase information and compresses linear frequency resolution**! A **<abbr class="term-tip" tabindex="0" data-term="Vocoder" data-def="Short for 'voice coder' — converts an acoustic spectrogram (or speech features) back into a playable 1D audio waveform.">vocoder</abbr>** is the final stage that turns that silent picture back into realistic air-pressure waves.

> **In Plain English (No Math Needed):**
> - **Sheet music → Orchestra:** FastSpeech 2 writes the sheet music; the **vocoder** is the orchestra that plays it!
> - **Four generations in one line:**
>   1. **Griffin–Lim (1984):** Guesses missing timing mathematically — fast, zero neural training, slightly hollow/metallic.
>   2. **WaveNet (2016):** Draws one audio sample at a time — natural, *but* painfully slow (`16,000` steps per second!).
>   3. **HiFi-GAN (2020):** Draws the whole clip in parallel while prime-period critics check pitch realism — studio quality, real time!
>   4. **Vocos (2023):** Predicts frequency waves directly and runs one analytic inverse FFT — crisp, zero checkerboard whine, blazing fast!

> **Everyday Analogy:**
> Imagine reading a **grayscale thermal photo** of ocean waves — you see *how tall* the waves are at each frequency, **but** you lost *where each wave crest lines up* (**phase**). Setting every crest to `0` forces all ripples to slam together at the exact same beat (robotic buzz!). A neural vocoder learns to align natural-sounding crests seamlessly across every overlapping window!

### Measured Griffin–Lim Convergence on the Real Clip Above

<figure class="editorial-illustration">
  <img src="../assets/images/ch12_griffin_lim_sc_curve.svg" alt="Measured Griffin-Lim spectral convergence curve over 32 iterations dropping from 0.6235 to 0.1736">
  <figcaption><strong>Figure 12.1 — Measured Spectral Convergence on <code>ch12_orig_speech.wav</code>:</strong> Plotted directly from <code>griffin_lim_vocoder(..., n_fft=512, hop_length=128, n_iter=32)</code>. Notice the steep drop in the first 5 iterations (<code>0.624 → 0.283</code>) followed by a diminishing tail (<code>0.174</code> at step 31) because alternating projections onto a fixed-magnitude constraint never guarantee reaching <code>0.0</code> from random phase.</figcaption>
</figure>

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Want to compare HiFi-GAN vs. Vocos architectures, verify odd-stride ConvTranspose1d arithmetic, and run the lab benchmark?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Classical Phase Recovery & Neural Vocoders

### 1.1 Vocoder Evolution at a Glance

| Vocoder | Year | Mechanism | Fidelity / Latency Trade-Off |
|---|---|---|---|
| **Griffin–Lim** ([1984](https://doi.org/10.1109/TASSP.1984.1164317)) | 1984 | Alternating `iSTFT → STFT` projection keeping target `|S|` | Zero training needed; faint metallic phase reverberation |
| **WaveNet** ([van den Oord et al., 2016](https://arxiv.org/abs/1609.03499)) | 2016 | Sample-by-sample causal dilated gated Conv1d | High naturalness; slow $O(N_{\text{samples}})$ autoregressive loop |
| **WaveGlow** ([Prenger et al., 2018](https://arxiv.org/abs/1811.00002)) | 2018 | Parallel invertible normalizing flow warping noise | Parallel GPU synthesis; large memory footprint (`~87M` params) |
| **HiFi-GAN** ([Kong et al., 2020](https://arxiv.org/abs/2010.05646)) | 2020 | **Transposed-Conv + MRF + MPD/MSD + Mel L1** | High fidelity, compact footprint, fast real-time synthesis |
| **Vocos** ([Siuzdak, 2023](https://arxiv.org/abs/2306.00814)) | 2023 | ConvNeXt predicts complex STFT bins $\to$ analytic `iSTFT` | Zero transposed-conv checkerboard hiss; very fast CPU/GPU! |

### 1.2 Time-Domain (HiFi-GAN) vs. Fourier-Domain (Vocos)

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch12-mpd-title fig-ch12-mpd-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch12-mpd-title">Two Neural Vocoding Paradigms: HiFi-GAN Time Upsampling vs. Vocos Direct Fourier iSTFT</title>
  <desc id="fig-ch12-mpd-desc">Compares HiFi-GAN ConvTranspose1d plus MRF time-domain upsampling checked by 2D coprime Multi-Period Discriminator grids against Vocos ConvNeXt predicting magnitude and cos/sin phase directly at frame rate followed by single-step analytical iSTFT.</desc>
  <defs>
    <marker id="vc-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="vc-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#vc-arr)" x1="176" y1="98" x2="220" y2="56"/>
  <line class="ef-edge-accent" marker-end="url(#vc-arr-acc)" x1="176" y1="98" x2="220" y2="142"/>
  <line class="ef-edge" marker-end="url(#vc-arr)" x1="496" y1="54" x2="546" y2="54"/>
  <line class="ef-edge-accent" marker-end="url(#vc-arr-acc)" x1="496" y1="142" x2="546" y2="142"/>
  <rect class="ef-card" x="16" y="54" width="160" height="88" rx="8"/>
  <text class="ef-eyebrow" x="96" y="76" text-anchor="middle">ACOUSTIC MEL</text>
  <text class="ef-title" x="96" y="100" text-anchor="middle">[B, 80, T]</text>
  <text class="ef-mono" x="96" y="120" text-anchor="middle">~10 ms frames</text>
  <rect class="ef-card" x="224" y="16" width="272" height="72" rx="8"/>
  <text class="ef-eyebrow" x="360" y="36" text-anchor="middle">TIME-DOMAIN (HIFI-GAN)</text>
  <text class="ef-title" x="360" y="56" text-anchor="middle">ConvTranspose1d + MRF</text>
  <text class="ef-mono" x="360" y="74" text-anchor="middle">256x upsample · MPD p=(2,3,5,7,11)</text>
  <rect class="ef-card-accent" x="224" y="106" width="272" height="72" rx="8"/>
  <text class="ef-eyebrow-accent" x="360" y="126" text-anchor="middle">FOURIER-DOMAIN (VOCOS)</text>
  <text class="ef-title" x="360" y="146" text-anchor="middle">ConvNeXt ➔ Mag &amp; Phase</text>
  <text class="ef-mono" x="360" y="164" text-anchor="middle">stays at 10 ms resolution!</text>
  <rect class="ef-card" x="550" y="16" width="254" height="72" rx="8"/>
  <text class="ef-title" x="677" y="46" text-anchor="middle">Direct Waveform Samples</text>
  <text class="ef-mono" x="677" y="66" text-anchor="middle">tanh(ConvPost) -> 22 kHz PCM</text>
  <rect class="ef-card-link" x="550" y="106" width="254" height="72" rx="8"/>
  <text class="ef-title" x="677" y="136" text-anchor="middle">Single Analytic iSTFT</text>
  <text class="ef-mono" x="677" y="156" text-anchor="middle">Zero checkerboard artifacts!</text>
</svg>
<figcaption><strong>Figure 12.2 — Time-Domain vs. Fourier-Domain Neural Vocoding:</strong> HiFi-GAN (top, <a href="../diagrams-view/08-hifigan.html">08-hifigan.html</a>) upsamples all the way to raw sample rate using transposed convolutions and MRF blocks, checked by 2D coprime period critics. Vocos (bottom) stays at compact frame rate and predicts complex STFT bins for one analytic <code>torch.istft</code>—avoiding transposed-conv checkerboard aliasing completely!</figcaption>
</figure>

### 1.3 Try It in Python (Expected Output Verified)

```python
import torch

# 1. Exact HiFi-GAN ConvTranspose1d stride math (k=2s, pad=(s+1)//2, out_pad=s%2)
L = 10
for s in (4, 4, 5):
    k, p, op = 2 * s, (s + 1) // 2, s % 2
    L = (L - 1) * s - 2 * p + k + op
    print(f"stride={s} k={k} pad={p} out_pad={op} -> L={L}")

# 2. PeriodDiscriminator2D(period=3) reflect-pad folding on L=10
x = torch.arange(10, dtype=torch.float32)
xp = torch.nn.functional.pad(x.view(1, 1, 10), (0, 2), mode="reflect").view(4, 3)
print("MPD p=3 rows:", xp.int().tolist())
```

```output
stride=4 k=8 pad=2 out_pad=0 -> L=40
stride=4 k=8 pad=2 out_pad=0 -> L=160
stride=5 k=10 pad=3 out_pad=1 -> L=800
MPD p=3 rows: [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 8, 7]]
```

### 1.4 Full CLI Lab & Tensor Shape Contract

```bash
uv run python labs/part_03/chapter_12_vocoders.py --demo
```

```output
Griffin-Lim (24 iter)      | len=4000 | SpecConv 0.6320 -> 0.1462
WaveNet (4 dilated blocks) | shape=(1, 1, 2000) | causal receptive-field pass
HiFi-GAN (80x up + MPD)    | shape=(1, 1, 2000) | 2.09 ms | MR-STFT=5.848 | 5 MPD scales
Vocos (Fourier iSTFT)      | shape=(1, 1, 3840) | 1.27 ms | direct complex STFT bins
```

| Component (`phase3_tts/vocoder.py`) | Input Shape | Output Shape | Key Design Detail |
|---|---|---|---|
| **`TinyHiFiGANGenerator`** | `[2, 80, 10]` | `[2, 1, 800]` | Strides `(4, 4, 5)` = `80×` exact; `tanh` output |
| **`MultiPeriodDiscriminator`** | `[2, 1, 800]` pairs | `3 × [2, 90]` lists | Coprime 2D period critics |
| **`TinyWaveNet`** | `[2, 1, 800], [2, 80, 800]` | `[2, 1, 800]` | Parallel masked train; $O(N)$ causal infer |
| **`TinyVocosHead`** | `[2, 80, 10]` | `[2, 1, 720]` | Complex STFT bins → `torch.istft` (`(T-1)·hop`) |

### 1.5 Common Vocoder Failure Modes & Fixes

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **Buzzy Griffin–Lim pitch** | Metallic hollow tone | Fixed-magnitude non-convex projection; increase `n_iter` or use HiFi-GAN/Vocos |
| **Odd-stride `ConvTranspose1d` drift** | Length `799` instead of `800` | Under `k=2s`, pair `padding=(s+1)//2` with `output_padding=s%2` |
| **Acoustic–Vocoder Mel mismatch** | Whispery breath / muffled hiss | Match `n_fft`, `fmax`, Slaney/HTK, and log base bit-for-bit across Ch. 11 & 12 (or move to Ch. 13 **VITS**!) |
| **Checkerboard tonal whine** | Faint `f_s / upsample_rate` artifact | Uneven transposed-conv overlap; use MR-STFT loss or **Vocos** iSTFT |

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the formal Spectral Convergence equation, WaveNet gated activation, and alternating-projection explanation?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Spectral Convergence & Dilated WaveNet Gating

$$\mathcal{L}_{\text{SC}} = \frac{\|\,|S| - |\operatorname{STFT}(y_k)|\,\|_F}{\|\,|S|\,\|_F}, \qquad z = \tanh(W_{f} * x + V_f * c) \odot \sigma(W_g * x + V_g * c)$$

<details class="quiz-answer">
<summary>Derivation — Why Zero Phase Sounds Buzzy &amp; Why Alternating STFT Projections Never Reach 0.0</summary>
<div class="quiz-answer-body">
<p>Setting &phi; = 0 aligns every harmonic cosine peak synchronously at every window center, injecting periodic impulse clicks at the frame rate (e.g., 125 Hz clicks for 8 ms hops). Alternating <code>iSTFT &rarr; STFT</code> projects the estimate onto the linear subspace of realizable time-domain signals while resetting magnitude onto the non-convex fixed-magnitude sphere; non-convexity means iterations monotonically lower error toward a local fixed point (~0.17 on real speech) rather than hitting 0.0 globally from random phase.</p>
</div>
</details>

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Research Maturity

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Studio TTS</div>
    <strong>HiFi-GAN &amp; BigVGAN</strong>
    High-fidelity real-time waveform generation paired with FastSpeech 2, Matcha-TTS, or F5-TTS / IndicF5.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Low-Latency CPU</div>
    <strong>Vocos Fourier Synthesis</strong>
    Runs cleanly at frame rate with one analytic <code>iSTFT</code>—ideal for laptops, browsers, and voice agents.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Quick Debugging</div>
    <strong>Griffin–Lim Sanity Check</strong>
    Zero-training check confirming your Mel spectrogram actually encodes intelligible speech before training a neural vocoder!
  </div>
</div>

**Research Maturity:** <span class="tier-badge tier-established">Established</span> Griffin–Lim, WaveNet, HiFi-GAN, and Vocos are widely deployed staples across both research and commercial speech engines.

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>Vocoder</dt><dd>Reconstructs playable 1D audio waveforms from spectrograms or acoustic latents.</dd></div>
  <div class="glossary-card"><dt>Phase Reconstruction</dt><dd>Recovering fine STFT wave timing lost when keeping only Mel magnitudes.</dd></div>
  <div class="glossary-card"><dt>Spectral Convergence</dt><dd>Normalized Frobenius error measuring how closely <code>|STFT(y)|</code> matches target magnitude <code>|S|</code>.</dd></div>
  <div class="glossary-card"><dt>Multi-Period Discriminator</dt><dd>Folds 1D audio into 2D strips of prime periods (<code>2,3,5,7,11</code>) to spot pitch artifacts.</dd></div>
  <div class="glossary-card"><dt>Checkerboard Artifact</dt><dd>High-frequency whine caused by uneven transposed-convolution kernel overlaps.</dd></div>
  <div class="glossary-card"><dt>Vocos</dt><dd>Predicts complex STFT coefficients at frame rate and runs one analytic <code>iSTFT</code>.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Ear Training Check:** Play all three audio clips above (`Original`, `Zero Phase`, `Griffin–Lim`) and describe in 2 sentences what improves—and what metallic artifact still remains.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Griffin–Lim Sweep:** Run `griffin_lim_vocoder(..., return_history=True)` with `n_iter` in `[4, 16, 48]` and compare final Spectral Convergence values.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Prime Period Folding:** Verify `PeriodDiscriminator2D(period=3)` on a 10-sample ramp and explain why `mode="reflect"` avoids step discontinuities.
4. <span class="tier-badge tier-advanced">Advanced</span> **HiFi-GAN vs. Vocos Throughput:** Benchmark `TinyHiFiGANGenerator` vs. `TinyVocosHead` parameter counts and CPU Real-Time Factor on `(1, 80, 100)`.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why does inverting a Mel magnitude spectrogram using strictly zero phase sound noticeably unnatural and buzzy?  
   **A:** Zero phase aligns every sinusoid harmonic peak identically at window center `0`, creating artificial impulse clicks inside every overlapping STFT hop.
2. **Q:** How does Griffin–Lim infer missing phase information iteratively using only forward and inverse STFT?  
   **A:** Because overlapping STFT frames constrain adjacent phase consistency; projecting a guessed waveform back through `STFT(iSTFT(spec))` forces compatible inter-frame phases, while resetting exact target magnitudes enforces spectral accuracy.
3. **Q:** Why can a 30-layer WaveNet require minutes to synthesize a short sentence despite running fast during training?  
   **A:** Training runs in parallel across known ground-truth samples via causal masked convolutions, whereas inference must generate each `16,000 Hz` sample sequentially one at a time.
4. **Q:** Why did HiFi-GAN pair **Multi-Period** 2D discriminators (`MPD`) with **Multi-Scale** 1D discriminators (`MSD`)?  
   **A:** Voiced pitch harmonics repeat periodically; folding waveforms into 2D grids of prime periods (`2, 3, 5, 7, 11`) spots periodic phase artifacts sharply while MSD checks broad waveform envelopes across time scales.
5. **Q:** Why does HiFi-GAN include an explicit `45×` Mel spectrogram L1 loss alongside adversarial GAN loss?  
   **A:** GAN discriminators alone can hallucinate plausible texture missing exact vowel formants; paired Mel/STFT L1 reconstruction locks frequency content accurately onto the target spectrogram.
6. **Q:** How does **Multi-Resolution STFT Loss** avoid the Heisenberg resolution limit of a single FFT window?  
   **A:** Small FFT windows (`e.g., 128`) track fast consonant edges tightly in time while large windows (`512–2048`) resolve fine harmonic pitch spacing in frequency.
7. **Q:** How does **Vocos** eliminate transposed-convolution checkerboard artifacts completely?  
   **A:** It runs a non-upsampling ConvNeXt directly at coarse frame resolution to output complex Fourier magnitude and phase bins, performing exact waveform reconstruction in one analytic `iSTFT` call.
8. **Q:** What causes "vocoder hiss or muffling" when swapping a pretrained HiFi-GAN onto a new acoustic TTS model without fine-tuning?  
   **A:** Mismatched Mel filterbank conventions (Slaney vs HTK, `fmax`, log base `ln` vs `log10`) or smoothed over-regularized acoustic predictions unseen by the vocoder when trained strictly on ground-truth studio audio.
9. **Q:** *(Calculation)* A single `ConvTranspose1d` stage receives $L_{\text{in}} = 160$ frames with odd stride $s = 5$ and HiFi-GAN parameters $k = 2s = 10$, $\text{pad} = (s + 1) // 2 = 3$, $\text{out\_pad} = s \bmod 2 = 1$. Using $L_{\text{out}} = (L_{\text{in}} - 1) s - 2 \cdot \text{pad} + k + \text{out\_pad}$, calculate the exact output sample length—and what happens if you forget `out_pad = 1`?  
   **A:** $(160 - 1)\cdot 5 - 2(3) + 10 + 1 = 795 - 6 + 11 = \mathbf{800}$ samples (exact $5\times$ upsampling). Forgetting `output_padding = 1` yields **`799` samples**, breaking strict length divisibility downstream!
10. **Q:** *(Calculation)* A `10`-sample audio snippet `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` is passed to `PeriodDiscriminator2D(period = 3)` using reflect padding (`mode="reflect"`). How many reflect samples are appended, and what are the exact values in row `0` and row `3` (last row) of the `(1, 1, H, 3)` reshaped grid?  
    **A:** Since $10 \bmod 3 = 1$, $n_{\text{pad}} = 3 - 1 = \mathbf{2}$ samples (`[8, 7]`) are appended, making length `12` &rarr; shape `(1, 1, 4, 3)`. Row `0` is **`[0, 1, 2]`** and row `3` is **`[9, 8, 7]`**.

---

> **Chapter Summary & Key Takeaways:**
> - **Classic TTS complete!** Ch. 10 (Text → Phonemes) → Ch. 11 (Phonemes → Mel) → Ch. 12 (Mel → Waveform)!
> - **Next step:** In **Chapter 13 (VITS)** we merge Ch. 11 and Ch. 12 into *one single end-to-end model*, and in **Chapter 15** we unlock multi-speaker **voice cloning**!

## 7. Further Reading & Verified Research Sources

**Primary Research Papers (Advanced):**
- [Signal Estimation from Modified Short-Time Fourier Transform (Griffin & Lim, 1984)](https://doi.org/10.1109/TASSP.1984.1164317) (`griffin-lim-1984`)
- [WaveNet (van den Oord et al., 2016)](https://arxiv.org/abs/1609.03499) (`wavenet-2016`)
- [WaveGlow (Prenger et al., 2018)](https://arxiv.org/abs/1811.00002) (`waveglow-2018`)
- [HiFi-GAN (Kong et al., 2020)](https://arxiv.org/abs/2010.05646) (`hifigan-2020`)
- [Vocos (Siuzdak, 2023)](https://arxiv.org/abs/2306.00814) (`vocos-2023`)
