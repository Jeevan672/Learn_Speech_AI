# Chapter 12 — Vocoders: From Griffin–Lim Phase Retrieval to WaveNet, HiFi-GAN & Vocos

> **Chapter Goal:** Understand the missing-phase inverse problem separating an `80`-bin Mel spectrogram from crisp `22–24 kHz` audible air pressure—tracing iterative **Griffin–Lim** phase recovery, autoregressive **WaveNet**, flow-based **WaveGlow**, adversarial **HiFi-GAN** (`MRF + MPD`), and modern complex-STFT **Vocos** (`labs/part_03/chapter_12_vocoders.py`).  
> **Code Module:** [`src/speech_ai/phase3_tts/vocoder.py`](../../src/speech_ai/phase3_tts/vocoder.py)  
> **Architecture Diagram:** [`diagrams/08-hifigan.html`](../../diagrams/08-hifigan.html)  
> **Interactive Notebook:** [`notebooks/03_tts_text_to_speech.ipynb`](../../notebooks/03_tts_text_to_speech.ipynb)

---

## Learning Objectives

By the end of Chapter 12, you will understand how every modern vocoder converts spectrograms into human-sounding audio:

1. Why an acoustic Mel spectrogram discards **all phase information and compresses linear frequency resolution**—and why guessing zero phase sounds distinctly "buzzy."
2. How **Griffin–Lim (1984)** recovers missing phase analytically via alternating STFT projections (reusing Chapter 2's `stft_from_scratch` / `istft_from_scratch`), and why metallic "phasiness" remains.
3. How **WaveNet** models raw `16 kHz` samples autoregressively with exponentially dilated causal convolutions, and how **WaveGlow** parallelizes waveform synthesis via invertible flows.
4. How **HiFi-GAN** hits real-time studio fidelity via **Multi-Receptive Field Fusion (MRF)** + **Multi-Period Discriminator (MPD)** + **Multi-Resolution STFT Loss**, and why **Vocos** removes transposed-conv checkerboard glitches using direct complex iSTFT prediction.

> **In Plain English (No Math Needed):**
> Acoustic models like FastSpeech 2 only paint the **sheet music** (a Mel spectrogram) — you still can't hear sheet music! A **vocoder** is the **orchestra** that turns that picture back into playable sound waves.
> - **The catch:** Spectrograms throw away fine wave timing (*phase*), so the vocoder must plausibly rebuild it.
> - **Evolution in one glance:** **Griffin–Lim** guesses phase mathematically (fast but buzzy) → **WaveNet** draws one sound sample at a time (gorgeous but slow) → **HiFi-GAN** uses multi-scale judges to sound crisp in real time → **Vocos** predicts frequency waves directly for blistering speed.

---

## 1. The Phase Reconstruction Problem

Remember Chapter 2: an STFT produces complex bins $S = |S| e^{j\phi}$, then Log-Mel compression collapses frequencies cleanly into `80` smooth perceptual magnitudes and **throws away $\phi$ altogether**!
Suppose you invert Mel back to coarse linear magnitude $|\hat{S}|$ (`mel_to_linear_stft_approx` in [`vocoder.py`](../../src/speech_ai/phase3_tts/vocoder.py)) and try setting $\phi = 0$ everywhere: because adjacent STFT overlap windows overlap by `75%`, every window aligns all cosine harmonics artificially at peak `0`—creating a weird **mechanical buzz**!

A good **vocoder** solves both tasks simultaneously: recovering crisp harmonic spacing *and* coherent glottal phase across overlapping frames!

---

## 2. Classical Baseline: Griffin–Lim Phase Retrieval (1984)

Before neural vocoders, [Daniel Griffin and Jae Lim (1984)](https://doi.org/10.1109/TASSP.1984.1164317) noticed a subtle geometric constraint: *not every arbitrary magnitude + random phase pair corresponds to any real time-domain 1D waveform!* Overlap-add consistency constrains valid phases cleanly between adjacent hops.

Their **LSEE-MSTFTM** algorithm (`griffin_lim_vocoder` in [`vocoder.py`](../../src/speech_ai/phase3_tts/vocoder.py)) repeats three simple steps starting from random phases:
1. Convert current complex spectrogram $\hat{S}_k$ back to a 1D waveform $y_k = \operatorname{iSTFT}(\hat{S}_k)$.
2. Re-compute forward STFT $R_k = \operatorname{STFT}(y_k)$ (which adjusts overlapping regions into a **valid consistent phase** $\angle R_k$!).
3. Keep the newly consistent phase $\angle R_k$, restore exact target magnitudes $|S|$, and repeat!

Watch **Spectral Convergence** drop steadily over iterations (`conv_history` in [`vocoder.py`](../../src/speech_ai/phase3_tts/vocoder.py)):

$$\mathcal{L}_{\text{SC}} = \frac{\|\,|S| - |\operatorname{STFT}(y_k)|\,\|_F}{\|\,|S|\,\|_F}$$

Even after 64 iterations, Griffin–Lim still exhibits faint metallic "phase reverberation" on noisy voiced consonants—sparking the neural vocoder revolution!

### 2.1 Worked Signal Trace: Griffin–Lim Spectral Convergence Decay
Running `griffin_lim_vocoder(..., n_fft=512, hop_length=128)` on a synthetic `140 Hz` harmonic vowel produces monotone non-increasing phase consistency errors:

| Iteration $k$ | `0` (Random Initial Phase) | `5` | `15` | `31` |
|---|---|---|---|---|
| **Spectral Convergence $\mathcal{L}_{\text{SC}}$** | `0.6318` | `0.2931` | `0.2144` | `0.1668` |

<details class="quiz-answer">
<summary>Derivation — Why Zero Phase Sounds Buzzy &amp; Why Alternating STFT Projections Never Reach 0.0</summary>
<div class="quiz-answer-body">
<p>Setting &phi; = 0 aligns every harmonic cosine peak synchronously at every window center, injecting periodic impulse clicks at the frame rate (e.g., 125 Hz clicks for 8 ms hops). Alternating <code>iSTFT &rarr; STFT</code> projects the estimate onto the linear subspace of realizable time-domain signals while resetting magnitude onto the non-convex fixed-magnitude sphere; non-convexity means iterations monotonically lower error toward a local fixed point (~0.16) rather than hitting 0.0 globally from random phase.</p>
</div>
</details>

---

## 3. Autoregressive vs. Parallel Neural Vocoders

| Vocoder | Year | Mechanism | Fidelity / Latency Trade-Off |
|---|---|---|---|
| **WaveNet** ([van den Oord et al., 2016](https://arxiv.org/abs/1609.03499)) | 2016 | Sample-by-sample causal dilated gated Conv1d (`tanh * sigmoid`) | High naturalness; brutally slow $O(N_{\text{samples}})$ autoregressive loop at `16–24 kHz` |
| **WaveGlow** ([Prenger et al., 2018](https://arxiv.org/abs/1811.00002)) | 2018 | Parallel invertible normalizing flow warping Gaussian noise $\to$ waveform | Real-time parallel GPU synthesis; huge memory footprint (`~87M` params) |
| **HiFi-GAN** ([Kong et al., 2020](https://arxiv.org/abs/2010.05646)) | 2020 | **Transposed-Conv + MRF + MPD/MSD + Mel L1** | Studio MOS **~4.3**, tiny footprints, `>10×–100×` faster than real time! |
| **Vocos** ([Siuzdak, 2023](https://arxiv.org/abs/2306.00814)) | 2023 | ConvNeXt predicts complex STFT bins $\to$ single analytic `iSTFT` | Zero transposed-conv checkerboard hiss; fastest CPU/GPU inference! |

### 3.1 Inside WaveNet's Exponential Dilated Gated Stack
Inspect [`WaveNetResidualBlock`](../../src/speech_ai/phase3_tts/vocoder.py): how can a 1D convolutional network see `50–100 ms` (`800–1600` samples!) of history with tiny kernels? By doubling dilation `d = 1, 2, 4, 8, ..., 512` across layers! Each block pads strictly on the **left (`(k - 1) * d, 0`)** for causality and applies gated activation conditioned on upsampled Mel frames:

$$z = \tanh(W_{f} * x + V_f * c) \odot \sigma(W_g * x + V_g * c)$$

### 3.2 Inside HiFi-GAN: Multi-Receptive Field Fusion & Prime-Period Critics
Look at [diagrams/08-hifigan.html](../../diagrams/08-hifigan.html) alongside [`TinyHiFiGANGenerator`](../../src/speech_ai/phase3_tts/vocoder.py):
1. **Exact Transposed-Conv Stride Arithmetic:** Upsampling `80×` (or `256×`) steps through cascaded `ConvTranspose1d` stages (`(4, 4, 5)` or `(8, 8, 2, 2)`). Notice an important engineering bug fixed in `TinyHiFiGANGenerator`: under HiFi-GAN's `kernel_size = 2 * s` convention, for **odd stride `s`** (like `rate = 5`), naive `padding = s // 2` stretches output by `+1` sample per frame (`961` instead of `960`) unless setting `padding = (s + 1) // 2` and `output_padding = s % 2`!
2. **Multi-Receptive Field Fusion (MRF):** At every scale, parallel residual blocks with diverse kernels (`k = 3, 7, 11`) and dilations `(1, 3, 5)` capture tiny plosive edges *and* wide vowel harmonics simultaneously!
3. **Why Prime Multi-Period Discriminators (`p = 2, 3, 5, 7, 11`) Work So Well:** Voiced vowels oscillate periodically at glottal cycles! Folding 1D audio into 2D strips of width $p$ (`PeriodDiscriminator2D`) turns every `p`-th audio cycle into clean vertical columns inspected by 2D convolutions—immediately catching buzzy periodicity mistakes that blind 1D critics ignore! Notice using **coprime periods `[2, 3, 5, 7, 11]`** minimizes overlapping blind spots!
4. **Multi-Resolution STFT + Feature Matching Stability:** Pure GAN training collapses easily without strong frequency-domain grounding; **Multi-Resolution STFT Loss** (`multi_resolution_stft_loss`) combines **Spectral Convergence** + **Log-Magnitude L1** across small (`n_fft=128`, sharp transients) and wide (`n_fft=512`, crisp pitch harmonics) windows!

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
<figcaption><strong>Figure 12.1 — Time-Domain vs. Fourier-Domain Neural Vocoding:</strong> Avoiding heavy sample-rate transposed convolutions, <em>Vocos</em> predicts complex spectral coefficients at compact Mel frame rate and delegates waveform expansion to exact analytic <code>torch.istft</code>.</figcaption>
</figure>

### 3.3 Vocos: Closing the Gap With Fourier Vocoding
Notice why `TinyVocosHead` ([`vocoder.py`](../../src/speech_ai/phase3_tts/vocoder.py)) wins speed benchmarks: running convolutions across `T = 100` Mel frames instead of `25,600` raw audio samples slashes MACs dramatically, predicts bounded `exp(log_mag)` + `cos/sin` phase angles directly, and leaves exact waveform overlap-add synthesis to fast `torch.istft`—eliminating transposed-conv aliasing ("checkerboard artifacts") natively!

### 3.4 Worked Numerical Traces: Odd-Stride Transposed Conv & 2D Coprime Folding

1. **Exact `ConvTranspose1d` Stride Arithmetic (`L_0 = 10`, `upsample_rates = (4, 4, 5)`):**  
   Using PyTorch's transposed-convolution output length formula under HiFi-GAN's $k = 2s$, $\text{pad} = \lfloor (s+1)/2 \rfloor$, $\text{out\_pad} = s \bmod 2$ convention:
   $$L_{\text{out}} = (L_{\text{in}} - 1) s - 2 \cdot \text{pad} + k + \text{out\_pad}$$
   - **Stage 0 ($s = 4, k = 8, \text{pad} = 2, \text{out\_pad} = 0$):** $(10 - 1)\cdot 4 - 4 + 8 + 0 = \mathbf{40}$ (`4×`).
   - **Stage 1 ($s = 4, k = 8, \text{pad} = 2, \text{out\_pad} = 0$):** $(40 - 1)\cdot 4 - 4 + 8 + 0 = \mathbf{160}$ (`16×`).
   - **Stage 2 ($s = 5, k = 10, \text{pad} = 3, \text{out\_pad} = 1$):** $(160 - 1)\cdot 5 - 6 + 10 + 1 = 795 + 5 = \mathbf{800}$ (`80×` exact; notice without `output_padding=1` the odd stride `s=5` drops to `799` unless padding is dropped to `2` causing off-by-1 alignment drift!).

2. **`PeriodDiscriminator2D(period = 3)` 2D Reshape Trace (`L = 10`, `x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`):**  
   - $10 \bmod 3 = 1 \implies n_{\text{pad}} = 3 - 1 = 2$ via `F.pad(..., mode="reflect")`, appending reflected tail samples `8, 7`: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 8, 7]` (`L = 12`).
   - Reshaped as `(1, 1, 4, 3)` (4 time rows × 3 period columns):  
     `[[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 8, 7]]` — vertical Conv2d columns now read every $3\text{rd}$ audio sample in step!

### 3.5 Layer-by-Layer Tensor Shape Contract (`src/speech_ai/phase3_tts/vocoder.py`)
Running `B = 2, n_mels = 80, T = 10` Mel frames (and `800`-sample reference audio where applicable):

| Architecture Component | Stage / Call | Input Shape | Output Shape | Key Design Detail |
|---|---|---|---|---|
| **`TinyHiFiGANGenerator`** | `conv_pre` | `[2, 80, 10]` | `[2, 64, 10]` | Projects Mel channels to `upsample_initial_channel = 64` |
| **`TinyHiFiGANGenerator`** | `ups[0] -> ups[1] -> ups[2]` (`4, 4, 5`) | `[2, 64, 10]` | `[2, 32, 40] -> [2, 16, 160] -> [2, 16, 800]` | Halves channels while multiplying time steps `(4 × 4 × 5 = 80×)` |
| **`TinyHiFiGANGenerator`** | `forward(mel)` final waveform | `[2, 80, 10]` | `[2, 1, 800]` | Bounded in `[-1, 1]` via `tanh` |
| **`MultiPeriodDiscriminator`** | `forward(wav_real, wav_fake)` (`p=(2,3,5)`) | `[2, 1, 800]` pairs | `3 × [2, 90]` score lists | Independent 2D conv critics per prime period |
| **`TinyWaveNet`** | `forward(wav, mel_cond)` (dilated causal) | `[2, 1, 800], [2, 80, 800]` | `[2, 1, 800]` | Parallel masked teacher training; causal `O(N_samples)` loop at test time |
| **`TinyVocosHead`** | `forward(mel)` (`n_fft=320, hop=80`) | `[2, 80, 10]` | `[2, 1, 720]` | Complex bins projected at `10`-frame rate, then center-trimmed `torch.istft` (`(T-1)·hop`) |

---

## 4. Common Vocoder Failure Modes & Fixes

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **Buzzy mechanical pitch on Griffin–Lim** | Speech sounds metallic and hollow | Alternating projection traps on inconsistent zero phase; increase `n_iter` or switch to neural HiFi-GAN / Vocos |
| **Odd-stride `ConvTranspose1d` length drift** | Waveform length `961` breaks Mel shape checks | Under HiFi-GAN's `kernel_size = 2 * s` rule, match `padding=(s+1)//2` with `output_padding=s%2` so exact length equals `T * prod(strides)` |
| **Acoustic-Vocoder Mel mismatch** | Whispery breath or muffled hiss at test time | Ground-truth training Mel extractor (`n_fft`, `fmax`, log floor) must match Chapter 11 acoustic model Mel outputs bit-for-bit (or train **Vocoder fine-tuning** on predicted Mels / adopt Ch. 13 **VITS**!) |
| **High-frequency checkerboard buzz** | Faint `f_s / upsample_rate` tonal whine | `ConvTranspose1d` uneven kernel/stride overlaps; apply anti-aliased kernels, Multi-Resolution STFT loss, or **Vocos** iSTFT |

---

## 5. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase3_tts/vocoder.py`](../../src/speech_ai/phase3_tts/vocoder.py) (`mel_to_linear_stft_approx`, `griffin_lim_vocoder`, `TinyWaveNet`, `TinyHiFiGANGenerator`, `MultiPeriodDiscriminator`, `multi_resolution_stft_loss`, `TinyVocosHead`) and run the vocoder comparison demo:

```bash
uv run python labs/part_03/chapter_12_vocoders.py --demo
```

---

## 6. Guided Exercises (Physics → Losses → Code)

1. **Observe Griffin–Lim Convergence:** Call `griffin_lim_vocoder(..., return_history=True)` with `n_iter` in `[4, 16, 48]` on a synthetic `220 Hz` vowel tone from `common.audio_io.generate_formant_vowel`. Plot Spectral Convergence vs iteration and inspect audible metallic residuals.
2. **Audit Coprime Period Folding:** Trace `PeriodDiscriminator2D` on periodic `p = 2, 3, 5` for a 1000-sample clip. Explain why padding via `mode="reflect"` handles sequences whose length isn't divisible by `p`, and why prime periods avoid blind phase harmonics.
3. **Compare HiFi-GAN vs. Vocos Throughput:** Benchmark `TinyHiFiGANGenerator` vs `TinyVocosHead` parameter counts and CPU inference Real-Time Factor (`RTF`) on `(1, 80, 100)` frames (`~1.0 s` speech).

---

## 7. Self-Check Quiz (10 Questions With Worked Answers)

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

## 8. Verified Primary Sources

- [Signal Estimation from Modified Short-Time Fourier Transform (Griffin & Lim, 1984)](https://doi.org/10.1109/TASSP.1984.1164317) — Alternating-projection phase recovery (`griffin-lim-1984`)
- [WaveNet (van den Oord et al., 2016)](https://arxiv.org/abs/1609.03499) — Dilated causal autoregressive waveform synthesis (`wavenet-2016`)
- [WaveGlow (Prenger et al., 2018)](https://arxiv.org/abs/1811.00002) — Parallel flow-based vocoding (`waveglow-2018`)
- [HiFi-GAN (Kong et al., 2020)](https://arxiv.org/abs/2010.05646) — MRF generator, MPD/MSD critics, and feature matching (`hifigan-2020`)
- [Vocos (Siuzdak, 2023)](https://arxiv.org/abs/2306.00814) — Fourier spectral-coefficient vocoding (`vocos-2023`)
