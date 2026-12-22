# Chapter 3 — Filtering, Noise Reduction, VAD, Resampling, and Augmentation

> **Chapter Goal:** Master how messy real-world recordings are cleaned, segmented, resampled, and augmented for production Speech AI—understanding physically when signal processing helps neural models and when it silently breaks them (`labs/part_01/chapter_03_pipeline.py`).  
> **Code Module:** [`src/speech_ai/phase1_dsp/pipeline.py`](../../src/speech_ai/phase1_dsp/pipeline.py)  
> **Interactive Notebook:** [`notebooks/01_audio_signal_foundations.ipynb`](../../notebooks/01_audio_signal_foundations.ipynb)

---

## Learning Objectives

By the end of Chapter 3, you will understand—first from physical acoustics and systems trade-offs, then in code:

1. How digital **FIR and IIR filters** shape frequency bands, why **Second-Order Sections (`sos`)** stop high-order filters from diverging to `NaN`, and why live microphone streams need **causal stateful buffering** instead of offline zero-phase filtering.
2. Why **pre-emphasis** sharpens consonant spectrograms yet must **never** be fed blindly into Whisper or Wav2Vec 2.0.
3. The physical difference between **additive noise** and **convolutive room reverberation ($RT_{60}$)**—and why classical **spectral subtraction** creates eerie **"musical noise"** while **decision-directed Wiener filtering** smooths it away.
4. Why feeding unsegmented silence into encoder–decoder ASR triggers text **hallucinations**, and how **energy + ZCR + hangover smoothing** preserves tiny stop-consonant closures and aspirated releases.
5. How **polyphase resampling** converts sample rates safely without spectral images or aliasing, and what physical invariances waveform perturbations and **SpecAugment** teach modern Speech AI models.

> **In Plain English (No Math Needed):**
> Real recordings contain traffic, fan hum, silence, and room echo — never clean studio audio. This chapter is your **audio cleanup and training-prep toolkit**.
> - **Filters & Denoisers:** Remove rumble/hiss (just like lowering the bass knob or turning on noise cancellation during a call).
> - **VAD (Voice Activity Detection):** A smart gatekeeper that notices *"someone is speaking now"* vs. *"just background silence,"* plus a short **hangover** pause so it doesn't accidentally chop the middle of a word.
> - **Augmentation (SpecAugment & Reverb):** Slightly mess up clean training audio (mask small patches or add faint echo) so the AI learns to handle messy real-world rooms.

---

## 1. From Clean Lab Signals to Messy Microphones

Step out of a quiet sound booth into a kitchen, metro train, or speakerphone conference room, and your clean vocal formants immediately drown beneath three hostile guests:

- Low `50/60 Hz` electrical hum and microphone handling thuds vibrating below voice pitch.
- Steady background air conditioners, engines, and room hiss competing directly with quiet consonants.
- Hundreds of delayed wall echoes smearing vowel tails straight across the gaps before following consonants.

Yet experienced Speech AI engineers learn a humbling truth early: **signal preprocessing is a precision scalpel, not a sledgehammer.** Aggressive noise gates chop off spoken breaths; over-filtering wipes out `/f/` vs `/s/` cues; harsh denoisers distort neural checkpoints trained on un-denoised mixtures! Everything in Chapter 3 teaches *what physically happens* at each preprocessing stage so you apply every filter and augmentation deliberately.

---

## 2. Digital Filtering From Physical Intuition

### 2.1 Moving Averages (FIR) vs. Feedback Loops (IIR)

Think of any linear digital filter simply as a local arithmetic recipe mixing current and recent sound samples into a cleaner output stream ([SciPy Signal Docs](https://docs.scipy.org/doc/scipy/reference/signal.html)):

1. **FIR (Finite Impulse Response) — Weighted Moving Average:** Each output number averages *only* current and past **inputs** (`x[n], x[n-1], ...`). Why is it useful? Because it has zero internal feedback loop, an FIR filter can **never explode to infinity** (`BIBO stable`). Better yet, picking symmetric weights gives every single pitch and formant identical **linear phase delay**—preserving crisp wave shapes across consonants. Its only drawback: cutting off steep frequencies (`80 Hz` high-pass at `48 kHz`) requires hundreds of taps!
2. **IIR (Infinite Impulse Response) — Feedback Echo Loop:** By mixing a tiny fraction of *previous outputs* (`y[n-1], y[n-2]`) back in alongside inputs, an IIR filter mimics how real vocal tracts and guitar bodies ring sympathetically! With just 4–8 feedback coefficients, a classic **Butterworth IIR filter** drops unwanted bass rumble smoothly (`0` passband ripple, steep roll-off) at a fraction of FIR cost—so long as its feedback stays damped (`|poles| < 1`) rather than screeching into runaway feedback like a mic pointed at a speaker!

### 2.2 Why Second-Order Sections (`sos`) Rescue Filters From `NaN` Explosions

Classic textbooks often write an IIR transfer function as two big high-degree polynomials `(b, a)`. In real 64-bit Python pipelines, passing high filter orders (`N >= 6`) or narrow low cutoffs (`80 Hz` at `48,000 Hz`) through raw `(b, a)` polynomial arrays regularly produces garbage or `NaN` explosions!

Why? High-degree polynomials are mathematically fragile: rounding the 12th coefficient by `10^-15` can shove one feedback pole outside the stability circle, causing exponential blowup. Factoring the big filter into tiny **cascaded 2-pole building blocks called Second-Order Sections (`output="sos"`)** keeps every pole pair isolated and numerically rock-solid ([`butterworth_filter`](../../src/speech_ai/phase1_dsp/pipeline.py)).

### 2.3 Offline Zero-Phase (`sosfiltfilt`) vs. Real-Time Causal Streaming (`zi`)

When filtering a pre-recorded `.wav` file sitting safely on disk, `scipy.signal.sosfiltfilt` pulls a clever trick: filter forward left-to-right, reverse the array, and filter backward right-to-left. Any phase lag pushed forward during pass one gets canceled symmetrically during pass two (**zero phase shift!**) while doubling filter steepness (`-24 -> -48 dB/octave` for 4th-order Butterworth).

Now picture a live voice assistant listening in real time (`20 ms` chunks streaming off a microphone). You **cannot** reverse future speech you have not recorded yet! If you naively reset a regular filter (`sosfilt`) cleanly from zero on each isolated `20 ms` buffer, every chunk boundary resets filter momentum to zero, injecting audible **ticking clicks 50 times per second**!

Instead, live streaming filters pass internal spring tension (**filter state vector `zi`**) from chunk $t$ straight into chunk $t+1$ (`CausalButterworthStream` in [`pipeline.py`](../../src/speech_ai/phase1_dsp/pipeline.py)), reproducing whole-utterance causal filtering bit-for-bit across arbitrary streaming buffer sizes!

### 2.4 Pre-Emphasis: Flat Balance vs. Modern Neural Mismatch

Remember Chapter 1's source–filter physics: voiced speech radiates out of the lips sloping downward at roughly **`-6 dB/octave`**. At `200 Hz`, vowels carry tens of times more raw energy than `4,000 Hz` consonant formants and bursts.

Applying a one-step high-pass tilt boost (**pre-emphasis**):

$$y[n] = x[n] - \alpha\, x[n-1] \qquad (\alpha \approx 0.97)$$

acts physically as a gentle `+6 dB/octave` treble lift—suppressing slow DC drift (`0 Hz`) while whitening voiced vowels so upper formants $F_2, F_3$ shine clearly on classic spectrograms and HMM/LPC acoustic analyzers.

> **Critical Production Warning — When NOT to Apply Pre-Emphasis:**  
> Modern pretrained checkpoints (**Whisper, Wav2Vec 2.0, HuBERT, Seamless**) were trained directly on **un-emphasized waveforms** (or calibrated log-Mel spectrograms without prior `1 - 0.97 z^{-1}`). Feeding pre-emphasized audio into Whisper shifts the overall spectral slope away from pretraining statistics and *hurts* accuracy! Use pre-emphasis for classical GMM/LPC/feature visualization, never blindly before modern transformers.

---

## 3. Two Physically Different Corruptions: Additive Noise vs. Room Reverb

A noisy recording is rarely just static. Real microphones record two distinct physical corruptions rolled into one waveform:

$$y[n] = (s * h_{\text{room}})[n] + d[n]$$

1. **Additive Noise (`+ d[n]`):** An *unrelated* sound source (HVAC rumble, traffic roar, distant chatter) vibrates air independently alongside your voice. Because sound waves sum linearly in air, noise adds energy on top of speech—masking quiet stops (`p, t, k`) and high fricatives (`s, f`) without distorting your voice timing directly.
2. **Convolutive Reverberation (`s * h_room`):** Talk inside an empty tiled hallway or far from a laptop speakerphone. Your direct voice arrives first; then **hundreds of wall, ceiling, and desk reflections** arrive `5–500 ms` later, weighted by surface absorption. Engineers measure a room's acoustic memory by **$RT_{60}$**—how long echoes take to fade `-60 dB` down to one-thousandth pressure (`~0.15 s` padded podcast booth vs. `0.6–1.2 s` concrete classroom).  
   Notice why reverberation devastates ASR far worse than modest additive hiss: your **loud vowel from 100 ms ago physically smears forward in time**, drowning out quiet consonants right after it! Even worse, our ears adapt remarkably well to familiar room echoes (*binaural dereverberation* in the auditory cortex), fooling engineers into ignoring `0.4 s` room reverb until single-channel Word Error Rate doubles!

---

## 4. Classical Speech Enhancement & The "Musical Noise" Paradox

Can signal processing strip away stationary fan hum without neural networks? Yes—through two landmark STFT ideas ([Aalto Speech Processing Book](https://speechprocessingbook.aalto.fi/)), and understanding why simple subtraction breaks reveals crucial spectral intuition!

### 4.1 Boll Spectral Subtraction ([1979](https://doi.org/10.1109/TASSP.1979.1163209)) & Why Musical Noise Happens

Suppose the first `200 ms` before a caller speaks captures steady fan hum. Transforming into STFT spectrograms gives us an estimate of the noise's average strength $|\hat{D}(\omega)|$ in every frequency bin. In stationary noise uncorrelated with speech, a naive idea immediately jumps out: *for every incoming speech frame, just subtract the average noise profile from each bin magnitude (reusing the noisy phase $\angle Y$ when converting back with ISTFT)!*

Listen to naive spectral subtraction on real noisy audio and something bizarre hits your ears immediately: the steady hiss vanishes—replaced by creepy flickering **"robotic water bubbles"** or **tiny random ringing bells ("musical noise")** warbling continuously during pauses!

**Why does simple subtraction create twinkling bells?**  
Remember randomness: an average noise estimate is *just a mean*. On any real `25 ms` snapshot, noise power in each bin bounces randomly above and below that average! Wherever noise jumps *below* average, subtracting puts it negative (clamped flat to `0`—creating silent valleys). Wherever noise happens to spike cleanly *above* average at random bins from frame to frame, subtracting leaves isolated sharp spectral peaks winking cleanly on and off every `10 ms`. In time domain, brief isolated pure-frequency peaks sound literally like tiny synth tones (**musical noise**)!

To curb this artifact, [Berouti, Schwartz, & Makhoul (ICASSP 1979)](https://doi.org/10.1109/ICASSP.1979.1170788) generalized Boll's subtraction with two practical guardrails (`spectral_subtraction_denoise` in [`pipeline.py`](../../src/speech_ai/phase1_dsp/pipeline.py)):
1. **Oversubtraction ($\beta > 1$):** Subtract slightly *more* than mean noise to push random upward spikes below threshold.
2. **Spectral Floor ($\gamma \in [0.02, 0.1]$):** Never chop quiet bins all the way down to `0` silence—leave a gentle uniform noise cushion (`γ · |D|`) masking tiny isolated spikes from sticking out awkwardly!

### 4.2 Decision-Directed Wiener Filtering ([Lim & Oppenheim, 1979](https://doi.org/10.1109/PROC.1979.11540); [Ephraim & Malah, 1984](https://doi.org/10.1109/TASSP.1984.1164453))

Instead of harshly subtracting magnitudes, Wiener theory asks: *"What soft multiplier $G(\omega, t) \in [0, 1]$ per spectrogram cell minimizes expected squared reconstruction error?"*

$$G(\omega, t) = \frac{\xi(\omega, t)}{1 + \xi(\omega, t)} \qquad \text{(where } \xi(\omega, t) = \frac{P_S(\omega, t)}{P_D(\omega, t)} \text{ is the a priori SNR)}$$

Here $\xi(\omega, t)$ denotes the ***a priori* signal-to-noise ratio (SNR)** at frequency $\omega$ and frame $t$—the ratio of expected clean speech power $P_S(\omega, t)$ to background noise power $P_D(\omega, t)$. When speech power far exceeds noise ($\xi \gg 1$), gain $G \to 1.0$ passes speech completely untouched; where noise dominates ($\xi \to 0$), gain smoothly fades bins toward zero without hard discontinuities! Pairing Wiener gain with **Ephraim–Malah's decision-directed recursion** ([1984](https://doi.org/10.1109/TASSP.1984.1164453), blending `92%` of the previous frame's cleaned speech estimate with `8%` current evidence, implemented in `wiener_denoise` in [`pipeline.py`](../../src/speech_ai/phase1_dsp/pipeline.py)) prevents frame-to-frame jitter, achieving **`>9 dB` clean SNR improvement** on synthetic noisy speech with dramatically softer, natural pauses!

> **Modern ASR Warning — Denoisers Can Hurt Whisper:**  
> Before slapping *any* aggressive denoiser in front of large ASR models, test WER carefully! Single-channel denoisers inevitably erase quiet voiceless bursts (`/f/`, `/θ/`, subtle Hindi aspirated puffs) alongside noise—artifacts that confuse Transformers already pretrained across thousands of hours of un-denoised noisy web audio. Often **multi-condition noisy training** beats pre-denoising cleanly!

---

## 5. Voice Activity Detection (VAD) & Acoustic Segmentation

Why slice out silence instead of feeding full 10-minute streams straight into ASR? Beyond wasting GPU FLOPs on empty background air, sequence-to-sequence models like **Whisper exhibit catastrophic hallucinations on extended silence**—cheerfully transcribing invisible air as `"Thank you for watching!"`, subtitles, or infinite multilingual loops!

A solid foundational **VAD** (`vad_energy_zcr` in [`pipeline.py`](../../src/speech_ai/phase1_dsp/pipeline.py)) solves segmentation through three physical principles working in concert:

1. **Relative Frame Energy Threshold:** Measure how many dB quieter each `25 ms` frame sits relative to utterance peak energy. Frames inside silence or quiet hum sit `20–35 dB` below speech vowels.
2. **ZCR Plausibility Guard:** Broadband thermal hiss and high-frequency static exhibit rapid erratic sign flipping (`ZCR > 0.45–0.65`) distinct from steady vocal vibrations—though engineers tune this threshold gently so strong high-frequency sibilants (`/s/`, `/sh/`) are never accidentally discarded!
3. **Schmitt-Trigger & Hangover Smoothing (`50–150 ms`):** Picture saying `"a big dog"`. Right before releasing the vocal occlusion for `/b/` and `/d/`, your vocal tract shuts airtight for `40–80 ms` of dead physical **stop closure silence**! A frame-by-frame energy threshold immediately drops active status inside the middle of the word, shattering `"a big dog"` into micro-fragments missing consonant release cues (or erasing **Voice Onset Time aspiration** in Hindi and Telugu!). Keeping VAD **latched open for 5–15 hangover frames** bridges short intra-word stops seamlessly into clean phrase segments.

<figure class="editorial-fig">
<svg viewBox="0 0 820 156" role="img" aria-labelledby="fig-ch3-vad-title fig-ch3-vad-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch3-vad-title">Audio Preprocessing, Classical Enhancement, and Hangover VAD Pipeline</title>
  <desc id="fig-ch3-vad-desc">Four-stage frontend chain moving from noisy microphone recordings through SOS bandpass filtering, Wiener STFT denoising, and hangover-smoothed VAD into clean ASR/TTS utterance segments.</desc>
  <defs>
    <marker id="vad-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="vad-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#vad-arr)" x1="186" y1="78" x2="216" y2="78"/>
  <line class="ef-edge-accent" marker-end="url(#vad-arr-acc)" x1="398" y1="78" x2="424" y2="78"/>
  <line class="ef-edge" marker-end="url(#vad-arr)" x1="608" y1="78" x2="634" y2="78"/>
  <rect class="ef-card" x="16" y="18" width="170" height="120" rx="8"/>
  <text class="ef-eyebrow" x="101" y="42" text-anchor="middle">1. NOISY INPUT</text>
  <text class="ef-title" x="101" y="66" text-anchor="middle">Reverb &amp; Noise Mix</text>
  <text class="ef-body" x="101" y="88" text-anchor="middle">y = s * h_room + d</text>
  <text class="ef-body" x="101" y="108" text-anchor="middle">DC, hum &amp; echoes</text>
  <rect class="ef-card" x="220" y="18" width="178" height="120" rx="8"/>
  <text class="ef-eyebrow" x="309" y="42" text-anchor="middle">2. BANDPASS SOS</text>
  <text class="ef-title" x="309" y="66" text-anchor="middle">Causal / Zero-Phase</text>
  <text class="ef-body" x="309" y="88" text-anchor="middle">80–7600 Hz passband</text>
  <text class="ef-mono" x="309" y="109" text-anchor="middle">Keeps persistent zi</text>
  <rect class="ef-card-accent" x="428" y="18" width="180" height="120" rx="8"/>
  <text class="ef-eyebrow-accent" x="518" y="42" text-anchor="middle">3. STFT ENHANCER</text>
  <text class="ef-title" x="518" y="66" text-anchor="middle">Wiener Gain Mask</text>
  <text class="ef-body" x="518" y="88" text-anchor="middle">Smooth 0..1 soft filter</text>
  <text class="ef-mono" x="518" y="109" text-anchor="middle">Avoids musical noise</text>
  <rect class="ef-card-link" x="638" y="18" width="166" height="120" rx="8"/>
  <text class="ef-eyebrow-link" x="721" y="42" text-anchor="middle">4. SEGMENTATION</text>
  <text class="ef-title" x="721" y="66" text-anchor="middle">Hangover VAD</text>
  <text class="ef-body" x="721" y="88" text-anchor="middle">Energy + ZCR guard</text>
  <text class="ef-body" x="721" y="108" text-anchor="middle">Bridges 50 ms stops</text>
</svg>
<figcaption><strong>Figure 3.1 — Frontend Conditioning &amp; Segmentation:</strong> Separating sub-80 Hz rumble via numerically stable SOS filtering, applying smooth STFT Wiener gains, and latching hangover VAD windows preserves subtle consonant releases while blocking empty silence hallucinations.</figcaption>
</figure>

---

## 6. Safe Resampling Across Sample Rates (Polyphase Decomposition)

Chapter 1 noted why `48 kHz` studio gear, `24 kHz` TTS waveforms, and `16 kHz` ASR encoders coexist everywhere. Converting `48 kHz -> 16 kHz` safely cannot mean dropping two out of every three samples—you must low-pass filter below the lower Nyquist limit (`8 kHz`) first to stop **aliasing** (Chapter 1). Similarly, converting `16 kHz -> 24 kHz` conceptually inserts extra zeros between samples—creating high-frequency mirror ghosts (**spectral imaging**) unless scrubbed smooth by low-pass interpolation!

**Rational Polyphase Resampling (`scipy.signal.resample_poly`)** performs both cleanly in one pass: simplify the rate conversion into whole integers `up / down` (e.g., `16000 -> 24000` is `3 / 2`; `48000 -> 16000` is `1 / 3`), design a linear-phase FIR anti-aliasing/anti-imaging filter tuned to whichever Nyquist cutoff is lower, and mathematically **skip multiplying any inserted zeros** via polyphase sub-filters ([`resample_audio`](../../src/speech_ai/common/audio_io.py)). Result: rock-solid anti-aliased sample-rate conversion at high speed with minimal ringing!

---

## 7. Data Augmentation: Teaching Neural Models What Never Changes Labels

Small ASR datasets memorize speaker habits, microphone coloration, and exact room silence in just a few epochs. **Data augmentation** teaches Speech AI models explicit physical invariances—exposing the model to transformed sound versions whose transcript label remains strictly invariant:

| Augmentation Method | Where Applied | What Physical Real-World Effect It Simulates | Key Engineering Trade-Off |
|---|---|---|---|
| **Additive Noise Mixing (`0–20 dB SNR`)** | Waveform | Fans, traffic, cafés mixed at calibrated decibels (`add_awgn`) | Keep clean peaks safe below `1.0` so added noise never clips! |
| **Synthetic / Real Room RIR Convolution** | Waveform | Distance from mic (`RT60 = 0.2–0.8 s`, `simulate_reverb`) | Convolving reverb tails lengthens speech—align segment timestamps carefully |
| **Speed Perturbation (`0.9×, 1.0×, 1.1×`)** | Waveform | Speaking faster/slower **and** shifting apparent vocal tract size (`±10%` pitch/formant shift!) | Effectively triples small datasets with almost zero distortion artifacts |
| **Random Gain Jitter (`±6 dB`)** | Waveform | Quiet distant talker vs. close loud talker | Prevents features from overfitting absolute loudness cues |
| **SpecAugment ([Park et al., 2019](https://arxiv.org/abs/1904.08779))** | **Log-Mel Tensor** | Dropping horizontal **frequency strips** (lost mic bands / missing formants) & vertical **time blocks** (cough / dropouts) | Zero GPU-to-CPU overhead! Runs inline inside minibatch training on GPU/MPS |

### Why SpecAugment Transformed Speech Transformers

Applying augmentations directly to **2-D Log-Mel spectrograms** inside GPU/MPS training batches unlocked massive overfitting reductions without slow waveform resampling:
- **Frequency Masking** wipes out contiguous horizontal frequency ribbons—forcing Conformer and Whisper attention heads to recognize vowels even when $F_2$ or `3–4 kHz` radio interference is missing by reading neighboring harmonics!
- **Time Masking** hides contiguous `100–400 ms` vertical time curtains—training the network to infer short swallowed syllables directly from wider acoustic and phonotactic context!

> **Multilingual Guardrail (Part V Preview — Telugu & Hindi Timing Contrasts):**  
> Unlike English, Telugu and Hindi encode minimal word pairs via subtle vowel length (`పలు` *palu* "many" vs. `పాలు` *pālu* "milk") and short vs. geminate consonants (`/k/` vs. `/kk/`). Setting SpecAugment's maximum time-mask width too wide (`>150 ms` on short utterances) can erase an entire contrasting syllable cleanly! Tune `max_time_mask` tightly alongside vowel-duration checks for Indian-language ASR.

---

## 8. Common Preprocessing Failure Modes & Fixes

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **Offline `sosfiltfilt` inside streaming callback** | Faint 50 Hz clicking buzz between mic chunks | Reversing buffers fails causally across seams; swap to `CausalButterworthStream` keeping persistent `zi` |
| **Zero leading silence before denoising** | Speech turns metallic, hollow, and robotic | `spectral_subtraction_denoise` estimates `noise_frames` across active voice and subtracts actual vowel formants! Detect quiet frames first via VAD |
| **VAD losing stop consonants / aspiration** | Clipped word initials (`"pat"` -> `"at"`) | Missing `50–150 ms` hangover frames or overly high energy floor drops voiceless bursts and VOT |
| **VAD trailing far into pauses** | Giant padded tail segments on distant mics | Late room reverb ($RT_{60} \approx 0.5\text{ s}$) rings slowly after voice stops; raise trailing floor or estimate background decay |
| **Hidden clipping after noise / reverb** | Jagged flat waveform peaks, broken SNR tests | Adding noise or room reflections boosts crest peaks past `±1.0`; peak-normalize to `-1..-3 dBFS` cleanly afterward |

---

## 9. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase1_dsp/pipeline.py`](../../src/speech_ai/phase1_dsp/pipeline.py) to read clean modular implementations of SOS Butterworth filtering, causal `zi` streaming, pre-emphasis, Boll spectral subtraction, Ephraim–Malah decision-directed Wiener enhancement, energy+ZCR hangover VAD, simulated Schroeder RIR reverberation, and SpecAugment:

```bash
# Run Chapter 3 complete preprocessing benchmark (24kHz->16kHz, VAD segmentation, Wiener SNR gain, SpecAugment)
uv run python labs/part_01/chapter_03_pipeline.py --demo

# Process your own WAV/FLAC speech file
uv run python labs/part_01/chapter_03_pipeline.py --audio path/to/speech.wav
```

---

## 10. Guided Exercises (Concept → Analysis → Code)

1. **Visualizing Causal vs. Zero-Phase Ringing:** Send a clean single spike (`1.0` at sample `n = 100` surrounded by zeros) into `butterworth_filter(..., zero_phase=True)` vs `zero_phase=False`. Explain intuitively *why* zero-phase ripples ripple symmetrically **before** `n = 100` (anti-causal lookahead!) while causal ripples appear strictly **after** `n = 100`.
2. **Spectral Subtraction vs. Wiener Across Noisy Realities:** Sweep `add_awgn` across `[20, 10, 5, 0]` dB SNR on a synthetic sentence and measure output SNR + listen cleanly via WAV export. Describe at what SNR Boll's musical noise becomes obvious and how decision-directed Wiener smoothing alters the perceived background.
3. **Echo Smears Everything:** Pass clean segmented speech through `simulate_reverb(rt60_sec=0.55)` followed by `vad_energy_zcr` and inspect the blurred spectrogram in [Notebook 1 Visual Labs](../../notebooks/01_audio_signal_foundations.ipynb). Observe directly why VAD trailing segments stretch outward under room echoes.

---

## 11. Self-Check Quiz (10 Conceptual & Applied Questions)

1. **Q:** Why can high-order `(b, a)` IIR filters explode to `NaN` in floating point while Second-Order Sections (`sos`) stay rock solid?  
   **A:** High-degree denominator roots are numerically hyper-sensitive to rounding errors, drifting outside the stability boundary $|z| = 1$. Factoring into small quadratic sections keeps every pole pair safely isolated.
2. **Q:** Why does `sosfiltfilt` work wonderfully offline yet break real-time live voice assistants?  
   **A:** Its backward pass runs from the future tail back to sample `0`. Live audio streams cannot look into future unrecorded speech and must run causally with persistent memory state `zi`.
3. **Q:** Why should you **avoid** applying pre-emphasis (`1 - 0.97 z^-1`) right before Whisper or Wav2Vec 2.0?  
   **A:** Pretrained transformers expect exact un-emphasized input spectra matching their pretraining data; injecting a `+6 dB/octave` high-pass boost skews acoustic input distributions and harms recognition accuracy.
4. **Q:** Why does reverberation often degrade single-channel ASR more severely than moderate stationary fan noise?  
   **A:** Reverberation convolves prior loud vowels forward across hundreds of milliseconds, directly smearing and masking subsequent weak consonants in time rather than adding uncorrelated uniform hiss.
5. **Q:** What causes eerie bubbly **"musical noise"** after naive spectral subtraction, and how does decision-directed Wiener filtering calm it?  
   **A:** Random frame-to-frame upward noise variance leaves isolated spectral peaks poking above average subtraction thresholds like brief ringing tones; decision-directed Wiener multiplies frames smoothly between `0` and `1` while smoothing SNR estimates across adjacent frames.
6. **Q:** What happens if denoising accidentally samples an active vowel inside `noise_frames`?  
   **A:** The denoiser mistakes the talker's vowel formants for steady background noise and hollows out the human voice itself.
7. **Q:** Why is `hangover_frames` essential inside Voice Activity Detection?  
   **A:** Oral closures before plosives (`/p/, /t/, /k/`) create short `40–80 ms` silent dips inside spoken words; hangover keeps segmentation active briefly after energy falls so words are not hacked into orphaned fragments.
8. **Q:** Why does `scipy.signal.resample_poly` combine a rational low-pass FIR filter directly with up/down indexing instead of naive array slicing?  
   **A:** Naive downsampling omits low-pass filtering (causing irreversible aliasing), while naive upsampling creates spectral mirror ghosts; polyphase filtering handles both safely without wasting multiplies on inserted zeros.
9. **Q:** Why does `0.9× / 1.1×` speed perturbation expand dataset speaker diversity more effectively than pitch-preserving time stretching?  
   **A:** Speeding or slowing raw waveforms simultaneously scales tempo and stretches vocal-tract pitch/formant frequencies slightly, mimicking genuine physical speaker-length variation alongside faster/slower talking styles.
10. **Q:** Why might blindly copying huge `time_mask` widths from English SpecAugment configs hurt Telugu or Hindi ASR?  
    **A:** Telugu and Hindi distinguish word meanings cleanly via subtle short vs. long vowels (`పలు` vs. `పాలు`) and crisp geminate durations; overly wide masks can wipe out those brief phonemic timing distinctions completely.

---

## 12. Verified Primary Sources

- [Suppression of acoustic noise in speech using spectral subtraction (Boll, 1979)](https://doi.org/10.1109/TASSP.1979.1163209) — Spectral subtraction denoising foundation (`boll-1979`)
- [Enhancement of speech corrupted by acoustic noise (Berouti, Schwartz, & Makhoul, 1979)](https://doi.org/10.1109/ICASSP.1979.1170788) — Oversubtraction ($\beta$) and spectral floor ($\gamma$) musical-noise guardrails (`berouti-1979`)
- [Enhancement and bandwidth compression of noisy speech (Lim & Oppenheim, 1979)](https://doi.org/10.1109/PROC.1979.11540) — Wiener speech enhancement theory (`lim-oppenheim-1979`)
- [Speech enhancement using a minimum-mean square error short-time spectral amplitude estimator (Ephraim & Malah, 1984)](https://doi.org/10.1109/TASSP.1984.1164453) — Decision-directed *a priori* SNR estimation (`ephraim-malah-1984`)
- [SpecAugment: A Simple Data Augmentation Method for ASR (Park et al., 2019)](https://arxiv.org/abs/1904.08779) — Frequency & time spectrogram masking (`specaugment-2019`)
- [SciPy Signal Processing Documentation](https://docs.scipy.org/doc/scipy/reference/signal.html) — `butter`, `sosfilt`, `sosfiltfilt`, and `resample_poly` (`scipy-signal-docs`)
- [Spectral Audio Signal Processing (Julius O. Smith III)](https://www.dsprelated.com/freebooks/sasp/) — Overlap-add, windows, and linear filtering (`jos-sasp`)
- [Introduction to Speech Processing (Aalto University)](https://speechprocessingbook.aalto.fi/) — Pre-emphasis, acoustic noise models, and VAD (`aalto-speech-book`)
