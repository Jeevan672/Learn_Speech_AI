# Chapter 3 — Filtering, Noise, VAD, Resampling & Augmentation

> **Chapter Goal:** Start from **zero DSP background** and understand how messy real-world recordings (fan hum, traffic, room echo, silence) are cleaned, segmented, resampled, and augmented for production Speech AI—and when preprocessing **helps** vs. silently **hurts** neural models ([`labs/part_01/chapter_03_pipeline.py`](../../labs/part_01/chapter_03_pipeline.py)).  
> **Code Module:** [`src/speech_ai/phase1_dsp/pipeline.py`](../../src/speech_ai/phase1_dsp/pipeline.py) · **Interactive Notebook:** [`notebooks/01_audio_signal_foundations.ipynb`](../../notebooks/01_audio_signal_foundations.ipynb)

---

## Learning Objectives

By the end of Chapter 3, you will be able to:

1. **Beginner:** Hear the difference between **clean, noisy, Wiener-denoised, and reverberant** speech, explain what **low-pass / high-pass / band-pass filters**, **SNR**, **VAD + hangover**, and **data augmentation** do in plain English.
2. **Intermediate:** Choose **FIR vs. IIR (`sos`)** filters, avoid **causal vs. zero-phase boundary bugs**, **pre-emphasis mismatches on Whisper**, **resampling aliasing**, and **VAD clipping stops**, and run verified Python preprocessing.
3. **Advanced:** Explain **Boll spectral subtraction & musical noise**, **Berouti oversubtraction/floor**, **Ephraim–Malah decision-directed Wiener gain** $\xi(\omega, t)$, and multilingual **SpecAugment** guardrails for **Hindi/Telugu** timing contrasts (**Ch. 8, 10**).

---

> **A Real-World Moment:**
> Step out of a quiet studio into a kitchen, moving bus, or echoed classroom and say **`"Hello, welcome to Speech AI."`** Now listen to the four recordings below: the **exact same sentence** clean, buried in `8 dB` background hiss, cleaned by our repo's **Wiener filter (`+8.2 dB` SNR!)**, and bounced around a tiled hall (`RT60 = 0.45 s`).
>
> **How do Speech AI systems separate human voice from noise, silence, and echo—without accidentally wrecking the words?**

<div class="audio-demo-card">
  <div class="audio-demo-head">
    <strong>1. Clean Reference — <code>"Hello, welcome to Speech AI."</code> (macOS ref, padded)</strong>
    <span class="audio-demo-meta">2.66 s · 16 kHz mono · 0.25 s lead silence</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch03_clean_speech.wav">▶ Clean</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch03_clean_speech.wav">Download <a href="../assets/audio/ch03_clean_speech.wav">ch03_clean_speech.wav</a>.</audio>
  <div class="audio-demo-head" style="margin-top:0.75rem;">
    <strong>2. Noisy Input — Additive White Noise (measured <code>7.96 dB</code> SNR)</strong>
    <span class="audio-demo-meta">2.66 s · real <code>add_awgn</code> output</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch03_noisy_speech.wav">▶ Noisy (8 dB)</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch03_noisy_speech.wav">Download <a href="../assets/audio/ch03_noisy_speech.wav">ch03_noisy_speech.wav</a>.</audio>
  <div class="audio-demo-head" style="margin-top:0.75rem;">
    <strong>3. Wiener Denoised — After <code>wiener_denoise()</code> (measured <code>16.16 dB</code> SNR, +8.20 dB!)</strong>
    <span class="audio-demo-meta">2.66 s · hear how soft &amp; natural the background becomes</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch03_wiener_speech.wav">▶ Wiener (+8.2 dB)</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch03_wiener_speech.wav">Download <a href="../assets/audio/ch03_wiener_speech.wav">ch03_wiener_speech.wav</a>.</audio>
  <div class="audio-demo-head" style="margin-top:0.75rem;">
    <strong>4. Room Echo — Simulated Reverberation (<code>RT60 = 0.45 s</code>)</strong>
    <span class="audio-demo-meta">2.66 s · real <code>simulate_reverb</code> output</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch03_reverb_speech.wav">▶ Reverb</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch03_reverb_speech.wav">Download <a href="../assets/audio/ch03_reverb_speech.wav">ch03_reverb_speech.wav</a>.</audio>
</div>

> **Why This Problem Matters:**
> Bad preprocessing quietly ruins production Speech AI: feeding long silence makes Whisper hallucinate `"Thank you for watching!"`, aggressive noise gates chop off consonant bursts, naive resampling adds metallic aliasing whistles, and un-checked denoisers can actually **hurt** modern ASR accuracy!

> **In Plain English (No Math Needed):**
> Think of this chapter as your **audio cleanup and training-prep toolkit**:
> - **<abbr class="term-tip" tabindex="0" data-term="Digital Filter" data-def="A tool that keeps useful frequencies (human voice) and turns down unwanted ones (low traffic rumble or high electrical hiss).">Filters (Low/High/Band-Pass)</abbr>:** Just like bass/treble knobs on a speaker — **High-Pass** cuts low rumble, **Low-Pass** cuts sharp hiss, **Band-Pass** keeps the middle voice range.
> - **<abbr class="term-tip" tabindex="0" data-term="SNR (Signal-to-Noise Ratio)" data-def="How much louder the speech is than the background noise, measured in decibels (dB). Higher dB = cleaner audio.">SNR</abbr> & <abbr class="term-tip" tabindex="0" data-term="Wiener Filter" data-def="A smart spectrogram dimmer that softly turns down noisy frequency cells while keeping loud speech cells bright.">Wiener Denoising</abbr>:** SNR measures *"voice loudness vs. background loudness."* Wiener gently dims quiet hiss without chopping words.
> - **<abbr class="term-tip" tabindex="0" data-term="VAD (Voice Activity Detection)" data-def="An automatic gatekeeper that finds start/end times of speech so long silent gaps are skipped safely.">VAD + Hangover</abbr>:** A smart gatekeeper that spots *"someone is talking"* vs. *"silence,"* waiting a tiny moment (**hangover**) before shutting off so mid-word pauses aren't chopped!
> - **<abbr class="term-tip" tabindex="0" data-term="SpecAugment" data-def="Training trick that paints random blank stripes across spectrograms so AI learns to fill in missing frequencies or brief dropouts.">Data Augmentation</abbr>:** Intentionally adding faint noise, echo, or blank spectrogram stripes during training so the AI handles messy real rooms confidently!

> **Everyday Analogy *(and Its Limit)*:**
> Think of **audio preprocessing** like **editing a phone photo before reading street signs**: crop away empty sky (**VAD**), soften grain (**Wiener**), keep letters sharp (**band-pass**), and during practice intentionally blur or shade random signs (**augmentation**). *(Limit: over-denoising audio is like over-sharpening a photo—it erases tiny faint consonant cues like `"f"` vs. `"s"` that models genuinely need!)*

### Visual Guide: How Low-Pass, High-Pass & Band-Pass Filters Shape Frequencies

<figure class="editorial-illustration">
  <img src="../assets/images/ch03_filter_responses.svg" alt="Measured 4th-order Butterworth SOS frequency responses showing Low-Pass 1.5 kHz, High-Pass 300 Hz, and Band-Pass 300-4000 Hz at 16 kHz sample rate">
  <figcaption><strong>Figure 3.1 — Measured 4th-Order Butterworth SOS Filter Curves (<code>fs = 16 kHz</code>):</strong> Computed directly with <code>scipy.signal.sosfreqz</code>. <strong>Blue (Low-Pass, 1.5 kHz)</strong> keeps bass &amp; rolls off high hiss; <strong>Coral (High-Pass, 300 Hz)</strong> strips fan/traffic rumble; <strong>Dashed Green (Band-Pass, 300–4 kHz)</strong> isolates the core telephone voice band (Speech AI usually uses a wider <code>80–7,600 Hz</code> passband so <code>/s/</code> and <code>/f/</code> stay crisp!).</figcaption>
</figure>

### Common Types of Real-World Audio Noise

- **Low rumble (`< 80 Hz`):** AC hum (`50/60 Hz`), microphone bumps, bus engines.
- **Steady broadband hiss:** Air conditioners, laptop fans, poor mic preamps (heard in Clip 2!).
- **Room reverberation (`RT60`):** Delayed wall echoes smearing vowels into following consonants (heard in Clip 4!).

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Ready to compare FIR vs. IIR (`sos`), streaming `zi` state, resampling, VAD mistakes, and run verified Python preprocessing?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Filtering, Resampling, VAD, Augmentation & Python

### 1.1 FIR vs. IIR (`sos`), Boundary Effects & Streaming `zi`

- **FIR (Weighted Moving Average):** Uses only past *inputs* (`x[n], x[n-1], ...`). Always **BIBO stable**, easy **linear phase**, but steep low cutoffs need hundreds of taps.
- **IIR (Feedback Echo Loop):** Also feeds back past *outputs* (`y[n-1], y[n-2]`). Very cheap (**Butterworth** has flat passband!), provided poles stay inside the unit circle (`|z| < 1`).
- **Why Second-Order Sections (`sos`) save you from `NaN`:** High-degree `(b, a)` polynomials lose floating-point precision easily (`N >= 6` or `80 Hz @ 48 kHz`) and explode to `NaN`! Factoring into tiny 2-pole blocks (`output="sos"` in [`butterworth_filter`](../../src/speech_ai/phase1_dsp/pipeline.py)) stays rock solid.
- **Offline Zero-Phase (`sosfiltfilt`) vs. Causal Streaming (`zi`):** `sosfiltfilt` filters forward then backward (**zero phase lag, double slope**) — wonderful on saved files, **illegal in live audio** (needs future samples!). Resetting `sosfilt` on every `20 ms` mic chunk creates audible 50 Hz ticking clicks at boundaries; carry persistent filter state **`zi`** across chunks (`CausalButterworthStream`)!
- **Pre-Emphasis Warning:** Classic pipelines tilt speech up `+6 dB/oct` via $y[n] = x[n] - 0.97 x[n-1]$ to sharpen upper formants. **Never** feed pre-emphasized audio blindly into **Whisper, Wav2Vec 2.0, or HuBERT**—they expect un-emphasized spectra!

### 1.2 Additive Noise vs. Convolutive Room Reverb ($RT_{60}$)

$$y[n] = (s * h_{\text{room}})[n] + d[n]$$

- **Additive noise (`+ d[n]`):** Unrelated background sound sums linearly on top of voice.
- **Room reverb (`s * h_room`):** Wall reflections smear loud vowels forward across `50–500+ ms`, drowning quiet consonants that follow! **$RT_{60}$** measures how long echoes take to decay `-60 dB` (`~0.15 s` studio booth vs. `0.6–1.2 s` concrete room).

### 1.3 Hangover VAD, Silence-Trimming Mistakes & Resampling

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
<figcaption><strong>Figure 3.2 — Frontend Conditioning &amp; Segmentation:</strong> Strip sub-80 Hz rumble via stable SOS filtering, smooth noise with Wiener gain, and latch <code>hangover_frames</code> in VAD so short stop closures never split words apart.</figcaption>
</figure>

- **VAD combines 3 checks:** (1) Relative frame energy (`dB` below peak), (2) **ZCR guard** (flags erratic thermal hiss `ZCR > 0.45–0.65`, tuned gently so `/s/` & `/sh/` survive!), and (3) **Hangover (`5–15` frames = `50–150 ms`)** so silent airtight closures before `/p/, /t/, /k/` don't split `"a big dog"` or clip Hindi/Telugu aspiration!
- **Safe Polyphase Resampling (`scipy.signal.resample_poly`):** Converts `48 kHz → 16 kHz` (`1/3`) or `16 kHz → 24 kHz` (`3/2`) with a built-in linear-phase anti-aliasing / anti-imaging FIR filter—preventing both downward **aliasing** and upward **spectral images** without multiplying inserted zeros!

### 1.4 Data Augmentation & SpecAugment ([Park et al., 2019](https://arxiv.org/abs/1904.08779))

| Augmentation | Domain | Simulates | Key Guardrail |
|---|---|---|---|
| **AWGN (`0–20 dB SNR`)** | Waveform | Fans, traffic, cafés | Peak-normalize after mixing so peaks stay `< 1.0` |
| **Room RIR (`RT60 = 0.2–0.8 s`)** | Waveform | Far-field mics & rooms | Update segment end times for reverb tails |
| **Speed Perturb (`0.9/1.0/1.1×`)** | Waveform | Tempo + mild vocal-tract size shift | Cheap `3×` effective dataset diversity |
| **Gain Jitter (`±6 dB`)** | Waveform | Quiet vs. loud speakers | Prevents overfitting absolute volume |
| **SpecAugment** | Log-Mel | Missing frequency bands & short dropouts | **Telugu/Hindi:** cap `max_time_mask` tightly (`<= 100 ms`) so short/long vowels (`పలు` vs. `పాలు`) aren't erased! |

### 1.5 Try It in Python (Expected Output Verified)

Verify the exact SNR improvement of our `ch03_wiener_speech.wav` clip, plus filtering, `16 → 24 kHz` resampling, and VAD segmentation:

```python
import numpy as np, soundfile as sf
from speech_ai.phase1_dsp.pipeline import butterworth_filter, resample_audio, vad_energy_zcr

def snr_db(clean, test):
    err = clean - test
    return float(10.0 * np.log10(np.sum(clean ** 2) / np.maximum(np.sum(err ** 2), 1e-12)))

clean, sr = sf.read("docs/assets/audio/ch03_clean_speech.wav")
noisy, _ = sf.read("docs/assets/audio/ch03_noisy_speech.wav")
wiener, _ = sf.read("docs/assets/audio/ch03_wiener_speech.wav")
print(f"SNR noisy={snr_db(clean, noisy):.2f} dB -> wiener={snr_db(clean, wiener):.2f} dB")

hp = butterworth_filter(noisy, sample_rate=sr, cutoff_hz=80.0, btype="highpass", order=4, zero_phase=True)
up24 = resample_audio(clean, sr, 24000)
mask, segs = vad_energy_zcr(clean, sample_rate=sr)
print(f"HP shape={hp.shape}, 16k->24k shape={up24.shape}, VAD active={int(mask.sum())}/{len(mask)}, segments={[(round(a,2), round(b,2)) for a,b in segs]}")
```

```output
SNR noisy=7.96 dB -> wiener=16.16 dB
HP shape=(42506,), 16k->24k shape=(63759,), VAD active=190/265, segments=[(0.26, 0.82), (0.96, 1.57), (1.62, 1.88), (1.86, 2.42)]
```

### 1.6 Full CLI Lab & Common Preprocessing Failures

```bash
uv run python labs/part_01/chapter_03_pipeline.py --demo
```

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **`sosfiltfilt` in live callback** | 50 Hz clicking buzz between chunks | Backward pass fails across seams; use `CausalButterworthStream` with `zi` |
| **Zero leading silence** | Hollow, robotic denoised voice | `noise_frames` averages actual vowels; run VAD first to locate noise |
| **Missing VAD hangover** | `"pat"` clipped into `"at"` | Stops/aspirations trigger false silence; add `5–15` hangover frames |
| **Reverb tail stretches VAD** | Huge trailing silence segments | `RT60 ≈ 0.5 s` decays slowly; raise trailing floor slightly |
| **Hidden clipping after noise mix** | Broken SNR & harsh crackle | Adding noise/reverb exceeds `±1.0`; peak-normalize to `-1..-3 dBFS` |

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the formal Boll/Berouti spectral subtraction equations and Ephraim–Malah decision-directed Wiener gain?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Spectral Subtraction, Musical Noise & Decision-Directed Wiener

- **Why Boll ([1979](https://doi.org/10.1109/TASSP.1979.1163209)) Creates "Musical Noise":** Subtracting average noise magnitude $|\hat{D}(\omega)|$ from noisy STFT $|Y(\omega, t)|$ leaves random upward noise spikes winking on and off every `10 ms` like eerie watery bells! [Berouti, Schwartz, & Makhoul (1979)](https://doi.org/10.1109/ICASSP.1979.1170788) tame this with **oversubtraction ($\beta > 1$)** and a smooth **spectral floor ($\gamma \in [0.02, 0.1]$)**: $|\hat{S}| = \max(|Y| - \beta|\hat{D}|,\; \gamma|\hat{D}|)$.

- **Decision-Directed Wiener Gain ([Lim & Oppenheim, 1979](https://doi.org/10.1109/PROC.1979.11540); [Ephraim & Malah, 1984](https://doi.org/10.1109/TASSP.1984.1164453)):** Applies a soft multiplier $G(\omega, t) \in [0, 1]$ minimizing expected MSE:

$$G(\omega, t) = \frac{\xi(\omega, t)}{1 + \xi(\omega, t)}, \qquad \xi(\omega, t) = \frac{P_S(\omega, t)}{P_D(\omega, t)}$$

Here $\xi(\omega, t)$ is the ***a priori* SNR**. Blending `92%` of the previous frame's cleaned speech power estimate with `8%` of current excess power prevents frame-to-frame gain jitter and eliminates harsh musical noise (`+8.2 dB` on our real `"Hello, welcome..."` demo above!).

> **Production Warning — Denoisers Can Hurt Large ASR:** Always A/B test WER before putting a single-channel denoiser in front of **Whisper** or **Conformer**! Removing subtle voiceless puffs (`/f/, /θ/`, Hindi aspiration) often costs more WER than mild background noise—multi-condition noisy training frequently wins.

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Where This Connects Next

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">ASR &amp; Voice Agents (Ch. 4–9, 27)</div>
    <strong>Blocking Silence Hallucinations</strong>
    Hangover VAD &amp; endpointing cut wasted GPU compute and stop Whisper from hallucinating on empty air.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Robust Training (Ch. 7–8)</div>
    <strong>Noise, Reverb &amp; SpecAugment</strong>
    Teaching acoustic models invariances on Telugu, Hindi &amp; English without erasing vowel-length cues.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Production Pipelines (Ch. 16–20)</div>
    <strong>Safe Resampling &amp; Streaming State</strong>
    <code>resample_poly</code> + persistent <code>zi</code> filters anchor every live microphone callback in Part IV.
  </div>
</div>

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>SOS Filter</dt><dd>Second-Order Sections — cascaded 2-pole filter blocks preventing high-order <code>NaN</code> blowups.</dd></div>
  <div class="glossary-card"><dt>Causal State (<code>zi</code>)</dt><dd>Filter memory carried between live audio chunks to prevent clicking seams.</dd></div>
  <div class="glossary-card"><dt>Reverberation (<code>RT₆₀</code>)</dt><dd>Time for room echoes to fade <code>-60 dB</code>; smears vowels over following consonants.</dd></div>
  <div class="glossary-card"><dt>Musical Noise</dt><dd>Warbling bell artifacts left by hard spectral subtraction spikes.</dd></div>
  <div class="glossary-card"><dt>Hangover VAD</dt><dd>Holding speech detection open <code>50–150 ms</code> past quiet dips so stop closures stay intact.</dd></div>
  <div class="glossary-card"><dt>SpecAugment</dt><dd>Random frequency/time masking on Log-Mel spectrograms during neural training.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Listening Lab:** Play all four clips (`Clean`, `Noisy`, `Wiener`, `Reverb`) and describe in 2 sentences how **reverb** harms clarity differently from **white hiss**.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Causal vs. Zero-Phase Ringing:** Pass a single spike (`1.0` at `n = 100`) into `butterworth_filter(..., zero_phase=True)` vs. `False`. Explain why zero-phase ripples appear *before* `n = 100` while causal ripples stay strictly *after*.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **VAD Hangover Sweep:** Test the interactive VAD & SpecAugment lab below with `hangover = 0` vs. `hangover = 8` on the intra-word `60 ms` stop dip and report what happens to segment counts.
4. <span class="tier-badge tier-advanced">Advanced</span> **Musical Noise Sweep:** Sweep `add_awgn` across `[20, 10, 5, 0]` dB SNR comparing `spectral_subtraction_denoise` vs. `wiener_denoise` and note at what SNR musical noise becomes obvious.

---

## 6. Self-Check Quiz (10 Conceptual & Applied Questions)

1. **Q:** Why can high-order `(b, a)` IIR filters explode to `NaN` in floating point while Second-Order Sections (`sos`) stay rock solid?  
   **A:** High-degree denominator roots are hyper-sensitive to rounding errors and can drift outside $|z| = 1$. Factoring into small quadratic sections isolates each pole pair safely.
2. **Q:** Why does `sosfiltfilt` work wonderfully offline yet break real-time live voice assistants?  
   **A:** Its backward pass reads from the future tail back to sample `0`; live streams must run causally with persistent memory state `zi`.
3. **Q:** Why should you **avoid** applying pre-emphasis (`1 - 0.97 z^-1`) right before Whisper or Wav2Vec 2.0?  
   **A:** Pretrained transformers expect un-emphasized spectra matching their pretraining data; injecting `+6 dB/oct` boost skews input distributions and hurts accuracy.
4. **Q:** Why does reverberation often degrade single-channel ASR more severely than moderate stationary fan noise?  
   **A:** Reverberation convolves prior loud vowels forward across hundreds of milliseconds, smearing subsequent weak consonants rather than adding uncorrelated hiss.
5. **Q:** What causes eerie bubbly **"musical noise"** after naive spectral subtraction, and how does decision-directed Wiener filtering calm it?  
   **A:** Random upward noise spikes poke above subtraction thresholds like brief ringing tones; decision-directed Wiener applies smooth `[0, 1]` gain with cross-frame SNR smoothing.
6. **Q:** What happens if denoising accidentally samples an active vowel inside `noise_frames`?  
   **A:** The denoiser mistakes vowel formants for steady background noise and hollows out the voice itself.
7. **Q:** Why is `hangover_frames` essential inside Voice Activity Detection?  
   **A:** Oral closures before plosives (`/p/, /t/, /k/`) create short `40–80 ms` silent dips inside words; hangover bridges them so words stay intact.
8. **Q:** Why does `scipy.signal.resample_poly` combine a rational low-pass FIR filter directly with up/down indexing instead of naive array slicing?  
   **A:** Naive downsampling causes irreversible aliasing, and naive upsampling creates spectral mirror ghosts; polyphase filtering prevents both while skipping multiplies on inserted zeros.
9. **Q:** Why does `0.9× / 1.1×` speed perturbation expand dataset speaker diversity more effectively than pitch-preserving time stretching?  
   **A:** Scaling raw waveforms changes both tempo and vocal-tract pitch/formant scale slightly, simulating physical speaker diversity alongside speaking speed.
10. **Q:** Why might blindly copying huge `time_mask` widths from English SpecAugment configs hurt Telugu or Hindi ASR?  
    **A:** Telugu and Hindi encode meaning via short vs. long vowels (`పలు` vs. `పాలు`) and geminate durations; overly wide masks can erase those timing contrasts entirely.

---

> **Chapter Summary & Key Takeaways:**
> - **Clean smartly:** Use `sos` filters (`zi` for streaming!), polyphase resampling, and hangover VAD to protect consonants and stop silence hallucinations.
> - **Test before deploying denoisers:** Wiener beats naive subtraction (`+8.2 dB` on our demo clip!), yet always check WER on pretrained Whisper/Conformer.
> - **You finished Part I!** Next in **Part II · Chapter 4**, we dive into **Speech Recognition (`ASR`)**: how HMMs, GMMs, and **CTC** turn spectrogram frames into written words!

## 7. Further Reading & Verified Research Sources

**Accessible Tutorials & Docs (Beginner–Intermediate):**
- [SciPy Signal Processing Documentation](https://docs.scipy.org/doc/scipy/reference/signal.html) (`scipy-signal-docs`) · [Introduction to Speech Processing (Aalto University)](https://speechprocessingbook.aalto.fi/) (`aalto-speech-book`) · [Spectral Audio Signal Processing (Julius O. Smith III)](https://www.dsprelated.com/freebooks/sasp/) (`jos-sasp`)

**Primary Research Papers (Advanced):**
- [Boll (1979)](https://doi.org/10.1109/TASSP.1979.1163209) (`boll-1979`) · [Berouti, Schwartz, & Makhoul (1979)](https://doi.org/10.1109/ICASSP.1979.1170788) (`berouti-1979`) · [Lim & Oppenheim (1979)](https://doi.org/10.1109/PROC.1979.11540) (`lim-oppenheim-1979`) · [Ephraim & Malah (1984)](https://doi.org/10.1109/TASSP.1984.1164453) (`ephraim-malah-1984`) · [SpecAugment (Park et al., 2019)](https://arxiv.org/abs/1904.08779) (`specaugment-2019`)
