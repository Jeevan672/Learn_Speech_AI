# Chapter 1 — Sampling, PCM, Digital Waveforms & How Sound Enters Speech AI

> **Chapter Goal:** Start from **zero DSP background** and understand exactly how speaking **`"Hello"`** into a phone microphone becomes a list of numbers inside Python—covering sound physics, **sampling & Nyquist aliasing**, **quantization & bit depth**, **PCM / WAV files**, **clipping vs. dynamic range**, **mono vs. stereo**, and the human **source–filter** model ([`labs/part_01/chapter_01_waveforms.py`](../../labs/part_01/chapter_01_waveforms.py)).  
> **Code Modules:** [`src/speech_ai/common/audio_io.py`](../../src/speech_ai/common/audio_io.py) · [`src/speech_ai/phase1_dsp/waveforms.py`](../../src/speech_ai/phase1_dsp/waveforms.py) · **Visual Atlas:** [`diagrams/p1-dsp-feature-pipeline.html`](../../diagrams/p1-dsp-feature-pipeline.html) · **Notebook:** [`notebooks/01_audio_signal_foundations.ipynb`](../../notebooks/01_audio_signal_foundations.ipynb)

---

## Learning Objectives

By the end of Chapter 1, you will be able to:

1. **Beginner:** Explain in plain English how a microphone turns moving air into a list of digital numbers (**sampling + quantization + PCM**), hear **hard clipping** and **8-bit quantization crunch**, and explain why `16 kHz` works for speech recognition.
2. **Intermediate:** Inspect WAV files with `python-soundfile`, convert between linear amplitude and **decibels (`dBFS`)**, calculate **aliased frequencies**, avoid **wrong sample-rate metadata** & **mono/stereo mixing bugs**, and extract frame energy, ZCR, and pitch ($F_0$).
3. **Advanced:** Derive the **Dirac-comb spectral replication** behind Nyquist–Shannon, prove **`SQNR ≈ 6.02N + 1.76 dB`**, explain **TPDF dithering** & **G.711 $\mu$-law companding**, and connect waveform physics to **ASR (Ch. 4–9)** and **neural TTS (Ch. 12–15)**.

---

> **A Real-World Moment:**
> Pull out your phone and record yourself saying one short word: **`"Hello"`**. Less than a second later, your phone hands you a tiny `.wav` file—and inside that file sits **no letters, no syllables, and no picture of your voice**. Open it in Python and all you see is **`11,465` ordinary decimal numbers** bouncing above and below zero!
>
> **How on earth did your voice turn into a list of numbers—and how does Speech AI make sense of them?**

<div class="audio-demo-card">
  <div class="audio-demo-head">
    <strong>1. Clean Reference — <code>"Hello"</code> (16 kHz · int16-range PCM · -3 dBFS)</strong>
    <span class="audio-demo-meta">0.72 s · 22 KB · mono</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch01_hello_16k.wav">▶ Clean Hello</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch01_hello_16k.wav">Download <a href="../assets/audio/ch01_hello_16k.wav">ch01_hello_16k.wav</a>.</audio>
  <div class="audio-demo-head" style="margin-top:0.75rem;">
    <strong>2. Hard Clipped — Boosted Past <code>±1.0</code> (1,190 flat-topped samples!)</strong>
    <span class="audio-demo-meta">0.72 s · hear the harsh crackle!</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch01_hello_clipped.wav">▶ Clipped Hello</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch01_hello_clipped.wav">Download <a href="../assets/audio/ch01_hello_clipped.wav">ch01_hello_clipped.wav</a>.</audio>
  <div class="audio-demo-head" style="margin-top:0.75rem;">
    <strong>3. Quiet Speech at 8-bit Uniform PCM (then turned back up)</strong>
    <span class="audio-demo-meta">0.72 s · hear the gritty staircase hiss!</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch01_hello_8bit.wav">▶ 8-Bit Quiet</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch01_hello_8bit.wav">Download <a href="../assets/audio/ch01_hello_8bit.wav">ch01_hello_8bit.wav</a>.</audio>
</div>

> **Why This Problem Matters:**
> Every speech system in this book—from **Whisper & Conformer ASR (Ch. 4–9, 21)** to **FastSpeech 2, VITS & Voice Cloning TTS (Ch. 10–15)**—begins or ends right here with a **discrete audio waveform**. Silent errors in sample rate, clipping, channel mixing, or bit depth quietly break every neural model downstream.

> **In Plain English (No Math Needed):**
> Sound is **tiny ripples in air pressure**. When you speak `"Hello"`, your microphone tracks how hard air pushes inward and outward over time—just like measuring ripple height on a pond:
> - **<abbr class="term-tip" tabindex="0" data-term="Amplitude" data-def="How tall the air-pressure swing is away from zero. Bigger swings carry more energy and sound louder.">Amplitude</abbr> (How loud?):** Tall wave swings = loud; tiny swings = quiet whisper.
> - **<abbr class="term-tip" tabindex="0" data-term="Frequency (Hz)" data-def="How many full back-and-forth wave cycles happen in 1 second. Low Hz = deep bass; high Hz = crisp hiss or whistle.">Frequency</abbr> (How high or low?):** Measured in **Hertz (Hz)** — cycles per second. Deep voices vibrate slowly (`~100 Hz`); sharp `"s"` sounds vibrate rapidly (`4,000–8,000 Hz`).
> - **<abbr class="term-tip" tabindex="0" data-term="Sample Rate" data-def="How many pressure snapshots the microphone records each second (e.g., 16,000 snapshots/s = 16 kHz).">Sample Rate</abbr> (How often we snapshot):** Recording **`16,000` snapshots per second (`16 kHz`)** captures speech frequencies cleanly up to **`8,000 Hz`**.
> - **<abbr class="term-tip" tabindex="0" data-term="Bit Depth / PCM" data-def="How many rounding levels store each sample's height. 16-bit signed PCM uses 65,536 integer levels (-32,768 to +32,767).">Bit Depth & PCM</abbr> (How precisely we round height):** **16-bit PCM** rounds each snapshot onto `65,536` fine rungs—smooth enough that quantization hiss sits far below room noise!

> **Everyday Analogy *(and Its Limit)*:**
> Think of digitizing sound like making a **flipbook animation** (**sampling** = how many pages per second) traced on **graph paper** (**quantization** = how fine the grid lines are). More pages per second capture faster motion; finer grid lines capture gentler curves. *(Limit: unlike a camera shutter snapping independent pictures, a real microphone **must** filter out ultrasonic frequencies above half the sample rate **before** taking snapshots—otherwise fast ripples impersonate slow ones!)*

### Visual Walkthrough: Sound Wave → Sampling → Quantization → PCM Integers

<figure class="editorial-illustration">
  <img src="../assets/images/ch01_digitization_walkthrough.svg" alt="Real 18-sample slice from Hello recording showing continuous waveform, blue 16 kHz sample dots, coral quantization staircase, and real int16 PCM values">
  <figcaption><strong>Figure 1.1 — Real Digitization Walkthrough on <code>"Hello"</code>:</strong> What are you looking at? An actual <code>18</code>-sample slice (<code>~1.1 ms</code>) taken right out of the vowel inside <code>ch01_hello_16k.wav</code> above. Dashed curve = underlying continuous wave; <strong>blue dots</strong> = <code>16 kHz</code> snapshots (one every <code>62.5 µs</code>); <strong>coral staircase</strong> = exaggerated 4-bit rounding so you can see staircase error clearly (real 16-bit PCM uses <code>65,536</code> tiny steps!). The box prints the <strong>actual first 8 signed 16-bit integers</strong> stored in memory.</figcaption>
</figure>

### From Microphone to Software Tensor (4 Stages)

<figure class="editorial-fig">
<svg viewBox="0 0 820 144" role="img" aria-labelledby="fig-ch1-adc-title fig-ch1-adc-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch1-adc-title">Analog-to-Digital Speech Signal Chain</title>
  <desc id="fig-ch1-adc-desc">Four-stage digitization flow from microphone pressure wave p(t), through mandatory analog anti-aliasing low-pass filter, into sample-and-hold ADC conversion, yielding discrete array x[n].</desc>
  <defs>
    <marker id="adc-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="adc-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#adc-arr)" x1="186" y1="72" x2="216" y2="72"/>
  <line class="ef-edge-accent" marker-end="url(#adc-arr-acc)" x1="398" y1="72" x2="424" y2="72"/>
  <line class="ef-edge" marker-end="url(#adc-arr)" x1="604" y1="72" x2="630" y2="72"/>
  <rect class="ef-card" x="16" y="18" width="170" height="108" rx="8"/>
  <text class="ef-eyebrow" x="101" y="42" text-anchor="middle">1. TRANSDUCER</text>
  <text class="ef-title" x="101" y="67" text-anchor="middle">Microphone p(t)</text>
  <text class="ef-body" x="101" y="88" text-anchor="middle">Pressure ripples become</text>
  <text class="ef-body" x="101" y="106" text-anchor="middle">continuous voltage x(t)</text>
  <rect class="ef-card-accent" x="220" y="18" width="178" height="108" rx="8"/>
  <text class="ef-eyebrow-accent" x="309" y="42" text-anchor="middle">2. CRITICAL GUARD</text>
  <text class="ef-title" x="309" y="67" text-anchor="middle">Anti-Aliasing LPF</text>
  <text class="ef-body" x="309" y="88" text-anchor="middle">Blocks freqs &gt; fs / 2</text>
  <text class="ef-mono" x="309" y="107" text-anchor="middle">MUST precede sampling!</text>
  <rect class="ef-card" x="428" y="18" width="176" height="108" rx="8"/>
  <text class="ef-eyebrow" x="516" y="42" text-anchor="middle">3. DIGITIZER</text>
  <text class="ef-title" x="516" y="67" text-anchor="middle">Sample &amp; Hold + ADC</text>
  <text class="ef-body" x="516" y="88" text-anchor="middle">Freezes Ts = 1/fs slices</text>
  <text class="ef-body" x="516" y="106" text-anchor="middle">&amp; quantizes voltage</text>
  <rect class="ef-card-link" x="634" y="18" width="170" height="108" rx="8"/>
  <text class="ef-eyebrow-link" x="719" y="42" text-anchor="middle">4. SOFTWARE TENSOR</text>
  <text class="ef-title" x="719" y="67" text-anchor="middle">Discrete Array x[n]</text>
  <text class="ef-body" x="719" y="88" text-anchor="middle">float32 in [-1.0, +1.0]</text>
  <text class="ef-mono" x="719" y="107" text-anchor="middle">Feeds Ch. 2 / ASR / TTS</text>
</svg>
<figcaption><strong>Figure 1.2 — Analog-to-Digital Signal Chain:</strong> If you remove Stage 2 (the anti-aliasing filter), high frequencies above <code>f_s / 2</code> fold permanently into fake low whistles inside Stage 3—and no software filter can undo them afterward!</figcaption>
</figure>

### Why Raw Samples Challenge Computers (and Mono vs. Stereo)

- **Shift & sign sensitivity:** Delay `"Hello"` by `0.5 ms` (`8` samples) or flip its sign (`-x`): human ears hear *nothing* different, yet every raw number changes! That is why **Chapter 2** converts waveforms into frequency spectrograms.
- **Mono vs. Stereo:** One microphone = **mono** (`shape = (N,)`). Two microphones (left & right ears/mics) = **stereo** (`shape = (N, 2)`). Most ASR/TTS models expect **mono**. Averaging `(L + R) / 2` usually works—*unless* two microphones are wired out of phase, causing **phase cancellation** that hollows out the voice!
- **Clipping & Dynamic Range:** Digital integer audio caps at **`±1.0`** (`0 dBFS`). Pushing loudness past the ceiling slices off wave tops (**hard clipping**, heard in Clip 2 above!), adding harsh crackle. Keep peak headroom around `-1` to `-3 dBFS`.

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Ready to inspect WAV files in Python, compute Nyquist aliasing & decibels, and learn how human vocal cords shape vowels?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Physics, Decibels, Aliasing & Python Inspection

### 1.1 The Source–Filter Model of Human Speech

Hold your fingers lightly against your throat and hum `"zzzz"` vs. `"ssss"`. Engineers model human speech production as a **Source** (vocal-fold buzz or consonant hiss) passing through a movable **Filter** (throat, tongue, jaw, lips):

<figure class="editorial-fig">
<svg viewBox="0 0 820 316" role="img" aria-labelledby="fig-ch1-sf-title fig-ch1-sf-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch1-sf-title">The Source-Filter Model of Human Speech Production</title>
  <desc id="fig-ch1-sf-desc">Airflow from the lungs excites either vibrating vocal folds (voiced harmonics) or open turbulent constrictions (unvoiced hiss), then passes through the vocal tract acoustic resonator (formants F1-F3) before radiating out the lips.</desc>
  <defs>
    <marker id="sf-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="sf-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <path class="ef-edge-accent" marker-end="url(#sf-arr-acc)" d="M 152 158 L 172 158 Q 182 158 182 148 L 182 82 Q 182 72 192 72 L 204 72"/>
  <path class="ef-edge" marker-end="url(#sf-arr)" d="M 152 158 L 172 158 Q 182 158 182 168 L 182 234 Q 182 244 192 244 L 204 244"/>
  <path class="ef-edge-accent" marker-end="url(#sf-arr-acc)" d="M 464 72 L 480 72 Q 490 72 490 82 L 490 132 Q 490 142 500 142 L 508 142"/>
  <path class="ef-edge" marker-end="url(#sf-arr)" d="M 464 244 L 480 244 Q 490 244 490 234 L 490 184 Q 490 174 500 174 L 508 174"/>
  <line class="ef-edge" marker-end="url(#sf-arr)" x1="676" y1="158" x2="704" y2="158"/>
  <rect class="ef-card" x="16" y="104" width="136" height="108" rx="8"/>
  <text class="ef-eyebrow" x="84" y="130" text-anchor="middle">1. POWER SUPPLY</text>
  <text class="ef-title" x="84" y="156" text-anchor="middle">Lungs &amp; Airflow</text>
  <text class="ef-body" x="84" y="178" text-anchor="middle">Subglottal pressure</text>
  <text class="ef-body" x="84" y="195" text-anchor="middle">drives vocal airstream</text>
  <rect class="ef-card-accent" x="208" y="18" width="256" height="108" rx="8"/>
  <text class="ef-eyebrow-accent" x="336" y="42" text-anchor="middle">VOICED EXCITATION</text>
  <text class="ef-title" x="336" y="65" text-anchor="middle">Vocal Folds Snap &amp; Buzz</text>
  <text class="ef-body" x="336" y="86" text-anchor="middle">Harmonic ladder k·F0 (vowels, nasals)</text>
  <text class="ef-mono" x="336" y="106" text-anchor="middle">~ -12 dB/oct glottal spectral roll-off</text>
  <rect class="ef-card" x="208" y="190" width="256" height="108" rx="8"/>
  <text class="ef-eyebrow" x="336" y="214" text-anchor="middle">UNVOICED / TRANSIENT</text>
  <text class="ef-title" x="336" y="237" text-anchor="middle">Open Glottis + Constriction</text>
  <text class="ef-body" x="336" y="258" text-anchor="middle">Turbulence &amp; bursts (/s/, /sh/, /p/, /t/)</text>
  <text class="ef-mono" x="336" y="278" text-anchor="middle">Broadband high-freq 3–8 kHz energy</text>
  <rect class="ef-card-link" x="512" y="94" width="164" height="128" rx="8"/>
  <text class="ef-eyebrow-link" x="594" y="120" text-anchor="middle">2. ACOUSTIC FILTER</text>
  <text class="ef-title" x="594" y="145" text-anchor="middle">Vocal Tract Cavity</text>
  <text class="ef-body" x="594" y="168" text-anchor="middle">Throat, tongue, jaw &amp; lips</text>
  <text class="ef-body" x="594" y="186" text-anchor="middle">sculpts spectral peaks:</text>
  <text class="ef-mono" x="594" y="206" text-anchor="middle">Formants F1, F2, F3</text>
  <rect class="ef-card" x="708" y="104" width="96" height="108" rx="8"/>
  <text class="ef-eyebrow" x="756" y="130" text-anchor="middle">3. OUTPUT</text>
  <text class="ef-title" x="756" y="154" text-anchor="middle">Lips x(t)</text>
  <text class="ef-body" x="756" y="176" text-anchor="middle">+6 dB/oct lift</text>
  <text class="ef-body" x="756" y="194" text-anchor="middle">Hits microphone</text>
</svg>
<figcaption><strong>Figure 1.3 — Source–Filter Speech Production:</strong> Glottal buzz sets pitch (<code>F₀</code>: <code>85–180 Hz</code> adult men, <code>165–255 Hz</code> adult women); reshaping your mouth shifts resonant peaks called <strong>formants</strong> (<code>F₁, F₂, F₃</code>)—which is why you can sing the same vowel <code>/a/</code> on a low note or high note!</figcaption>
</figure>

| Vowel | Example Word | Articulatory Posture | Typical Adult Male $(F_1, F_2, F_3)$ (Hz) |
|---|---|---|---|
| `/i/` | *beat* | High tongue, pushed front, spread lips | `(270, 2290, 3010)` |
| `/a/` | *father* | Low jaw/tongue, open oral cavity | `(730, 1090, 2440)` |
| `/u/` | *boot* | High tongue pulled back, rounded lips | `(300, 870, 2240)` |

### 1.2 Decibels (`dBFS`), Sample Rates & Aliasing Formula

Because human hearing compresses loudness logarithmically (and power $\propto A^2$):

$$\text{Level}_{\text{dB}} = 20 \log_{10}\!\left(\frac{A}{A_{\text{ref}}}\right) = 10 \log_{10}\!\left(\frac{P}{P_{\text{ref}}}\right)$$

- **`+6 dB`** $\approx 2\times$ amplitude · **`+20 dB`** $= 10\times$ amplitude · **`+3 dB`** $\approx 2\times$ power · **`0 dBFS`** $=$ digital `±1.0` ceiling (float arrays can temporarily hold `|x| > 1`, but clip on integer PCM export!).

And if a tone above **Nyquist ($f_s / 2$)** slips past anti-aliasing (like naive `wav[::3]` downsampling!), it folds permanently to:

$$f_{\text{alias}} = \left| \bigl((|f| + f_s / 2) \bmod f_s\bigr) - f_s / 2 \right|$$

For example, at `f_s = 16,000 Hz`, a `13,500 Hz` whistle folds onto an audible **`2,500 Hz` phantom whistle**!

| Standard Rate | Nyquist Limit | Where Used | Trade-Off |
|---|---|---|---|
| **`8,000 Hz`** | `4,000 Hz` | PSTN phone lines, call centers | Softens `/s/` & `/f/` (`4–8 kHz` lost!) |
| **`16,000 Hz`** | `8,000 Hz` | **Whisper, Wav2Vec 2.0, HuBERT, Conformer** | Preserves formants & fricatives cleanly at `1/3` size of 48 kHz |
| **`22.05 / 24 kHz`** | `11–12 kHz` | Neural TTS & codecs (**Tacotron 2, VITS, EnCodec**) | Crisp airiness without ultrasonic waste |
| **`44.1 / 48 kHz`** | `22.05 / 24 kHz` | Music CDs, podcasts, broadcast video | Cushion above `20 kHz` human hearing limit |

> **Indian-Language Phonetics Preview (Ch. 8, 10):** Hindi aspiration (`पल` vs. `फल`), retroflex vs. dental stops (`ट` vs. `त`, `ట` vs. `త`), and Telugu vowel length (`పలు` vs. `పాలు`) rely on subtle `40–80 ms` cues—preserving `16 kHz+` bandwidth and `10 ms` frame resolution protects them cleanly!

### 1.3 Try It in Python (Expected Output Verified)

Throughout this textbook we standardize WAV/FLAC I/O on [`python-soundfile`](https://python-soundfile.readthedocs.io/) (avoiding deprecated `torchaudio` backend paths).

```python
import numpy as np, soundfile as sf
from speech_ai.phase1_dsp.waveforms import (
    aliased_frequency, compare_pcm_bit_depths, quantize_mulaw_8bit,
)

# 1. Inspect our real "Hello" WAV clip
wav, sr = sf.read("docs/assets/audio/ch01_hello_16k.wav")
print(f"Loaded Hello: sr={sr}, shape={wav.shape}, duration={len(wav)/sr:.3f}s, peak={np.max(np.abs(wav)):.3f}")

# 2. First 6 signed int16 PCM samples
pcm16 = np.round(wav[:6] * 32767).astype(np.int16)
print("First 6 int16 samples:", pcm16.tolist())

# 3. Nyquist aliasing check + quiet (-30 dBFS) 8-bit Linear vs G.711 mu-law
print("Alias 13,500 Hz @ 16 kHz ->", aliased_frequency(13500, 16000), "Hz")
quiet_tone = 0.0316 * np.sin(2 * np.pi * 440 * np.arange(1600) / 16000)
lin_sqnr = compare_pcm_bit_depths(quiet_tone, (8,))[0]["measured_sqnr_db"]
_, mulaw_sqnr = quantize_mulaw_8bit(quiet_tone)
print(f"Quiet (-30 dBFS) 8-bit SQNR: linear={lin_sqnr:.2f} dB vs mu-law={mulaw_sqnr:.2f} dB")
```

```output
Loaded Hello: sr=16000, shape=(11465,), duration=0.717s, peak=0.708
First 6 int16 samples: [-34, -26, -14, -7, 0, 9]
Alias 13,500 Hz @ 16 kHz -> 2500.0 Hz
Quiet (-30 dBFS) 8-bit SQNR: linear=20.44 dB vs mu-law=37.36 dB
```

### 1.4 Full CLI Lab & Common Audio Engineering Bugs

```bash
uv run python labs/part_01/chapter_01_waveforms.py --demo
```

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **Naive decimation (`x[::3]`)** | Metallic ringing whistles | Skips anti-aliasing LPF; always use `resample_poly` (Ch. 3) |
| **Wrong sample-rate metadata** | Chipmunk or slow-motion monster voice | Header says `16 kHz` while PCM bytes are `48 kHz`; never overwrite `sr` without resampling! |
| **Hard clipping (`\|x\| >= 1.0`)** | Harsh crackle & fake treble | Gain exceeded digital ceiling; leave `-1..-3 dBFS` headroom |
| **DC offset (`mean != 0`)** | Pops at edits; broken ZCR & pitch | Subtract mean or apply `50–80 Hz` high-pass filter |
| **Stereo phase cancellation** | Hollow, vanished vocals | Check individual channels before averaging `(L + R)/2` |
| **Peak-normalizing pure silence** | Roaring thermal hiss | Cap maximum gain (`max_gain_db=30.0` in `normalize_audio`) |

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the formal proofs for Nyquist spectral replication, SQNR = 6.02N + 1.76 dB, TPDF dithering, and G.711 μ-law?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Sampling Proofs, SQNR, Dithering & $\mu$-Law

<details class="quiz-answer">
<summary>Optional Mathematical Proof — Why Sampling Replicates Spectra Every fs</summary>
<div class="quiz-answer-body">
<p>Ideal impulse sampling multiplies continuous $x(t)$ by a periodic train of Dirac spikes spaced by $T_s = 1/f_s$. By the Fourier convolution theorem, multiplication in time becomes convolution in frequency with an impulse comb spaced by $f_s$:</p>
$$X_s(f) = \frac{1}{T_s} \sum_{k=-\infty}^{\infty} X(f - k f_s)$$
<p>That shifts and copies the original spectrum centered around $0, \pm f_s, \pm 2f_s, \dots$. Whenever the original signal band stays within $(-f_s/2, +f_s/2)$, adjacent copies never touch, so an ideal low-pass filter keeping only $[-f_s/2, +f_s/2]$ recovers $x(t)$ identically.</p>
</div>
</details>

<details class="quiz-answer">
<summary>Optional Mathematical Proof — Deriving SQNR ≈ 6.02N + 1.76 dB</summary>
<div class="quiz-answer-body">
<p>An $N$-bit uniform quantizer covering $[-1, +1]$ has step width $\Delta = 2 / 2^N = 2^{1 - N}$. Assuming busy signals keep rounding error $e \in [-\Delta/2, +\Delta/2]$ uniformly distributed, error variance is:</p>
$$\sigma_e^2 = \int_{-\Delta/2}^{+\Delta/2} e^2 \frac{1}{\Delta}\,de = \frac{\Delta^2}{12} = \frac{2^{2 - 2N}}{12}$$
<p>A full-scale sinusoid $\sin(\omega t)$ has signal power $\sigma_x^2 = 1/2$, giving $10\log_{10}(\sigma_x^2 / \sigma_e^2) = 10\log_{10}(1.5 \cdot 2^{2N}) \approx 6.02N + 1.76\text{ dB}$.</p>
</div>
</details>

- **TPDF Dithering:** Adding `±1` step triangular random noise *before* rounding breaks quiet distortion harmonics into smooth, velvety shimmer.
- **G.711 $\mu$-Law Companding ([ITU-T G.711](https://www.itu.int/rec/T-REC-G.711)):** Clusters fine levels near zero (lifting quiet `-30 dBFS` speech by `~17–22 dB` SQNR inside just `256` levels!) — the exact trick **WaveNet (Ch. 12)** later reused for 256-way softmax audio generation:

$$F(x) = \operatorname{sgn}(x)\frac{\ln(1 + \mu |x|)}{\ln(1 + \mu)}, \qquad \mu = 255, \; x \in [-1, 1]$$

- **Time-Domain Features & Pitch ($F_0$):** Slicing into `25 ms` frames (`10 ms` hop) enables **short-time energy**, **ZCR**, and **autocorrelation $F_0$** ([Rabiner, 1977](https://doi.org/10.1109/TASSP.1977.1162905))—watch for **octave doubling/halving** where lag $2\tau_0$ rivals true lag $\tau_0$.

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Where This Connects Next

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">ASR Input (Ch. 4–9)</div>
    <strong>Standardizing 16 kHz Mono</strong>
    Every ASR encoder expects verified sample-rate metadata, clean headroom, and mono `float32` waveforms in `[-1, +1]`.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">TTS Output (Ch. 12–15)</div>
    <strong>22.05 / 24 kHz Crisp Audio</strong>
    Neural vocoders export high-dynamic-range WAV/FLAC files where clipping or wrong bit depth ruins perceived voice naturalness.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Next Step (Ch. 2)</div>
    <strong>Seeing Hidden Frequencies</strong>
    In Chapter 2, we take this exact <code>ch01_hello_16k.wav</code> clip and transform it into FFT spectra, spectrograms, Mel bands, and MFCCs!
  </div>
</div>

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>Waveform</dt><dd>1D list of air-pressure snapshots over time (<code>float32</code> in <code>[-1, 1]</code> or signed <code>int16</code>).</dd></div>
  <div class="glossary-card"><dt>Sample Rate (<code>f_s</code>)</dt><dd>Number of measurements per second (e.g., <code>16,000 Hz</code> for ASR, <code>24,000 Hz</code> for TTS).</dd></div>
  <div class="glossary-card"><dt>Nyquist Limit &amp; Aliasing</dt><dd>Maximum representable frequency (<code>f_s / 2</code>); higher frequencies fold down as fake tones.</dd></div>
  <div class="glossary-card"><dt>Quantization &amp; PCM</dt><dd>Rounding sample heights onto finite integer rungs (16-bit PCM = <code>65,536</code> levels).</dd></div>
  <div class="glossary-card"><dt>Clipping &amp; dBFS</dt><dd>Flattening wave peaks past <code>±1.0</code> (<code>0 dBFS</code>), producing harsh harmonic crackle.</dd></div>
  <div class="glossary-card"><dt>Source–Filter Model</dt><dd>Vocal-fold pitch buzz (source) sculpted by throat/mouth resonances (formants <code>F₁–F₃</code>).</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Listening Lab:** Play all three `"Hello"` clips above (`Clean`, `Clipped`, `8-Bit Quiet`) and describe in 2 plain sentences how clipping differs from low-bit-depth staircase noise.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Aliasing Calculator:** Predict by hand where a `13,500 Hz` tone folds at `16,000 Hz`, then verify with `aliased_frequency(13500, 16000)`.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Quiet Speech $\mu$-Law:** Compare `compare_pcm_bit_depths(..., (8,))` vs. `quantize_mulaw_8bit` on `-32 dBFS` audio and explain the `>15 dB` gain in plain terms.
4. <span class="tier-badge tier-advanced">Advanced</span> **Octave Jump Debugging:** Test `autocorrelation_f0` on a `200 Hz` vowel with minimum pitch lowered to `40 Hz` and disable first-peak preference to observe octave halving firsthand.

---

## 6. Self-Check Quiz (10 Conceptual & Applied Questions)

1. **Q:** Why do two recordings of the exact same spoken vowel sound identical to a human ear even if one is shifted by `2 ms` or polarity-inverted (`-x[n]`), while raw L2 sample comparison flags them as completely different?  
   **A:** Your inner ear analyzes energy across frequency bands and envelopes over `10–30 ms` windows rather than comparing raw sample-by-sample signs or millisecond shifts. Polarity inversion shifts phase by `180°` globally without altering harmonic amplitudes or formant shapes.
2. **Q:** Why can a `16 kHz` ASR pipeline understand human languages cleanly even though young ears hear all the way up to `20 kHz`?  
   **A:** At `16 kHz`, Nyquist sits at `8 kHz`—covering vocal $F_0$ pitch, vowel formants $F_1$–$F_4$, nasal resonances, and the dominant energy of fricatives and plosive bursts that carry virtually all phonetic information.
3. **Q:** What goes wrong if someone drops a `48 kHz` audio file to `16 kHz` using Python slice `wav[::3]` instead of a polyphase resampler?  
   **A:** Naive skipping omits the low-pass anti-aliasing filter, folding real energy between `8 kHz` and `24 kHz` downward into `[0, 8 kHz]` as irreversible metallic aliasing noise.
4. **Q:** In physical articulatory terms, how do you change your mouth to go from `/i/` (*beat*) to `/a/` (*father*), and how do $F_1$ and $F_2$ respond?  
   **A:** You drop your jaw and pull your tongue lower/farther back. Jaw openness raises $F_1$ dramatically (`~270 Hz -> 730 Hz`), while pulling the tongue away from the front palate lowers $F_2$ sharply (`~2,290 Hz -> 1,090 Hz`).
5. **Q:** Why must a speech engineer recording Hindi or Telugu pay extra attention to quiet release gaps (`40–80 ms`) right after consonants like `/p/` vs `/pʰ/`?  
   **A:** Aspiration (Voice Onset Time) distinguishes completely separate words in Hindi and Telugu; aggressive thresholds or low-bit quantization can wipe out or bury that faint breathy aspiration cue.
6. **Q:** Why does boosting digital volume by `+6 dB` roughly double linear amplitude, whereas boosting by `+20 dB` multiplies linear amplitude by `10`?  
   **A:** Because decibels use $20\log_{10}(\text{ratio})$ for amplitudes: $20\log_{10}(2) \approx 6.02\text{ dB}$ and $20\log_{10}(10) = 20\text{ dB}$.
7. **Q:** Why does uniform 8-bit PCM sound reasonable on loud shouting (`~50 dB` SNR) yet degrade horribly during quiet speech endings?  
   **A:** Fixed step size $\Delta$ gives constant quantization noise power regardless of speech volume; when speech shrinks `-30 dB` quieter, it spans far fewer quantization steps, pulling effective SNR down below `20 dB`.
8. **Q:** Why does TPDF dithering add *noise* to improve quiet audio quality, and how did $\mu$-law influence WaveNet?  
   **A:** Adding ~1 step of triangular random dither breaks up deterministic rounding squares into soft, unnoticeable uncorrelated hiss. $\mu$-law compressed quiet steps closer together in `256` levels, which WaveNet later repurposed to convert raw audio generation into clean 256-way classification.
9. **Q:** Looking at one `25 ms` frame, you measure high RMS energy + low ZCR (`0.08`) vs. medium energy + very high ZCR (`0.52`). Which sound types are these, and what happens if your recording has positive DC offset?  
   **A:** High energy + low ZCR is a periodic voiced vowel/sonorant; medium energy + high ZCR is an unvoiced fricative (`/s/`, `/f/`, `/sh/`). Positive DC offset shifts small waves above zero, falsely dragging ZCR toward `0` and biasing autocorrelation positive at every lag.
10. **Q:** Why can a pitch tracker jump down cleanly by half (`F0 / 2`, e.g., `220 Hz -> 110 Hz`)?  
    **A:** Because a periodic wave repeats equally cleanly at *two* periods ($2\tau_0$) as at one period ($\tau_0$), allowing noise or subtle pulse variations to push the second-harmonic lag peak slightly past the true first-period peak.

---

> **Chapter Summary & Key Takeaways:**
> - **Sound → Digital Numbers:** Air pressure ripples → anti-aliasing LPF → sampling (`16 kHz` ASR / `24 kHz` TTS) → quantization (`int16` PCM / `float32`).
> - **Respect the ceiling & Nyquist:** Leave `-1..-3 dBFS` headroom, never downsample without filtering, and always verify sample-rate metadata.
> - **Next step:** In **Chapter 2**, we turn our exact `"Hello"` waveform into **FFT spectra, STFT spectrograms, Mel bands, and MFCCs**!

## 7. Further Reading & Verified Research Sources

**Accessible Tutorials & Docs (Beginner–Intermediate):**
- [Introduction to Speech Processing (Aalto University)](https://speechprocessingbook.aalto.fi/) (`aalto-speech-book`) · [python-soundfile Documentation](https://python-soundfile.readthedocs.io/) (`soundfile-docs`) · [NumPy Reference](https://numpy.org/doc/stable/) (`numpy-docs`)

**Authoritative Standards & Primary Papers (Advanced):**
- [Mathematics of the Discrete Fourier Transform (Julius O. Smith III)](https://www.dsprelated.com/freebooks/mdft/) (`jos-mdft`)
- [ITU-T Recommendation G.711 ($\mu$-law / A-law PCM)](https://www.itu.int/rec/T-REC-G.711) (`itu-g711`)
- [On the use of autocorrelation analysis for pitch detection (Rabiner, 1977)](https://doi.org/10.1109/TASSP.1977.1162905) (`rabiner-1977`)
