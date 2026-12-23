# Chapter 2 — Fourier Transform, STFT, Spectrograms, Mel Hearing & MFCCs

> **Chapter Goal:** Start from **zero Fourier math** and discover how a computer turns the exact **`"Hello"`** recording from Chapter 1 into **frequencies, spectrograms, Mel bands, and MFCCs**—understanding **DFT/FFT**, **windowing & leakage**, **STFT time–frequency trade-offs**, **Mel psychoacoustics**, and **cepstral features** ([`labs/part_01/chapter_02_spectrogram.py`](../../labs/part_01/chapter_02_spectrogram.py)).  
> **Code Module:** [`src/speech_ai/phase1_dsp/spectral.py`](../../src/speech_ai/phase1_dsp/spectral.py) · **Visual Atlas:** [`diagrams/p1-dsp-feature-pipeline.html`](../../diagrams/p1-dsp-feature-pipeline.html) · **Notebook:** [`notebooks/01_audio_signal_foundations.ipynb`](../../notebooks/01_audio_signal_foundations.ipynb)

---

## Learning Objectives

By the end of Chapter 2, you will be able to:

1. **Beginner:** Explain in plain English why computers convert raw waveforms into **sheet-music spectrograms**, what the **Mel scale** mimics in the human ear, and why **MFCCs** summarize vocal-tract shape.
2. **Intermediate:** Follow the **same `"Hello"` clip** through **FFT → STFT → Log-Mel → MFCC**, avoid **periodic vs. symmetric window bugs**, **window vs. hop-size confusion**, and **HTK vs. Slaney Mel mismatches**, and verify exact tensor shapes in Python.
3. **Advanced:** Derive **complex orthogonality & Parseval's theorem**, explain **COLA vs. NOLA** weighted overlap-add, apply the **orthonormal DCT-II & Furui $\Delta/\Delta\Delta$** equations, and trace why neural ASR shifted from `39`-dim MFCCs to `80`-bin log-Mels and learned 1D CNN stems (**Ch. 4–15**).

---

> **A Real-World Moment:**
> Open the **`"Hello"`** waveform from Chapter 1. You see `11,465` jagged numbers bouncing up and down. Now ask a simple question: **is a deep bass voice playing, a crisp `"s"` hiss, or both at once?** Looking at raw wave height alone makes it nearly impossible to tell — especially when two sounds overlap in air!
>
> **How can a computer tell *which* frequencies are inside `"Hello"`—and *when* each one happens?**

<div class="audio-demo-card">
  <div class="audio-demo-head">
    <strong>Recurring Sample — <code>"Hello"</code> (Exact Same Clip From Ch. 1 · 16 kHz mono)</strong>
    <span class="audio-demo-meta">0.72 s · 11,465 samples · fed into every stage below</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch01_hello_16k.wav">▶ Play Hello</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch01_hello_16k.wav">Download <a href="../assets/audio/ch01_hello_16k.wav">ch01_hello_16k.wav</a>.</audio>
</div>

> **Why This Problem Matters:**
> Every modern ASR and TTS frontend—from **Whisper (`80/128`-bin log-Mel, Ch. 5)** and **Conformer (Ch. 9)** to **Tacotron 2, FastSpeech 2, HiFi-GAN & VITS (Ch. 11–13)**—reads **time–frequency representations**, not raw sample-by-sample waveforms. Understanding STFT and Mel filterbanks prevents silent feature mismatches that quietly ruin model accuracy.

> **In Plain English (No Math Needed):**
> Imagine hearing a chord on a piano and trying to write down the notes.
> - **<abbr class="term-tip" tabindex="0" data-term="Fourier Transform (FFT)" data-def="A mathematical prism that splits a mixed sound wave into the strength of each pure frequency (low bass up to high hiss).">Fourier Transform (FFT)</abbr>:** Like a **glass prism splitting white light into a rainbow**, it splits one mixed sound into pure tones from deep bass (`0 Hz`) to sharp treble (`8,000 Hz`).
> - **<abbr class="term-tip" tabindex="0" data-term="Spectrogram (STFT)" data-def="A 2D image built by slicing audio into tiny overlapping moments and running an FFT on each slice: time left-to-right, pitch bottom-to-top, brightness = loudness.">Spectrogram (STFT)</abbr>:** Like **sheet music**, it runs that prism on short overlapping slices so you can see *which* notes play *when*.
> - **<abbr class="term-tip" tabindex="0" data-term="Mel Scale" data-def="A perceptual pitch scale that stretches low frequencies (where human ears notice tiny differences) and compresses high frequencies (where ears hear broad bands).">Mel Scale</abbr>:** Adjusts the vertical axis to match **how human ears hear**—giving generous room to warm vowel frequencies and squeezing ultra-high whistles.
> - **<abbr class="term-tip" tabindex="0" data-term="MFCC" data-def="Mel-Frequency Cepstral Coefficients: ~13 compact summary numbers per audio slice describing the smooth shape of the mouth/throat spectrum rather than pitch.">MFCCs</abbr>:** A **13-number postcard summary** of each slice's smooth spectral shape—great for telling *"ee"* from *"ah"*!

> **Everyday Analogy *(and Its Limit)*:**
> Think of the **Fourier Transform** like tasting a fruit smoothie and listing the exact recipe (*"60% mango, 30% banana, 10% lime"*), and a **spectrogram** like listing the recipe for **every spoonful from start to finish**. *(Limit: real speech sounds change continuously, so using very short spoonfuls freezes fast clicks sharply while blurring exact pitches—the time–frequency trade-off you will see below!)*

### Visual Walkthrough: One `"Hello"` Clip Across All 5 Representations

<figure class="editorial-illustration">
  <img src="../assets/images/ch02_hello_5stage_pipeline.svg" alt="Same Hello audio recording transformed through 5 real computed stages: Waveform (11465,), FFT (257,), STFT (257, 72), Log-Mel (80, 72), and MFCC (13, 72)">
  <figcaption><strong>Figure 2.1 — Five Ways to Look at the Exact Same <code>"Hello"</code> Clip:</strong> Every panel above was computed directly from <code>ch01_hello_16k.wav</code> using this repository's code! Read left to right: <strong>(1) Waveform</strong> <code>(11465,)</code> shows loudness over time; <strong>(2) 1-Frame FFT</strong> <code>(257,)</code> shows which frequencies live inside one <code>32 ms</code> vowel slice; <strong>(3) STFT</strong> <code>(257, 72)</code> stacks 72 overlapping frames into linear-Hz sheet music; <strong>(4) Log-Mel</strong> <code>(80, 72)</code> warps vertical spacing to match human hearing (the direct input to <strong>Whisper &amp; TTS</strong>); <strong>(5) MFCC</strong> <code>(13, 72)</code> compresses each column into 13 smooth vocal-shape numbers.</figcaption>
</figure>

### Why Waveform Alone Is Not Enough

In Chapter 1, delaying `"Hello"` by `0.5 ms` or flipping its sign changed *every* sample number even though it sounded identical. Turning `"Hello"` into a frequency map solves two huge puzzles at once:
1. **Shift robustness:** Millisecond shifts move phase, **not** where your vowel resonance peaks (formants $F_1, F_2$) sit in Hertz!
2. **Separating mixed sounds:** A `60 Hz` electrical hum, a `125 Hz` voice, and a `5,000 Hz` `"s"` hiss collide on the same waveform line—yet sit in completely separate rows on a spectrogram!

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Ready to see how FFT works, why chopping leaks phantom frequencies, how window vs. hop size behave, and run the Python pipeline?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — FFT, Windowing, STFT, Mel & Python

### 1.1 From Resonance Probes to `rfft` & Cooley–Tukey FFT

Imagine walking up to a grand piano with the sustain pedal down and singing `"ah"`. Only the strings matching your pitch and overtones hum back! The **Discrete Fourier Transform (DFT)** does that digitally by correlating your frame `x[n]` against pure rotating probes tuned to frequencies $f_k = k \cdot \frac{f_s}{N}$:

- **The Phase Trap:** Testing with a `cosine`-only wave completely misses a `90°`-shifted `sine` wave (dot product = `0`). Combining **cosine (Real)** and **sine (Imaginary)** as a complex spinning arrow $e^{-i\theta} = \cos\theta - i\sin\theta$ solves this completely: magnitude $|X[k]| = \sqrt{\text{Re}^2 + \text{Im}^2}$ is phase-invariant!

$$X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-i\frac{2\pi k n}{N}} \qquad \bigl(k \in \{0, \dots, N-1\}\bigr)$$

- **Why `rfft` outputs `N/2 + 1` bins:** Real audio has mirror symmetry above Nyquist (`X[N - k] = X*[k]`), so bins `257..511` of a `512`-point FFT repeat bins `255..1`. Calling `np.fft.rfft` keeps only the **`257` unique bins** from `0 Hz` (DC) to `8,000 Hz` (Nyquist).
- **Why Radix-2 FFT changed audio history ([Cooley & Tukey, 1965](https://doi.org/10.1090/S0025-5718-1965-0178586-1)):** Naive DFT costs $N^2 = 512^2 = 262,144$ operations per frame. Splitting even and odd samples recursively via "butterfly" steps shrinks that to $N\log_2 N = 512 \times 9 = \mathbf{4,608}$ operations (**~57× faster**)!

### 1.2 Windowing, Spectral Leakage & Zero-Padding

Chopping a `512`-sample (`32 ms`) slice straight out of `"Hello"` (**Rectangular window**) makes its start and end slam abruptly to zero when wrapped around a loop. That cliff edge forces energy to splatter sideways into fake ripples (**spectral leakage**, `-13 dB` sidelobes) that bury quiet consonants!

Fading both ends smoothly down to zero (**windowing**, [Harris, 1978](https://doi.org/10.1109/PROC.1978.10837)) trades peak sharpness against clean dark valleys:

| Window | Highest Sidelobe (Leakage) | Main-Lobe Width | Common Speech AI Toolkits |
|---|---|---|---|
| **Rectangular** (no fade) | `-13 dB` (severe splatter) | Narrowest ($2\Delta f$) | Almost never used on real speech |
| **Hann** (smooth cosine taper) | **`-31 dB`** | Moderate ($4\Delta f$) | **Whisper, librosa, PyTorch, HiFi-GAN** |
| **Hamming** (small edge pedestal) | **`-43 dB`** | Moderate ($4\Delta f$) | Classic **Kaldi / HTK MFCC** |
| **Blackman** (double cosine) | **`-58 dB`** | Wide ($6\Delta f$) | High-dynamic-range tone analysis |

- **Edge Case 1 — Periodic vs. Symmetric Window:** FFT analysis treats each frame as a repeating loop, so use **`periodic=True`** (`scipy.signal.windows.hann(L, sym=False)` or `scipy.signal.get_window("hann", L, fftbins=True)`), dividing by `L` rather than `L - 1`. Symmetric `sym=True` duplicates the zero endpoint across wraps and injects slight gain ripple in STFT/ISTFT!
- **Edge Case 2 — The Zero-Padding Illusion:** Padding a `512`-sample frame (`31.25 Hz` bin spacing at `16 kHz`) with zeros out to `n_fft = 2048` shrinks spacing to `7.81 Hz`—yet **cannot split two close tones**! It only draws smooth interpolated dots between the same wide peaks determined by the true `32 ms` non-zero slice.

### 1.3 STFT: Window Size vs. Hop Size (and Time–Frequency Uncertainty)

Taking one FFT over an entire sentence erases word order (`"cat"` and `"tack"` contain similar frequencies!). **STFT** slides a short window of length `win_length` forward by **`hop_length`** samples each step ([Julius O. Smith III, SASP](https://www.dsprelated.com/freebooks/sasp/)).

- **Don't confuse Window Size vs. Hop Size:**
  - **`win_length`** (e.g., `25 ms = 400` samples) sets **how blurred or sharp** each snapshot is in time vs. frequency!
  - **`hop_length`** (e.g., `10 ms = 160` samples) sets **how often** you take snapshots (`100 frames/s`) and controls overlap!
  - **`n_fft`** (e.g., `512`) is the FFT length (`>= win_length`); any extra difference (`512 - 400 = 112`) is zero-padding per frame.

| Analysis Style | Window (`@ 16 kHz`) | Hop | Razor-Sharp Detail | Blurred Detail |
|---|---|---|---|---|
| **Wideband** | `5–8 ms` (`80–128` samples) | `2 ms` | Fast plosives (`/p/, /t/`), glottal pulses | Individual pitch harmonics blend into formants |
| **Neural Standard** | **`25 ms`** (`400`, `n_fft=512`) | **`10 ms`** (`160`) | Balanced syllables + broad formants (**Whisper/TTS**) | Sub-5 ms clicks span ~2 frames |
| **Narrowband** | `40–64 ms` (`640–1024`) | `10 ms` | Discrete pitch harmonics (`F0, 2F0, 3F0...`) | Stop bursts smear across `50 ms` |

<figure class="editorial-fig">
<svg viewBox="0 0 820 248" role="img" aria-labelledby="fig-ch2-wn-title fig-ch2-wn-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch2-wn-title">Wideband vs. Narrowband Time-Frequency Trade-Off</title>
  <desc id="fig-ch2-wn-desc">Visual comparison of short 5-8ms wideband windows showing sharp vertical glottal striations and broad formants, the 25ms/10ms neural ASR standard, and long 40-64ms narrowband windows revealing horizontal pitch harmonics.</desc>
  <rect class="ef-card" x="16" y="16" width="248" height="216" rx="8"/>
  <text class="ef-eyebrow" x="140" y="39" text-anchor="middle">WIDEBAND · 5–8 ms WINDOW</text>
  <text class="ef-title" x="140" y="60" text-anchor="middle">Sharp Time, Broad Formants</text>
  <rect class="ef-zone" x="34" y="74" width="212" height="84" rx="4"/>
  <line class="ef-edge" x1="56" y1="84" x2="56" y2="150"/>
  <line class="ef-edge" x1="76" y1="84" x2="76" y2="150"/>
  <line class="ef-edge" x1="96" y1="84" x2="96" y2="150"/>
  <line class="ef-edge" x1="116" y1="84" x2="116" y2="150"/>
  <line class="ef-edge" x1="136" y1="84" x2="136" y2="150"/>
  <line class="ef-edge" x1="156" y1="84" x2="156" y2="150"/>
  <line class="ef-edge" x1="176" y1="84" x2="176" y2="150"/>
  <line class="ef-edge" x1="196" y1="84" x2="196" y2="150"/>
  <line class="ef-edge" x1="216" y1="84" x2="216" y2="150"/>
  <rect x="42" y="92" width="196" height="12" rx="4" class="ef-accent-fill" opacity="0.28"/>
  <rect x="42" y="124" width="196" height="14" rx="4" class="ef-accent-fill" opacity="0.34"/>
  <rect class="ef-card" x="40" y="90" width="24" height="15" rx="3" opacity="0.95"/>
  <rect class="ef-card" x="40" y="123" width="24" height="15" rx="3" opacity="0.95"/>
  <text class="ef-eyebrow-accent" x="52" y="101" text-anchor="middle" font-size="9.5">F2</text>
  <text class="ef-eyebrow-accent" x="52" y="134" text-anchor="middle" font-size="9.5">F1</text>
  <text class="ef-body" x="140" y="182" text-anchor="middle">Resolves plosives &amp; glottal stripes;</text>
  <text class="ef-body" x="140" y="200" text-anchor="middle">pitch harmonics merge cleanly into</text>
  <text class="ef-body" x="140" y="218" text-anchor="middle">broad formant hills (Δt tight)</text>
  <rect class="ef-card-accent" x="286" y="16" width="248" height="216" rx="8"/>
  <text class="ef-eyebrow-accent" x="410" y="39" text-anchor="middle">NEURAL STANDARD · 25 ms / 10 ms</text>
  <text class="ef-title" x="410" y="60" text-anchor="middle">Whisper &amp; TTS Compromise</text>
  <rect class="ef-zone" x="304" y="74" width="212" height="84" rx="4"/>
  <rect x="314" y="90" width="84" height="14" rx="4" class="ef-accent-fill" opacity="0.3"/>
  <rect x="314" y="124" width="84" height="14" rx="4" class="ef-accent-fill" opacity="0.35"/>
  <path class="ef-edge-accent" d="M 398 131 C 420 131 428 110 456 106 L 504 106"/>
  <line class="ef-edge-dashed" x1="410" y1="80" x2="410" y2="152"/>
  <text class="ef-mono" x="356" y="114" text-anchor="middle">100 frames/s</text>
  <text class="ef-body" x="410" y="182" text-anchor="middle">Balances syllable timing (10 ms hop)</text>
  <text class="ef-body" x="410" y="200" text-anchor="middle">and vowel formants (31.25 Hz bins</text>
  <text class="ef-body" x="410" y="218" text-anchor="middle">at n_fft = 512, 16 kHz)</text>
  <rect class="ef-card" x="556" y="16" width="248" height="216" rx="8"/>
  <text class="ef-eyebrow" x="680" y="39" text-anchor="middle">NARROWBAND · 40–64 ms WINDOW</text>
  <text class="ef-title" x="680" y="60" text-anchor="middle">Sharp Freq, Smeared Time</text>
  <rect class="ef-zone" x="574" y="74" width="212" height="84" rx="4"/>
  <line class="ef-edge" x1="584" y1="84" x2="776" y2="84"/>
  <line class="ef-edge" x1="584" y1="95" x2="776" y2="95"/>
  <line class="ef-edge" x1="584" y1="106" x2="776" y2="106"/>
  <line class="ef-edge" x1="584" y1="117" x2="776" y2="117"/>
  <line class="ef-edge-accent" x1="584" y1="128" x2="776" y2="128"/>
  <line class="ef-edge-accent" x1="584" y1="139" x2="776" y2="139"/>
  <text class="ef-eyebrow-accent" x="772" y="153" text-anchor="end" font-size="9">F0, 2F0, 3F0...</text>
  <text class="ef-body" x="680" y="182" text-anchor="middle">Splits crisp horizontal pitch</text>
  <text class="ef-body" x="680" y="200" text-anchor="middle">harmonics k·F0 cleanly, while</text>
  <text class="ef-body" x="680" y="218" text-anchor="middle">fast stop releases smear (Δf tight)</text>
</svg>
<figcaption><strong>Figure 2.2 — Heisenberg–Gabor Uncertainty (Δt · Δf ≥ 1/4π):</strong> Short windows nail timing; long windows nail pitch harmonics; modern ASR &amp; TTS live in the balanced <code>25 ms / 10 ms</code> compromise.</figcaption>
</figure>

- **Edge Case 3 — `center=True` Leaks Future Samples in Streaming:** Standard offline `librosa.stft` pads `n_fft // 2` zeros on both sides (`center=True`), so frame `0` peeks ahead into future samples. Live streaming ASR (**Ch. 9**) must switch to `center=False` or causal left-padding!

### 1.4 Mel Scale: HTK vs. Slaney & Area Normalization

Your inner ear's cochlea packs hair cells densely below `1,000 Hz` and spaces them logarithmically above `2,000 Hz` ([Stevens, Volkmann, & Newman, 1937](https://doi.org/10.1121/1.1915893)). Two incompatible Mel definitions circulate across toolkits—mixing them silently ruins pretrained models!

| Frequency (Hz) | HTK Mel (`2595 log10(1+f/700)`) | Slaney Mel (`librosa` / Whisper default) | Notes |
|---:|---:|---:|---|
| `100 Hz` | `150.5` | `1.50` | Linear zone in Slaney |
| `1,000 Hz` | `1,000.0` | `15.00` | Slaney switches linear → log here |
| `4,000 Hz` | `2,146.1` | `35.16` | Notice different log curvature |
| `8,000 Hz` | `2,840.0` | `45.25` | Never mix HTK & Slaney checkpoints! |

- **Why Slaney Area Normalization (`norm="slaney"`) matters:** High-frequency Mel triangles are much wider in Hertz than low ones. Without dividing each triangle by its Hz width (`2 / (f_upper - f_lower)`), wide treble bands scoop up far more noise energy per channel!
- **Why Log (`dB`) Compression matters:** Applying `10 log10(...)` (clamped by `top_db = 80.0`) mirrors Chapter 1's loudness perception so huge vowel-to-consonant power swings train stably in neural networks.

### 1.5 Try It in Python (Expected Output Verified)

Run our exact `"Hello"` clip through STFT → Log-Mel → MFCC and verify the HTK vs. Slaney numbers:

```python
import soundfile as sf
from speech_ai.phase1_dsp.spectral import (
    hz_to_mel, log_mel_spectrogram, mfcc_from_scratch, stft_from_scratch,
)

wav, sr = sf.read("docs/assets/audio/ch01_hello_16k.wav")
stft = stft_from_scratch(wav, n_fft=512, hop_length=160, win_length=400, center=True)
log_mel = log_mel_spectrogram(wav, sample_rate=sr, n_fft=512, hop_length=160, win_length=400, n_mels=80)
mfcc = mfcc_from_scratch(wav, sample_rate=sr, n_mfcc=13, n_mels=40, n_fft=512, hop_length=160, win_length=400)
print(f"Hello shapes -> wav={wav.shape}, STFT={stft.shape}, Log-Mel={log_mel.shape}, MFCC={mfcc.shape}")
for f in [100, 1000, 4000, 8000]:
    print(f"f={f:4d} Hz -> HTK={float(hz_to_mel(f, htk=True)):6.1f} mel | Slaney={float(hz_to_mel(f, htk=False)):5.2f} mel")
```

```output
Hello shapes -> wav=(11465,), STFT=(257, 72), Log-Mel=(80, 72), MFCC=(13, 72)
f= 100 Hz -> HTK= 150.5 mel | Slaney= 1.50 mel
f=1000 Hz -> HTK=1000.0 mel | Slaney=15.00 mel
f=4000 Hz -> HTK=2146.1 mel | Slaney=35.16 mel
f=8000 Hz -> HTK=2840.0 mel | Slaney=45.25 mel
```

### 1.6 Full CLI Lab & Common Spectral Frontend Bugs

```bash
# Run naive DFT vs Radix-2 FFT vs STFT vs Mel/MFCC parity benchmark
uv run python labs/part_01/chapter_02_spectrogram.py --demo
```

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **Symmetric window (`sym=True`)** | Subtle amplitude ripple in STFT/ISTFT | Wrap duplicates zero edge; pass `sym=False` / `fftbins=True` |
| **HTK vs. Slaney mismatch** | Whisper/HiFi-GAN outputs gibberish | Match exact `htk` & `norm="slaney"` config to checkpoint |
| **`center=True` in streaming** | Illegal lookahead latency | Switch to `center=False` or causal left-padding (**Ch. 9**) |
| **`n_fft=2048` on speech stops** | Crisp pitch lines, smeared `/p/, /t/` | Use `25 ms` window (`400` samples @ `16 kHz`) |

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want Parseval's proof, COLA vs. NOLA overlap-add, the Cepstrum &amp; orthonormal DCT-II / Furui deltas, and the shift from MFCCs to learned CNN stems?</strong> Open the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Proofs, COLA/NOLA, Cepstrum & Representation Evolution

<details class="quiz-answer">
<summary>Optional Mathematical Proof — Inverse DFT, Orthogonality &amp; Parseval's Theorem</summary>
<div class="quiz-answer-body">
<p>Reconstructing time audio plays back every rotating probe weighted by $X[k]/N$. Distinct probes $m \neq k$ cancel exactly over $N$ samples because roots of unity around the unit circle sum to zero:</p>
$$\sum_{n=0}^{N-1} e^{i\frac{2\pi (m - k) n}{N}} = \begin{cases} N, & \text{if } m \equiv k \pmod N \\ 0, & \text{otherwise} \end{cases}$$
<p>By <strong>Parseval's Theorem</strong>, rotating into orthogonal frequency coordinates preserves energy: $\sum |x[n]|^2 = \frac{1}{N} \sum |X[k]|^2$.</p>
</div>
</details>

- **COLA vs. NOLA in `ISTFT` Reconstruction:** Unsquared Hann windows satisfy **COLA** ($\sum_m w[n - mH] = \text{const}$) at `hop = L/2` (`1.0`) and `hop = L/4` (`2.0`). In weighted overlap-add (`istft_from_scratch`, which multiplies by a synthesis window and divides by $\sum_m w^2[n - mH]$), we only need **NOLA** ($\sum_m w^2 > 0$)! On `L = 400`, `Hann²` is perfectly flat at `hop = 100` (`1.500`), varies gently at `hop = 160` (`0.857–1.018`, safely normalized), and drops sharply at `hop = 300` (`0.043–1.000`, `23.3×` ratio — amplifying numerical noise!).

### 2.1 Cepstrum, Orthonormal DCT-II, CMVN & Furui Deltas

In the source–filter model (Ch. 1), vocal buzz multiplies vocal tract resonance in frequency ($|X(f)| = |E(f)| \cdot |H(f)|$). Taking a **logarithm** turns multiplication into addition:

$$\log |X(f)| = \log |E(f)| + \log |H(f)|$$

Running a second transform (inverse FFT or **DCT-II**) on that log spectrum splits slow-varying **formant hills** (low quefrency `< 2 ms`, phoneme shape) from rapid **pitch ripples** (high quefrency `2.5–16 ms`, $\tau_0 = 1/F_0$)—the **Cepstrum** ([Davis & Mermelstein, 1980](https://doi.org/10.1109/TASSP.1980.1163420))!
- **CMVN** subtracts utterance/speaker mean and divides by std, canceling constant mic EQ tilt & volume shifts.
- **Stacking `13 MFCC + 13 Δ + 13 ΔΔ = 39` dims** ([Furui, 1986](https://doi.org/10.1109/TASSP.1986.1164788)) gave diagonal-covariance **GMM-HMMs** decorrelated dynamic trajectories for three decades.

<details class="quiz-answer">
<summary>Optional Mathematical Reference — Orthonormal Type-II DCT &amp; Furui Regression Deltas</summary>
<div class="quiz-answer-body">
<p>Given $M$ log-Mel bands $S_{\text{dB}}[m, t]$, orthonormal MFCC coefficients are:</p>
$$c[i, t] = \alpha_i \sum_{m=0}^{M-1} S_{\text{dB}}[m, t]\,\cos\!\left(\frac{\pi i(m + 0.5)}{M}\right), \qquad \alpha_i = \begin{cases} \sqrt{1/M}, & i = 0 \\ \sqrt{2/M}, & i \ge 1 \end{cases}$$
<p>Furui's temporal regression slope over context half-width $W$ (typically $W = 2$, 5 frames) computes:</p>
$$d_t = \frac{\sum_{w=1}^{W} w\,(c_{t+w} - c_{t-w})}{2 \sum_{w=1}^{W} w^2}$$
</div>
</details>

<figure class="editorial-fig">
<svg viewBox="0 0 820 156" role="img" aria-labelledby="fig-ch2-evo-title fig-ch2-evo-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch2-evo-title">Evolution of Speech Representations</title>
  <desc id="fig-ch2-evo-desc">Three eras of speech frontend design: 1980s-2010s 39-dimensional MFCC vectors for GMM-HMMs, 2014-present 80/128-bin Log-Mel spectrograms for Whisper and TTS, and 2020-present learned 1D convolutional frontends on raw audio.</desc>
  <defs>
    <marker id="evo-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="evo-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#evo-arr)" x1="256" y1="78" x2="284" y2="78"/>
  <line class="ef-edge-accent" marker-end="url(#evo-arr-acc)" x1="532" y1="78" x2="560" y2="78"/>
  <rect class="ef-card" x="16" y="18" width="240" height="120" rx="8"/>
  <text class="ef-eyebrow" x="136" y="42" text-anchor="middle">1980s–2010s · GMM-HMM</text>
  <text class="ef-title" x="136" y="66" text-anchor="middle">39-dim MFCC + Δ + ΔΔ</text>
  <text class="ef-body" x="136" y="90" text-anchor="middle">DCT decorrelates bands for</text>
  <text class="ef-body" x="136" y="108" text-anchor="middle">diagonal-covariance Gaussians</text>
  <rect class="ef-card-accent" x="288" y="18" width="244" height="120" rx="8"/>
  <text class="ef-eyebrow-accent" x="410" y="42" text-anchor="middle">2014–NOW · WHISPER &amp; TTS</text>
  <text class="ef-title" x="410" y="66" text-anchor="middle">80 / 128-bin Log-Mel</text>
  <text class="ef-body" x="410" y="90" text-anchor="middle">CNNs &amp; Attention keep fine</text>
  <text class="ef-body" x="410" y="108" text-anchor="middle">spatial &amp; harmonic cues intact</text>
  <rect class="ef-card-link" x="564" y="18" width="240" height="120" rx="8"/>
  <text class="ef-eyebrow-link" x="684" y="42" text-anchor="middle">2020–NOW · WAV2VEC2 / HUBERT</text>
  <text class="ef-title" x="684" y="66" text-anchor="middle">Learned 1D Conv Encoder</text>
  <text class="ef-body" x="684" y="90" text-anchor="middle">Discovers task representations</text>
  <text class="ef-body" x="684" y="108" text-anchor="middle">directly from 16/24 kHz audio</text>
</svg>
<figcaption><strong>Figure 2.3 — From Hand-Crafted MFCCs to Learned Frontends:</strong> Deep neural encoders handle correlated Mel channels easily and exploit localized harmonic cues lost under DCT—while SSL models (Ch. 6) replace STFT entirely with learned 1D convolutions.</figcaption>
</figure>

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Where This Connects Next

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">ASR Frontends (Ch. 4–5, 9)</div>
    <strong>80 / 128-Bin Log-Mel Input</strong>
    Whisper, Conformers, and RNN-T ingest <code>10 ms</code> log-Mel frames; exact Mel config parity decides accuracy.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">SSL Encoders (Ch. 6)</div>
    <strong>Beyond Fixed STFT Filters</strong>
    Wav2Vec 2.0 and HuBERT learn their own filterbanks directly from raw <code>16 kHz</code> waveforms via 7 Conv1d layers.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">TTS Vocoders (Ch. 11–13)</div>
    <strong>Turning Log-Mel Back to Sound</strong>
    Acoustic models predict Mel spectrograms that HiFi-GAN and Vocos invert back into crisp waveforms!
  </div>
</div>

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>FFT / <code>rfft</code></dt><dd>Fast algorithm computing frequencies; <code>rfft</code> keeps only <code>N/2 + 1</code> unique bins for real audio.</dd></div>
  <div class="glossary-card"><dt>Spectral Leakage</dt><dd>Fake frequency ripples caused by sharp frame edges; tamed by Hann/Hamming tapering.</dd></div>
  <div class="glossary-card"><dt>STFT (Window vs. Hop)</dt><dd><code>win_length</code> controls time–freq blur; <code>hop_length</code> controls how far the window slides per frame.</dd></div>
  <div class="glossary-card"><dt>Mel Filterbank</dt><dd>Triangular bands spaced by human ear perception (linear below 1 kHz in Slaney, log above).</dd></div>
  <div class="glossary-card"><dt>Cepstrum &amp; Quefrency</dt><dd>Transform of a log-spectrum, splitting slow vowel formants from fast pitch harmonics.</dd></div>
  <div class="glossary-card"><dt>CMVN &amp; Deltas</dt><dd>Mean/variance normalization cancels mic EQ; <code>Δ</code> and <code>ΔΔ</code> add velocity and acceleration.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Read the 5-Stage Picture:** Using Figure 2.1 above and the interactive Mel slider below, describe in 2 sentences what changes between a linear-Hz STFT and a Log-Mel spectrogram.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Where Mel Scales Diverge:** Call `hz_to_mel([100, 500, 1000, 4000, 8000])` with `htk=True` vs. `htk=False`, normalize each by its `1,000 Hz` value, and explain why both share similar *normalized* spacing below `1 kHz` despite different raw scales (`0–1000` vs. `0–15`).
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Window vs. Hop Experiment:** Run `stft_from_scratch` on a `200 → 7,000 Hz` chirp with `(n_fft=256, hop=64)` vs. `(n_fft=1024, hop=256)` and state which smears time vs. frequency.
4. <span class="tier-badge tier-advanced">Advanced</span> **Pitch From Cepstrum:** Call `real_cepstrum` on a `120 Hz` vowel `/a/` and confirm the pitch spike appears near `q* = 133` samples (`16000 / 120`).

---

## 6. Self-Check Quiz (10 Conceptual & Applied Questions)

1. **Q:** Why does a `cosine`-only frequency probe completely miss a true `500 Hz` sine wave, and how does complex notation fix it?  
   **A:** Cosine and sine are `90°` orthogonal, so their dot product averages to zero. Combining both as Real (`cos`) and Imaginary (`sin`) coordinates measures vector magnitude `sqrt(Re^2 + Im^2)`, making detection completely phase-invariant.
2. **Q:** Why does `np.fft.rfft` output only `N/2 + 1` bins instead of `N` on real microphone recordings?  
   **A:** For real waveforms, upper frequency bins above Nyquist are redundant complex-conjugate mirrors (`X[N - k] = X*[k]`) of positive frequencies.
3. **Q:** Why do sharp rectangular cuts leak energy across all FFT bins (`-13 dB` sidelobes) even when only one tone is present?  
   **A:** Abrupt start/stop jumps create artificial cliff discontinuities when the frame wraps around itself, forcing broad ripples across neighboring bins unless tapered by a Hann/Hamming window.
4. **Q:** If you zero-pad a `25 ms` voice clip out to `2,048` samples, can you suddenly separate two steady hums spaced `10 Hz` apart?  
   **A:** No. Zero-padding only draws interpolated points along the already-blurred continuous spectrum; resolving closer tones requires a longer *non-zero* recording window.
5. **Q:** Contrast what a **wideband** (`6 ms` window) vs. **narrowband** (`50 ms` window) spectrogram reveals on human speech.  
   **A:** Wideband pins down rapid plosive bursts and glottal pulses while blending harmonics into broad formant hills; narrowband resolves individual musical harmonics (`k · F0`) while blurring rapid consonant boundaries.
6. **Q:** Why does Slaney normalization scale each triangular Mel filter inversely by its Hertz width?  
   **A:** Higher Mel triangles span much wider Hz bands than low ones; without dividing by filter width, wide high-frequency triangles collect disproportionately more noise/energy per channel.
7. **Q:** Explain physically how taking a logarithm + cosine/Fourier transform (Cepstrum) untangles pitch from vowel formants.  
   **A:** Logging turns Source × Filter multiplication into Source + Filter addition; in log space formants vary slowly while pitch harmonics ripple fast, so a second transform separates them into low vs. high quefrency.
8. **Q:** What microphone nuisance does speaker/utterance CMVN eliminate cleanly before ASR inference?  
   **A:** Constant linear channel coloration (bass boost, phone EQ roll-off) appears as an additive offset in log-Mel/cepstral space, which mean-subtraction cancels alongside loudness variance.
9. **Q:** Why did classic GMM-HMM systems stack `13 MFCC + 13 Δ + 13 ΔΔ` instead of `80` log-Mel bands, whereas Whisper uses `80` log-Mels directly?  
   **A:** Diagonal-covariance GMMs struggled with correlated Mel triangles, so DCT decorrelated them and `Δ/ΔΔ` added temporal slopes; deep neural encoders handle correlated channels easily and preserve localized harmonic cues lost by DCT.
10. **Q:** What happens if an STFT/ISTFT enhancer uses `hop = 0.75 * L` with a Hann window?  
    **A:** It nearly violates overlap-add coverage (`Hann²` dips from `1.000` down to `0.043`, a `23×` swing), injecting trembling amplitude modulation or amplifying numerical noise during reconstruction.

---

> **Chapter Summary & Key Takeaways:**
> - **Same audio, richer view:** FFT shows *what* frequencies exist; STFT tracks *when* they occur; Log-Mel matches *human hearing*; MFCC summarizes *vocal-tract shape*.
> - **Respect window conventions:** Always use `periodic=True` (`sym=False`) for FFTs, keep `win_length` distinct from `hop_length`, and never mix HTK and Slaney Mel scales.
> - **Next step:** In **Chapter 3**, we step out of the quiet studio into noisy rooms, traffic, and echoes—cleaning speech with **filters, Wiener denoising, hangover VAD, resampling, and SpecAugment**!

## 7. Further Reading & Verified Research Sources

**Accessible Tutorials & Docs (Beginner–Intermediate):**
- [librosa Documentation](https://librosa.org/doc/main/) (`librosa-docs`) · [SciPy FFT Documentation](https://docs.scipy.org/doc/scipy/reference/fft.html) (`scipy-fft-docs`) · [Mathematics of the Discrete Fourier Transform (Julius O. Smith III)](https://www.dsprelated.com/freebooks/mdft/) (`jos-mdft`)

**Authoritative Books & Primary Papers (Advanced):**
- [Spectral Audio Signal Processing (Julius O. Smith III)](https://www.dsprelated.com/freebooks/sasp/) (`jos-sasp`) · [Cooley & Tukey (1965)](https://doi.org/10.1090/S0025-5718-1965-0178586-1) (`cooley-tukey-1965`) · [Harris (1978)](https://doi.org/10.1109/PROC.1978.10837) (`harris-1978`) · [Stevens, Volkmann, & Newman (1937)](https://doi.org/10.1121/1.1915893) (`stevens-volkmann-1937`) · [Davis & Mermelstein (1980)](https://doi.org/10.1109/TASSP.1980.1163420) (`davis-mermelstein-1980`) · [Furui (1986)](https://doi.org/10.1109/TASSP.1986.1164788) (`furui-1986`)
