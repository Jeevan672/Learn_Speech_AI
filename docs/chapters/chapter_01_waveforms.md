# Chapter 1 — The Physics of Sound, Human Speech Production, and Digital Waveforms

> **Chapter Goal:** Build deep physical, acoustic, and engineering intuition for how spoken language turns into moving air, enters a microphone, becomes digital arrays in memory, and exposes time-domain structure (`labs/part_01/chapter_01_waveforms.py`).  
> **Code Modules:** [`src/speech_ai/common/audio_io.py`](../../src/speech_ai/common/audio_io.py) · [`src/speech_ai/phase1_dsp/waveforms.py`](../../src/speech_ai/phase1_dsp/waveforms.py)  
> **Interactive Notebook:** [`notebooks/01_audio_signal_foundations.ipynb`](../../notebooks/01_audio_signal_foundations.ipynb)

---

## Learning Objectives

By the end of Chapter 1, you will understand—first physically and conceptually, and then quantitatively in code:

1. Why speech waveforms are fundamentally harder for neural networks to parse raw than text tokens or images.
2. How vibrating vocal folds and a moving vocal tract tube produce harmonics, frication, and **formants** across vowels and consonants (including aspiration and retroflexion in Indian languages).
3. How digital **sampling** turns continuous air pressure into discrete arrays, what happens physically during **Nyquist aliasing**, and why Speech AI relies on `8 kHz`, `16 kHz`, `24 kHz`, and `48 kHz`.
4. How loudness works on logarithmic **decibel (dBFS)** scales, why uniform quantization produces background hiss and distortion, how **TPDF dithering** smooths quiet sounds, and how **G.711 $\mu$-law** bridges 1970s telephony and modern neural vocoders.
5. How uncompressed `.wav` files sit on disk, why this textbook standardizes audio I/O on `python-soundfile`, and how `25 ms` overlapping frames let us read energy, noisiness, and vocal pitch ($F_0$) directly from time-domain waveforms.

> **In Plain English (No Math Needed):**
> Think of sound as **ripples on a pond** made by your throat and mouth. A microphone simply writes down how high the ripple is **16,000 times every second** — like a super-fast flipbook of air pressure.
> - **Why speech looks messy to computers:** Shift the same word `"hello"` by half a millisecond and your ear hears nothing different, yet every number in the computer's list changes.
> - **The big picture:** Your vocal cords create the *buzz* (or hiss for letters like *s*), and your tongue and lips shape that buzz into vowels and consonants — just like a musician shaping air inside a trumpet.
> - **Read your way:** Skip the decibel and bit-depth formulas on your first pass — play with the live browser audio lab and come back to the math whenever you want exact numbers.

---

## 1. Why Speech Is Harder Than Text or Images

If you have trained language models or vision models before, your first look at a raw audio tensor can feel surprising. A single second of clean speech recorded for Automatic Speech Recognition (ASR) is not five word tokens or a neat spatial grid—it is a single 1-D sequence of **16,000 floating-point numbers** bouncing above and below zero hundreds of times per millisecond.

Even more challenging, raw sample values carry **extreme representational fragility**:

- **Shift sensitivity:** Play the exact same word `"hello"` shifted by a single `0.5 ms` delay (8 samples at `16 kHz`), and human ears hear *no difference whatsoever*. Yet the sample-by-sample Euclidean distance or cosine similarity between the original array and the shifted array changes dramatically.
- **Phase blindness vs. waveform chaos:** Invert an audio recording vertically (`x = -x`), flipping every positive air pressure peak into a negative trough. To your ear, a single voice plays identically. To a naive pixel-like neural layer matching raw amplitudes, every value has flipped sign.
- **Simultaneous superposition:** In text, characters arrive strictly one after another. In an office or street recording, air molecules carry your voice, an air-conditioner hum, room wall echoes, and background conversation *summed linearly on top of the exact same numbers*.

Everything in Part I of this textbook exists to turn this chaotic 1-D stream of pressures into stable, physically meaningful representations that machines—and engineers—can actually reason about. Before touching a Fourier transform or neural encoder, we must understand what a sound wave physically is and how the human body creates speech in the first place.

---

## 2. The Physics of Sound & Human Hearing

### 2.1 Moving Air: Compression, Rarefaction, and Wavelength

Sound does not travel as "pieces of air" flying across the room from your mouth to a listener's ear. Instead, each molecule oscillates back and forth around its resting position, bumping its neighbor in a chain reaction of tiny high-pressure pulses (**compressions**) and low-pressure dips (**rarefactions**). That pressure disturbance travels outward at roughly **343 meters per second** at room temperature (`20°C`).

When those ripples strike a microphone diaphragm (or your eardrum), the membrane flexes inward during compressions and outward during rarefactions. Plotting that inward/outward displacement over time gives a **waveform** $x(t)$.

Every pure tone (a smooth single-frequency vibration, like a tuning fork) is described completely by three physical properties:

1. **Amplitude ($A$):** How hard the air molecules squeeze together compared to ambient air pressure. Physically, bigger diaphragm swings carry more acoustic energy; perceptually, larger amplitude sounds **louder**.
2. **Frequency ($f$, measured in Hertz / cycles per second):** How fast the pressure cycles repeat. A `100 Hz` bass tone completes 100 full back-and-forth swings every second (`10 ms` per cycle), while a `4,000 Hz` whistle completes 4,000 cycles per second (`0.25 ms` per cycle). Because speed in air is fixed (`c ≈ 343 m/s`), low frequencies have **long physical wavelengths** ($\lambda = c/f \approx 3.4\text{ m}$ at `100 Hz`), allowing bass voices and room rumble to wrap effortlessly around furniture and doorways. High-frequency speech details like `/s/` (`6,000 Hz`, $\lambda \approx 5.7\text{ cm}$) travel more directionally and get muffled quickly by cloth masks, closed doors, or turning your head away from a microphone.
3. **Phase ($\phi$):** Where along the cycle the wave happens to sit at time $t = 0$.

$$x(t) = A \sin(2\pi f t + \phi)$$

> **Why Are Ears Nearly Phase-Deaf on Steady Sounds, Yet Engineers Still Track Phase?**  
> Inside your inner ear, tiny hair cells sit along a spiraling membrane that behaves like an organic frequency analyzer, responding mainly to how much vibrational energy arrives in each frequency band rather than its starting alignment $\phi$. For a steady isolated tone, shifting $\phi$ by 90° is inaudible.  
>
> However, two important caveats catch Speech AI engineers off guard: (1) **Across two ears**, microsecond timing/phase differences tell your brain where a talker sits in space (critical for beamforming smart speakers); and (2) **Across time** inside one microphone channel, discontinuous phase jumps sound like metallic clicks and robotic buzzes—one of the toughest problems in Part III neural vocoders!

### 2.2 Why Loudness Follows Decibels Instead of Linear Ratios

Human sensory systems—hearing, vision, touch—did not evolve to care about absolute energy differences. In a quiet forest, hearing a twig snap matters for survival; beside a roaring waterfall, your ear cannot afford to blow out. Consequently, biological hearing follows **logarithmic compression** (roughly the Weber–Fechner law): adding `+10x` acoustic power does not sound ten times louder—it sounds roughly *twice* as loud to a human listener!

Meanwhile, real-world sound pressures span an enormous physical gap: roughly **a million-to-one** in linear air pressure amplitude (`10^12` in acoustic power) from the threshold of human hearing up to a jet engine. Working with raw linear numbers from `0.00001` to `10.0` is awkward both on paper and in debugging logs. Decibels (**dB**) solve this by expressing ratios on a base-10 log scale.

Because **power** in a sound wave is proportional to squared pressure ($P \propto A^2$), and $\log_{10}(A^2) = 2\log_{10}(A)$, engineers use factor **`20`** when converting amplitudes (`V` or float waveform samples) and factor **`10`** when converting energies or powers:

$$\text{Level}_{\text{dB}} = 20 \log_{10}\!\left(\frac{A}{A_{\text{ref}}}\right) = 10 \log_{10}\!\left(\frac{P}{P_{\text{ref}}}\right)$$

Remember four anchor benchmarks in your head and speech debugging gets dramatically easier:
- **`+6 dB`** $\approx$ **double** linear amplitude (`4×` power).
- **`+20 dB`** $=$ **`10×`** linear amplitude (`100×` power).
- **`+3 dB`** $\approx$ **double acoustic power** (`1.414×` amplitude).
- **`0 dBFS` (Decibels Full Scale)** $=$ the fixed-point digital full-scale ceiling for integer PCM (`-32,768..+32,767` for 16-bit signed PCM) and the **nominal `±1.0` full-scale reference** in floating-point audio. Float arrays *can* internally exceed `±1.0` temporarily without wrapping, though values outside `[-1.0, +1.0]` clip on integer PCM export or DAC playback (typical clean studio speech averages around `-20 dBFS` RMS with peaks near `-3 dBFS`).

---

## 3. How Humans Produce Speech: The Source–Filter Model

Real human speech is never a single sinusoid. Look closely at a speech waveform and you will see three wildly different textures interleaved within half a second: smooth silent gaps, lush repeating pulses during vowels, and jagged noise bursts during consonants like `s`, `sh`, `t`, and `k`.

Engineers model this astonishing variety through a beautifully simple physical abstraction called the **Source–Filter Model** ([Aalto Speech Processing Book](https://speechprocessingbook.aalto.fi/)), splitting speech production into two largely independent organs:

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
<figcaption><strong>Figure 1.1 — Source–Filter Speech Production:</strong> Glottal pitch pulses or noisy turbulence act as the acoustic source, while the shifting geometry of the tongue, jaw, and lips filters that excitation into recognizable vowel and consonant formants.</figcaption>
</figure>

### 3.1 The Source: Vocal Fold Buzz vs. Consonant Turbulence

1. **Voiced Excitation (The Glottal Buzz):** Hold your fingers lightly against your throat and say `"zzzz"` vs. `"ssss"`. For `"zzzz"`, you feel a rapid vibration. Air from the lungs forces two muscular folds (**vocal folds**) apart; as air rushes through the narrow slit (**glottis**), pressure drops (the **Bernoulli effect**) and sucks them abruptly shut again. This **myoelastic–aerodynamic cycle** snaps open and shut roughly `85–180` times per second in adult men, `165–255` times per second in adult women, and `250–400+` times per second in children.  
   That repetition rate is your **fundamental frequency ($F_0$)**, which listeners hear as pitch and musical melody. Crucially, because the vocal folds *snap* shut abruptly rather than swinging sinusoidally, the glottal airflow waveform looks like a sequence of sharp asymmetric pulses. Sharp edges always contain high-frequency overtones, producing a full ladder of **harmonics** ($F_0, 2F_0, 3F_0, \dots$) extending past `5,000 Hz`, sloping downward smoothly in amplitude (~`-12 dB/octave` at the glottis, flattened slightly by `+6 dB/octave` radiation from the lips into a net **`-6 dB/octave` spectral tilt**).
2. **Unvoiced Excitation (Turbulent Noise & Plosive Bursts):** Now switch to `"ssss"`. Your vocal folds open wide and stay quiet. Air blows past a tight constriction formed between tongue and teeth, churning into chaotic **turbulence** (white-like broadband hiss heavy between `3,000` and `8,000 Hz`). For **plosives** (`/p/, /t/, /k/`), you completely seal the lips or tongue, let lung pressure build behind the dam for ~`30–80 ms` of near silence, and then blow it open in a `5–15 ms` explosive pressure spike!
3. **Mixed Excitation:** Consonants like `/z/`, `/v/`, and Hindi `/bʱ/, /d̪ʱ/` mix *both* vibrating vocal folds below *and* noisy air turbulence or breathy airflow above at the exact same moment.

### 3.2 The Filter: Vocal Tract Formants & Why Phonemes Sound Different

On its own, raw vocal-fold buzz sounds almost identical to a rubber duck quack—it has no vowel identity. What turns a raw glottal buzz into `"beat"`, `"bot"`, or `"boot"` is the **vocal tract** (`~17 cm` long in adult males from vocal folds to lips, shorter in women and children).

Think of the throat and mouth as an acoustic organ pipe open at one end (the lips) and nearly closed at the other (the glottis). Like blowing across a half-empty soda bottle, air inside that cavity naturally resonates strongly at specific frequencies while absorbing others. When you move your tongue, jaw, and lips, you reshape the pipe's cross-sections, shifting those acoustic peaks—called **Formants ($F_1, F_2, F_3, \dots$)**—without changing your glottal pitch $F_0$ at all!

Notice the deep miracle of human communication hidden here: **you can sing the exact same vowel `/a/` on a low note or a high note**, and listeners always recognize both the *word* (carried by slow vocal tract formants $F_1, F_2, F_3$) and the *tune/emotion* (carried by rapid glottal fundamental frequency $F_0$):

- **$F_1$ tracks jaw openness / tongue height:** Drop your jaw wide for `/a/` (*"father"*), shrinking the back pharynx cavity and widening the front mouth, and $F_1$ climbs high (~`730 Hz`). Raise your tongue close to the roof of your mouth for `/i/` (*"beat"*) or `/u/` (*"boot"*), and $F_1$ drops low (~`270–300 Hz`).
- **$F_2$ tracks tongue frontness vs. backness & lip rounding:** Push the tongue forward for `/i/` and $F_2$ jumps high (~`2,290 Hz`). Pull it back and round your lips for `/u/` (making the tube effectively longer!) and $F_2$ plunges down (~`870 Hz`).
- **$F_3$ and Nasal Antiformants:** Raising or curling the tongue tip alters $F_3$. Opening the velum flap at the back of the mouth lets sound detour into the nasal cavity during `/m/, /n/, /ŋ/`, introducing broad low-frequency **nasal murmurs** and spectral dips (**antiformants**) that absorb neighboring vowel energy.

| Vowel | Example Word | Articulatory Posture | Typical Adult Male $(F_1, F_2, F_3)$ (Hz) |
|---|---|---|---|
| `/i/` | *beat* | High tongue, pushed front, spread lips | `(270, 2290, 3010)` |
| `/a/` | *father* | Low jaw/tongue, open oral cavity | `(730, 1090, 2440)` |
| `/u/` | *boot* | High tongue pulled back, rounded lips | `(300, 870, 2240)` |

Our helper [`generate_formant_vowel`](../../src/speech_ai/common/audio_io.py) recreates this exact physics directly: a decaying harmonic glottal pulse train filtered sequentially through three damped acoustic resonators at $(F_1, F_2, F_3)$. You can hear how convincing even three simple resonators sound in the interactive playground below!

> **Indian-Language Phonetics Preview (Part V Connection):**  
> Formant and excitation physics immediately illuminate why English-only speech pipelines often struggle on Telugu and Hindi:  
> 1. **Aspiration Contrasts (Hindi & Telugu):** English treats `/p/` and `/pʰ/` (*spin* vs *pin*) as tiny variations of one letter, whereas Hindi `पल` (*pal*) vs `फल` (*phal*) and Telugu `/p/` vs `/pʰ/` distinguish word meaning strictly by **Voice Onset Time (VOT)**—a `40–80 ms` burst of breathy glottal noise between lip release and vowel onset! Clipping quiet transitions or using overly aggressive VAD damages this contrast.  
> 2. **Retroflex vs. Dental Stops (Hindi & Telugu):** Curling the tongue tip backward for retroflex `/ʈ/, /ɖ/` (`ट, ड` / `ట, డ`) creates a sub-tongue pocket that pulls **$F_3$ sharply downward** into adjacent vowels compared to flat dental `/t̪/, /d̪/`.  
> 3. **Short vs. Long Vowels & Geminates (Telugu & Hindi):** Unlike English stress timing, doubling a vowel duration (`పలు` *palu* vs `పాలు` *pālu* in Telugu) or consonant closure flips lexical meaning—forcing ASR frame rates (`10 ms`) and segmentation windows to preserve sub-50 ms boundaries cleanly.

---

## 4. From Continuous Air Pressure to Digital Arrays: Sampling & Aliasing

Computers can only store finite lists of numbers, never a true continuous curve $x(t)$. To digitize speech, an **Analog-to-Digital Converter (ADC)** measures the microphone voltage once every fixed interval $T_s = 1 / f_s$ seconds, where $f_s$ is the **sample rate (Hz)**:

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
  <text class="ef-mono" x="719" y="107" text-anchor="middle">WAV / FLAC / Tensor</text>
</svg>
<figcaption><strong>Figure 1.2 — Analog-to-Digital Signal Chain:</strong> Any energy above <em>f<sub>s</sub>/2</em> must be filtered out in analog hardware <em>before</em> the ADC snapshots the voltage; once aliased, high frequencies impersonate low tones permanently.</figcaption>
</figure>

### 4.1 The Wagon-Wheel Intuition Behind Nyquist–Shannon & Aliasing

Everyone has watched a movie or smartphone video of a fast-spinning car wheel or ceiling fan that suddenly appears to **slow down, stop, or spin backward**. Your camera is not broken—and the wheel is not changing direction. A camera flashing only 24 frames per second cannot tell whether a spoke advanced `+330°` clockwise between frames or stepped `-30°` backward! Once recorded onto video frames, the true rapid rotation and the fake slow backward rotation leave **identical pixels**.

Audio sampling works identically ([Julius O. Smith III, MDFT](https://www.dsprelated.com/freebooks/mdft/)). Take samples at `16,000 Hz` (`16,000` snapshots/second). Suppose you feed in two pure tones without analog protection:
- One true `4,000 Hz` whistle (four samples per cycle: `[0, +1, 0, -1, 0, ...]`).
- One true `12,000 Hz` ultrasonic whistle (three-quarters of a full cycle *per sample*!).

At sample timestamps $t = 0, 1/16000, 2/16000, \dots$, a `12,000 Hz` wave completes `3/4` of a cycle per step—reaching `[0, -1, 0, +1, 0, ...]`, which is **sample-for-sample identical** to `-4,000 Hz` (the exact upside-down `4,000 Hz` wave)!

This impersonation is called **aliasing**, and it leads directly to the **Nyquist–Shannon Sampling Theorem**:

> **Nyquist–Shannon Criterion:** A continuous signal whose frequencies all stay strictly below $f_{\text{Nyquist}} = f_s / 2$ can be reconstructed *perfectly*—with zero lost detail—from its discrete samples taken at rate $f_s$. Once any frequency above $f_s / 2$ sneaks past into the sampler, it **folds permanently** below $f_s / 2$ like an accordion hinge, corrupting the signal so no filter on Earth can ever separate the real sound from the alias afterward!

Notice the practical consequence for hardware and DSP engineers: an **anti-aliasing low-pass filter** MUST exist *in analog hardware* before the ADC (when recording) and *in software* before throwing away samples (when downsampling from `48 kHz` to `16 kHz`). Doing naive slicing like `wav[::3]` in Python skips anti-aliasing and folds bright `/s/` hiss down into metallic gargling whistles across your speech!

For tracking exactly where a folded high tone lands inside $[0, f_s/2]$:

$$f_{\text{alias}} = \left| \bigl((|f| + f_s / 2) \bmod f_s\bigr) - f_s / 2 \right|$$

For example, at $f_s = 16,000\text{ Hz}$ ($f_{\text{Nyquist}} = 8,000\text{ Hz}$), a `13,500 Hz` whistle sits `5,500 Hz` above Nyquist (`2,500 Hz` below `16,000 Hz`), so it folds straight onto an audible **`2,500 Hz` phantom whistle**!

<details class="quiz-answer">
<summary>Optional Mathematical Proof — Why Sampling Replicates Spectra Every fs</summary>
<div class="quiz-answer-body">
<p>Ideal impulse sampling multiplies continuous $x(t)$ by a periodic train of Dirac spikes spaced by $T_s = 1/f_s$. By the Fourier convolution theorem, multiplication in time becomes convolution in frequency with an impulse comb spaced by $f_s$:</p>
$$X_s(f) = \frac{1}{T_s} \sum_{k=-\infty}^{\infty} X(f - k f_s)$$
<p>That shifts and copies the original spectrum centered around $0, \pm f_s, \pm 2f_s, \dots$. Whenever the original signal band stays within $(-f_s/2, +f_s/2)$, adjacent copies never touch, so an ideal low-pass filter keeping only $[-f_s/2, +f_s/2]$ recovers $x(t)$ identically.</p>
</div>
</details>

### 4.2 Why Speech AI Standardizes on `8 kHz`, `16 kHz`, `24 kHz`, and `48 kHz`

Choosing a sample rate balances **phonetic information captured** against **compute, memory bandwidth, and acoustic quality**:

| Standard Rate | Nyquist Limit | Where You Encounter It | Acoustic & Engineering Trade-Off |
|---|---|---|---|
| **`8,000 Hz`** | `4,000 Hz` | Traditional PSTN phone lines, call centers | Clips high sibilants (`/s/`, `/f/`, `/θ/` center at `4–8 kHz`) and softens bursts; `/s/` vs `/f/` errors spike cleanly on `8 kHz` audio |
| **`16,000 Hz`** | `8,000 Hz` | Universal ASR standard (**Whisper, Wav2Vec 2.0, HuBERT, Conformer**) | Preserves vocal-tract formants, glottal bursts, and primary fricative energy at one-third the disk/compute of studio audio |
| **`22.05 / 24 kHz`** | `11–12 kHz` | Neural TTS & codecs (**Tacotron 2, VITS, HiFi-GAN, EnCodec**) | Captures crisp airiness, dental fricatives, and sparkling room naturalness absent in `16 kHz` speech without paying for ultrasonic silence |
| **`44.1 / 48 kHz`** | `22.05 / 24 kHz` | Music CDs, broadcast mics, podcasts, video calls | Leaves ~`2–4 kHz` gentle analog roll-off cushion above the `20 kHz` upper threshold of human hearing |

> **Engineering Trap — Zero-Padding Narrowband `8 kHz` Audio to `16 kHz`:**  
> Resampling `8 kHz` telephone speech up to `16 kHz` so it fits Whisper's input tensor does **not** magically restore the missing `4–8 kHz` consonant energy—those frequencies sit flat zero above `4 kHz`! Good speech systems use bandwidth extension or train models explicitly with mixed narrowband/wideband augmentations (Chapter 3).

---

## 5. Amplitude Precision: Bit Depth, Staircase Noise, Dithering, and $\mu$-Law

Sampling chops **time** into discrete moments. **Quantization** chops **amplitude** (voltage height) into finite binary levels so each sample fits inside an integer or floating-point slot.

### 5.1 Quantization as a Digital Staircase (and Why Bit Depth Sets the Noise Floor)

Imagine measuring speaker height with a ruler marked only to the nearest 10 cm instead of millimeter marks. Small errors appear at every measurement—sometimes `+4 cm`, sometimes `-3 cm`. When you round smooth sound waves onto discrete steps spaced by height $\Delta$, those small rounding errors subtract from or add to the audio:

- **When speech is loud and energetic**, the curve zips rapidly across hundreds of rungs per millisecond. Rounding errors change unpredictably from sample to sample, sounding just like soft, steady, uncorrelated **white background hiss** (*quantization noise*).
- **Every single bit added to bit depth doubles the number of staircase rungs**, cutting quantization step height $\Delta$ in half (`1/4` the noise power!), buying roughly **`+6.02 dB`** of clean dynamic range!

Notice the devastating consequence for **quiet sounds**: quantization step height $\Delta$ is *fixed* across the entire scale. Whether someone shouts at `0 dBFS` or whispers at `-30 dBFS`, the hiss floor stays at the exact same absolute volume!

- **16-bit Linear PCM (`65,536` rungs, `~98 dB` theoretical max SNR):** Even if someone whispers softly `-40 dB` below full scale, there is still `~58 dB` of clean signal above the digital noise floor—quieter than most physical microphones! That is why **16-bit PCM (`int16`)** and **`float32`** remain the universal standards for speech datasets.
- **8-bit Linear PCM (`256` rungs, `~50 dB` theoretical max SNR):** At loud shouting peaks, 8-bit sounds passable (`~50 dB` SNR). But the moment a speaker drops `-30 dBFS` during a quiet syllable ending or pause, the signal drops down to roughly `8–12` remaining rungs! Signal-to-noise plunges below `20 dB`, filling every quiet word tail with an unmistakable gravelly, robotic crunch (hear it live in the Chapter 1 widget below!).

$$\text{SQNR}_{\text{dB}} \approx 6.02\, N + 1.76\text{ dB} \quad (\text{for a full-scale sine wave quantized to } N \text{ bits})$$

<details class="quiz-answer">
<summary>Optional Mathematical Proof — Deriving SQNR ≈ 6.02N + 1.76 dB</summary>
<div class="quiz-answer-body">
<p>An $N$-bit uniform quantizer covering $[-1, +1]$ has step width $\Delta = 2 / 2^N = 2^{1 - N}$. Assuming busy signals keep rounding error $e \in [-\Delta/2, +\Delta/2]$ uniformly distributed, the error variance (noise power) is:</p>
$$\sigma_e^2 = \int_{-\Delta/2}^{+\Delta/2} e^2 \frac{1}{\Delta}\,de = \frac{\Delta^2}{12} = \frac{2^{2 - 2N}}{12}$$
<p>A full-scale sinusoid $\sin(\omega t)$ has signal power $\sigma_x^2 = 1/2$. Taking $10\log_{10}(\sigma_x^2 / \sigma_e^2)$ gives $10\log_{10}(1.5 \cdot 2^{2N}) = 20N\log_{10}(2) + 10\log_{10}(1.5) \approx 6.02N + 1.76\text{ dB}$.</p>
</div>
</details>

### 5.2 Dithering: Why Tiny Randomness Makes Digital Audio Smooth

What happens when a super-quiet fadeout drops below half a quantization step (`|x| < Δ/2`)? A plain deterministic quantizer rounds everything near zero cleanly to `0`, chopping the tail off abruptly—or turns a quiet sine wave into a harsh buzzing **square wave** filled with nasty artificial harmonics!

Signal engineers discovered an astonishingly counterintuitive fix: **TPDF dithering**. Before rounding to integers, add a tiny whisper of **Triangular Probability Density Function random noise** (`±1` step wide, created cleanly by summing two independent uniform random numbers). That tiny randomness flips the quantizer randomly back and forth between adjacent rungs proportional to the underlying waveform height, breaking up correlated buzzes into smooth, velvety analog-like background shimmer so listeners can actually hear fading voices cleanly *below* a single quantization step!

### 5.3 $\mu$-Law Companding (ITU-T G.711) & How It Shaped Neural Vocoders

Telephone networks in the 1960s and 70s desperately wanted **8 bits per sample** to save copper cable bandwidth, yet uniform 8-bit PCM made quiet talkers sound awful while wasting thousands of levels between `0.5` and `1.0` where ears barely detect fine differences.

Bell Labs engineers solved this via **logarithmic companding** (**compressing** before quantizing, **expanding** on playback—standardized as **$\mu$-law** in North America/Japan and A-law in Europe, [ITU-T G.711](https://www.itu.int/rec/T-REC-G.711)):

Instead of spacing all 256 rungs uniformly, $\mu$-law bends the amplitude axis logarithmically so **many fine rungs cluster tightly around zero** (giving quiet whispers 12-to-13-bit-like precision!) while **steps stretch wider near `±1.0`** where loud speech masks small step errors naturally:

$$F(x) = \operatorname{sgn}(x)\frac{\ln(1 + \mu |x|)}{\ln(1 + \mu)}, \qquad \mu = 255, \; x \in [-1, 1]$$

Look at [`quantize_mulaw_8bit`](../../src/speech_ai/phase1_dsp/waveforms.py) in our code suite: on quiet `-30 dBFS` peak speech, 8-bit $\mu$-law beats 8-bit linear PCM by **over 20 dB of measured SQNR**—turning fuzzy static back into crisp intelligible speech without adding a single extra bit!

> **Bridge to Modern Neural TTS (Part III Preview):**  
> Decades after 1972 telephony, DeepMind's **WaveNet (2016)** faced a huge ML roadblock: predicting raw 16-bit audio waveforms directly as a `65,536`-way classification problem was absurdly sparse, while regression MSE loss averaged ambiguous phases into muffled silence! By companding waveforms with **8-bit $\mu$-law**, WaveNet shrank the output vocabulary to a crisp **`256`-way softmax**, unlocking the first near-human neural speech synthesis!

---

## 6. How Audio Sits on Disk: WAV, FLAC, Codecs, and Why Tooling Matters

Understanding file formats saves countless silent training bugs:

- **Container vs. Codec:** A `.wav` file is a Microsoft RIFF *container* typically storing **uncompressed linear PCM** bytes (or IEEE `float32`). Because it runs no compression, reading sample index `n` is instantaneous and lossless, though storage grows quickly (`16 kHz × 2 bytes ≈ 32 KB/s` ≈ `1.9 MB/min`).
- **`.flac` (Lossless Compression):** Shrinks PCM speech roughly `2x`–`3x` bit-for-bit without changing a single sample (`read_wav` / `sf.read` decodes `.flac` identically to `.wav`). Ideal for speech corpora!
- **`.mp3` / `.aac` / `.opus` (Lossy Psychoacoustic Compression):** Throws away quiet frequencies masked by louder neighbors. Great for streaming podcasts, **dangerous when misused silently**: mixing low-bitrate MP3 training clips with clean studio mic test audio introduces codec ringing and high-frequency brickwall cutoffs around `12–16 kHz` that confuse ASR models!

Inside a standard `.wav` header sit just **44 bytes** describing `"RIFF"`, `"WAVE"`, `"fmt "` (sample rate, channel count, `16`-bit integer PCM vs `32`-bit float), and `"data"` byte count, followed immediately by interleaved sample numbers. Notice a critical quirk with integer storage: signed 16-bit integers span **`[-32768, +32767]`** (asymmetric because zero sits on the non-negative side), so normalizing `int16` audio divides cleanly by **`32768.0`**, mapping samples smoothly into floating-point **`[-1.0, +1.0)`**.

> **Project I/O Standard (`soundfile` over deprecated `torchaudio` paths):**  
> Recent `torchaudio` releases deprecated legacy `sox_io` and backend switching paths and increasingly offload decoding to external FFmpeg/TorchCodec wrappers. Throughout this entire textbook, we standardize all WAV and FLAC I/O in [`audio_io.py`](../../src/speech_ai/common/audio_io.py) on [`python-soundfile`](https://python-soundfile.readthedocs.io/) (backed by rock-solid C library `libsndfile`), always returning normalized mono `float32` tensors alongside explicit sample rate metadata.

---

## 7. Reading Speech in Time: Quasi-Stationarity, Energy, ZCR, and Pitch ($F_0$)

A 3-second sentence is globally non-stationary: it zips through silences, vowels, nasals, and explosions. Yet human vocal muscles—tongue body, jaw hinge, lips—have physical inertia and cannot teleport across the mouth in 20 milliseconds. That biological speed limit gives engineers their most important analytical lever: **short-time quasi-stationarity**.

If we slice speech through a sliding `20–30 ms` window moved forward every **`10 ms` hop** (`100 frames/sec`), the vocal tract behaves almost like a frozen acoustic snapshot inside each individual frame, while `10 ms` steps track syllable motion smoothly without missing quick stops.

Once sliced into frames, just **three intuitive time-domain clues** allow a simple algorithm (or feature extractor) to diagnose whether a frame contains silence, a voiced vowel, or an unvoiced fricative:

1. **Short-Time Energy (How loud is the frame?):** Average squared amplitude inside the frame. Vowels carry strong lung pressure projected through open mouths, driving huge energy; whispered consonants and stops sit lower; room pauses sit near zero.
2. **Zero-Crossing Rate — ZCR (How jaggedly does the waveform flip signs?):** Count how often neighboring samples cross the zero line from `+` to `-` or `-` to `+` per frame.  
   - **Voiced vowels** carry most energy in low frequencies (`100–1,000 Hz`), swaying smoothly across zero roughly `0.05–0.15` fraction of steps at `16 kHz`.  
   - **Unvoiced fricatives** (`/s/, /f/, /sh/`) buzz wildly with turbulent `4–8 kHz` noise, flipping sign constantly (`ZCR > 0.35–0.65`)!  
   *(Caution: if your microphone adds a positive DC voltage offset pushing the entire wave above `y = 0`, zero crossings drop falsely to zero! Always subtract mean / remove DC drift before computing ZCR.)*
3. **Autocorrelation Pitch ($F_0$) Estimation ([Rabiner, 1977](https://doi.org/10.1109/TASSP.1977.1162905)):** How do we measure vocal pitch without even leaving time domain? Slide a copy of a frame sideways over itself by **lag $\tau$ samples** and measure how strongly peaks align with peaks (**normalized autocorrelation**):
   - When $\tau = 0$, the copy sits right on top of itself (`correlation = 1.0`).
   - As $\tau$ shifts a quarter-period away, positive peaks collide with negative valleys and correlation plunges.
   - The instant $\tau$ lands cleanly on **one full glottal pitch period** ($\tau_0 = f_s / F_0$), every vocal pulse lines up cleanly again—producing a tall sharp peak (`> 0.35`)! Unvoiced hiss has zero periodicity and stays flat near zero across every lag $\tau$.

> **Classic Pitch Bug — Octave Doubling & Halving:**  
> Think physically about autocorrelation: if a `200 Hz` vowel repeats every `80` samples (`5 ms`), shifting it by *two* cycles (`160` samples = `10 ms` = `100 Hz`) lines up almost just as cleanly! Noise or subtle cycle differences can push the `100 Hz` peak slightly higher than `200 Hz`, causing pitch trackers to jump falsely down an octave! Robust trackers (like YIN or Rabiner's normalized searcher) favor the **earliest strong lag peak** inside plausible human bounds (`60–400 Hz`) rather than blindly grabbing any giant lag.

---

## 8. Common Audio Engineering Failure Modes

Even senior ML engineers lose days to silent waveform bugs before training ever converges:

| Failure Mode | Audible / Model Symptom | Physical Root Cause & Fix |
|---|---|---|
| **Naive decimation (`x[::3]`)** | Metallic ringing whistles on downsampled speech | Skipping anti-aliasing filter mirrors high frequencies into false low tones; always use `scipy.signal.resample_poly` or `resampy` |
| **Hard clipping (`\|x\| >= 1.0`)** | Harsh crackle; false upper-band energy on spectrograms | Gains exceeded digital ceiling before export; keep peak headroom around `-1` to `-3 dBFS` |
| **DC offset (`mean != 0`)** | Pop/click noises when stitching segments; broken ZCR & pitch | Unbalanced analog preamp biases waveform away from `0.0`; center clip mean or apply `50–80 Hz` high-pass filter |
| **Whispering silence normalization** | Massive burst of roaring hiss inside empty audio clips | Blindly scaling silence by peak `1 / max(\|x\|)` amplifies `-70 dBFS` microphone thermal hiss to `0 dBFS`; clamp max gain (`normalize_audio`) |
| **Stereo phase cancellation** | Hollow, vanished vocals when mixing left + right channels | Out-of-phase dual microphones cancel when averaged `(L + R)/2`; check single clean channel energy first |
| **Low-bitrate MP3 train/test mismatch** | Clean wav WER fine, compressed audio accuracy tanks | Lossy codecs prune `>12 kHz` harmonics and smear transients (**pre-echo**); store datasets cleanly in WAV/FLAC |

---

## 9. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase1_dsp/waveforms.py`](../../src/speech_ai/phase1_dsp/waveforms.py) alongside [`src/speech_ai/common/audio_io.py`](../../src/speech_ai/common/audio_io.py) to read clean pure-NumPy implementations of aliasing calculation, bit-depth SQNR benchmarking, G.711 $\mu$-law companding, short-time energy, ZCR, and autocorrelation $F_0$:

```bash
# Run built-in synthetic sampling, aliasing, PCM vs mu-law, and F0 pitch experiments
uv run python labs/part_01/chapter_01_waveforms.py --demo

# Inspect your own WAV or FLAC speech recording
uv run python labs/part_01/chapter_01_waveforms.py --audio path/to/speech.wav
```

---

## 10. Guided Exercises (Concept → Analysis → Code)

1. **Acoustic Prediction First (Pen & Paper + Code):** Suppose an office fan emits a high `13,500 Hz` whine while your microphone records at `16,000 Hz` without proper analog filtering. Explain physically *why* a `13,500 Hz` whistle mimics a slower tone, predict the exact folded audible frequency, and verify via `aliased_frequency(13500, 16000)`.
2. **Quiet Speech Staircase Experiment:** Synthesize a vowel with `generate_formant_vowel`, attenuate it down to quiet `-32 dBFS` (`amplitude=0.025`), and run both `compare_pcm_bit_depths(..., (8,))` and `quantize_mulaw_8bit`. Explain in physical staircase terms why $\mu$-law beats uniform 8-bit by `>20 dB` even though both use only 256 discrete values.
3. **Resolving Octave Jumps:** Inspect `autocorrelation_f0` in `waveforms.py` and test what happens on a `200 Hz` synthetic vowel if you extend the candidate pitch range down to `40 Hz` and disable the first-peak preference. Explain why lag `2 * τ0` can beat `τ0` mathematically and acoustically.

---

## 11. Self-Check Quiz (10 Conceptual & Applied Questions)

1. **Q:** Why do two recordings of the exact same spoken vowel sound identical to a human ear even if one is shifted by `2 ms` or polarity-inverted (`-x[n]`), while raw L2 sample comparison flags them as completely different?  
   **A:** Your inner ear analyzes energy across frequency bands and envelopes over `10–30 ms` windows rather than comparing raw sample-by-sample signs or millisecond shifts. Polarity inversion shifts phase by `180°` globally without altering harmonic amplitudes or formant shapes.
2. **Q:** Why can a `16 kHz` ASR pipeline understand human languages cleanly even though young ears hear all the way up to `20 kHz`?  
   **A:** At `16 kHz`, Nyquist sits at `8 kHz`—covering vocal $F_0$ pitch, vowel formants $F_1$–$F_4$, nasal resonances, and the dominant energy of fricatives and plosive bursts that carry virtually all phonetic information.
3. **Q:** What goes wrong if someone drops a `48 kHz` audio file to `16 kHz` using Python slice `wav[::3]` instead of a polyphase resampler?  
   **A:** Naive skipping omits the low-pass anti-aliasing filter, folding real energy between `8 kHz` and `24 kHz` downward into `[0, 8 kHz]` as irreversible metallic aliasing noise.
4. **Q:** In physical articulatory terms, how do you change your mouth to go from `/i/` (*beat*) to `/a/` (*father*), and how do $F_1$ and $F_2$ respond?  
   **A:** You drop your jaw and pull your tongue lower/farther back. Jaw openness raises $F_1$ dramatically (~`270 Hz -> 730 Hz`), while pulling the tongue away from the front palate lowers $F_2$ sharply (~`2,290 Hz -> 1,090 Hz`).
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

## 12. Verified Primary Sources

- [Introduction to Speech Processing (Aalto University)](https://speechprocessingbook.aalto.fi/) — Acoustic phonetics, source–filter model, sampling, and time-domain features (`aalto-speech-book`)
- [Mathematics of the Discrete Fourier Transform (Julius O. Smith III)](https://www.dsprelated.com/freebooks/mdft/) — Sinusoids, sampling theorem, decibels, and aliasing (`jos-mdft`)
- [ITU-T Recommendation G.711](https://www.itu.int/rec/T-REC-G.711) — Standard $\mu$-law and A-law logarithmic PCM specification (`itu-g711`)
- [On the use of autocorrelation analysis for pitch detection (Rabiner, 1977)](https://doi.org/10.1109/TASSP.1977.1162905) — Autocorrelation $F_0$ tracking and octave disambiguation (`rabiner-1977`)
- [python-soundfile Documentation](https://python-soundfile.readthedocs.io/) — `libsndfile`-backed WAV/FLAC audio I/O (`soundfile-docs`)
- [NumPy Reference Documentation](https://numpy.org/doc/stable/) — Array striding and numerical audio operations (`numpy-docs`)
