# Chapter 11 — Acoustic TTS Models: Tacotron 2 & FastSpeech 2

> **Chapter Goal:** Continue the TTS pipeline from **Chapter 10's phoneme IDs** straight into **`80`-bin Mel spectrograms**—comparing autoregressive **Tacotron 2** (Location-Sensitive Attention, always-on Prenet dropout, Stop Token) against parallel **FastSpeech 2** (Length Regulator, explicit Duration/Pitch/Energy Variance Adaptor, and end-to-end alignment) ([`labs/part_03/chapter_11_acoustic.py`](../../labs/part_03/chapter_11_acoustic.py)).  
> **Code Module:** [`src/speech_ai/phase3_tts/acoustic.py`](../../src/speech_ai/phase3_tts/acoustic.py) · **Diagrams:** [`diagrams/05-tacotron2.html`](../../diagrams/05-tacotron2.html) · [`diagrams/06-fastspeech2.html`](../../diagrams/06-fastspeech2.html) · **Notebook:** [`notebooks/03_tts_text_to_speech.ipynb`](../../notebooks/03_tts_text_to_speech.ipynb)

---

## Learning Objectives

By the end of Chapter 11, you will be able to:

1. **Beginner:** Explain in plain English why turning text into speech is **one-to-many** (harder than ASR!), contrast **Tacotron 2's** frame-by-frame reading with **FastSpeech 2's** parallel musical score, and test speaking speed cleanly with `duration_control`.
2. **Intermediate:** Trace **Location-Sensitive Attention** cumulative tracking, compute **`LengthRegulator`** expansions and **`ln(d + 1)` MSE (`31.5×` stronger penalty on short consonants!)**, and inspect `TinyTacotron2` & `TinyFastSpeech2` tensor shapes.
3. **Advanced:** Explain `One TTS Alignment` (forward-sum + beta-binomial diagonal prior + Viterbi durations), diagnose Prenet dropout & stop-token traps, and analyze why L1/MSE without pitch/energy variance blurs acoustic spectrograms.

---

> **A Real-World Moment:**
> Take the 4-sound Telugu word **`"పాలు"`** (*"milk"*). You can say it quickly, slowly, excitedly, or softly in a whisper — yet **the typed text looks 100% identical every single time**! Now ask a neural network to stretch those `4` tiny symbols into `120+` rich audio frames (`80` frequency bands per frame).

> **Why This Problem Matters:**
> In **Stage 1 of TTS (Chapter 10)**, we turned messy text into clean phoneme IDs (`[p, aː, l, u]`). Now **Stage 2 (this chapter)** must invent the **Mel spectrogram** ("the sheet music") before **Stage 3 (Chapter 12's vocoder)** turns that sheet music back into playable sound! Unlike ASR (many audio clips → one canonical sentence), TTS is **one-to-many**: one sentence matches infinitely many valid rhythms, pitches, and speaking styles.

> **In Plain English (No Math Needed):**
> Two famous designs solved the *"how long should each sound last?"* puzzle:
> - **<abbr class="term-tip" tabindex="0" data-term="Tacotron 2" data-def="An autoregressive TTS acoustic model that predicts one Mel spectrogram frame at a time while marching a soft attention cursor across the input phonemes.">Tacotron 2</abbr> (Careful frame-by-frame reader):** Speaks one `10 ms` audio slice at a time while sliding a bookmark across the sentence. Very natural—**but** slow on long paragraphs and occasionally skips words, repeats a phrase, or babbles past the end!
> - **<abbr class="term-tip" tabindex="0" data-term="FastSpeech 2" data-def="A parallel non-autoregressive TTS acoustic model that predicts duration, pitch, and energy first, expands phonemes explicitly, and draws every Mel frame at once.">FastSpeech 2</abbr> (Parallel musical score):** First writes down *how many slices* each sound lasts, *how high* the pitch goes, and *how loud* it is—then paints **all audio slices simultaneously in one pass**! Fast, stable, and gives clean speed/pitch knobs.

> **Everyday Analogy:**
> Imagine two ways to perform a song: **Tacotron 2** improvises **note by note** with a bookmark on the lyrics (expressive, but can lose its place on a tricky tongue-twister!). **FastSpeech 2** prints out the **full sheet music** first (exact note lengths, pitch highs/lows, loud/soft markings) and hands it to the orchestra to play cleanly in parallel!

### Side-by-Side Pipeline Comparison

<figure class="editorial-illustration">
  <img src="../assets/images/ch11_tts_pipeline_comparison.svg" alt="Tacotron 2 sequential frame-by-frame loop vs FastSpeech 2 parallel duration expansion">
  <figcaption><strong>Figure 11.1 — Two Acoustic Modeling Philosophies:</strong> Left (Tacotron 2) runs an <code>O(T)</code> autoregressive frame loop conditioned on previous frames (keeping Prenet dropout ON at inference to force reading the text!). Right (FastSpeech 2) predicts explicit durations, pitch (<code>F₀</code>), and energy first, then synthesizes every Mel frame in parallel—eliminating attention-collapse loops and unlocking clean <code>duration_control</code> speed sliders.</figcaption>
</figure>

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Want to see Location-Sensitive Attention, the Length Regulator math (`31.5×` consonant protection), and verified PyTorch code?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Attention Tracking, Length Regulator & Code

### 1.1 Tacotron 2: Three Tricks That Stabilize Autoregressive Reading

Building on **Tacotron** ([Wang et al., 2017](https://arxiv.org/abs/1703.10135)), **Tacotron 2** ([Shen et al., 2017](https://arxiv.org/abs/1712.05884); [diagrams/05-tacotron2.html](../../diagrams/05-tacotron2.html)) predicts one Mel frame $y_t$ at a time using three crucial safeguards:

1. **Location-Sensitive Attention ([`LocationSensitiveAttention`](../../src/speech_ai/phase3_tts/acoustic.py)):**  
   Vanilla dot-product attention (Ch. 5) checks only *content similarity*—easily confusing repeated words (`"no no no"`). Tacotron 2 runs a 1D convolution over both the **previous frame weights** $\alpha_{t-1}$ and the **cumulative history** $\sum_{k=0}^{t-1} \alpha_k$:

   $$e_{t,i} = v^\top \tanh\!\bigl(W_q q_t + W_k h_i + W_f f_{t,i} + b\bigr), \quad f_t = \operatorname{Conv1d}\!\Bigl(\bigl[\alpha_{t-1};\, \textstyle\sum_{k<t}\alpha_k\bigr]\Bigr)$$

   Cumulative weight tells attention *"you already read encoder positions `0..4`"*, nudging the cursor diagonally forward!
2. **Always-On `0.5` Dropout Prenet Bottleneck:**  
   Consecutive `10 ms` frames look nearly identical. Pushing $y_{t-1}$ through two narrow layers with **50% dropout left ON even at inference** (`training=True`) stops lazy frame copying and forces reliance on text attention!
3. **Stop Gate & Residual Postnet:**  
   A sigmoid head stops decoding when $p_{\text{stop}} > 0.5$, while a 5-layer Conv1d **Postnet** sharpens spectral details after decoding finishes.

Despite warm prosody, Tacotron 2 shows **three fatal production weaknesses**: sequential $O(T)$ latency (`800–1000` loops for 10 s), attention-collapse skips/babbles on unseen words, and no clean independent speed/pitch knobs.

### 1.2 FastSpeech 2: Parallel Synthesis & Telugu Vowel Length

**FastSpeech** ([Ren et al., 2019](https://arxiv.org/abs/1905.09263)) and **FastSpeech 2** ([Ren et al., 2020](https://arxiv.org/abs/2006.04558); [diagrams/06-fastspeech2.html](../../diagrams/06-fastspeech2.html)) eliminate soft attention decoding completely:

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch11-len-title fig-ch11-len-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch11-len-title">FastSpeech 2 Length Regulation &amp; Variance Conditioning</title>
  <desc id="fig-ch11-len-desc">Illustrates discrete phoneme embeddings h1, h2, h3 expanded to frame durations 2, 4, 2 via Length Regulator, summed with quantized Pitch F0 and Energy variance embeddings before parallel Mel decoding.</desc>
  <defs>
    <marker id="fs-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="fs-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#fs-arr)" x1="184" y1="98" x2="218" y2="98"/>
  <line class="ef-edge-accent" marker-end="url(#fs-arr-acc)" x1="406" y1="98" x2="438" y2="98"/>
  <line class="ef-edge-accent" marker-end="url(#fs-arr-acc)" x1="636" y1="98" x2="668" y2="98"/>
  <rect class="ef-card" x="16" y="40" width="168" height="116" rx="8"/>
  <text class="ef-eyebrow" x="100" y="64" text-anchor="middle">PHONEME EMBEDS</text>
  <text class="ef-title" x="100" y="88" text-anchor="middle">[p, aː, l, u]</text>
  <text class="ef-body" x="100" y="112" text-anchor="middle">Predicted durations:</text>
  <text class="ef-mono" x="100" y="132" text-anchor="middle">d = [2, 5, 2, 3]</text>
  <rect class="ef-card-accent" x="222" y="40" width="184" height="116" rx="8"/>
  <text class="ef-eyebrow-accent" x="314" y="64" text-anchor="middle">LENGTH REGULATOR</text>
  <text class="ef-title" x="314" y="88" text-anchor="middle">Repeat &amp; Scale α</text>
  <text class="ef-body" x="314" y="112" text-anchor="middle">Long vowels get 5 frames</text>
  <text class="ef-mono" x="314" y="132" text-anchor="middle">[p,p, aː..aː, l,l, u,u,u]</text>
  <rect class="ef-card" x="442" y="40" width="194" height="116" rx="8"/>
  <text class="ef-eyebrow" x="539" y="64" text-anchor="middle">VARIANCE SUM</text>
  <text class="ef-title" x="539" y="88" text-anchor="middle">+ Pitch (F0) + Energy</text>
  <text class="ef-body" x="539" y="112" text-anchor="middle">Quantized prosody bins</text>
  <text class="ef-mono" x="539" y="132" text-anchor="middle">Breaks L1 blurriness</text>
  <rect class="ef-card-link" x="672" y="40" width="132" height="116" rx="8"/>
  <text class="ef-eyebrow-link" x="738" y="64" text-anchor="middle">PARALLEL DECODE</text>
  <text class="ef-title" x="738" y="88" text-anchor="middle">80-Bin Mel</text>
  <text class="ef-body" x="738" y="112" text-anchor="middle">Parallel FFT</text>
  <text class="ef-mono" x="738" y="132" text-anchor="middle">(1, 80, 12)</text>
</svg>
<figcaption><strong>Figure 11.2 — Inside FastSpeech 2's Length Regulator:</strong> Phoneme vectors from Chapter 10 enter on the left; <code>LengthRegulator</code> repeats each vector <code>d_i</code> times (preserving Telugu long <code>aː</code> = 5 frames vs. short consonants = 2 frames!). Pitch (<code>F₀</code>) and energy embeddings supply the missing variation so L1 regression doesn't average prosody flat.</figcaption>
</figure>

### 1.3 Worked Numerical Traces: Attention History, `duration_control` & `ln(d+1)` MSE

| Decoder Frame | Input History (`[attn_prev; attn_cum]`) | Emitted Weights $\alpha_t$ | Updated `attn_cum` | Why Attention Moves Right |
|---|---|---|---|---|
| **$t = 0$** | `[0.00, 0.00, 0.00, 0.00]` | `[0.85, 0.12, 0.02, 0.01]` | `[0.85, 0.12, 0.02, 0.01]` | Fresh start focuses on index `0` (`p`) |
| **$t = 1$** | Prev `[0.85, 0.12, ...]`, Cum `[0.85, 0.12, ...]` | `[0.08, 0.80, 0.10, 0.02]` | `[0.93, 0.92, 0.12, 0.03]` | Conv1d sees `0.85` consumed &rarr; shifts to `1` (`aː`) |
| **$t = 2$** | Prev `[0.08, 0.80, ...]`, Cum `[0.93, 0.92, ...]` | `[0.01, 0.10, 0.78, 0.11]` | `[0.94, 1.02, 0.90, 0.14]` | Cum &approx; `1.0` at pos `0,1` &rarr; moves to `2` (`l`) |

### 1.4 Try It in Python (Expected Output Verified)

```python
import math, torch

d = torch.tensor([[2, 5, 2, 3]])
for dc in (0.8, 1.0, 1.2):
    ds = torch.clamp(torch.round(d.float() * dc), min=1).long()
    print(f"duration_control={dc}: d={ds[0].tolist()} -> T={ds.sum().item()}")

# Why VarianceAdaptor regresses ln(d + 1) instead of raw frame counts
e_short = (math.log(5) - math.log(3)) ** 2   # d: 2 -> 4 (+2 error)
e_long = (math.log(23) - math.log(21)) ** 2  # d: 20 -> 22 (+2 error)
print(f"log(d+1) MSE +2 err: short={e_short:.4f}, long={e_long:.4f}, ratio={e_short/e_long:.1f}x")
```

```output
duration_control=0.8: d=[2, 4, 2, 2] -> T=10
duration_control=1.0: d=[2, 5, 2, 3] -> T=12
duration_control=1.2: d=[2, 6, 2, 4] -> T=14
log(d+1) MSE +2 err: short=0.2609, long=0.0083, ratio=31.5x
```

### 1.5 Full CLI Lab & Tensor Shape Contract

```bash
uv run python labs/part_03/chapter_11_acoustic.py --demo
```

```output
Tacotron 2 Teacher-Forced Mel Shape  | (1, 80, 29)
Tacotron 2 Attention Sum Check       | mean=1.000000 | stop_logits=(1, 29)
Tacotron 2 Autoregressive Infer      | (1, 80, 30) in 3.29 ms (align=(1, 30, 8))
FastSpeech 2 Parallel (rate=1.0)     | (1, 80, 29) in 4.64 ms (2 runs)
FastSpeech 2 Fast+High Pitch (α=0.7) | mel=(1, 80, 9) | pitch=(1, 9)
```

| Model & Method (`phase3_tts/acoustic.py`) | Input Tensors | Output Tensors & Exact Shapes | Critical Invariant |
|---|---|---|---|
| **`TinyTacotron2.forward`** | `tokens [2, 10]`, `target_mels [2, 80, 40]` | `mel_before [2, 80, 40]`, `mel_after [2, 80, 40]`, `stop_logits [2, 40]`, `alignments [2, 40, 10]` | Alignments row-sum to `1.0` over `N = 10` |
| **`TinyTacotron2.infer`** | `tokens [2, 10]`, `max_steps = 12` | `mel_after [2, 80, T_gen]`, `alignments [2, T_gen, 10]`, `stop_probs [2, T_gen]` | Stops early when all pass `> 0.5` or `max_steps` |
| **`TinyFastSpeech2.forward`** | `tokens [2, 10]`, `dur [2, 10]`, `pitch [2, 40]`, `energy [2, 40]` | `dict`: `'mel' [2, 80, 40]`, `'log_duration' [2, 10]`, `'pitch' [2, 40]`, `'energy' [2, 40]` | Single parallel forward pass |

### 1.6 Common Acoustic Modeling Failure Modes & Fixes

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **Disabling Prenet dropout at Tacotron 2 inference** | Decoder stalls emitting blank buzz | Force `F.dropout(..., training=True)` inside `_prenet` |
| **Zero duration rounding clamp (`d_i = 0`)** | Swallowed short consonants in FastSpeech 2 | Clamp active phoneme frames (`min=1`) or preserve silence tokens explicitly |
| **Linear duration MSE instead of `ln(d+1)`** | Model ignores tiny 20 ms stop bursts | Regress `log(duration + 1)` via MSE (`31.5×` fairer weighting!) |
| **Mel MSE without pitch/energy conditioning** | Voice sounds robotic, flat, and muffled | Supply `F0` and energy embeddings during training |

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the complexity comparison and One TTS Alignment (Badlani et al., 2021) details?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Alignment Complexity & Teacher-Free Training

<details class="quiz-answer">
<summary>Derivation — Soft vs. Hard Alignment Complexity &amp; One TTS Alignment Diagonal Prior</summary>
<div class="quiz-answer-body">
<p>Location-sensitive attention computes a <code>Conv1d</code> over shape <code>[B, 2, N]</code> plus additive attention energy across <code>N</code> encoder states at each of <code>T</code> autoregressive decoder frames, costing <code>O(T &middot; N)</code> sequential memory passes. By contrast, forward-sum alignment (Badlani et al., 2021) computes the full pairwise Gaussian log-likelihood matrix <code>[B, N, T]</code> in parallel, weights it with a fixed 2D beta-binomial diagonal prior, maximizes the CTC-like forward path probability in a single pass, and extracts discrete hard durations via Viterbi without any slow recurrent frame loop.</p>
</div>
</details>

<details class="quiz-answer">
<summary>Optional Engineering Note — Where Do Training Durations Come From Without MFA? (Badlani et al., 2021)</summary>
<div class="quiz-answer-body">
<p>Original FastSpeech (2019) distilled alignments from an autoregressive Tacotron teacher, while FastSpeech 2 (2020) extracted durations offline via Montreal Forced Aligner (MFA). Modern parallel TTS (e.g., <strong>RAD-TTS / One TTS Alignment</strong>, Badlani et al., 2021) optimizes CTC-like forward-sum alignment probability inline with a beta-binomial prior and extracts exact integer durations via Viterbi—requiring zero external aligner binaries even on new Indian languages!</p>
</div>
</details>

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Research Maturity

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Screen Readers</div>
    <strong>Speed-Controlled Accessibility</strong>
    FastSpeech 2's <code>duration_control</code> lets blind users listen at <code>1.5×–2.5×</code> speed without chipmunk pitch distortion!
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">IVR &amp; Navigation</div>
    <strong>Zero-Loop Reliable Prompts</strong>
    Explicit monotonic durations eliminate Tacotron's rare word-skipping or babbling failures on phone numbers and OTPs.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Next Step (Ch. 12–13)</div>
    <strong>Vocoders &amp; End-to-End VITS</strong>
    Remember: these Mel spectrograms are still silent pictures! Chapter 12 turns them into waveforms, and Chapter 13 merges both stages.
  </div>
</div>

**Research Maturity:** <span class="tier-badge tier-established">Established</span> Tacotron 2 and FastSpeech 2 are foundational classics taught in every speech course; modern open stacks build on their variance-conditioning ideas inside VITS (Ch. 13) and Flow Matching (Ch. 14).

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>One-to-Many Problem</dt><dd>One text string maps to infinitely many valid rhythms, pitches, and speaking styles.</dd></div>
  <div class="glossary-card"><dt>Location-Sensitive Attention</dt><dd>Tacotron 2 attention reading previous + cumulative alignment weights to stay monotonic.</dd></div>
  <div class="glossary-card"><dt>Prenet Dropout</dt><dd>Keeping 50% dropout active at inference so autoregressive decoders don't copy prior frames blindly.</dd></div>
  <div class="glossary-card"><dt>Length Regulator</dt><dd>Repeats each phoneme vector <code>d_i</code> times to expand length <code>N → T</code> in parallel.</dd></div>
  <div class="glossary-card"><dt>Variance Adaptor</dt><dd>Predicts duration, pitch (<code>F₀</code>), and RMS energy explicitly before Mel decoding.</dd></div>
  <div class="glossary-card"><dt>Stop Gate</dt><dd>Sigmoid probability stopping autoregressive decoding when <code>p_stop &gt; 0.5</code>.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Sheet Music Analogy:** In 2 plain sentences, explain why FastSpeech 2 handles fast speech (`1.5×`) without dropping words or turning into a chipmunk voice.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Attention Diagonality:** Plot `align_inf[0]` from `TinyTacotron2.infer` (`max_steps=30`) in [Notebook 3](../../notebooks/03_tts_text_to_speech.ipynb) and describe what a clean diagonal ridge means.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Speed Control Sweep:** Run `TinyFastSpeech2` with `duration_control` in `[0.75, 1.0, 1.5]` on Telugu `"నమస్కారం"` and verify output frame counts scale cleanly.
4. <span class="tier-badge tier-advanced">Advanced</span> **Latency Scaling Benchmark:** Time `TinyTacotron2.infer` vs `TinyFastSpeech2` across target lengths `T = 50, 200, 500` on CPU/MPS and plot `O(T)` vs parallel scaling.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why is TTS inherently harder as a regression problem than ASR classification?  
   **A:** ASR maps infinitely varied acoustic waveforms onto one canonical text target (many-to-one), whereas TTS must invent one crisp, realistic pitch, timing, and timbre trajectory from sparse text (one-to-many).
2. **Q:** How does Location-Sensitive Attention prevent Tacotron 2 from skipping or repeating words?  
   **A:** By convolving previous and cumulative alignment weights into attention scoring, directly showing the decoder which encoder characters were already consumed.
3. **Q:** Why does Tacotron 2 deliberately keep `50%` Prenet dropout enabled even during inference?  
   **A:** Consecutive acoustic frames correlate heavily; adding stochastic Prenet noise forces the decoder to consult encoder text attention at every step rather than lazily copying prior Mel frames.
4. **Q:** What happens in Tacotron 2 if the predicted stop-gate probability stays strictly below `0.5` ($\text{logit} < 0.0$) after the last word?  
   **A:** The autoregressive loop keeps running forward across phantom frames, generating silence hiss, breath loops, or gibberish babble until `max_steps` forcibly terminates it.
5. **Q:** How does FastSpeech 2 mathematically eliminate word skipping and infinite loops?  
   **A:** Replacing soft attention with `LengthRegulator` (`repeat_interleave(h, d_i)`) forces every phoneme token to expand monotonically right onto `>= 1` acoustic frames.
6. **Q:** Why does FastSpeech 2 train duration predictors in `log(d)` space rather than raw frame counts `d`?  
   **A:** A `2`-frame error on a `3`-frame consonant (`/t/`) is perceptually catastrophic, whereas a `2`-frame difference on a `30`-frame vowel is minor; `log`-domain MSE penalizes relative errors proportionally.
7. **Q:** How does scaling `duration_control = 0.8` in FastSpeech 2 speed up speech without creating high-pitched chipmunk voices?  
   **A:** `LengthRegulator` changes only the number of expanded frames per phoneme (`F0` and vocal-tract spectral formants stay anchored separately via pitch/energy embeddings and the decoder).
8. **Q:** Why did Badlani et al. (2021) replace teacher-distilled alignment with forward-sum + Viterbi extraction?  
   **A:** Distilling alignments from an auxiliary Tacotron teacher requires maintaining fragile autoregressive models and external MFA dictionaries, whereas forward-sum alignment trains cleanly from scratch alongside any language script.
9. **Q:** *(Calculation)* Suppose Telugu `[p, aː, l, u]` has predicted baseline durations `d = [2, 5, 2, 3]` frames (`T = 12`). Compute the integer duration list and total frame count $T'$ when `duration_control = 0.8` with minimum-1 clamping (`round` to nearest even/integer).  
   **A:** Multiplying `[2, 5, 2, 3]` by `0.8` gives `[1.6, 4.0, 1.6, 2.4]`, which rounds and clamps (`min=1`) to `[2, 4, 2, 2]`, producing **$T' = 10$ frames** ($16.7\%$ shorter duration).
10. **Q:** *(Calculation)* Compare $\ln(d+1)$ MSE for a $+2$-frame error on a short phoneme ($d = 2 \to 4$) versus a long vowel ($d = 20 \to 22$). Roughly how many times stronger is the loss on the short phoneme?  
    **A:** Short phoneme error: $(\ln 5 - \ln 3)^2 = 0.5108^2 \approx \mathbf{0.2609}$. Long vowel error: $(\ln 23 - \ln 21)^2 = 0.0910^2 \approx \mathbf{0.0083}$. The log-domain loss penalizes the consonant error **$0.2609 / 0.0083 \approx 31.5\times$** more heavily than the identical absolute frame error on the long vowel.

---

> **Chapter Summary & Key Takeaways:**
> - **One-to-many TTS:** Text lacks timing and pitch—acoustic models must predict both *alignment* and *variance*.
> - **Tacotron 2 vs. FastSpeech 2:** Sequential soft attention vs. parallel `LengthRegulator` + `F₀`/energy conditioning.
> - **Next in the TTS Pipeline:** In **Chapter 12**, we hand these silent Mel spectrograms to a **Vocoder** so you can actually *hear* the generated speech!

## 7. Further Reading & Verified Research Sources

**Primary Research Papers (Advanced):**
- [Tacotron: Towards End-to-End Speech Synthesis (Wang et al., 2017)](https://arxiv.org/abs/1703.10135) (`tacotron-2017`)
- [Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions (Shen et al., 2017 — Tacotron 2)](https://arxiv.org/abs/1712.05884) (`tacotron2-2017`)
- [FastSpeech (Ren et al., 2019)](https://arxiv.org/abs/1905.09263) & [FastSpeech 2 (Ren et al., 2020)](https://arxiv.org/abs/2006.04558) (`fastspeech-2019`, `fastspeech2-2020`)
- [One TTS Alignment To Rule Them All (Badlani et al., 2021)](https://arxiv.org/abs/2108.10447) (`badlani-tts-align-2021`)
