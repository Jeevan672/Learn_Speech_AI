# Chapter 11 — Acoustic TTS Models: Tacotron 2 & FastSpeech 2

> **Chapter Goal:** Understand the fundamental challenge of predicting long audio frames from short phoneme sequences—moving from autoregressive **Tacotron 2** (Location-Sensitive Attention, Prenet bottleneck, Stop Token) to parallel **FastSpeech 2** (Length Regulator, explicit Duration/Pitch/Energy Variance Adaptor, and end-to-end alignment without external teachers) (`labs/part_03/chapter_11_acoustic.py`).  
> **Code Module:** [`src/speech_ai/phase3_tts/acoustic.py`](../../src/speech_ai/phase3_tts/acoustic.py)  
> **Architecture Diagrams:** [`diagrams/05-tacotron2.html`](../../diagrams/05-tacotron2.html) · [`diagrams/06-fastspeech2.html`](../../diagrams/06-fastspeech2.html)  
> **Interactive Notebook:** [`notebooks/03_tts_text_to_speech.ipynb`](../../notebooks/03_tts_text_to_speech.ipynb)

---

## Learning Objectives

By the end of Chapter 11, you will master both eras of Mel-spectrogram synthesis:

1. Why **Text-to-Speech is strictly harder as a one-to-many problem** than ASR (many-to-one): one text string matches infinitely many valid pitches, durations, and speaking rhythms.
2. How **Tacotron 2** stabilizes autoregressive alignment using **Location-Sensitive Attention**, **always-on Prenet dropout**, **Stop-Token prediction**, and a **Postnet residual CNN**.
3. Why autoregressive TTS suffers **word skipping, endless loops, and slow linear inference latency**, and how **FastSpeech 2** solves all three via parallel Feed-Forward Transformers + a **Variance Adaptor**.
4. How `One TTS Alignment` eliminates brittle autoregressive teachers using soft forward-sum + hard Viterbi extraction ([Badlani et al., 2021](https://arxiv.org/abs/2108.10447)).

> **In Plain English (No Math Needed):**
> Turning 10 letters into 250 audio slices is a **one-to-many** job: you can say the exact same word fast, slow, cheerful, or tired.
> - **Tacotron 2** speaks **one slice at a time** (like a careful narrator reading word by word) — natural, but sometimes loses its place, repeats a word, or skips to the end.
> - **FastSpeech 2** plans ahead like a musical score: first predict *how long* each sound lasts, *how high* the pitch goes, and *how loud* it is — then draw **every audio slice in parallel** at once. Fast, controllable, and great for testing speed sliders (try the live Telugu **పలు / పాలు** widget!).

---

## 1. The One-to-Many Challenge: Why ASR Mirrors Don't Automatically Work

Chapter 4–9 mapped long noisy audio (`300` frames) down into short crisp text (`20` tokens)—a **many-to-one compression**. Speech synthesis reverses the arrow into a **one-to-many expansion**: a 12-phoneme string expands to `150–400` continuous `80`-bin log-Mel frames (`~1.5–4.0 s`), yet text carries **zero timing, pitch contour, or breath pause markings**!

If you train a plain regression network directly on raw text $\to$ Mel spectrograms without conditioning on rhythm or pitch, minimizing MSE averages over all possible speaking speeds and intonations—producing **blurry, washed-out, metallic speech**! Every neural TTS design solves **two coupled puzzles**:
1. **Alignment:** How many acoustic frames belong to each phoneme?
2. **Variance:** Which pitch ($F_0$), volume, and subtle micro-modulation realize this specific utterance?

---

## 2. Tacotron 2: Autoregressive Attention Alignment

Building on original **Tacotron** ([Wang et al., 2017](https://arxiv.org/abs/1703.10135)), **Tacotron 2** ([Shen et al., 2017](https://arxiv.org/abs/1712.05884); full architecture in [diagrams/05-tacotron2.html](../../diagrams/05-tacotron2.html)) predicts one Mel frame $y_t$ at a time conditioned on the previously predicted frame $y_{t-1}$ and an attention glimpse over encoder states. Three crucial tricks make it speak clearly:

1. **Location-Sensitive Attention ([`LocationSensitiveAttention`](../../src/speech_ai/phase3_tts/acoustic.py)):**  
   Vanilla dot-product attention (Chapter 5) checks only *content similarity* between decoder query and encoder keys—easily confusing repeated words (`"no no no"`) or jumping backward! Tacotron 2 runs a 1D convolution over both the **previous frame weights** $\alpha_{t-1}$ and the **cumulative history** $\sum_{k=0}^{t-1} \alpha_k$:

   $$e_{t,i} = v^\top \tanh\!\bigl(W_q q_t + W_k h_i + W_f f_{t,i} + b\bigr), \quad f_t = \operatorname{Conv1d}\!\Bigl(\bigl[\alpha_{t-1};\, \textstyle\sum_{k<t}\alpha_k\bigr]\Bigr)$$

   Because cumulative weight tells attention *"you already read encoder positions `0..4`"*, the pointer naturally marches diagonally forward across speech time!
2. **Always-On `0.5` Dropout Prenet Bottleneck:**  
   Successive `10 ms` acoustic frames look `98%` identical! Feeding raw $y_{t-1}$ cleanly into the decoder invites lazy cheating (*"just copy `y_{t-1}` forward and ignore the text!"*). Pushing $y_{t-1}$ through two narrow linear layers with **50% dropout left ON even during inference** (`training=True` in `TinyTacotron2._prenet`) corrupts trivial frame copying and forces reliance on text attention!
3. **Stop Gate & Residual Postnet:**  
   A linear sigmoid head predicts $p_{\text{stop}} > 0.5$ to terminate variable-length decoding, while a 5-layer Conv1d **Postnet** adds fine inter-frame spectral sharpening after generation completes.

### 2.1 Where Autoregressive TTS Breaks in Production
Despite warm natural prosody, Tacotron 2 exhibits **three fatal production weaknesses**:
- **Inference Latency:** Generating `10` seconds of audio (`800–1000` frames) runs `800–1000` sequential RNN loops one frame at a time!
- **Attention Collapse Traps:** Noisy speaker breaths or unseen rare words (`"₹4,250"`) can knock cumulative attention off the diagonal—skipping entire words, mumbling, or ignoring the stop token so the model babbles hiss until hitting `max_steps`!
- **No Explicit Speed / Pitch Knobs:** Cannot cleanly instruct *"speak 1.25× faster without raising pitch"*.

### 2.2 Worked Numerical Trace: Cumulative Attention State Tracking
Watch [`LocationSensitiveAttention`](../../src/speech_ai/phase3_tts/acoustic.py) accumulate attention weights on a `4`-phoneme utterance (`[p, aː, l, u]`) starting from zeros (`attn_prev = [0, 0, 0, 0]`, `attn_cum = [0, 0, 0, 0]`):

| Decoder Frame | Input History (`[attn_prev; attn_cum]`) | Emitted Weights $\alpha_t$ | Updated `attn_cum` $= \sum_{k=0}^{t} \alpha_k$ | Why Attention Moves Right |
|---|---|---|---|---|
| **$t = 0$** | `[0.00, 0.00, 0.00, 0.00]` | `[0.85, 0.12, 0.02, 0.01]` | `[0.85, 0.12, 0.02, 0.01]` | Fresh utterance puts mass on index `0` (`p`) |
| **$t = 1$** | Previous `[0.85, 0.12, ...]`, Cum `[0.85, 0.12, ...]` | `[0.08, 0.80, 0.10, 0.02]` | `[0.93, 0.92, 0.12, 0.03]` | Conv1d sees `0.85` consumed at pos `0` &rarr; shifts to `1` (`aː`) |
| **$t = 2$** | Previous `[0.08, 0.80, ...]`, Cum `[0.93, 0.92, ...]` | `[0.01, 0.10, 0.78, 0.11]` | `[0.94, 1.02, 0.90, 0.14]` | Cum &approx; `1.0` at pos `0, 1` &rarr; advances cleanly to `2` (`l`) |

<details class="quiz-answer">
<summary>Derivation — Soft vs. Hard Alignment Complexity &amp; One TTS Alignment Diagonal Prior</summary>
<div class="quiz-answer-body">
<p>Location-sensitive attention computes a <code>Conv1d</code> over shape <code>[B, 2, N]</code> plus additive attention energy across <code>N</code> encoder states at each of <code>T</code> autoregressive decoder frames, costing <code>O(T &middot; N)</code> sequential memory passes. By contrast, forward-sum alignment (Badlani et al., 2021) computes the full pairwise Gaussian log-likelihood matrix <code>[B, N, T]</code> in parallel, weights it with a fixed 2D beta-binomial diagonal prior, maximizes the CTC-like forward path probability in a single pass, and extracts discrete hard durations via Viterbi without any slow recurrent frame loop.</p>
</div>
</details>

---

## 3. FastSpeech 2: Parallel Synthesis & Explicit Variance Modeling

In 2019–2020, **FastSpeech** ([Ren et al., 2019](https://arxiv.org/abs/1905.09263)) and **FastSpeech 2** ([Ren et al., 2020](https://arxiv.org/abs/2006.04558); see [diagrams/06-fastspeech2.html](../../diagrams/06-fastspeech2.html)) eliminated soft attention decoding completely, turning TTS into a **fast parallel sequence expansion**:

1. **Feed-Forward Transformer (FFT) Encoder:** Mixes self-attention across the sentence with local `1D Conv` FFN blocks so every phoneme sees surrounding context (coarticulation, punctuation intonation).
2. **Length Regulator ([`length_regulate`](../../src/speech_ai/phase3_tts/acoustic.py)):**  
   Given integer phoneme durations $d_1, \dots, d_N$ (say `[3, 5, 2]` frames), repeat each hidden phoneme vector $h_i$ exactly $d_i$ times via `torch.repeat_interleave`, deterministically expanding length `N -> T`! Because every phoneme advances monotonically right with an explicit duration prediction (`>= 1` under positive clamping), FastSpeech 2 **eliminates Tacotron 2's autoregressive attention-collapse loops and stop-token early cutoffs**—though badly predicted durations or poor teacher alignments can still drop or blur acoustic syllables!
3. **Pitch ($F_0$) & Energy Variance Adaptor ([`VarianceAdaptor`](../../src/speech_ai/phase3_tts/acoustic.py)):**  
   Predict continuous `log(duration)` at the phoneme level, expand features via `LengthRegulator`, and predict continuous frame-level **pitch ($F_0$)** and **RMS energy** contours, quantizing them into learned embedding bins added directly before the FFT Decoder! At inference, multiplying `duration_control = 0.8` speeds speech cleanly `1.25×` without chipmunk pitch artifacts, while `pitch_control = 1.15` lifts expressiveness cleanly!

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
  <text class="ef-eyebrow-link" x="738" y="64" text-anchor="middle">O(1) DECODE</text>
  <text class="ef-title" x="738" y="88" text-anchor="middle">80-Bin Mel</text>
  <text class="ef-body" x="738" y="112" text-anchor="middle">Parallel FFT</text>
  <text class="ef-mono" x="738" y="132" text-anchor="middle">(1, 80, 12)</text>
</svg>
<figcaption><strong>Figure 11.1 — Telugu Long Vowel Timing in FastSpeech 2:</strong> Explicit duration regulation keeps Telugu long <em>aː</em> (<em>పాలు</em>) measurably wider than short <em>a</em> (<em>పలు</em>), eliminating Tacotron attention skips completely.</figcaption>
</figure>

<details class="quiz-answer">
<summary>Optional Engineering Note — Where Do Training Durations Come From Without MFA? (Badlani et al., 2021)</summary>
<div class="quiz-answer-body">
<p>Original FastSpeech (2019) distilled alignments from an autoregressive Tacotron teacher, while FastSpeech 2 (2020) extracted durations offline via Montreal Forced Aligner (MFA). Modern parallel TTS (e.g., <strong>RAD-TTS / One TTS Alignment</strong>, Badlani et al., 2021) computes soft pairwise Gaussian/text-to-mel cosine scores, optimizes CTC-like forward-sum alignment probability with a static 2D beta-binomial diagonal prior, and extracts exact hard integer durations inline via Viterbi—requiring zero external aligner binaries even on new Indian languages!</p>
</div>
</details>

### 3.1 Worked Numerical Traces: Length Regulator & `log(d + 1)` Error Scaling

1. **Speed Control via `LengthRegulator` (`d = [2, 5, 2, 3]`, total `12` frames):**
   - `duration_control = 0.8` ($1.25\times$ faster): $\operatorname{clamp}(\operatorname{round}(0.8 \cdot d), \min=1) = \text{round}([1.6, 4.0, 1.6, 2.4]) = [2, 4, 2, 2] \implies T = \mathbf{10}$ frames (`20` ms per vowel unit cut smoothly without pitch shift).
   - `duration_control = 1.2` ($0.83\times$ slower): $\operatorname{round}([2.4, 6.0, 2.4, 3.6]) = [2, 6, 2, 4] \implies T = \mathbf{14}$ frames.

2. **Why `VarianceAdaptor` Regresses $\ln(d + 1)$ Instead of Raw Frame Counts:**  
   Compare the exact gradient penalty caused by the exact same **$+2$-frame prediction error** on a short stop consonant ($d = 2 \to 4$) versus a sustained long vowel ($d = 20 \to 22$):
   - **Linear-Space MSE:** $(4 - 2)^2 = \mathbf{4.0}$ vs. $(22 - 20)^2 = \mathbf{4.0}$ (*equal weight—the optimizer ignores the consonant!*).
   - **Log-Domain MSE ($\ln(d + 1)$):** $(\ln 5 - \ln 3)^2 = 0.5108^2 = \mathbf{0.2609}$ vs. $(\ln 23 - \ln 21)^2 = 0.0910^2 = \mathbf{0.0083}$ — a **$31.5\times$ stronger penalty** protecting the crisp short consonant!

### 3.2 Layer-by-Layer Tensor Shape Contract (`src/speech_ai/phase3_tts/acoustic.py`)
Running `B = 2, N = 10` tokens (`vocab_size = 32`), `d_model = 64, prenet_dim = 32, n_mels = 80`, target `T = 40` frames (`durations = 4` per token):

| Model & Method | Input Tensors | Output Tensors & Exact Shapes | Critical Shape Invariant |
|---|---|---|---|
| **`TinyTacotron2.forward`** | `tokens [2, 10]`, `target_mels [2, 80, 40]` | `mel_before [2, 80, 40]`, `mel_after [2, 80, 40]`, `stop_logits [2, 40]`, `alignments [2, 40, 10]` | Returns 4-tuple; alignments row-sum to `1.0` over encoder `N = 10` |
| **`TinyTacotron2.infer`** | `tokens [2, 10]`, `max_steps = 12` | `mel_after [2, 80, T_gen]`, `alignments [2, T_gen, 10]`, `stop_probs [2, T_gen]` (e.g., `T_gen = 7`) | Stops early at first step where all batch items pass stop threshold (`> 0.5`) or at `max_steps` |
| **`TinyFastSpeech2.forward`** (Train) | `tokens [2, 10]`, `duration_target [2, 10]`, `pitch_target [2, 40]`, `energy_target [2, 40]` | `dict`: `'mel' [2, 80, 40]`, `'log_duration' [2, 10]`, `'pitch' [2, 40]`, `'energy' [2, 40]` | Teacher-forced `duration_target` expands `N=10 -> T=40` in one parallel pass |

---

## 4. Common Acoustic Modeling Failure Modes & Fixes

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **Disabling Prenet dropout at Tacotron 2 inference** | Decoder stalls emitting blank buzz after 5 frames | Clean identical frames bypass attention; force `F.dropout(..., training=True)` inside `_prenet` |
| **Zero duration rounding clamp (`d_i = 0`)** | Swallowed short consonants in FastSpeech 2 | Predicted short durations can round down to 0; clamp active phoneme frames or preserve silence tokens explicitly |
| **Linear duration prediction MSE instead of log-domain** | Model ignores tiny 20ms stop bursts vs huge 300ms vowels | Regress `log(duration + 1)` via MSE so relative errors on short stops weigh fairly alongside long vowels |
| **Training Mel MSE without pitch/energy conditioning** | Voice sounds robotic, flat, and muffled | Always supply Variance Adaptor embeddings (`F0`, `energy`) during training so acoustic L1 doesn't average prosody out |

---

## 5. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase3_tts/acoustic.py`](../../src/speech_ai/phase3_tts/acoustic.py) (`LocationSensitiveAttention`, `TinyTacotron2`, `length_regulate`, `VarianceAdaptor`, `TinyFastSpeech2`) and run the lab demo:

```bash
uv run python labs/part_03/chapter_11_acoustic.py --demo
```

---

## 6. Guided Exercises (Concept → Architecture → Code)

1. **Inspect Attention Diagonality:** Plot `align_inf[0]` from `TinyTacotron2.infer` (`max_steps=30`) in [Notebook 3](../../notebooks/03_tts_text_to_speech.ipynb). Explain visually why a sharp diagonal ridge from `(0, 0)` to `(T, N)` guarantees intelligible monotonic pronunciation.
2. **Speed Control Verification:** Call `TinyFastSpeech2` with `duration_control` in `[0.75, 1.0, 1.5]` on Telugu `"నమస్కారం"`. Verify output frame counts scale inversely with speaking rate while remaining completely parallel!
3. **Compare Latency Scaling:** Measure wall-clock time on `CPU`/`MPS` for `TinyTacotron2.infer` vs `TinyFastSpeech2` across target lengths `T = 50, 200, 500`. Explain why Tacotron scales $O(T)$ sequentially while FastSpeech 2 runs in a single batched pass.

---

## 7. Self-Check Quiz (10 Questions With Worked Answers)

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

## 8. Verified Primary Sources

- [Tacotron: Towards End-to-End Speech Synthesis (Wang et al., 2017)](https://arxiv.org/abs/1703.10135) — Original CBHG + attention TTS (`tacotron-2017`)
- [Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions (Shen et al., 2017 — Tacotron 2)](https://arxiv.org/abs/1712.05884) — Location-sensitive attention & Prenet (`tacotron2-2017`)
- [FastSpeech (Ren et al., 2019)](https://arxiv.org/abs/1905.09263) & [FastSpeech 2 (Ren et al., 2020)](https://arxiv.org/abs/2006.04558) — Length Regulator & Variance Adaptor (`fastspeech-2019`, `fastspeech2-2020`)
- [One TTS Alignment To Rule Them All (Badlani et al., 2021)](https://arxiv.org/abs/2108.10447) — Self-contained alignment without teacher/MFA dependencies (`badlani-tts-align-2021`)
