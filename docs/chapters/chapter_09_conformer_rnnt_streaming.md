# Chapter 9 — Conformer, RNN-Transducer (RNN-T), Streaming ASR, and Forced Alignment

> **Chapter Goal:** Build the architecture of real-time low-latency Speech AI—understanding why Conformer's Macaron sandwich fuses Transformers and CNNs, tracing **exact `(k-1, 0)` left-padding causality** (and avoiding sequence-level normalization leaks!), evaluating a complete **3 × 3 RNN-Transducer forward `alpha(t, u)` table** by hand, and recovering word timestamps via CTC Viterbi forced alignment ([`labs/part_02/chapter_09_streaming.py`](../../labs/part_02/chapter_09_streaming.py)).  
> **Code Module:** [`src/speech_ai/phase2_asr/streaming.py`](../../src/speech_ai/phase2_asr/streaming.py)  
> **Architecture Diagrams:** [`diagrams/03-conformer.html`](../../diagrams/03-conformer.html) · [`diagrams/04-rnnt.html`](../../diagrams/04-rnnt.html)  
> **Interactive Notebook:** [`notebooks/02_asr_speech_to_text.ipynb`](../../notebooks/02_asr_speech_to_text.ipynb)

---

## Learning Objectives

By the end of Chapter 9, you will understand—in streaming geometry, explicit lattice math, and `torchaudio`-parity PyTorch:

1. Why pure self-attention lacks local edge inductive bias, why CNNs flip that trade-off, and how **Conformer** ([Gulati et al., 2020](https://arxiv.org/abs/2005.08100)) integrates both inside a Macaron `0.5 × FFN` sandwich.
2. Exact **`(k - 1, 0)` causal convolution left-padding index arithmetic**—and why causal streaming convolutions must normalize **strictly per frame (`LayerNorm`)** rather than sequence-wide (`GroupNorm(1, D)` or un-frozen BatchNorm) to prevent invisible future-frame variance leakage!
3. How the **RNN-Transducer (RNN-T)** ([Graves, 2012](https://arxiv.org/abs/1211.3711)) combines acoustic frames + autoregressive Prediction LSTM on a **2D `(T × U+1)` lattice**, verified numerically with a worked **`3 × 3` `alpha(t, u)` table** including terminal blank exit.
4. How `ChunkedStreamingASR` tunes chunk vs. hangover latency and how `ctc_forced_align` pins exact token boundaries in linear frame sweeps.

> **In Plain English (No Math Needed):**
> Offline transcribers like Whisper can wait until you finish speaking and rewind the whole recording. **Live captioning and voice assistants cannot wait** — they can only hear the *past and present*, never the future.
> - **Conformer:** Combines two strengths — *local ears* (spotting nearby sound transitions) and *global context* (connecting words across a sentence) — with **causal padding** so it never peeks ahead into future audio.
> - **RNN-T (Transducer):** Think of a live stenographer who types words as fast as you talk *and* keeps track of grammar already typed so far. Step downward when waiting on audio (`<blank>`), step right when typing a new letter!

---

## 1. Conformer & Strict Streaming Causality

Transformer self-attention (`Q K^T`) mixes global phrase structure effortlessly—yet lacks built-in bias toward crisp `10–50 ms` plosives and formant transitions! Meanwhile pure 1D CNNs model sharp local edges cleanly yet struggle carrying long-distance syntactic context across `10`-second sentences.

**Conformer** ([diagrams/03-conformer.html](../../diagrams/03-conformer.html)) brackets **Multi-Head Self-Attention** and a **Depthwise Convolution Module** cleanly between two half-step Feed-Forward layers (**Macaron-Net**):

$$
\begin{aligned}
y &= \operatorname{LayerNorm}\!\Bigl(x_{\text{conv}} + \tfrac{1}{2}\operatorname{FFN}_2(x_{\text{conv}})\Bigr), \\
&\text{following } \tfrac{1}{2}\operatorname{FFN}_1 \to \operatorname{MHSA} \to \operatorname{ConvModule}
\end{aligned}
$$

### 1.1 Causal Index Trace: Why `(k - 1, 0)` Left-Padding & Per-Frame Norm Matter

In an offline `Conv1d(kernel=5, padding=2)`, computing output index $y_5$ centers the `5`-tap kernel over inputs **$[x_3, x_4, x_5, x_6, x_7]$**—peeking two frames (`x_6, x_7`) into the future!

Now trace `ConformerConvModule(kernel_size=5, causal=True)` in [`streaming.py`](../../src/speech_ai/phase2_asr/streaming.py):
- Calling `F.pad(h, (k - 1, 0))` prepends **`4` zeros at the left** and **`0` at the right**: `[0, 0, 0, 0, x_0, x_1, ..., x_5, x_6, ...]`.
- Applying valid `Conv1d(padding=0)` maps sliding `5`-element windows cleanly:
  - Output $y_0$ reads $[0, 0, 0, 0, x_0]$ *(strictly $t \le 0$!)*
  - Output $y_5$ reads $[x_1, x_2, x_3, x_4, x_5]$ *(strictly $t \le 5$!)*
- Paired with upper-triangular causal attention masking (`diagonal=1 -> -inf`), changing any future inputs **$x_{t \ge 6}$** leaves outputs $y_{0 \dots 5}$ **bit-for-bit identical (`max diff = 0.0`)**!

> **Subtle Engineering Bug Caught by Testing — Sequence-Level Normalization Leaks Future Frames!**  
> Standard `nn.GroupNorm(num_groups=1, num_channels=D)` normalizes across **both channels $D$ AND the full time axis $T$**! If used inside a causal conv branch, adding loud future noise at frame $t \ge 6$ shifts the mean and variance across all frames `[0..9]`, leaking `~0.07–0.10` non-zero error backward into `t < 6` even though convolutions were left-padded! That is why `ConformerConvModule(causal=True)` applies **per-frame `LayerNorm(D)` strictly along channels at each independent timestep $t$**, guaranteeing exact `0.0` leakage under arbitrary future inputs!

---

## 2. RNN-Transducer (RNN-T): Streaming Time-Synchronously Beyond CTC

Compare Part II's three core ASR alignment families side by side:

| Architecture | Internal Language Conditioning? | Streams Live Below `200 ms`? | Handles Word Reordering? | Primary Modern Role |
|---|---|---|---|---|
| **CTC** (Ch. 4) | No (frame emissions conditionally independent) | Yes cleanly | No | Ultra-fast offline/edge CTC + SSL fine-tuning |
| **AED / Whisper** (Ch. 5) | Yes (full cross-attention GPT-like decoder) | Hard (`30 s` bidirectional encoder) | Yes | Multilingual batch transcription & translation |
| **RNN-T** ([Graves, 2012](https://arxiv.org/abs/1211.3711)) | **Yes** (dedicated Prediction LSTM LM!) | **Yes (time-synchronous)** | Monotonic (like speech!) | Live voice bots, mobile dictation, call-center streams |

### 2.1 How the Prediction Net, Joint Net, and 2D Lattice Work

Visualize a **2D `(T × U+1)` checkerboard grid** ([diagrams/04-rnnt.html](../../diagrams/04-rnnt.html)) where rows $t = 0 \dots T-1$ count audio frames downward and columns $u = 0 \dots U$ count emitted text tokens rightward:
1. **Acoustic Encoder (`f_t`):** Causal Conformer reads live microphone chunks, emitting state `f_t` every `20–40 ms`.
2. **Prediction Network (`RNNTPredictor` -> `g_u`):** Autoregressive LSTM reading strictly **already-emitted non-blank words** $y_0 \dots y_{u-1}$ (prepending SOS blank token at $u = 0$). **Blank steps never advance the Prediction LSTM**, saving compute across silent pauses!
3. **Joint Network (`RNNTJointNetwork`):** Fuses acoustic frame + language state via `Out(tanh(W_e f_t + W_p g_u))` over `Vocab ∪ {<blank>}` at `(t, u)`:
   - **Step Right `(t, u) -> (t, u+1)` (Emit token $y_u$):** Emit word *now* and advance the Prediction LSTM cleanly while holding frame `t` (capped at `max_symbols_per_step = 4` so bad models cannot emit endlessly at one frame!).
   - **Step Down `(t, u) -> (t+1, u)` (Emit `<blank>` $\varnothing$):** Finish audio frame `t` and step downward to `t + 1`.

<figure class="editorial-fig">
<svg viewBox="0 0 820 220" role="img" aria-labelledby="fig-ch9-lat-title fig-ch9-lat-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch9-lat-title">RNN-T 2D (T x U+1) Decoding Lattice</title>
  <desc id="fig-ch9-lat-desc">Shows acoustic time rows moving top-to-bottom on blank predictions and text prefix columns moving left-to-right when emitting labels y1 and y2 without advancing time.</desc>
  <defs>
    <marker id="rn-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="rn-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <rect class="ef-zone" x="128" y="18" width="380" height="176" rx="8"/>
  <text class="ef-mono" x="108" y="54" text-anchor="end">t=0 (f0)</text>
  <text class="ef-mono" x="108" y="106" text-anchor="end">t=1 (f1)</text>
  <text class="ef-mono" x="108" y="158" text-anchor="end">t=2 (f2)</text>
  <text class="ef-mono" x="180" y="210" text-anchor="middle">u=0 (Ø)</text>
  <text class="ef-title" x="316" y="210" text-anchor="middle">u=1 ("c")</text>
  <text class="ef-title" x="452" y="210" text-anchor="middle">u=2 ("at")</text>
  <line class="ef-edge" marker-end="url(#rn-arr)" x1="180" y1="58" x2="180" y2="94"/>
  <line class="ef-edge-accent" marker-end="url(#rn-arr-acc)" x1="188" y1="104" x2="306" y2="104"/>
  <line class="ef-edge" marker-end="url(#rn-arr)" x1="316" y1="112" x2="316" y2="148"/>
  <line class="ef-edge-accent" marker-end="url(#rn-arr-acc)" x1="324" y1="156" x2="442" y2="156"/>
  <circle cx="180" cy="50" r="7" class="ef-card"/>
  <circle cx="180" cy="104" r="7" class="ef-card-accent"/>
  <circle cx="316" cy="104" r="7" class="ef-card-accent"/>
  <circle cx="316" cy="156" r="7" class="ef-card-accent"/>
  <circle cx="452" cy="156" r="7" class="ef-card-link"/>
  <rect class="ef-card-accent" x="540" y="28" width="264" height="156" rx="8"/>
  <text class="ef-eyebrow-accent" x="672" y="54" text-anchor="middle">TRANSITION RULES AT CELL (T, U)</text>
  <text class="ef-title" x="672" y="80" text-anchor="middle">Downward: Blank (t ➔ t+1)</text>
  <text class="ef-body" x="672" y="100" text-anchor="middle">Wait for next acoustic frame; hold g_u</text>
  <text class="ef-title" x="672" y="130" text-anchor="middle">Rightward: Token (u ➔ u+1)</text>
  <text class="ef-body" x="672" y="150" text-anchor="middle">Stream text now &amp; update LSTM LM!</text>
  <text class="ef-mono" x="672" y="170" text-anchor="middle">Matches torchaudio rnnt_loss</text>
</svg>
<figcaption><strong>Figure 9.1 — RNN-T 2D Transduction Lattice:</strong> Vertical transitions consume one acoustic frame via <code>&lt;blank&gt;</code>; horizontal transitions immediately emit recognized text tokens and step the autoregressive Prediction Network forward.</figcaption>
</figure>

### 2.2 Worked Numerical Trace: Complete `3×3` RNN-T Forward `alpha(t, u)` Lattice

Let us verify [`rnnt_loss_from_scratch`](../../src/speech_ai/phase2_asr/streaming.py) step-by-step on `T = 3` acoustic frames and target tokens `y = [1, 2]` (`U = 2`, grid `3 × 3` with $u \in \{0, 1, 2\}$, vocabulary `{0: Ø, 1: 'c', 2: 'a'}`). Starting with `log_softmax` probabilities at each `(t, u)` cell:
- At $t=0$: $u=0 \to [\varnothing: 0.4223,\; \text{'c'}: 0.4223]$ (`log = -0.8620`); $u=1 \to [\varnothing: 0.1065,\; \text{'a'}: 0.7870]$ (`log = -2.2395, -0.2395`).
- At $t=1, 2$: $u=0 \to [\varnothing: 0.6652,\; \text{'c'}: 0.2447]$ (`log = -0.4076, -1.4076`); $u=1 \to [\varnothing: 0.2447,\; \text{'a'}: 0.6652]$ (`log = -1.4076, -0.4076`); at all $u=2 \to [\varnothing: 0.7870]$ (`log = -0.2395`).

Now sweep the **RNN-T Forward DP Table** $\alpha(t, u)$ (`logaddexp` combining top blank exit and left symbol emit!):
1. **Top Row ($t = 0$, zero-cost start + rightward emissions):**
   - $\alpha(0, 0) = \mathbf{0.0000}$ (`prob = 1.0`).
   - $\alpha(0, 1) = 0 + \log p_{0,0}(\text{'c'}) = \mathbf{-0.8620}$.
   - $\alpha(0, 2) = -0.8620 + \log p_{0,1}(\text{'a'}) = -0.8620 + (-0.2395) = \mathbf{-1.1015}$.
2. **Row $t = 1$ & Row $t = 2$ ($\alpha(t, u) = \operatorname{logaddexp}(\alpha(t-1,u)+\log p_{t-1,u}(\varnothing),\; \alpha(t, u-1)+\log p_{t, u-1}(y_u))$):**
   - Look at $\alpha(1, 2)$ explicitly:
     - From Top (blank at `(0, 2)`): $-1.1015 + (-0.2395) = -1.3410$.
     - From Left (emit `'a'` at `(1, 1)`): $\alpha(1,1) = -1.9083$, adding $\log p_{1,1}(\text{'a'}) = -0.4076 \implies -2.3159$.
     - Combining paths: $\operatorname{logaddexp}(-1.3410,\; -2.3159) = \mathbf{-1.0210}$!

| Time Row | $u=0$ (pref `""`) | $u=1$ (pref `"c"`) | $u=2$ (pref `"ca"`) |
|---|---|---|---|
| **$t = 0$** | `0.0000` | `-0.8620` | `-1.1015` |
| **$t = 1$** | `-0.8620` | `-1.9083` | `-1.0210` |
| **$t = 2$** | `-1.2696` | `-2.2533` | **`-1.0402`** |

3. **Mandatory Terminal Blank Exit at $(T-1, U) = (2, 2)$:**
   Complete utterances must finish consuming the last acoustic frame via a final blank transition out of `(2, 2)`:
   $$\log P(\mathbf{y} \mid \mathbf{x}) = \alpha(2, 2) + \log p_{2,2}(\varnothing) = -1.0402 + (-0.2395) = \mathbf{-1.2797} \implies \mathcal{L}_{\text{RNN-T}} = \mathbf{1.2797}$$
   (`P = 0.2781`, verified bit-for-bit against both `rnnt_loss_from_scratch` and `torchaudio.functional.rnnt_loss`!).

<details class="quiz-answer">
<summary>Formal Derivation — Exact 2D RNN-T Forward Transition Equations</summary>
<div class="quiz-answer-body">

<p>Denote softmax log-probability at lattice node $(t, u)$ for vocabulary token $v$ as $\ell(v \mid t, u) = \log P(v \mid f_t, g_u)$. Paths reach $(t, u)$ solely from immediately above (consuming frame $t-1$ via blank) or immediately left (emitting $y_u$ without advancing time):</p>

$$
\alpha(t, u) = \operatorname{logaddexp}\!\left(\begin{aligned}
&\alpha(t-1, u) + \ell(\varnothing \mid t-1, u),\\
&\alpha(t, u-1) + \ell(y_u \mid t, u-1)
\end{aligned}\right)
$$

<p>with boundaries $\alpha(0, 0) = 0$, top edge purely rightward emits, and left edge purely downward blanks. Total sequence probability multiplies the final sink cell by its closing blank: $\log P(\mathbf{y}\mid \mathbf{x}) = \alpha(T-1, U) + \ell(\varnothing \mid T-1, U)$.</p>

</div>
</details>

---

## 3. Layer-by-Layer Tensor Shape Contract (`phase2_asr/streaming.py`)

| Module / Function | Stage Description | Input Shapes | Output Shapes | Streaming Property |
|---|---|---|---|---|
| **`ConformerConvModule`** | LN + `1×1` GLU + causal DW Conv + per-frame norm + `1×1` | `[B, T, D]` | `[B, T, D]` | `F.pad((k-1, 0))` + `LayerNorm(D)` when `causal=True` |
| **`ConformerBlock`** | `0.5 FFN1 -> Causal MHSA -> Conv -> 0.5 FFN2 -> LN` | `[B, T, D]` | `[B, T, D]` | Zero future leakage (`diff = 0.0` for `t' >= t_cut`) |
| **`RNNTPredictor`** | Prepend `blank_id` SOS + Emb + LSTM over `[B, U]` | `[B, U]` | `[B, U+1, H_p]` | State `(h, c)` updates **only** on non-blank tokens |
| **`RNNTJointNetwork`** | Broadcast sum `[B, T, 1, J] + [B, 1, U+1, J]` + `tanh` + Linear | `[B,T,D]`, `[B,U+1,H_p]` | `[B, T, U+1, V]` | Jointly scores blank + all tokens across lattice |
| **`rnnt_loss_from_scratch`** | 2D log-space lattice DP matching `torchaudio` | `[B, T, U+1, V]` | Scalar loss | Differentiable backward passes match `torchaudio` to `1e-5` |
| **`ChunkedStreamingASR`** | Sliding left-context chunks + argmax partial commit | `[1, T, D]` | Partial dict list | Simulates live streaming tail slice every chunk |
| **`ctc_forced_align`** | Constrained CTC Viterbi backtrack over `2U + 1` states | `[T, V]`, `targets` | `list[AlignmentSegment]` | Produces exact `[start_sec, end_sec, confidence]` per token |

---

## 4. Production Streaming Mechanics & Forced Alignment Timestamps

Real voice systems balance three streaming levers inside [`ChunkedStreamingASR`](../../src/speech_ai/phase2_asr/streaming.py):
- **Causal vs. Look-Ahead Scope:** `ConformerBlock(causal=True)` (with `F.pad((k-1, 0))`, per-frame `LayerNorm(D)`, and triangular attention mask) is strictly causal with zero future leakage, whereas chunked streaming (`ChunkedStreamingASR`) processes blocks of `chunk_size` frames (`40–320 ms`)—adding intra-chunk look-ahead equal to the chunk step—while offline `ConformerBlock(causal=False)` (`attn_mask=None`) requires the full utterance.
- **Left Context Window (`0.5–3 s`):** Bounds self-attention memory from $O(T^2)$ across long phone calls while preserving local speaker accent adaptation.
- **VAD Endpointing (`500–800 ms` hangover):** Distinguishes momentary mid-thought breaths from real turn completion (Chapter 16 merges diarization turns cleanly atop these boundaries).
- **CTC Forced Alignment ([`ctc_forced_align`](../../src/speech_ai/phase2_asr/streaming.py)):** Given known text `y`, Viterbi backtracking over the `2U+1` lattice snaps every phoneme/word directly to exact acoustic timestamps in $O(T \cdot U)$ time.

---

## 5. Common Streaming & Alignment Failure Modes

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **Offline symmetric Conv in live streaming** | Offline WER strong, live captions rewrite continuously | Centered padding reads unseen future audio; apply **left padding `(k-1, 0)`** + causal attention mask |
| **Sequence `GroupNorm(1, D)` in causal Conv** | Subtle non-zero output shifts (`~0.1`) on early frames when future noise spikes | Sequence-wide time normalization leaks future statistics; switch causal branch normalization strictly to **per-frame `LayerNorm(D)`** |
| **Unbounded `max_symbols_per_step`** | Streaming decoder loops forever on one audio frame | Always bound horizontal RNN-T steps (`3–5`) before forcing time step `t -> t+1` |
| **Timestamp lag on forced alignment** | Captions trail speech by `150+ ms` | Account precisely for Conv encoder frame stride (`0.02–0.04 s`) and lookahead when converting frames to seconds |

---

## 6. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase2_asr/streaming.py`](../../src/speech_ai/phase2_asr/streaming.py) and run the Conformer causal check, `torchaudio` RNN-T parity test, chunk streaming demo, and Viterbi forced alignment lab:

```bash
uv run python labs/part_02/chapter_09_streaming.py --demo
```

---

## 7. Guided Exercises (Concept → Latency → Code)

1. **Prove Causality Under Non-Constant Future Noise:** Compare `ConformerConvModule(causal=True)` against random future noise perturbations `torch.randn * 50` past $t = 6$ and confirm exact `0.0` change on `0..5`. Contrast what happens if you swap `LayerNorm` back to `GroupNorm(1, D)`!
2. **Verify the `3 × 3` RNN-T Hand Trace:** Construct the `3 × 3` logit matrix from Section 2.2 in PyTorch, call `rnnt_loss_from_scratch`, and confirm `1.2797` (`P = 0.2781`) matches your table cell-by-cell.
3. **Chunk Size vs. Compute Budget Sweep:** Sweep `ChunkedStreamingASR(chunk_frames=...)` across `[4, 8, 16, 32]` at `20 ms` frame stride and measure how total forward passes scale vs. partial emission latency.

---

## 8. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why does Conformer wrap Relative Self-Attention and a Depthwise Conv Module inside a split Macaron `0.5 × FFN` sandwich?  
   **A:** Self-attention captures sentence-scale global context while depthwise convolution captures sharp local phoneme transitions (`150–300 ms`); bracketing both in two half-step FFNs mirrors Macaron operator splitting for smooth gradient flow.
2. **Q:** Why can standard `Conv1d(padding=(k-1)//2)` never run strictly causally inside a live streaming loop?  
   **A:** Symmetric padding reads `(k-1)//2` future samples that have not yet occurred; shifting padding strictly left (`(k-1, 0)`) eliminates future dependence.
3. **Q:** Why did replacing `GroupNorm(1, D)` with per-frame `LayerNorm(D)` inside causal `ConformerConvModule` prevent future leakage?  
   **A:** `GroupNorm(1, D)` averages across both channels AND all time frames `[0..T-1]`, leaking future signal energy backward into past outputs, whereas `LayerNorm(D)` normalizes independently at each frame $t$.
4. **Q:** In an RNN-T lattice at `(t, u)`, compare emitting `<blank>` vs. token `'c'`.  
   **A:** `<blank>` preserves `u` and steps downward to frame `t + 1` (leaving Prediction LSTM unchanged); emitting `'c'` outputs `'c'`, updates Prediction LSTM (`u -> u+1`), and checks the same frame `t` for any further tokens.
5. **Q:** Why does RNN-T's Prediction Network skip passing `<blank>` through its LSTM?  
   **A:** `<blank>` carries zero lexical meaning—it signals "keep waiting acoustically," so feeding blanks would waste computation across silences without changing linguistic prefix history.
6. **Q:** Why must `rnnt_greedy_decode` cap `max_symbols_per_step` (e.g., `4` symbols)?  
   **A:** Without a cap, an overconfident prediction loop could emit horizontal tokens endlessly at one single acoustic frame without advancing time.
7. **Q:** Why does `ChunkedStreamingASR` include a `left_context_frames` buffer alongside new `chunk_frames`?  
   **A:** Keeping recent left frames preserves immediate vocal-tract pitch, accent, and linguistic context while preventing quadratic attention complexity across long recordings.
8. **Q:** Why is **CTC Forced Alignment** cleaner for recovering word timestamps than argmax frame plotting?  
   **A:** Constraining Viterbi decoding monotonically along the ground-truth transcript prevents noisy frame glitches from skipping or repeating syllables out of order.
9. **Q (Numerical):** For a causal `ConformerConvModule` with `kernel_size = 15`, how many zero frames must `F.pad` prepend to the left, and what exact input slice feeds output frame $y_2$ (`0`-indexed)?  
   **A:** Prepend `k - 1 = 14` left zeros (`F.pad(h, (14, 0))`). Sliding a `15`-tap window starting at padded index `2` reads **`12` zeros followed by `[x_0, x_1, x_2]`** (`x_3..` remain completely unseen!).
10. **Q (Numerical):** Suppose at `RNN-T` lattice node `(t=1, u=1)` (`targets = [1, 2]`), top path arrives with log-prob `-1.50` (`log p_blank(0, 1) = -1.00`), left path arrives from `(1, 0)` with log-prob `-1.20` (`log p_emit(1, 0) = -0.30`). Compute $\alpha(1, 1)$!  
    **A:** Top contribution $= -1.50 + (-1.00) = -2.50$; left contribution $= -1.20 + (-0.30) = -1.50$. Combining via $\operatorname{logaddexp}(-2.50, -1.50) = -1.50 + \ln(1 + e^{-1.0}) = -1.50 + 0.3133 = \mathbf{-1.1867}$.

---

## 9. Verified Primary Sources

- [Conformer: Convolution-augmented Transformer for Speech Recognition (Gulati et al., 2020)](https://arxiv.org/abs/2005.08100) — Macaron FFN, MHSA, & depthwise Conv module (`conformer-2020`)
- [Sequence Transduction with Recurrent Neural Networks (Graves, 2012)](https://arxiv.org/abs/1211.3711) — Foundational RNN-T lattice forward-backward algorithm (`graves-rnnt-2012`)
- [Connectionist Temporal Classification (Graves et al., 2006)](https://doi.org/10.1145/1143844.1143891) — CTC alignment foundations (`graves-ctc-2006`)
- [SpecAugment (Park et al., 2019)](https://arxiv.org/abs/1904.08779) — Conformer ASR time/frequency regularization (`specaugment-2019`)
- [TorchAudio Documentation](https://pytorch.org/audio/) — `torchaudio.functional.rnnt_loss` reference (`torchaudio-docs`)
