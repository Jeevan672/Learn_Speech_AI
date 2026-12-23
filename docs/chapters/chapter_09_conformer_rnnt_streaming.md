# Chapter 9 — Conformer, RNN-Transducer (RNN-T), Streaming ASR, and Forced Alignment

> **Chapter Goal:** Understand *how* live captioning and voice assistants type words **while you are still speaking** (without peeking into future audio!), meet **Conformer's** local+global blend, trace **RNN-T's** live 2D grid, catch the subtle **`GroupNorm` future-leakage bug (`4.1127` vs. `0.00e+00`)**, and verify the complete **`3×3` RNN-T forward DP table** against `torchaudio`.  
> **Code Module:** [`src/speech_ai/phase2_asr/streaming.py`](../../src/speech_ai/phase2_asr/streaming.py) · **CLI Lab:** [`labs/part_02/chapter_09_streaming.py`](../../labs/part_02/chapter_09_streaming.py) · **Diagrams:** [`diagrams/03-conformer.html`](../../diagrams/03-conformer.html) · [`diagrams/04-rnnt.html`](../../diagrams/04-rnnt.html) · **Notebook:** [`notebooks/02_asr_speech_to_text.ipynb`](../../notebooks/02_asr_speech_to_text.ipynb)

---

## Learning Objectives

By the end of Chapter 9, you will be able to:

1. **Beginner:** Explain in plain English why live speech recognition cannot wait until a sentence finishes, how **Conformer** combines close-up and big-picture listening, and how **RNN-T** writes words live without forgetting grammar.
2. **Intermediate:** Trace **causal `(k - 1, 0)` left-padding**, catch why sequence-wide **`GroupNorm` leaks future audio**, run `ConformerConvModule` and `ChunkedStreamingASR` in Python, and extract word timestamps with `ctc_forced_align`.
3. **Advanced:** Compute the complete **`3×3` RNN-T forward `alpha(t, u)` DP table** including the closing blank exit, verify exact parity with `torchaudio.functional.rnnt_loss`, and reason about chunk look-ahead vs. latency budgets.

---

> **A Real-World Moment:**
> Imagine reading **live captions** during a video call — or talking to a phone assistant in traffic. If the app used an offline model that waited 30 seconds before printing a single word, the conversation would feel completely broken. You need words appearing **within a fraction of a second as you speak**, with *no peeking ahead into words you haven't said yet!*

> **Why This Problem Matters:**
> Chapter 4's basic **CTC** architecture has **no autoregressive label-history network** — its frame predictions do not explicitly condition on previously emitted symbols. Chapter 5's **Whisper** conditions on emitted text history, yet its bidirectional 30-second encoder waits for the whole chunk before decoding. Real-time voice products need a streaming-safe encoder paired with a label-history decoder.

> **In Plain English (No Math Needed):**
> - **Conformer (The Ears):** Pairs two strengths — *close-up ears* (catching quick consonants like `/t/` and `/p/`) and *wide context* (linking words across a sentence). **Important:** a default Conformer is *offline*, not automatically streaming! To run live, engineers must explicitly switch its attention to causal or chunked mode, pad its convolutions strictly on the left, and use per-frame normalization.
> - **<abbr class="term-tip" tabindex="0" data-term="RNN-T" data-def="Recurrent Neural Network Transducer — a streaming speech recognizer that reads live audio downward on <blank> and emits text rightward while conditioning on already-emitted non-blank tokens.">RNN-T</abbr> (The Live Typist):** Keeps an autoregressive text-history network. At each audio frame it can emit **one or more non-blank tokens** (moving **right** without advancing audio time) before outputting **`<blank>`** to step **down** to the next audio frame.
> - **Chunked streaming:** Audio arrives in tiny packets (e.g., `40–160 ms`); smaller chunks respond faster, while larger chunks give extra context for tricky words.

> **Everyday Analogy:**
> Imagine a **live court stenographer** typing testimony in real time. They wear **blinders toward the future** (they can only hear past and present words — never what the witness will say next!). They listen closely to sharp sounds (**local CNN**), keep track of the whole sentence so far (**attention + text memory**), pause downward whenever someone takes a breath (`<blank>`), and type letters rightward the instant they hear them!

### Choosing the Right Speech Recognizer (Quick Comparison)

| Architecture | Autoregressive Label History? | Streaming-Safe by Default? | Typical Sweet Spot |
|---|---|---|---|
| **CTC** (Ch. 4) | No (no label-history network) | Yes (with causal encoder) | Fast baselines, forced alignment, SSL heads |
| **Whisper / AED** (Ch. 5) | Yes (full decoder LM) | No (30 s bidirectional encoder) | Offline multilingual transcription & translation |
| **Conformer + RNN-T** (This Ch.) | **Yes (Prediction LSTM)** | **Only when causal/chunked!** | Live captions, phone dictation, voice assistants |

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Want to see how causal left-padding works, catch the GroupNorm leak, and run the Python verification?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Causality, Conformer & RNN-T Pipeline

### 1.1 Causal Padding & The Subtle `GroupNorm` Future-Leakage Trap

A **<abbr class="term-tip" tabindex="0" data-term="Conformer" data-def="A speech encoder sandwiching Self-Attention and a Depthwise Convolution module between two half-step Feed-Forward layers (Macaron layout). Offline by default unless configured with causal/chunked attention, left-only padding, and per-frame normalization.">Conformer</abbr>** ([Gulati et al., 2020](https://arxiv.org/abs/2005.08100); [diagrams/03-conformer.html](../../diagrams/03-conformer.html)) sandwiches Self-Attention and a Depthwise Convolution between two half-step FFNs (`½ FFN₁ → MHSA → Conv → ½ FFN₂`). **Crucial nuance:** the original Conformer is **not** automatically causal or streaming—both its bidirectional self-attention and symmetric depthwise convolution read future frames unless modified with causal/chunked masking, left-only `(k - 1, 0)` padding, and per-frame normalization.

To stream live, **no past output may depend on unseen future frames**. **Figure 9.1** compares standard offline symmetric padding against causal `(k - 1, 0)` left-padding:

<figure class="editorial-illustration">
  <img src="../assets/images/ch09_causal_vs_leaky.svg" alt="Comparison of offline symmetric conv reading future frames x6 and x7 vs causal left-padded conv reading strictly x1 through x5">
  <figcaption><strong>Figure 9.1 — Why Symmetric Padding Breaks Live Streaming:</strong> With <code>kernel_size = 5</code>, offline centered padding (top) peeks ahead at <code>x₆</code> and <code>x₇</code>. Causal left-padding <code>F.pad((4, 0))</code> (bottom) keeps <code>y₅</code> strictly dependent on <code>[x₁..x₅]</code> — exact <code>0.00e+00</code> leakage!</figcaption>
</figure>

> **Subtle Bug Caught by Testing:** Standard `nn.GroupNorm(1, D)` averages across *both* channels `D` and the entire time axis `T`! Under a `+50` spike at `t >= 6`, `GroupNorm(1, D)` leaks **`4.1127`** error backward into past frames `t < 6`! Switching to **per-frame <abbr class="term-tip" tabindex="0" data-term="LayerNorm" data-def="Normalizes strictly across the feature channels inside each individual timestep t — zero cross-time leakage into earlier streaming frames.">LayerNorm(D)</abbr>** reduces past leakage to **`0.00e+00`**.

### 1.2 Inside RNN-T's 2D `(T × U+1)` Lattice

**Figure 9.2** illustrates the three RNN-T modules ([Graves, 2012](https://arxiv.org/abs/1211.3711); [diagrams/04-rnnt.html](../../diagrams/04-rnnt.html)):
- **Acoustic Encoder (`f_t`):** Causal Conformer emitting one summary per `20–40 ms` step.
- **Prediction Network (`g_u`):** LSTM reading *only* already-emitted non-blank words (**blanks never step the LSTM!**).
- **Joint Network:** Combines `(f_t, g_u)` to pick either **`<blank>` (step DOWN `t → t+1`)** or a **token (step RIGHT `u → u+1`)**. Unlike CTC (at most one symbol per frame), **RNN-T can emit multiple non-blank tokens at the *same* acoustic frame `t`** before a `<blank>` advances time to `t + 1` — capped at `max_symbols_per_step` to prevent infinite horizontal loops!

> **Mini Timeline — Multiple Tokens at One Frame (`t = 1`):**
> `t=0`: emit `<blank>` → advance to `t=1`. At **`t=1`**: emit `"c"` *(stays at `t=1`, LSTM updates!)* → emit `"a"` *(still at `t=1`, LSTM updates!)* → emit `<blank>` → advance to `t=2`. At `t=2`: emit `"t"` → emit `<blank>` → done! Notice `U = 3` tokens emitted across `T = 3` frames with **two** tokens bursting out of frame `t=1`.

<figure class="editorial-fig">
<svg viewBox="0 0 820 220" role="img" aria-labelledby="fig-ch9-lat-title fig-ch9-lat-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch9-lat-title">RNN-T 2D (T x U+1) Decoding Lattice</title>
  <desc id="fig-ch9-lat-desc">Acoustic time steps move downward on blank predictions; emitted tokens move rightward across text columns without advancing audio time.</desc>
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
  <text class="ef-eyebrow-accent" x="672" y="54" text-anchor="middle">RULES AT CELL (t, u)</text>
  <text class="ef-title" x="672" y="80" text-anchor="middle">Down: &lt;blank&gt; (t → t+1)</text>
  <text class="ef-body" x="672" y="100" text-anchor="middle">Wait for next frame; keep g_u</text>
  <text class="ef-title" x="672" y="130" text-anchor="middle">Right: Token (u → u+1)</text>
  <text class="ef-body" x="672" y="150" text-anchor="middle">Emit text now &amp; step LSTM</text>
  <text class="ef-mono" x="672" y="170" text-anchor="middle">Matches torchaudio rnnt_loss</text>
</svg>
<figcaption><strong>Figure 9.2 — RNN-T 2D Transduction Lattice:</strong> Vertical edges advance audio time via <code>&lt;blank&gt;</code>; horizontal edges emit text immediately and update the Prediction Network.</figcaption>
</figure>

### 1.3 Try It in Python (Expected Output Verified)

```python
import torch
import torch.nn as nn
from speech_ai.phase2_asr.streaming import ConformerConvModule

torch.manual_seed(0)
x1 = torch.randn(1, 10, 16)
x2 = x1.clone()
x2[:, 6:, :] += 50.0  # huge spike strictly in future frames (t >= 6)

c_causal = ConformerConvModule(d_model=16, kernel_size=5, causal=True).eval()
with torch.no_grad():
    y1, y2 = c_causal(x1), c_causal(x2)
    gn = nn.GroupNorm(1, 16)
    ln = nn.LayerNorm(16)
    d_gn = (gn(x1.transpose(1, 2))[:, :, :6] - gn(x2.transpose(1, 2))[:, :, :6]).abs().max().item()
    d_ln = (ln(x1)[:, :6] - ln(x2)[:, :6]).abs().max().item()

print(f"Causal ConformerConvModule past diff (t<6): {(y1[:,:6]-y2[:,:6]).abs().max():.2e}")
print(f"GroupNorm(1, D) past diff (t<6): {d_gn:.4f} (LEAKS!)")
print(f"LayerNorm(D) past diff (t<6): {d_ln:.2e} (SAFE!)")
```

```output
Causal ConformerConvModule past diff (t<6): 0.00e+00
GroupNorm(1, D) past diff (t<6): 4.1127 (LEAKS!)
LayerNorm(D) past diff (t<6): 0.00e+00 (SAFE!)
```

### 1.4 Layer-by-Layer Tensor Shape Contract (`phase2_asr/streaming.py`)

| Module / Function | Input Shapes | Output Shapes | Streaming Property |
|---|---|---|---|
| **`ConformerConvModule`** | `[B, T, D]` | `[B, T, D]` | `F.pad((k-1, 0))` + `LayerNorm(D)` when `causal=True` |
| **`ConformerBlock`** | `[B, T, D]` | `[B, T, D]` | Zero future leakage (`diff = 0.0` for `t < t_cut`) |
| **`RNNTPredictor`** | `[B, U]` | `[B, U+1, H_p]` | Updates `(h, c)` strictly on non-blank tokens |
| **`RNNTJointNetwork`** | `[B,T,D]`, `[B,U+1,H_p]` | `[B, T, U+1, V]` | Scores `<blank>` + all vocab tokens |
| **`ChunkedStreamingASR`** | `[1, T, D]` | Partial dict list | Sliding chunks + left-context window |
| **`ctc_forced_align`** | `[T, V]`, `targets` | `list[AlignmentSegment]` | `[start_sec, end_sec, confidence]` timestamps |

### 1.5 Full CLI Lab

```bash
uv run python labs/part_02/chapter_09_streaming.py --demo
```

```output
Causal Conformer future-leak error    │ 0.00e+00
From-scratch vs torchaudio rnnt_loss  │ 0.00e+00
Chunked streaming steps (20 ms/frame) │ 4 chunks | last latency=120.0 ms
CTC Forced Alignment timestamps       │ [(1, 0.04, 0.08, 0.9997), (2, 0.1, 0.16, 0.9997)]
```

### 1.6 Technical Accuracy Check

- **Strictly causal vs. chunked look-ahead:** `ConformerBlock(causal=True)` has **zero** future look-ahead. `ChunkedStreamingASR` introduces intra-chunk look-ahead equal to `chunk_size` (`40–320 ms`) — always include chunk size when quoting real streaming latency!
- **Forced-alignment offset:** Account for Conv encoder stride (`20–40 ms`) and look-ahead when converting frame indices to seconds.

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the complete 3×3 RNN-T forward DP table, terminal blank exit, and formal recurrence?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Exact `3×3` RNN-T Forward Lattice & Recurrence

Let target `y = [1, 2]` (`'c', 'a'`, `U = 2`) over `T = 3` frames with `log_softmax` probabilities:
- $t=0$: $u=0 \to [\varnothing: 0.4223,\; \text{'c'}: 0.4223]$ (`log = -0.8620`); $u=1 \to [\varnothing: 0.1065,\; \text{'a'}: 0.7870]$ (`log = -2.2395, -0.2395`).
- $t=1, 2$: $u=0 \to [\varnothing: 0.6652,\; \text{'c'}: 0.2447]$ (`log = -0.4076, -1.4076`); $u=1 \to [\varnothing: 0.2447,\; \text{'a'}: 0.6652]$ (`log = -1.4076, -0.4076`); at all $u=2 \to [\varnothing: 0.7870]$ (`log = -0.2395`).

| Time Row | $u=0$ (`""`) | $u=1$ (`"c"`) | $u=2$ (`"ca"`) |
|---|---|---|---|
| **$t = 0$** | `0.0000` | `-0.8620` | `-1.1015` |
| **$t = 1$** | `-0.8620` | `-1.9083` | `-1.0210` |
| **$t = 2$** | `-1.2696` | `-2.2533` | **`-1.0402`** |

**Mandatory terminal blank exit at $(2, 2)$:**
$$\log P(\mathbf{y} \mid \mathbf{x}) = \alpha(2, 2) + \log p_{2,2}(\varnothing) = -1.0402 - 0.2395 = \mathbf{-1.2797} \implies \mathcal{L}_{\text{RNN-T}} = \mathbf{1.2797}$$
(`P = 0.2781`, exact parity with `torchaudio.functional.rnnt_loss`!)

<details class="quiz-answer">
<summary>Formal Derivation — Complete 2D RNN-T Forward Transition Equation</summary>
<div class="quiz-answer-body">
<p>Denote \(\ell(v \mid t, u) = \log P(v \mid f_t, g_u)\). Each interior node combines strictly the top blank transition and the left label emission:</p>
$$
\alpha(t, u) = \operatorname{logaddexp}\!\left(\begin{aligned}
&\alpha(t-1, u) + \ell(\varnothing \mid t-1, u),\\
&\alpha(t, u-1) + \ell(y_u \mid t, u-1)
\end{aligned}\right)
$$
<p>with \(\alpha(0, 0) = 0\), top row purely rightward emits, left column purely downward blanks, and sink probability \(\alpha(T-1, U) + \ell(\varnothing \mid T-1, U)\).</p>
</div>
</details>

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Research Maturity

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Live Captions</div>
    <strong>Video Calls &amp; Accessibility</strong>
    Streaming Conformer + RNN-T emits partial text continuously while preserving context across phrases.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">On-Device</div>
    <strong>Mobile Voice Keyboards</strong>
    Causal encoders run smoothly frame-by-frame with bounded left-context memory without buffering 30 s clips.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Timestamps</div>
    <strong>Forced Alignment (<code>ctc_forced_align</code>)</strong>
    Pins known transcripts monotonically to audio frames for dataset slicing and subtitle syncing.
  </div>
</div>

**Research Maturity:**  
<span class="tier-badge tier-established">Established</span> **Conformer & RNN-T** — industry standard for streaming ASR. · <span class="tier-badge tier-emerging">Emerging Research</span> **Frame-skipping TDT (Ch. 21) & full-duplex speech-LLMs (Ch. 23)**.

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>Conformer</dt><dd>Encoder pairing self-attention (global) with depthwise convolution (local) inside two half-step FFNs.</dd></div>
  <div class="glossary-card"><dt>Causal Padding</dt><dd>Putting all <code>k − 1</code> padding zeros on the left so outputs never depend on future audio frames.</dd></div>
  <div class="glossary-card"><dt>LayerNorm vs. GroupNorm</dt><dd><code>LayerNorm(D)</code> normalizes per frame (streaming-safe); <code>GroupNorm(1, D)</code> leaks future time statistics.</dd></div>
  <div class="glossary-card"><dt>RNN-T</dt><dd>Transducer aligning audio downward on <code>&lt;blank&gt;</code> and emitting text rightward with an LSTM memory.</dd></div>
  <div class="glossary-card"><dt>Chunk Look-Ahead</dt><dd>Wait time equal to incoming audio chunk length before emitting partial hypotheses.</dd></div>
  <div class="glossary-card"><dt>Forced Alignment</dt><dd>Finding frame timestamps for a known transcript by running constrained Viterbi decoding.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Stenographer Analogy:** Explain in 2 plain sentences why a live captioner cannot use Whisper's centered offline window without delay.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Causality Leak Check:** Run Section 1.3's Python snippet and verify `GroupNorm(1, D)` leaks `4.1127` while `ConformerConvModule(causal=True)` outputs `0.00e+00`.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Lattice Stepper:** Click `Step Down (<blank>)` and `Step Right (Emit)` inside the interactive RNN-T Grid above to trace a complete path from `(0, 0)` to `(2, 2)`.
4. <span class="tier-badge tier-advanced">Advanced</span> **Hand-Trace Verification:** Verify every cell of Section 2's `3×3` table against `rnnt_loss_from_scratch` (`1.2797`) and sweep `ChunkedStreamingASR` chunk sizes `[4, 8, 16, 32]`.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why does Conformer wrap Attention and Conv inside a split Macaron `0.5 × FFN` sandwich?  
   **A:** Attention captures global context while Conv captures sharp local transitions; half-step FFNs mirror operator splitting for smooth gradient flow.
2. **Q:** Why can standard `Conv1d(padding=(k-1)//2)` never run strictly causally?  
   **A:** Centered padding reads `(k-1)//2` future samples that have not yet arrived.
3. **Q:** Why did `LayerNorm(D)` replace `GroupNorm(1, D)` inside causal `ConformerConvModule`?  
   **A:** `GroupNorm(1, D)` mixes statistics across all time frames `[0..T-1]`, leaking future spikes backward; `LayerNorm(D)` normalizes strictly per frame.
4. **Q:** At RNN-T cell `(t, u)`, compare emitting `<blank>` vs. token `'c'`.  
   **A:** `<blank>` steps downward `(t+1, u)` holding the LSTM unchanged; emitting `'c'` steps rightward `(t, u+1)` and updates the LSTM.
5. **Q:** Why does RNN-T's Prediction Network skip passing `<blank>` through its LSTM?  
   **A:** `<blank>` signals "keep waiting acoustically" and adds zero lexical history.
6. **Q:** Why must `rnnt_greedy_decode` cap `max_symbols_per_step`?  
   **A:** Prevents overconfident models from emitting endless horizontal tokens on one stuck audio frame.
7. **Q:** Why does `ChunkedStreamingASR` keep a `left_context_frames` buffer?  
   **A:** Preserves recent accent/context while bounding quadratic attention memory over long streams.
8. **Q:** Why is `ctc_forced_align` cleaner than raw frame argmax for timestamps?  
   **A:** Constraining Viterbi monotonically along the known transcript prevents noisy frame glitches from skipping syllables.
9. **Q:** *(Numerical)* For causal `ConformerConvModule(kernel_size=15)`, how many left zeros are padded, and what feeds `y_2`?  
   **A:** Prepend `14` left zeros; `y_2` reads **`12` zeros + `[x_0, x_1, x_2]`** (`x_3..` remain unseen).
10. **Q:** *(Numerical)* If top path arrives at `(1, 1)` with `-1.50` (`log p_blank = -1.00`) and left path from `(1, 0)` with `-1.20` (`log p_emit = -0.30`), compute $\alpha(1, 1)$.  
    **A:** $\operatorname{logaddexp}(-2.50, -1.50) = -1.50 + \ln(1 + e^{-1}) = \mathbf{-1.1867}$.

---

> **Chapter Summary & Key Takeaways:**
> - **Causality first:** Live models pad strictly left `(k-1, 0)` and normalize per frame (`LayerNorm`) to prevent future leakage.
> - **Conformer = local + global:** Blends crisp CNN edges with long-range self-attention.
> - **RNN-T = live streaming + grammar:** Moves down on `<blank>`, right on tokens, updating its text memory *only* when speaking real tokens.
> - **Next step:** In **Chapter 21 (TDT)** we upgrade RNN-T to skip multiple frames per step!

## 7. Further Reading & Verified Research Sources

**Primary Research Papers & Docs (Advanced):**
- [Conformer: Convolution-augmented Transformer for Speech Recognition (Gulati et al., 2020)](https://arxiv.org/abs/2005.08100) — Macaron FFN, MHSA & Conv module (`conformer-2020`)
- [Sequence Transduction with Recurrent Neural Networks (Graves, 2012)](https://arxiv.org/abs/1211.3711) — Original RNN-T lattice forward–backward (`graves-rnnt-2012`)
- [Connectionist Temporal Classification (Graves et al., 2006)](https://doi.org/10.1145/1143844.1143891) — CTC alignment foundations (`graves-ctc-2006`)
- [SpecAugment (Park et al., 2019)](https://arxiv.org/abs/1904.08779) — Time/frequency regularization (`specaugment-2019`)
- [TorchAudio Documentation](https://pytorch.org/audio/) — `torchaudio.functional.rnnt_loss` reference (`torchaudio-docs`)
