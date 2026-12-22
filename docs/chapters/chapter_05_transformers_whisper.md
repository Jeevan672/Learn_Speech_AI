# Chapter 5 — Attention, Speech Transformers, Encoder–Decoder Models, and Whisper

> **Chapter Goal:** Understand conceptually how scaled dot-product cross-attention learns soft, alignment-free speech-to-text mapping, compute an explicit `2×3` attention matrix trace by hand, inspect Whisper `tiny` vs. `large-v3` tensor shape contracts, and master Whisper's multitask architecture and production failure modes ([`labs/part_02/chapter_05_whisper.py`](../../labs/part_02/chapter_05_whisper.py)).  
> **Code Module:** [`src/speech_ai/phase2_asr/whisper_runner.py`](../../src/speech_ai/phase2_asr/whisper_runner.py)  
> **Architecture Diagram:** [`diagrams/02-whisper.html`](../../diagrams/02-whisper.html)  
> **Interactive Notebook:** [`notebooks/02_asr_speech_to_text.ipynb`](../../notebooks/02_asr_speech_to_text.ipynb)

---

## Learning Objectives

By the end of Chapter 5, you will understand deeply—in geometric intuition, concrete matrix arithmetic, and pure PyTorch:

1. Why Attention-Based Encoder–Decoder (**AED**) models break past CTC's frame independence limitation by letting a decoder look directly back at previously generated words **while** searching globally across acoustic frames.
2. How **Scaled Dot-Product Attention** ($Q K^\top / \sqrt{d_k}$), causal masking ($-\infty$), row-wise `softmax`, and multi-head concatenation (`weights @ V`) execute numerically on concrete `2×3` matrices.
3. Exact architecture specs of [Whisper (Radford et al., 2022)](https://arxiv.org/abs/2212.04356): `680,000` hours of weakly supervised training, `30`-second `2× Conv1d` stem (`3000 -> 1500` frames), `tiny` (`384`-d) vs. `large-v3` (`128`-Mel, `1280`-d) tensor contracts, and **multitask prompt prefixes**.
4. Why encoder–decoder models suffer from **silence hallucinations**, **non-streaming latency**, and **UTF-8 byte inflation on Hindi & Telugu**—and how VAD and CTC/RNN-T fix them.

> **In Plain English (No Math Needed):**
> Instead of marching slice-by-slice with rigid alignment rules, **Attention** lets the model read the *entire* audio clip like a listener glancing back and forth across a timeline to write the next word.
> - **Query, Key, Value analogy:** Imagine scanning a library shelf. Your **Query** is the question you're asking (*"what word comes next?"*), **Keys** are the labels on every audio slice, and **Values** are the actual acoustic clues inside those slices.
> - **Whisper** takes 30 seconds of audio at a time, chops it into visual Mel-spectrogram patches, and uses simple prompt tags (like `<|hi|>` or `<|transcribe|>`) to handle transcription and translation in one unified model.
> - **Read your way:** Click around the **Attention Heatmap** sandbox to see how words spotlight audio moments — the matrix arithmetic in Section 2.2 is optional!

---

## 1. Beyond Fixed Lattices: Why Attention-Based Encoder–Decoder Replaced Rigid Alignment

In Chapter 4, CTC solved unsegmented speech cleanly—yet paid two subtle prices: frame predictions could not explicitly condition on prior decoded tokens via an internal autoregressive LM, and **cross-lingual speech translation** across languages whose word order differs (like translating spoken Hindi verb-final grammar `मैंने खाना खाया` into English SVO `"I ate food"`) breaks strict left-to-right monotonic alignment altogether! Note the distinction: ordinary **monolingual Hindi ASR** follows spoken word order and works cleanly with CTC's monotonic paths, whereas **speech-to-text translation (`hi -> en`)** requires non-monotonic cross-frame reordering!

**Attention-Based Encoder–Decoder (AED)** speech recognition—pioneered by *Listen, Attend and Spell* ([Chan et al., 2016](https://arxiv.org/abs/1508.01211)) and scaled cleanly to pure Transformers ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762))—takes a completely different philosophy:

1. **The Encoder ("Listener")** digests the entire acoustic spectrogram at once, turning `25 ms` features into rich contextual acoustic vectors capturing phonemes, stress, and speaker tone across time.
2. **The Decoder ("Speller")** generates text tokens autoregressively (`token by token`), pausing at every new word to turn back toward the Listener's memory via **Cross-Attention** and ask: *"Given the words I already wrote (`'Please recognize...'`), which millisecond moments in the audio explain what comes next?"*

Notice how cleanly AED breaks CTC's bottleneck: the Decoder IS an internal neural language model conditioned dynamically on global audio evidence!

---

## 2. How Multi-Head Self- & Cross-Attention Work

### 2.1 Soft Content Addressing (`Query`, `Key`, `Value`) Intuitively

Think of **Attention** as a smooth, differentiable database query:
- **Keys (`K`)** act like indexed tags attached to every acoustic frame (`"frame 42 holds a sharp /s/ burst"`, `"frame 88 holds a stressed /a/ vowel"`).
- **Values (`V`)** hold the rich semantic/acoustic payload vectors stored inside those frames.
- **Query (`Q`)** is the current step's question: *"Which keys match what happens right here?"*

Taking the dot product $Q K^\top$ measures geometric alignment across every key simultaneously! Dividing by $\sqrt{d_k}$ keeps large-dimensional dot products from growing huge (`±50`), which would otherwise slam `softmax` into razor-thin `1.0 / 0.0` saturation and kill gradients during training:

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M_{\text{mask}}\right) V$$

### 2.2 Worked Numerical Trace: Exact `2×3` Scaled Dot-Product Attention

Verify every matrix operation implemented in [`MultiHeadAttention`](../../src/speech_ai/phase2_asr/whisper_runner.py) with concrete numbers (`d_k = 4`, so $\sqrt{d_k} = 2.0$, $T_q = 2$ queries, $T_k = 3$ keys, $d_v = 2$):

$$
\begin{aligned}
Q &= \begin{bmatrix} 1 & 0 & 2 & 0 \\ 0 & 2 & 1 & 1 \end{bmatrix}, \qquad
K = \begin{bmatrix} 2 & 0 & 1 & 0 \\ 0 & 2 & 0 & 2 \\ 1 & 1 & 1 & 1 \end{bmatrix}, \\
V &= \begin{bmatrix} 1 & 0 \\ 0 & 2 \\ 2 & 2 \end{bmatrix}
\end{aligned}
$$

1. **Raw Similarity Matrix $Q K^\top$ (`[2, 4] @ [4, 3] -> [2, 3]`):**
   - Row 0 vs. Keys 0, 1, 2: $[1{\cdot}2 + 2{\cdot}1,\; 0,\; 1{\cdot}1 + 2{\cdot}1] = [\mathbf{4.0},\; \mathbf{0.0},\; \mathbf{3.0}]$.
   - Row 1 vs. Keys 0, 1, 2: $[2{\cdot}0 + 1{\cdot}1,\; 2{\cdot}2 + 1{\cdot}2,\; 2{\cdot}1 + 1{\cdot}1 + 1{\cdot}1] = [\mathbf{1.0},\; \mathbf{6.0},\; \mathbf{4.0}]$.
2. **Scale by $1 / \sqrt{d_k} = 1 / 2$:**
   $$S_{\text{scaled}} = \frac{1}{2}\begin{bmatrix} 4 & 0 & 3 \\ 1 & 6 & 4 \end{bmatrix} = \begin{bmatrix} 2.0 & 0.0 & 1.5 \\ 0.5 & 3.0 & 2.0 \end{bmatrix}$$
3. **Apply Causal Mask (`j > i -> -inf`, blocking future Keys $1, 2$ for query $0$ and Key $2$ for query $1$):**
   $$S_{\text{masked}} = \begin{bmatrix} 2.0 & -\infty & -\infty \\ 0.5 & 3.0 & -\infty \end{bmatrix}$$
4. **Row-Wise Softmax Attention Weights $W$:**
   - Row 0: only position 0 is unmasked $\implies$ $[\mathbf{1.0000},$ $\mathbf{0.0000},$ $\mathbf{0.0000}]$.
   - Row 1: $\frac{e^{0.5}}{e^{0.5} + e^{3.0}} = \frac{1}{1 + e^{2.5}} = \mathbf{0.0759}$, $\frac{e^{3.0}}{e^{0.5} + e^{3.0}} = \mathbf{0.9241}$, col 2 = `0.0000`!
5. **Context Output Matrix $W V$ (`[2, 3] @ [3, 2] -> [2, 2]`):**
   $$
   \begin{aligned}
   \text{Context} &= \begin{bmatrix} 1.0000 & 0.0000 & 0 \\ 0.0759 & 0.9241 & 0 \end{bmatrix} \begin{bmatrix} 1 & 0 \\ 0 & 2 \\ 2 & 2 \end{bmatrix} \\
   &= \begin{bmatrix} \mathbf{1.0000} & \mathbf{0.0000} \\ \mathbf{0.0759} & \mathbf{1.8483} \end{bmatrix}
   \end{aligned}
   $$

Look at Query 1's output `[0.0759, 1.8483]`: weighted `92.4%` toward Key 1's value `[0, 2]` while staying completely blind to masked Key 2 `[2, 2]`!

### 2.3 Three Roles of Attention & Sinusoidal Positional Encoding

In [`SpeechEncoderLayer`](../../src/speech_ai/phase2_asr/whisper_runner.py) and [`SpeechDecoderLayer`](../../src/speech_ai/phase2_asr/whisper_runner.py), attention serves **three distinct jobs**:
1. **Encoder Bidirectional Self-Attention:** Every audio frame attends freely to past and future acoustic frames (`attn_mask = None`), resolving coarticulation before guessing letters.
2. **Decoder Causal Self-Attention (`triu(diagonal=1) -> -inf`):** Prevents token $u$ from peeking at token $u+1$ during parallel teacher-forced training.
3. **Encoder–Decoder Cross-Attention:** Text Queries attend globally across encoder Keys/Values (`[B, H, U, T_enc]`), forming a bright diagonal ribbon across spoken time without forced alignments.

<figure class="editorial-fig">
<svg viewBox="0 0 820 220" role="img" aria-labelledby="fig-ch5-attn-title fig-ch5-attn-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch5-attn-title">Encoder-Decoder Cross-Attention Alignment</title>
  <desc id="fig-ch5-attn-desc">Shows decoder causal token embeddings querying encoder acoustic frames via soft cross-attention weights that naturally trace a monotonic diagonal alignment ribbon across time.</desc>
  <defs>
    <marker id="w-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="w-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#w-arr)" x1="216" y1="68" x2="296" y2="68"/>
  <line class="ef-edge" marker-end="url(#w-arr)" x1="216" y1="156" x2="296" y2="156"/>
  <path class="ef-edge-accent" marker-end="url(#w-arr-acc)" d="M 488 68 L 530 68 Q 540 68 540 78 L 540 94 Q 540 104 550 104 L 580 104"/>
  <path class="ef-edge-accent" marker-end="url(#w-arr-acc)" d="M 488 156 L 530 156 Q 540 156 540 146 L 540 130 Q 540 120 550 120 L 580 120"/>
  <rect class="ef-card" x="16" y="20" width="200" height="84" rx="8"/>
  <text class="ef-eyebrow" x="116" y="42" text-anchor="middle">AUDIO STREAM (20 MS)</text>
  <text class="ef-title" x="116" y="66" text-anchor="middle">2x Conv1d + Sin PE</text>
  <text class="ef-body" x="116" y="88" text-anchor="middle">3000 Mels ➔ 1500 Enc Frames</text>
  <rect class="ef-card" x="296" y="20" width="192" height="84" rx="8"/>
  <text class="ef-eyebrow" x="392" y="42" text-anchor="middle">ENCODER MEMORY</text>
  <text class="ef-title" x="392" y="66" text-anchor="middle">Bidirectional MHSA</text>
  <text class="ef-body" x="392" y="88" text-anchor="middle">Provides Audio Keys K &amp; Values V</text>
  <rect class="ef-card-link" x="16" y="120" width="200" height="80" rx="8"/>
  <text class="ef-eyebrow-link" x="116" y="142" text-anchor="middle">PROMPT + PREFIX HISTORY</text>
  <text class="ef-title" x="116" y="164" text-anchor="middle">Autoregressive Tokens</text>
  <text class="ef-mono" x="116" y="184" text-anchor="middle">&lt;|sot|&gt;&lt;|en|&gt;&lt;|transcribe|&gt;</text>
  <rect class="ef-card" x="296" y="120" width="192" height="80" rx="8"/>
  <text class="ef-eyebrow" x="392" y="142" text-anchor="middle">CAUSAL DECODER LM</text>
  <text class="ef-title" x="392" y="164" text-anchor="middle">Masked Self-Attention</text>
  <text class="ef-body" x="392" y="184" text-anchor="middle">Emits Text Queries Q</text>
  <rect class="ef-card-accent" x="580" y="34" width="224" height="162" rx="8"/>
  <text class="ef-eyebrow-accent" x="692" y="58" text-anchor="middle">CROSS-ATTENTION ALIGNMENT</text>
  <text class="ef-title" x="692" y="80" text-anchor="middle">Q(text) · K(audio)ᵀ</text>
  <rect class="ef-zone" x="606" y="94" width="172" height="60" rx="4"/>
  <line class="ef-edge-accent" x1="622" y1="142" x2="762" y2="104"/>
  <text class="ef-mono" x="692" y="178" text-anchor="middle">Next BPE token + timestamps</text>
</svg>
<figcaption><strong>Figure 5.1 — Soft Cross-Attention Alignment in Whisper:</strong> Rather than enumerating monotonic paths like CTC, cross-attention lets each generated BPE token read globally across all 1,500 encoder time steps via learned query-key similarity.</figcaption>
</figure>

<details class="quiz-answer">
<summary>Formal Detail — Pre-LN Residual Flow, Sinusoidal Frequencies &amp; Variance Scaling Proof</summary>
<div class="quiz-answer-body">

<p><strong>1. Why $\sqrt{d_k}$ Keeps Variance Fixed:</strong> If $q_r, k_r$ are independent zero-mean unit-variance entries, then $\operatorname{Var}(\sum_{r=1}^{d_k} q_r k_r) = \sum_{r=1}^{d_k} \operatorname{Var}(q_r)\operatorname{Var}(k_r) = d_k$. Dividing by $\sqrt{d_k}$ scales variance back cleanly to $1.0$ regardless of hidden width!</p>

<p><strong>2. Fixed Sinusoidal PE Formula (<code>sinusoidal_positional_encoding</code>):</strong> Across positions $t \in [0, T_{\text{enc}}-1]$ and pairs $i \in [0, d_{\text{model}}/2 - 1]$:</p>

$$
\begin{aligned}
PE(t, 2i) &= \sin\!\left(\frac{t}{10000^{2i / d_{\text{model}}}}\right), \\
PE(t, 2i+1) &= \cos\!\left(\frac{t}{10000^{2i / d_{\text{model}}}}\right)
\end{aligned}
$$

<p>Because $\sin(\theta + \Delta)$ expands linearly in $\sin(\theta)$ and $\cos(\theta)$, any fixed offset $\Delta t$ corresponds to a clean orthogonal rotation matrix independent of absolute start position.</p>

<p><strong>3. Pre-LN vs. Post-LN Gradient Stability:</strong> Applying <code>LayerNorm</code> before Self-Attention and FFN (<code>x = x + Attn(LN(x))</code>) preserves an unscaled identity skip highway from output loss back to Conv2—training stably without delicate warmup tuning.</p>

</div>
</details>

---

## 3. Whisper Scaling & Layer-by-Layer Tensor Shape Contracts

Before OpenAI's **Whisper** ([Radford et al., 2022](https://arxiv.org/abs/2212.04356)), academic ASR models often overfit clean audiobook sets (LibriSpeech) and collapsed under web music, channel hiss, or Indian-English accents. Whisper unified `680,000` hours of filtered weak supervision using fixed `30`-second chunks and multitask special tokens ([diagrams/02-whisper.html](../../diagrams/02-whisper.html)):

- **`<|startoftranscript|>`** (`50258`) $\to$ **`<|en|>` / `<|hi|>` / `<|te|>`** (`50259` / `50276` / `50303`) $\to$ **`<|transcribe|>` / `<|translate|>`** (`50359` / `50358`) $\to$ **`<|notimestamps|>`** (`50363`)!

### 3.1 `TinyWhisperTransformer` vs. `whisper-tiny` vs. `whisper-large-v3` Shape Contract

| Stage / Parameter | [`TinyWhisperTransformer`](../../src/speech_ai/phase2_asr/whisper_runner.py) (`1.0 s` demo) | `openai/whisper-tiny` (`30 s`) | `openai/whisper-large-v3` (`30 s`) |
|---|---|---|---|
| **Mel Spec Input (`10 ms` hop)** | `[B, 80, 100]` | `[B, 80, 3000]` | `[B, 128, 3000]` |
| **Conv Stem (`k=3,s=1` + `k=3,s=2`)** | `[B, 128, 50]` (`d_model=128`) | `[B, 384, 1500]` (`d_model=384`) | `[B, 1280, 1500]` (`d_model=1280`) |
| **Transpose + Sinusoidal PE** | `[B, 50, 128]` | `[B, 1500, 384]` | `[B, 1500, 1280]` |
| **Encoder Blocks / Heads (`d_head=64`)** | `2` layers · `4` heads (`d_k=32`) | `4` layers · `6` heads (`d_k=64`) | `32` layers · `20` heads (`d_k=64`) |
| **Decoder Prefix Input (`U` tokens)** | `[B, U, 128]` | `[B, U, 384]` | `[B, U, 1280]` |
| **Cross-Attention Weight Map** | `[B, 4, U, 50]` | `[B, 6, U, 1500]` | `[B, 20, U, 1500]` |
| **LM Head Logits (`V`)** | `[B, U, 64]` | `[B, U, 51865]` | `[B, U, 51866]` *(adds Cantonese `yue` token)* |

---

## 4. Why Whisper Still Needs Engineering Around It

Despite zero-shot robustness, Whisper introduces **four concrete real-world traps**:
1. **Silence Hallucinations:** Because the GPT-style decoder always receives a full `30 s` window, ambient room tone triggers hallucinated YouTube outro phrases (`"Thank you for watching!"`). Always run **VAD gating** first (Chapters 3, 9, and 16).
2. **Non-Streaming Latency:** Bidirectional encoder self-attention waits for the end of the chunk before starting decoding. True sub-`200 ms` turn-taking belongs to streaming **Conformer + RNN-T** (Chapter 9).
3. **Byte-Level UTF-8 Indic Token Expansion:** GPT-2 byte-level BPE turns Devanagari and Telugu characters into **3 UTF-8 bytes per character**, inflating generation steps `3×–5×` relative to English (explored numerically in Chapters 7 & 8!).
4. **`30.0 s` Boundary Splitting:** Slicing recordings blindly every `30 s` truncates mid-word phonemes unless split along VAD silence valleys or merged with WhisperX (Chapter 16).

---

## 5. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase2_asr/whisper_runner.py`](../../src/speech_ai/phase2_asr/whisper_runner.py) (`sinusoidal_positional_encoding`, `MultiHeadAttention`, `SpeechEncoderLayer`, `SpeechDecoderLayer`, `TinyWhisperTransformer`, and lazy `transcribe_with_whisper`):

```bash
uv run python labs/part_02/chapter_05_whisper.py --demo
```

---

## 6. Guided Exercises (Concept → Arithmetic → Code)

1. **Inspect Soft Cross-Attention Weights:** Run `TinyWhisperTransformer.greedy_generate` in `chapter_05_whisper.py --demo` and verify each decoder step's cross-attention row across the `50` encoder frames sums strictly to `1.0`.
2. **Empirically Verify $\sqrt{d_k}$ Variance:** Draw `1,000` Gaussian vectors $q, k \sim \mathcal{N}(0, I_d)$ at `d = 64` and `d = 1024`. Compare standard deviation of $q \cdot k$ (`8.0` vs. `32.0`) vs. $(q \cdot k)/\sqrt{d}$ (`~1.0`).
3. **KV-Cache Speedup Analysis:** Why does cached autoregressive decoding reuse past $K_{\le u-1}, V_{\le u-1}$ tensors instead of calling `decode(tokens, enc_hidden)` recomputing $O(u^2)$ attention at step $u$? Estimate total FLOPs for `U = 200` tokens with vs. without KV caching!

---

## 7. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can Whisper naturally handle **speech translation** word reordering (translating spoken Hindi `मैंने खाना खाया` into English `"I ate food"`), whereas raw CTC cannot—while monolingual Hindi ASR works cleanly under CTC?  
   **A:** Monolingual ASR preserves spoken word order and satisfies monotonic alignment, whereas `hi -> en` speech translation requires reordering verb-final clauses relative to the spoken audio; Whisper's decoder cross-attention reads globally across encoder frames in arbitrary order.
2. **Q:** Why does `MultiHeadAttention` divide $Q K^\top$ by $\sqrt{d_k}$ before `softmax`?  
   **A:** Variance of a `d_k`-dimensional unit dot product scales as $d_k$; dividing by $\sqrt{d_k}$ stabilizes variance back to `1.0` so `softmax` does not saturate into near-zero gradients.
3. **Q:** What happens to decoder training if you omit the upper-triangular causal `attn_mask` inside `SpeechDecoderLayer`?  
   **A:** Token position $u$ peeks directly at ground-truth target token $u+1$ during parallel training, yielding fake `~100%` training accuracy while collapsing completely at inference!
4. **Q:** How many encoder frames per second leave Whisper's `2× Conv1d` stem on `10 ms` Mel frames?  
   **A:** Conv2 uses `stride=2`, turning `100` Mel frames/sec into `50` encoder frames/sec (`20 ms` step; `3,000 -> 1,500` over `30 s`).
5. **Q:** Why does Whisper fix input audio chunks to `30` seconds with sinusoidal positional encodings?  
   **A:** Uniform `(B, C, 3000)` shapes avoid complex dynamic padding overhead across batches and anchor deterministic `0.02 s` timestamp token predictions across `0..30.00 s`.
6. **Q:** Why does feeding 25 seconds of fan hiss into Whisper often emit phantom text like `"Thank you for watching!"`?  
   **A:** Autoregressive weak supervision trained the decoder on web captions where closing subtitles frequently appeared over ambient noise—and Whisper lacks an explicit acoustic blank barrier without VAD gating.
7. **Q:** Contrast Encoder Self-Attention vs. Decoder Cross-Attention tensor shapes for `tiny` (`U=20` text tokens, `H=6` heads).  
   **A:** Encoder Self-Attention builds `[B, 6, 1500, 1500]` audio-to-audio weights (`Q=K=V=audio`); Decoder Cross-Attention builds `[B, 6, 20, 1500]` text-to-audio weights (`Q=text, K=V=audio`).
8. **Q:** Why does `large-v3` increase `num_mel_bins` from `80` to `128` and `vocab_size` from `51,865` to `51,866`?  
   **A:** `128` Mel channels double spectral detail cleanly (`conv1` input channels `80 -> 128`), and adding Cantonese (`<|yue|>`) increments special language token count by 1.
9. **Q (Numerical):** Compute the 2-element context vector for row 1 (`weights[1] @ V`) if scaled scores for row 1 equal `[1.0, 1.0, 4.0]` with causal mask `[False, False, True]` and $V = [[2, 0], [0, 4], [9, 9]]$.  
   **A:** Masking column 2 leaves `[1.0, 1.0]` unmasked, giving exact equal softmax weights `[0.5, 0.5, 0.0]`; thus the context row is `0.5*[2, 0] + 0.5*[0, 4] = [1.0, 2.0]`.
10. **Q (Numerical):** Compute the size in **MB (`float16`, 2 bytes)** of one single Decoder Cross-Attention map `(B=1, H=20, U=100, T_enc=1500)` inside `whisper-large-v3`!  
    **A:** Total elements $= 1 \times 20 \times 100 \times 1500 = 3{,}000{,}000$; at `2 bytes` each (`float16`), that single layer's attention matrix uses $6{,}000{,}000\text{ bytes} \approx \mathbf{5.72\text{ MiB}}$ (`6.0 MB`).

---

## 8. Verified Primary Sources

- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) — Multi-head scaled dot-product attention & sinusoidal PE (`vaswani-2017`)
- [Listen, Attend and Spell (Chan et al., 2016)](https://arxiv.org/abs/1508.01211) — First end-to-end AED neural speech recognizer (`chan-las-2016`)
- [Robust Speech Recognition via Large-Scale Weak Supervision (Radford et al., 2022)](https://arxiv.org/abs/2212.04356) — Whisper architecture, weak supervision, & multitask prompting (`whisper-2022`)
- [Hugging Face Transformers Audio & ASR Docs](https://huggingface.co/docs/transformers/tasks/asr) — Production `WhisperForConditionalGeneration` API (`huggingface-transformers-docs`)
