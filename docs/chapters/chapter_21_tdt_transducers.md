# Chapter 21 — Token-and-Duration Transducers (TDT): Frame-Skipping Streaming ASR

> **Chapter Goal:** Go beyond standard RNN-Transducers (`Ch. 9`) by decoupling **what token to emit** from **how many encoder frames to skip**—implementing Xu et al. (2023)'s factored `TDTJointNetwork`, proving exact **blank zero-duration exclusion (`d >= 1` for `<blank>`, `d >= 0` for tokens)**, verifying **exact mathematical parity with RNN-T when `D_max = 0`**, and hand-tracing a complete `3 × 3` frame-skipping TDT lattice (`labs/part_06/chapter_21_tdt.py`).  
> **Code Module:** [`src/speech_ai/phase6_frontier/tdt.py`](../../src/speech_ai/phase6_frontier/tdt.py)  
> **Architecture Diagram:** [`diagrams/09-tdt.html`](../../diagrams/09-tdt.html)  
> **Interactive Notebook:** [`notebooks/06_frontier_speech_llms.ipynb`](../../notebooks/06_frontier_speech_llms.ipynb)

---

## Learning Objectives

By the end of Chapter 21, you can derive, implement, and benchmark modern fast transducers:

1. Why vanilla **RNN-T** ([Graves, 2012](https://arxiv.org/abs/1211.3711)) wastes `75–90%` of greedy joint-network evaluations predicting frame-by-frame `<blank>` transitions during steady vowels and silences.
2. How **Token-and-Duration Transducers (TDT)** ([Xu et al., 2023](https://arxiv.org/abs/2304.06795)) factorize joint predictions into conditionally independent token and duration heads $P(v, d \mid t, u) = P_T(v \mid t, u)\, P_D(d \mid t, u)$.
3. Why the 2D TDT lattice MUST allow **`d >= 0`** on non-blank emissions while forbidding **`d = 0` on `<blank>` transitions**, and how setting `D_max = 0` collapses TDT mathematically bit-for-bit onto `rnnt_loss_from_scratch`.
4. How `tdt_greedy_decode` achieves `1.5×–2.8×` inference speedup and exact `-sigma` logit under-normalization tuning.

> **In Plain English (No Math Needed):**
> Imagine reading along with a live helper who taps your shoulder **every 40 milliseconds** to ask, "Did the speaker say a new letter yet?" — even during a long "aaaah" or a quiet pause. That's classic RNN-T: accurate, but it wastes most of its effort saying "nope, still waiting." **TDT (Token-and-Duration Transducer)** upgrades the helper to answer **two quick questions at once**: *(1) What sound did you hear?* and *(2) How far ahead can we jump?*
> - **The big win:** Skip straight over steady vowels and silences in big strides instead of creeping forward one tiny frame at a time — cutting joint-network work dramatically.
> - **The one rule to remember:** Silence/blank **must** advance at least 1 step (otherwise you'd stand still forever). Real letters are allowed to advance 0 steps so rapid bursts can emit multiple tokens on the exact same moment.
> - **Read your way:** Look at Figure 21.1 and the Visual Atlas diagram first, then run `--demo`. Toggle **Full Math** in the top bar anytime you want to step through Section 2's DP calculation table!

---

## 1. The RNN-T Blank Bottleneck & Why Joint Duration Prediction Works

Examine a `4`-second utterance sampled at `100 Hz` after a `4×` Conformer subsampling encoder (`T = 100` frames at `40 ms` each) speaking just `U = 12` subword tokens:
- Standard **RNN-T (`Ch. 9`)** advances time strictly by **`+1` frame per `<blank>`**. Even if a steady `/aː/` vowel spans `400 ms` (`10` frames) or silence spans `600 ms`, the decoder must evaluate `RNNTJointNetwork` **100 times** for blanks plus `12` times for tokens (**`112` forward joint passes**!).
- **Observation:** Speech units hold natural multi-frame durations. Once the acoustic encoder at frame $t$ recognizes vowel `"a"` lasting three `40 ms` steps (`120 ms`), why evaluate `RNNTJointNetwork` again at $t+1$ and $t+2$ just to emit redundant blanks?

**TDT ([diagrams/09-tdt.html](../../diagrams/09-tdt.html))** solves this cleanly inside `TDTJointNetwork`:
Instead of projecting latent joint state $z_{t,u} = \tanh(W_e f_t + W_p g_u)$ through a single linear head, split two parallel linear projections:

$$
\begin{aligned}
P(v, d \mid t, u) &= P_T(v \mid t, u) \cdot P_D(d \mid t, u), \\
P_T &= \operatorname{softmax}(W_T z_{t,u}), \\
P_D &= \operatorname{softmax}(W_D z_{t,u})
\end{aligned}
$$

Notice the key engineering win: conditional factorization avoids an explosive $|\mathcal{V}| \times (D_{\max}+1)$ joint softmax! For a `4,096`-token vocabulary with $D_{\max} = 4$ (`5` durations `{0, 1, 2, 3, 4}`), naive joint prediction needs `20,480` logits per $(t, u)$ cell; TDT uses only **`4,096 + 5 = 4,101` logits**!

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch21-tdt-title fig-ch21-tdt-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch21-tdt-title">Factored TDT Joint Network and Frame-Skipping Lattice Transitions</title>
  <desc id="fig-ch21-tdt-desc">Diagram showing Conformer encoder and LSTM predictor fused in TDTJointNetwork into separate Token and Duration heads executing blank jumps (d &gt;= 1) and token skips (d &gt;= 0).</desc>
  <defs>
    <marker id="tdt-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="tdt-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#tdt-arr)" x1="184" y1="56" x2="232" y2="84"/>
  <line class="ef-edge" marker-end="url(#tdt-arr)" x1="184" y1="142" x2="232" y2="112"/>
  <line class="ef-edge" marker-end="url(#tdt-arr)" x1="396" y1="84" x2="444" y2="56"/>
  <line class="ef-edge-accent" marker-end="url(#tdt-arr-acc)" x1="396" y1="114" x2="444" y2="142"/>
  <line class="ef-edge" marker-end="url(#tdt-arr)" x1="600" y1="54" x2="640" y2="54"/>
  <line class="ef-edge-accent" marker-end="url(#tdt-arr-acc)" x1="600" y1="144" x2="640" y2="144"/>
  <rect class="ef-card" x="16" y="20" width="168" height="64" rx="8"/>
  <text class="ef-eyebrow" x="100" y="40" text-anchor="middle">ENCODER</text>
  <text class="ef-title" x="100" y="60" text-anchor="middle">Conformer f_t</text>
  <rect class="ef-card-link" x="16" y="114" width="168" height="64" rx="8"/>
  <text class="ef-eyebrow-link" x="100" y="134" text-anchor="middle">PREDICTOR</text>
  <text class="ef-title" x="100" y="154" text-anchor="middle">LSTM State g_u</text>
  <rect class="ef-card-accent" x="232" y="60" width="164" height="78" rx="8"/>
  <text class="ef-eyebrow-accent" x="314" y="82" text-anchor="middle">TDT JOINT</text>
  <text class="ef-title" x="314" y="104" text-anchor="middle">tanh(f_t + g_u)</text>
  <text class="ef-mono" x="314" y="122" text-anchor="middle">P_T(v) * P_D(d)</text>
  <rect class="ef-card" x="444" y="20" width="156" height="64" rx="8"/>
  <text class="ef-eyebrow" x="522" y="40" text-anchor="middle">TOKEN HEAD</text>
  <text class="ef-title" x="522" y="60" text-anchor="middle">V Logits (-sigma)</text>
  <rect class="ef-card-accent" x="444" y="114" width="156" height="64" rx="8"/>
  <text class="ef-eyebrow-accent" x="522" y="134" text-anchor="middle">DURATION HEAD</text>
  <text class="ef-title" x="522" y="154" text-anchor="middle">d in {0..D_max}</text>
  <rect class="ef-card" x="640" y="20" width="164" height="64" rx="8"/>
  <text class="ef-eyebrow" x="722" y="40" text-anchor="middle">BLANK RULE</text>
  <text class="ef-title" x="722" y="60" text-anchor="middle">Skip d &gt;= 1 Frame</text>
  <rect class="ef-card-link" x="640" y="114" width="164" height="64" rx="8"/>
  <text class="ef-eyebrow-link" x="722" y="134" text-anchor="middle">TOKEN RULE</text>
  <text class="ef-title" x="722" y="154" text-anchor="middle">t += d, u += 1</text>
</svg>
<figcaption><strong>Figure 21.1 — Token-and-Duration Transducer Factorization:</strong> Splitting token identity and duration skips avoids Cartesian logit blowup while enforcing acyclic <code>d &gt;= 1</code> time progress on blank transitions.</figcaption>
</figure>

### 1.1 Transition Grammar & Why Blanks Must Never Take `d = 0`

Let $\mathcal{D} = \{0, 1, \dots, D_{\max}\}$. At lattice state $(t, u)$ ($0 \le t < T$, $0 \le u \le U$):

| Emission Type | Allowed Durations | Destination State | Why This Constraint Exists |
|---|---|---|---|
| **Non-blank token $y_u$** ($u < U$) | **$d \in \{0, 1, \dots, D_{\max}\}$** | $(t + d,\; u + 1)$ (or terminal if $t + d \ge T, u + 1 = U$) | $d = 0$ enables emitting rapid consonant clusters or multi-subword bursts on a single `40 ms` frame; $d \ge 1$ skips over the phoneme's acoustic span! |
| **Blank symbol $\varnothing$** | **$d \in \{1, \dots, D_{\max}\}$** (`d = 0` forbidden!) | $(t + d,\; u)$ (or terminal if $t + d \ge T, u = U$) | Allowing $(\varnothing, d=0)$ would form a self-loop $(t, u) \to (t, u)$ consuming neither audio time nor output tokens, breaking DAG causality! |
| **RNN-T Degeneracy ($D_{\max} = 0$)** | Token: $d = 0$; Blank: $d = 1$ | $(t, u+1)$ for token; $(t+1, u)$ for blank | Reduces `tdt_loss_from_scratch` numerically to `rnnt_loss_from_scratch` (differing by `< 1e-6`). |

<details class="quiz-answer">
<summary>Mathematical Note — Logit Under-Normalization \(\sigma\) & DAG Probability Conservation</summary>
<div class="quiz-answer-body">
<p>In log space with under-normalization constant \(\sigma \ge 0\) (<a href="https://arxiv.org/abs/2304.06795">Xu et al., 2023</a>):</p>
\[\begin{aligned}
\log P'_T(v \mid t, u) &= \operatorname{log\_softmax}\!\bigl(h_T(t,u)\bigr)_v - \sigma, \\
\log P_D(d \mid t, u) &= \operatorname{log\_softmax}\!\bigl(h_D(t,u)\bigr)_d
\end{aligned}\]
<p>Setting small \(\sigma \in [0.02, 0.05]\) subtracts \(\sigma\) from <em>every</em> step along a path of length \(L\), giving a total log-penalty of \(-L\sigma\). Longer step-by-step blank chains suffer larger cumulative penalties than single multi-frame jumps (\(d \ge 2\)), biasing gradient descent toward aggressive frame skipping without corrupting token calibration!</p>
<p>Furthermore, because excluding \((\varnothing, d=0)\) and terminating overshoot edges cleanly at \(t + d \ge T\) leaves total outgoing probability from every active cell \((t, u)\) strictly \(\le 1 - P_T(\varnothing \mid t, u) P_D(0 \mid t, u) \le 1\), total probability across all valid terminating alignments is guaranteed \(\le 1\) (\(\mathcal{L}_{\text{TDT}} \ge 0\)) with no cyclic edges.</p>
</div>
</details>

---

## 2. Worked Numerical Hand-Trace: `3 × 3` Frame-Skipping TDT DP Lattice

Let us hand-compute [`tdt_loss_from_scratch`](../../src/speech_ai/phase6_frontier/tdt.py) on a tiny $T = 3$ frame (`t = 0, 1, 2`), $U = 2$ target `['a', 'b']` (`tgt = [1, 2]`, `blank_id = 0`), $D_{\max} = 2$ ($\mathcal{D} = \{0, 1, 2\}$), $\sigma = 0.0$ lattice:

- **Acoustic Cue at `t = 0, u = 0`:** Model strongly hears `'a'` lasting **`2` frames**: $P_T = [0.1_{\varnothing}, 0.8_a, 0.1_b]$, $P_D = [0.1_0, 0.2_1, 0.7_2]$.
  Notice its token+duration transition weight for `('a', d=2)` is $0.8 \times 0.7 = \mathbf{0.5600}$ ($\log = -0.5798$), jumping directly across `t = 1` straight into `(2, 1)`!
- **At `(0, 1)`:** $P_T = [0.5, 0.1, 0.4]$, $P_D = [0.2, 0.5, 0.3]$.
- **At `(2, 1)`:** After skipping `t = 1`, model strongly hears final token `'b'` lasting **`1` frame** (`t = 2 -> 3 = T`): $P_T = [0.1_{\varnothing}, 0.1_a, 0.8_b]$, $P_D = [0.2_0, 0.6_1, 0.2_2]$. Transition weight for `('b', d=1)` exiting audio cleanly is $0.8 \times 0.6 = \mathbf{0.4800}$ ($\log = -0.7340$).
- **All other `(t, u)` background cells:** $P_T = [0.5_{\varnothing}, 0.25_a, 0.25_b]$, $P_D = [0.2_0, 0.5_1, 0.3_2]$.

Trace active probabilities $\exp(\alpha(t, u))$ in row-major DAG order (`t = 0, 1, 2`; `u = 0, 1, 2`):

| Cell `(t, u)` | All Valid Incoming Paths (Non-blank `d >= 0`, Blank `d >= 1`) | Exact $\exp(\alpha)$ | Log $\alpha(t, u)$ |
|---|---|---|---|
| **`(0, 0)`** | Start state | `1.0000` | `0.0000` |
| **`(0, 1)`** | From `(0,0)` via `('a', d=0)`: $1.0 \times (0.8 \times 0.1)$ | `0.0800` | `-2.5257` |
| **`(0, 2)`** | From `(0,1)` via `('b', d=0)`: $0.08 \times (0.4 \times 0.2)$ | `0.0064` | `-5.0515` |
| **`(1, 0)`** | From `(0,0)` via `(Ø, d=1)`: $1.0 \times (0.1 \times 0.2)$ (`d=0` blank forbidden!) | `0.0200` | `-3.9120` |
| **`(1, 1)`** | `(0,0)` via `('a', d=1)` (`0.1600`) + `(0,1)` via `(Ø, d=1)` (`0.0200`) + `(1,0)` via `('a', d=0)` (`0.0010`) | `0.1810` | `-1.7093` |
| **`(1, 2)`** | `(0,1)` via `('b', d=1)` (`0.0160`) + `(0,2)` via `(Ø, d=1)` (`0.0016`) + `(1,1)` via `('b', d=0)` (`0.0090`) | `0.0266` | `-3.6250` |
| **`(2, 0)`** | `(0,0)` via `(Ø, d=2)` (`0.0700`) + `(1,0)` via `(Ø, d=1)` (`0.0050`) | `0.0750` | `-2.5903` |
| **`(2, 1)`** | `(0,0)` via `('a', d=2)` (**`0.5600`**!) + `(1,1)` blank `d=1` (`0.0452`) + `(0,1)` blank `d=2` (`0.0120`) + others (`0.0062`) | **`0.6235`** | `-0.4724` |
| **`(2, 2)`** | `(2,1)` via `('b', d=0)` (`0.0998`) + `(1,1)` via `('b', d=1)` (`0.0226`) + `(0,1)` via `('b', d=2)` (`0.0096`) + `(1,2)` (`0.0067`) + `(0,2)` (`0.0010`) | `0.1396` | `-1.9689` |

**Terminal Accumulation at `(T=3, U=2)`:** Summing every valid exit where $t + d \ge 3$ reaches `u = 2`:
- Direct frame-skip exit `(2, 1) --('b', d=1)--> (3, 2)`: $0.6235 \times 0.4800 = \mathbf{0.2993}$ (`log = -1.2064`)
- Multi-frame exit `(2, 1) --('b', d=2)--> (>=3, 2)`: $0.6235 \times (0.8 \times 0.2) = \mathbf{0.0998}$
- Terminal blanks from `(2, 2)`: $(d=1 \to 0.0349)$ $+ (d=2 \to 0.0209)$ $= \mathbf{0.0558}$
- Early `d=2` exits from `t = 1`: `(1,1)` token `'b'` `d=2` (`0.0136`) + `(1,2)` blank `d=2` (`0.0040`) = `0.0176`
- **Total alignment probability:** $P(y \mid x)$ $= 0.2993 + 0.0998$ $+ 0.0558 + 0.0176$ $= \mathbf{0.4725}$ $\implies \mathcal{L}_{\text{TDT}}$ $= -\ln(0.4725)$ $= \mathbf{0.7498}$!

<details class="quiz-answer">
<summary>Greedy Inference Speedup Check on That Exact Example</summary>
<div class="quiz-answer-body">
<p>Follow <code>tdt_greedy_decode</code> across the very same <code>3</code> frames:</p>
<ol>
<li>At <code>t = 0</code>: predicts <code>('a', d=2)</code>. Emits <code>'a'</code>, advances time straight to <code>t = 0 + 2 = 2</code> (skipping <code>t = 1</code> cleanly!).</li>
<li>At <code>t = 2</code>: predicts <code>('b', d=1)</code>. Emits <code>'b'</code>, advances <code>t = 2 + 1 = 3 &gt;= T</code> &rarr; <strong>Done!</strong></li>
</ol>
<p>Joint network calls: <strong>2 steps</strong> instead of RNN-T's <code>T + U = 3 + 2 = 5</code> calls (a <strong>2.50&times; speedup</strong>)!</p>
</div>
</details>

---

## 3. Tensor Shape Contract (`src/speech_ai/phase6_frontier/tdt.py`)

| Stage / Module | Input Shape | Output Shape | Key Mechanism |
|---|---|---|---|
| **Encoder & Predictor** | `enc [B, T, D_e]`, `tgt [B, U]` | `enc_out [B, T, D_e]`, `pred_out [B, U+1, D_p]` | Causal Conformer encoder + SOS-prepended `RNNTPredictor` (`Ch. 9`) |
| **`TDTJointNetwork`** | `enc_out`, `pred_out` | `token_logits [B, T, U+1, V]`, `dur_logits [B, T, U+1, D_max+1]` | Additive $\tanh$ fusion $\to$ parallel token + duration heads |
| **`tdt_loss_from_scratch`** | Both logit tensors + lengths | Scalar NLL (`()` or `[B]`) | Log-space DAG DP disallowing `(blank, d=0)` |
| **`tdt_greedy_decode`** | `enc_out [1, T, D_e]` | `TDTDecodeResult` | Selects blank duration strictly over `{1..D_max}` when `D_max > 0` (`1` when `D_max == 0`); `t += d, u += 1` on token |

---

## 4. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase6_frontier/tdt.py`](../../src/speech_ai/phase6_frontier/tdt.py) and run the TDT lab comparing `D_max=0` RNN-T parity, `3×3` numerical verification, and frame-skipping decoding speedups:

```bash
uv run python labs/part_06/chapter_21_tdt.py --demo
```

---

## 5. Guided Exercises

1. **Verifying Exact RNN-T Parity (`D_max = 0`):** Instantiate `TDTJointNetwork(..., d_max=0)` on random sequences, copy `token_logits` into `rnnt_loss_from_scratch`, and confirm `|L_TDT - L_RNNT| < 1e-6` and matching backward gradients.
2. **Under-Normalization $\sigma$ Ablation:** Train a tiny Conformer + `TDTJointNetwork(d_max=4)` toy aligner for `30` steps with $\sigma = 0.0$ vs. $\sigma = 0.05$ and inspect how mean predicted duration $\mathbb{E}[d]$ increases during silent spans.
3. **Worst-Case `d = 0` Guard Test:** Feed degenerate logits forcing `argmax(tok) != blank` and `argmax(dur) == 0` at every frame; confirm `max_symbols_per_step` forces `t += 1` progress without hanging in an infinite loop.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can RNN-T spend over `80%` of decoding compute running its Joint Network on `<blank>` transitions?  
   **A:** Every encoder frame (`20–40 ms`) advances `t` only by `1` per `<blank>`, so across long vowels, pauses, and silence frames the Joint Network executes once per frame solely to advance `t` without changing text state `g_u`.
2. **Q:** Why does TDT use two separate output heads ($W_T$ and $W_D$) instead of a joint Cartesian vocabulary of size $|\mathcal{V}| \times (D_{\max}+1)$?  
   **A:** Assuming conditional independence $P(v, d \mid t, u) = P_T(v \mid t, u) P_D(d \mid t, u)$ reduces output logit count and memory from $|\mathcal{V}| (D_{\max}+1)$ down to $|\mathcal{V}| + (D_{\max}+1)$ while keeping joint backpropagation exact.
3. **Q:** Why MUST `<blank>` transitions disallow duration `d = 0` in TDT training and decoding?  
   **A:** Transition `(t, u) --(blank, d=0)--> (t, u)` advances neither audio time `t` nor text index `u`, creating an infinite self-loop cycle that breaks the acyclic DP ordering and stalls greedy inference forever.
4. **Q:** Why MUST non-blank token emissions KEEP `d = 0` allowed?  
   **A:** Subwords or rapid speech bursts can align more than one token to the same `40–80 ms` encoder step (`U > T` bursts); `d = 0` lets `TDTJointNetwork` emit multiple tokens within one frame before skipping forward.
5. **Q:** What happens mathematically to `tdt_loss_from_scratch` when `d_max = 0` and `sigma = 0.0`?  
   **A:** Non-blank emissions only have `d = 0` (`(t, u) -> (t, u+1)`), and blanks take `d = 1` (`(t, u) -> (t+1, u)` with `log P_D(0) = 0`), reducing the lattice recurrence and gradients identically to classic RNN-T.
6. **Q:** What is the purpose of logit under-normalization $\sigma$ in TDT training?  
   **A:** Subtracting $\sigma > 0$ from every step's log-probability penalizes paths proportional to total step count $L$, nudging the model to prefer multi-frame jumps (`d >= 2`) over slow frame-by-frame blank stepping.
7. **Q:** Why does `tdt_greedy_decode` immediately `break` out of its inner token loop when an emitted non-blank has `d >= 1`, even below `max_symbols_per_step`?  
   **A:** A duration $d \ge 1$ physically moves the active acoustic encoder position from $t$ to $t + d$, so further tokens at the old vector $f_t$ would be stale and mis-timed.
8. **Q:** Compared to CTC (`Ch. 4`), what extra structural capability does TDT retain from RNN-T (`Ch. 9`)?  
   **A:** TDT keeps the autoregressive Prediction Network (`g_u`) conditioned on emitted non-blank token history `y_<u`, preserving language-model conditioning on top of frame-skipping speedups.
9. **Q:** *(Calculation — Multi-Step Joint Call Speedup)* Suppose a `3.0 s` speech utterance produces `T = 75` Conformer frames (`40 ms` stride) and `U = 15` target tokens. Under standard RNN-T vs. TDT emitting every token with average duration `d = 3` and skipping silent pauses in `d = 4` chunks (say `5` blank jumps totaling `20` frames plus `15` tokens covering `55` frames), compute exact joint-network evaluations and speedup ratio.  
   **A:** RNN-T requires $75 + 15 = \mathbf{90}$ joint evaluations (`1` per frame advance + `1` per emitted token). TDT evaluates the Joint Network only $15 + 5 = \mathbf{20}$ times, yielding a $\frac{90}{20} = \mathbf{4.5\times}$ reduction in joint-network calls!
10. **Q:** *(Calculation — Factored vs. Cartesian Joint Output Parameter Count)* Compute output projection parameters (weights + bias, with `joint_dim = 640`, $|\mathcal{V}| = 8{,}192$, $D_{\max} = 4$) for factored `TDTJointNetwork` vs. a naive Cartesian `|V| × (D_max + 1)` head.  
    **A:** Factored TDT has $(640 + 1)$ $\times (8{,}192 + 5)$ $= 641 \times 8{,}197$ $= \mathbf{5{,}254{,}277}$ output parameters (`~21.0 MB` FP32). Naive Cartesian outputs $(640 + 1)$ $\times (8{,}192 \times 5)$ $= 641 \times 40{,}960$ $= \mathbf{26{,}255{,}360}$ parameters (`~105.0 MB`)—saving **`4.997×`** memory and final linear FLOPs per `[B, T, U+1]` lattice evaluation!

---

## 7. Verified Primary Sources

- [Xu et al. (2023) — Efficient Sequence Transduction by Jointly Predicting Tokens and Durations (TDT)](https://arxiv.org/abs/2304.06795) (`xu-tdt-2023`)
- [Graves (2012) — Sequence Transduction with Recurrent Neural Networks (RNN-T)](https://arxiv.org/abs/1211.3711) (`graves-rnnt-2012`)
- [Gulati et al. (2020) — Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100) (`conformer-2020`)
