# Chapter 7 — ASR Fine-Tuning Building Blocks: Tokenizers, CTC Beam Search, and LoRA

> **Chapter Goal:** Master the post-encoder building blocks that turn raw ASR probabilities into accurate transcripts: choosing character vs. BPE/SentencePiece vocabularies (with explicit Unicode `NFC` normalization), working by hand through a complete **3-frame `(p_blank, p_nonblank)` CTC prefix beam search trace**, computing **LoRA parameter & optimizer-state savings** explicitly, and safely injecting validated LoRA adapters ([`labs/part_02/chapter_07_finetune_decode.py`](../../labs/part_02/chapter_07_finetune_decode.py)). *Note: This module focuses on modular fine-tuning components; for full end-to-end Whisper LoRA and XLS-R CTC training loops, datasets, validation, and WER/CER evaluation, see [`recipes/01_whisper_lora_fleurs_indic.py`](../../recipes/01_whisper_lora_fleurs_indic.py) and [`recipes/02_xlsr_ctc_indic.py`](../../recipes/02_xlsr_ctc_indic.py).*  
> **Code Module:** [`src/speech_ai/phase2_asr/finetune.py`](../../src/speech_ai/phase2_asr/finetune.py)  
> **Interactive Notebook:** [`notebooks/02_asr_speech_to_text.ipynb`](../../notebooks/02_asr_speech_to_text.ipynb)

---

## Learning Objectives

By the end of Chapter 7, you will understand—conceptually, numerically, and in runnable PyTorch/NumPy:

1. Why **tokenization** determines acoustic frame alignment headroom (`T >= U`) and decoding cost—and why English-centric **byte-level BPE** triggers `"fertility bloat"` on Hindi and Telugu.
2. How **Byte Pair Encoding (BPE)** ([`BytePairEncoder`](../../src/speech_ai/phase2_asr/finetune.py)) and **SentencePiece** merge frequent subword chunks seamlessly from raw text.
3. How to compute **CTC Prefix Beam Search** (`p_blank` vs. `p_nonblank`) by hand over a concrete **3-frame emission table**, proving numerically how summing collapsed paths beats greedy argmax and cleanly supports double letters + **Shallow LM Fusion**.
4. Exact **LoRA** parameter and AdamW memory savings on a `1024 × 1024` attention projection (`rank = 8`), plus how freezing early CNN stems defeats catastrophic forgetting.

> **In Plain English (No Math Needed):**
> Once a speech model hears audio and guesses probabilities for each letter, three practical building blocks turn those raw guesses into great transcripts without breaking your GPU budget:
> - **Tokenizers:** How text gets chopped into pieces — single letters, common word chunks (subwords), or raw computer bytes.
> - **Beam Search + Language Model:** Instead of blindly grabbing the #1 guess on every slice (*Greedy*), **Beam Search** keeps the top several candidate spellings alive and checks which sounds like real words (*Prefix Beam*).
> - **LoRA:** Instead of rewriting all 240 million settings inside a big model, attach tiny "sticky-note" adapters (`<1%` extra size) to customize it cheaply.

---

## 1. Speech Tokenization: Characters vs. Subwords vs. UTF-8 Bytes

Every ASR vocabulary sits on a trade-off between **acoustic ease** and **linguistic power**:

| Unit Choice | Typical Vocab Size | Sequence Length `U` | Linguistic Context | Critical Indian-Script (`en` / `hi` / `te`) Impact |
|---|---|---|---|---|
| **Characters** (`CharacterTokenizer`) | `~30–150` per language | Long (`1 tok/char`) | None inside CTC alone | Compact & unambiguous per script; must normalize Unicode (`NFC`) cleanly |
| **Native BPE / SentencePiece** ([Sennrich et al., 2016](https://arxiv.org/abs/1508.07909); [Kudo & Richardson, 2018](https://arxiv.org/abs/1808.06226)) | `1,000–32,000` | Short (`~0.3 tok/char` on roots) | Encodes stems (`-ing`, `करना`) | Best balance when vocabulary learns native Devanagari/Telugu akṣara merges |
| **Byte-Level BPE** (GPT-2 / Whisper) | `~50,000` | Very long for Indic! | Zero `<unk>` tokens ever | **Fertility Trap:** English splits `~1.3` tok/word; unseen Hindi/Telugu decomposes to `3` UTF-8 bytes/char (`3×–5×` longer!) |

### 1.1 How Byte Pair Encoding (BPE) Learns Subwords Intuitively

Split every word in your training text into characters plus an end-of-word marker `</w>`. Count every adjacent pair (`('l', 'o')` appears 400 times, `('e', 'r')` 320 times), **merge the highest-frequency pair into `'lo'`, and iterate** until reaching target vocabulary size ([`BytePairEncoder`](../../src/speech_ai/phase2_asr/finetune.py)).

Frequent stems (`"the</w>"`, `"speech</w>"`) become single IDs, while rare words smoothly decompose into valid sub-pieces—completely eliminating `<unk>` crashes! **SentencePiece** adds lossless round-trip spacing by replacing literal spaces with meta-character `▁` (`"speech ai" -> ["▁speech", "▁ai"]`) directly on raw Unicode streams without brittle whitespace assumptions.

---

## 2. Why Greedy Argmax Fails CTC—and Exact Prefix Beam Search

Look closely at what [`ctc_greedy_decode`](../../src/speech_ai/phase2_asr/ctc.py) actually optimizes: at every frame $t$, take $\arg\max_c P(\pi_t = c \mid \mathbf{x})$, then collapse repeats! That finds the **single highest-scoring alignment path $\pi^*$**, NOT the **highest-probability output text $\mathbf{y}$** summed across all valid alignments!

### 2.1 Merging Paths via `(p_blank, p_nonblank)` Without Breaking Double Letters

How can Beam Search merge equivalent paths for prefix `l` while still knowing when repeating a token means `"app"` vs. `"ap"`? By storing **two distinct probability totals** for every prefix `l` inside [`ctc_prefix_beam_search`](../../src/speech_ai/phase2_asr/finetune.py):

1. **`p_blank[l]` (`p_b`):** Probability of all alignments decoding to `l` that **currently end on `<blank>`** (`"apØ"`).
2. **`p_nonblank[l]` (`p_nb`):** Probability of all alignments decoding to `l` that **currently end directly on `l[-1]`** (`"app"`).

Now watch what happens when frame $t$ outputs character $c$:
- If $c = l[-1]$ (repeating the final character!):
  - Extending from **`p_nb[l]`** stretches the same phoneme and **stays on `l`** (`p_nb_next[l] += p_nb[l] * p_t(c)`).
  - Extending from **`p_b[l]`** crosses a `<blank>` barrier and **creates a genuine doubled character `l + (c,)`** (`p_nb_next[l + (c,)] += p_b[l] * p_t(c)`).
- If $c \neq l[-1]$, total mass `p_tot = p_b[l] + p_nb[l]` advances cleanly onto `l + (c,)`!
- Meanwhile emitting **`<blank>`** leaves text `l` unchanged and routes `p_tot * p_t(Ø)` into `p_b_next[l]`!

<figure class="editorial-fig">
<svg viewBox="0 0 820 200" role="img" aria-labelledby="fig-ch7-beam-title fig-ch7-beam-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch7-beam-title">CTC Prefix Beam Search Blank vs Non-Blank Tracking</title>
  <desc id="fig-ch7-beam-desc">Illustrates how tracking p_blank and p_nonblank separately allows extending prefix ap into stretched ap or doubled app on the next frame, followed by optional shallow language-model rescoring.</desc>
  <defs>
    <marker id="bm-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="bm-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <path class="ef-edge" marker-end="url(#bm-arr)" d="M 200 72 L 260 72 Q 270 72 270 62 L 270 60 Q 270 50 280 50 L 320 50"/>
  <path class="ef-edge-accent" marker-end="url(#bm-arr-acc)" d="M 200 132 L 260 132 Q 270 132 270 142 L 270 144 Q 270 154 280 154 L 320 154"/>
  <line class="ef-edge-accent" marker-end="url(#bm-arr-acc)" x1="544" y1="154" x2="604" y2="154"/>
  <line class="ef-edge" marker-end="url(#bm-arr)" x1="544" y1="50" x2="604" y2="100"/>
  <rect class="ef-card" x="16" y="28" width="184" height="76" rx="8"/>
  <text class="ef-eyebrow" x="108" y="48" text-anchor="middle">ENDS IN CHAR</text>
  <text class="ef-title" x="108" y="68" text-anchor="middle">p_nonblank["ap"]</text>
  <text class="ef-body" x="108" y="88" text-anchor="middle">next 'p' stretches ➔ "ap"</text>
  <rect class="ef-card-accent" x="16" y="114" width="184" height="72" rx="8"/>
  <text class="ef-eyebrow-accent" x="108" y="134" text-anchor="middle">ENDS IN BLANK Ø</text>
  <text class="ef-title" x="108" y="154" text-anchor="middle">p_blank["ap"]</text>
  <text class="ef-body" x="108" y="172" text-anchor="middle">next 'p' crosses Ø ➔ "app"</text>
  <rect class="ef-card" x="324" y="18" width="220" height="68" rx="8"/>
  <text class="ef-eyebrow" x="434" y="38" text-anchor="middle">SAME PREFIX MERGE</text>
  <text class="ef-title" x="434" y="60" text-anchor="middle">Beam keeps top-K prefixes</text>
  <rect class="ef-card-accent" x="324" y="112" width="220" height="76" rx="8"/>
  <text class="ef-eyebrow-accent" x="434" y="134" text-anchor="middle">NEW EMISSION ONLY</text>
  <text class="ef-title" x="434" y="156" text-anchor="middle">Shallow LM + Word Bonus</text>
  <text class="ef-mono" x="434" y="174" text-anchor="middle">+ λ log P_LM(c | prefix)</text>
  <rect class="ef-card-link" x="608" y="48" width="196" height="128" rx="8"/>
  <text class="ef-eyebrow-link" x="706" y="74" text-anchor="middle">DECODED WINNER</text>
  <text class="ef-title" x="706" y="98" text-anchor="middle">Ranked Hypotheses</text>
  <text class="ef-body" x="706" y="122" text-anchor="middle">Fixes acoustic homophones</text>
  <text class="ef-mono" x="706" y="144" text-anchor="middle">"apple" beats "aple"</text>
</svg>
<figcaption><strong>Figure 7.1 — Exact CTC Prefix Beam Search:</strong> Splitting each prefix into <code>p_blank</code> and <code>p_nonblank</code> cleanly allows repeated characters like <em>"pp"</em> to advance while preventing frame-stretches from inflating text duplicates, applying shallow LM priors whenever new symbols appear.</figcaption>
</figure>

### 2.2 Worked Numerical Trace: 3 Frames Showing Beam Search Rescuing `"a"` Over Greedy `"o"`

Consider a blurry `3`-frame vowel emission over vocab `{Ø: 0, a: 1, o: 2}`:

| Frame $t$ | $p_t(\varnothing)$ | $p_t(a)$ | $p_t(o)$ | Greedy Pick |
|---|---|---|---|---|
| $t = 0$ | `0.24` | `0.36` | **`0.40`** | **`o`** |
| $t = 1$ | **`0.45`** | `0.40` | `0.15` | **`Ø`** |
| $t = 2$ | **`0.50`** | `0.40` | `0.10` | **`Ø`** |

- **Greedy argmax decodes `[o, Ø, Ø]` $\to$ `"o"`** (`path prob = 0.40 × 0.45 × 0.50 = 0.0900`).
- **Exact Prefix Beam Search (`ctc_prefix_beam_search`)** tracks `(p_b, p_nb)` step-by-step:
  1. **After $t = 0$ (starting from `"": (1.0, 0.0)`):**
     - `""`: `(p_b=0.2400, p_nb=0.0000)` $\implies P = 0.2400$.
     - `"a"`: `(p_b=0.0000, p_nb=0.3600)` $\implies P = 0.3600$.
     - `"o"`: `(p_b=0.0000, p_nb=0.4000)` $\implies P = 0.4000$ (`"o"` initially leads!).
  2. **After $t = 1$ (notice `"a"` collects `[a, Ø]`, `[a, a]`, AND `[Ø, a]`!):**
     - `"a"`: `p_b = 0.36 × 0.45 = 0.1620`, `p_nb = 0.36 × 0.40 + 0.24 × 0.40 = 0.2400` $\implies$ **$P(\text{"a"}) = \mathbf{0.4020}$**!
     - `"o"`: `p_b = 0.40 × 0.45 = 0.1800`, `p_nb = 0.40 × 0.15 + 0.24 × 0.15 = 0.0960` $\implies$ $P(\text{"o"}) = 0.2760$.
     - `"oa"`: `0.40 × 0.40 = 0.1600` (`p_nb`).
  3. **After $t = 2$ (`"a"` absorbs trailing blanks & repeated `a`, while `"aa"` branches strictly from `p_b["a"] = 0.1620`!):**
     - **`"a"`**: `p_b = 0.4020 × 0.50 = 0.2010`; `p_nb = 0.2400 × 0.40 + 0.1080 × 0.40 = 0.1392` $\implies$ **Winner $P(\text{"a"}) = \mathbf{0.3402}$** (`logP = -1.0782`)!
     - `"oa"`: `p_b = 0.0800`, `p_nb = 0.1744` $\implies P = 0.2544$.
     - **`"o"`**: `p_b = 0.1380`, `p_nb = 0.0204` $\implies P(\text{"o"}) = \mathbf{0.1584}$ (`rank #3`!).
     - `"aa"`: `p_nb = p_b["a"] × 0.40 = 0.1620 × 0.40 = 0.0648` (`[a, Ø, a]` cleanly stays distinct!).

### 2.3 Shallow Fusion: Fixing CTC Homophones Without Retraining

Whenever a *new* character extends a prefix in `ctc_prefix_beam_search`, add an external language-model transition log-probability weighted by $\lambda$ plus a word/character insertion bonus $\beta$:

$$\text{Score}(\mathbf{y}) = \log P_{\text{CTC}}(\mathbf{y} \mid \mathbf{x}) + \lambda \log P_{\text{LM}}(\mathbf{y}) + \beta |\mathbf{y}|$$

In noisy acoustic clinics or specialized technical audio (`"aspirin"` vs. `"as per in"`), shallow fusion (`BigramCharLM`, 4-gram KenLM, or small neural LM) recovers rare spellings smoothly (`15–30%` relative WER drops) without modifying acoustic weights!

<details class="quiz-answer">
<summary>Formal Detail — Exact Prefix Beam Extension Equations &amp; LM Shallow Fusion Placement</summary>
<div class="quiz-answer-body">

<p>Initialize beam $\mathcal{B}_0 = \{\varnothing_{\text{str}}\}$ with $p_b(\varnothing) = 1$, $p_{nb}(\varnothing) = 0$. At frame $t$, for every prefix $\ell \in \mathcal{B}_{t-1}$ (defining $p_{\text{tot}}(\ell) = p_b(\ell) + p_{nb}(\ell)$):</p>
<ol>
<li><strong>Extend with Blank ($\varnothing$):</strong> $p_b^{(t)}(\ell) \mathrel{+}= p_{\text{tot}}(\ell) \cdot p_t(\varnothing)$.</li>
<li><strong>Repeat Last Character ($c = \ell_{-1}$):</strong> Stay on $\ell$ via $p_{nb}^{(t)}(\ell) \mathrel{+}= p_{nb}(\ell) \cdot p_t(c)$, and branch to $\ell' = \ell + c$ strictly from blank mass via $p_{nb}^{(t)}(\ell') \mathrel{+}= p_b(\ell) \cdot p_t(c) \cdot P_{\text{LM}}(c \mid \ell)^{\lambda} e^{\beta}$.</li>
<li><strong>New Non-Repeating Character ($c \neq \ell_{-1}$):</strong> Extend $\ell' = \ell + c$ via $p_{nb}^{(t)}(\ell') \mathrel{+}= p_{\text{tot}}(\ell) \cdot p_t(c) \cdot P_{\text{LM}}(c \mid \ell)^{\lambda} e^{\beta}$.</li>
</ol>
<p>Crucially, LM scores apply <em>only</em> when appending a new token onto $\ell'$, never on blank self-loops or non-blank frame repetitions—preventing speaking rate from distorting linguistic perplexity!</p>

</div>
</details>

---

## 3. Fine-Tuning Large Speech Checkpoints Safely & LoRA Arithmetic

Fine-tuning a 300M–1.5B speech backbone on `5–20` hours risks overfitting or destroying base language skills. Three rules prevent **catastrophic forgetting**:
1. **Freeze Early CNN Feature Stems (`conv1..7`):** Low-level acoustic filters generalize universally and consume large activation memory if unfrozen.
2. **Differential Learning Rates + SpecAugment (`Ch. 3`):** Keep backbone LR `10×` smaller than the new CTC classification head while masking time/frequency bands strongly.
3. **LoRA (Low-Rank Adaptation, [Hu et al., 2021](https://arxiv.org/abs/2106.09685)):** Using column-vector notation $x \in \mathbb{R}^d$, freeze $W_0 \in \mathbb{R}^{d \times d}$ and train two narrow matrices $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times d}$ (`r << d`):

$$h = W_0 x + \frac{\alpha}{r}(B A x)$$

### 3.1 Concrete Parameter & AdamW Memory Arithmetic (`d = 1024, r = 8`)

Verify the exact savings implemented in [`LoRALinear`](../../src/speech_ai/phase2_asr/finetune.py) on one Transformer projection $W_0 \in \mathbb{R}^{1024 \times 1024}$:
- **Full Fine-Tuning (`W_0` trainable):**
  - Trainable parameters $= 1{,}024 \times 1{,}024 = \mathbf{1{,}048{,}576}$.
  - Standard mixed-precision AdamW holds `BF16 weight (2 B) + FP32 master copy (4 B) + FP32 grad (4 B) + Adam m (4 B) + Adam v (4 B) = 18 bytes/param` $\implies \mathbf{18.0\text{ MiB}}$ **for one single matrix**!
- **LoRA Fine-Tuning (`W_0` frozen in BF16, `B (1024×8)` and `A (8×1024)` at rank `r = 8`):**
  - Frozen base `W_0`: $1{,}048{,}576 \times 2\text{ B} = \mathbf{2.00\text{ MiB}}$ (zero grads, zero `m/v` states!).
  - Trainable LoRA `B (1024×8)` + `A (8×1024)`: $8{,}192 + 8{,}192 = \mathbf{16{,}384}$ parameters (**`1.5625%`** of base weight count — a **`64×`** parameter compression!).
  - Optimizer states for `16,384` parameters at `18 B/param` take just **`0.28 MiB`** — dropping total weight + optimizer memory for that layer from `18.0 MiB` down to **`2.28 MiB`** (**`~7.9×` smaller!**), and `B` initialized to `zeros` means $\Delta W = 0$ at step `0`!

---

## 4. Layer & Algorithm Contract Table (`phase2_asr/finetune.py`)

| Component | Operation / Signature | Input | Output | Invariant |
|---|---|---|---|---|
| **`CharacterTokenizer`** | `encode` / `decode` | `str` (`"hi"`) | `list[int]` | Normalizes `NFC` by default (`normalize_nfc=True`), strips outer spaces if `strip_whitespace=True`; operates on Unicode code points (`blank=0`, `unk=1`, space pipe at `2`) |
| **`BytePairEncoder`** | `train(corpus, vocab_size)` | `list[str]` | Ordered merge table + vocab | Eliminates OOV by decomposing back to characters |
| **`BigramCharLM`** | `transition_log_prob(pref, c)` | `tuple[int, ...]`, `int` | Scalar $\log P(c \mid \text{prev})$ | Laplace smoothed (`smoothing=0.25`) over chars |
| **`ctc_prefix_beam_search`** | `(T, V)` log-probs | `[T, V]` | Top-`K` `BeamHypothesis` | Separates `p_blank` and `p_nonblank` log-probs |
| **`LoRALinear` + `inject_lora`** | `base(x) + scale * ((x @ A) @ B)` | `[B, T, D]` | `[B, T, D]` | Validates `rank > 0` & target matches **before** freezing (raises `ValueError` on 0 matches); merges $\Delta W = \frac{\alpha}{r} B A$ post-training |

---

## 5. Common Fine-Tuning & Decoding Traps

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **Forgetting `<blank>` at ID 0** | Empty transcripts or dropped leading letters | HF/PyTorch toolkits differ in pad vs. blank IDs; keep `blank_id=0` unified across tokenizer, loss, and decoder |
| **Zero LM weight vs. Giant $\lambda > 1.5$** | Spelling typos (`"wrld"`) or fluent hallucinations ignoring audio | Sweep `lm_weight` (`0.2–0.6`) and positive `length_bonus` on held-out dev sets |
| **Forgetting $B = 0$ init on LoRA** | Initial validation WER jumps sharply at epoch 0 | Zero-init `lora_b` ensures exact identity equivalence with the pretrained checkpoint on step 0 |
| **Ignoring Indic UTF-8 byte lengths** | Decoder truncates long Indian sentences mid-word | Use script-native SentencePiece or expanded `max_target_positions` instead of English-only byte-BPE |

---

## 6. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase2_asr/finetune.py`](../../src/speech_ai/phase2_asr/finetune.py) and run the tokenizer, BPE, beam-search rescoring, and LoRA compression lab:

```bash
uv run python labs/part_02/chapter_07_finetune_decode.py --demo
```

---

## 7. Guided Exercises (Concept → Arithmetic → Code)

1. **Trace BPE Fertility Across Scripts:** Encode `"meet at noon"` vs. `"నేను వస్తున్నాను"` and `"मैंने बोला"` using UTF-8 bytes vs. `CharacterTokenizer`, quantifying exact token expansion factors.
2. **Break & Rescue Greedy CTC:** Verify Section 2.2's `3 × 3` matrix numerically inside `ctc_prefix_beam_search`, then attach `BigramCharLM` and sweep `lm_weight` from `0.0` to `2.0`.
3. **LoRA Compression Sweep:** Apply `inject_lora` on `TinyWhisperTransformer` across `rank` `[2, 4, 8, 16]` and plot `count_trainable_parameters["trainable_pct"]`.

---

## 8. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can a frame sequence whose greedy argmax picks `"o"` actually hold much higher summed probability for `"a"`?  
   **A:** Multiple distinct CTC paths (`[a, Ø, Ø]`, `[Ø, a, Ø]`, `[a, a, Ø]`) collapse onto `"a"`, so their combined sum regularly beats one sharp noisy peak on `"o"`.
2. **Q:** Why must `ctc_prefix_beam_search` maintain both `p_blank` and `p_nonblank` for every prefix?  
   **A:** Repeating the trailing character can extend `"ap"` to `"app"` only along alignments ending on `<blank>`, whereas paths ending in `p` stretch `"ap"` without adding a duplicate character.
3. **Q:** Explain how Byte Pair Encoding avoids out-of-vocabulary `<unk>` drops compared to fixed word lexicons.  
   **A:** BPE initializes with base symbols/characters and builds merges upward, so rare words seamlessly break into known shorter morphemes or characters.
4. **Q:** Why can English-centric byte-level BPE inflate Whisper token lengths on Hindi or Telugu ASR compared to native SentencePiece?  
   **A:** Each Devanagari or Telugu character encodes as 3 UTF-8 bytes; unless the tokenizer learned native multi-byte merges during pretraining, unseen Indic text splits into many partial byte/subword pieces—increasing token counts substantially (always measure actual token counts with the model's exact tokenizer rather than equating UTF-8 bytes 1-to-1 with tokens!).
5. **Q:** Why does CTC beam search with an external LM add a positive `length_bonus` $\beta |\mathbf{y}|$?  
   **A:** Every character adds a negative log-probability ($\log P_{\text{LM}} < 0$), biasing beam search toward dropping short function words unless offset by a per-token bonus.
6. **Q:** During small-data SSL fine-tuning, why keep the 7-layer CNN encoder frozen?  
   **A:** Its early acoustic filters transfer across speakers cleanly, and freezing them cuts activation RAM dramatically while guarding against overfitting small splits.
7. **Q:** Why is `lora_b` initialized strictly to `zeros` while `lora_a` is random Gaussian?  
   **A:** Setting $B = 0$ forces $\Delta W = B A = 0$ at step `0`, ensuring fine-tuning begins from the exact intact pretrained function without initial noise corruption.
8. **Q:** Why does LoRA add zero latency to production serving once fine-tuning finishes?  
   **A:** Linearity lets you pre-merge adapted column-vector weights ($W_{\text{merged}} = W_0 + (\alpha / r) B A$) directly into the original weight matrix before deployment.
9. **Q (Numerical):** Continuing Section 2.2's trace after `t = 1` (`"a": p_b=0.1620, p_nb=0.2400`), suppose frame `t = 2` instead gave `[p_2(Ø)=0.10, p_2(a)=0.80, p_2(o)=0.10]`. Compute `P_next("aa")` and `p_nb_next("a")` after `t = 2`!  
   **A:** `"aa"` receives `p_b["a"] * p_2(a) = 0.1620 × 0.80 =` **`0.1296`**, while `"a"` absorbs `p_nb["a"] * p_2(a)` plus `p_tot("") * p_2(a)`: `0.2400 × 0.80 + 0.1080 × 0.80 = 0.1920 + 0.0864 =` **`0.2784`**.
10. **Q (Numerical):** How many trainable parameters are added when injecting `LoRALinear(rank=16)` into BOTH `q_proj` and `v_proj` (`2` projections) across all `32` decoder layers of a model with `d_model = 1280`?  
    **A:** Each `1280 × 1280` matrix adds $2 \times 1280 \times 16 = 40{,}960$ trainable weights. Across $32 \times 2 = 64$ projections, total LoRA weights $= 64 \times 40{,}960 =$ **`2,621,440` parameters** (`~2.62M` out of ~105M projection weights, only `2.5%`!).

---

## 9. Verified Primary Sources

- [Neural Machine Translation of Rare Words with Subword Units (Sennrich et al., 2016)](https://arxiv.org/abs/1508.07909) — Subword BPE formulation (`sennrich-bpe-2016`)
- [SentencePiece (Kudo & Richardson, 2018)](https://arxiv.org/abs/1808.06226) — Language-independent lossless tokenization (`kudo-sentencepiece-2018`)
- [Connectionist Temporal Classification (Graves et al., 2006)](https://doi.org/10.1145/1143844.1143891) — Original CTC formulation (`graves-ctc-2006`)
- [Towards End-to-End Speech Recognition with Recurrent Neural Networks (Graves & Jaitly, 2014)](https://proceedings.mlr.press/v32/graves14.html) & [Deep Speech (Hannun et al., 2014)](https://arxiv.org/abs/1412.5567) — Exact CTC prefix beam search + shallow LM fusion (`graves-jaitly-2014`, `hannun-deepspeech-2014`)
- [LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)](https://arxiv.org/abs/2106.09685) — Low-rank fine-tuning of attention projections (`hu-lora-2021`)
- [Hugging Face Transformers Audio & ASR Docs](https://huggingface.co/docs/transformers/tasks/asr) — Fine-tuning workflows for Wav2Vec 2.0 & Whisper (`huggingface-transformers-docs`)
