# Chapter 7 — ASR Fine-Tuning Building Blocks: Tokenizers, CTC Beam Search, and LoRA

> **Chapter Goal:** Turn raw frame probabilities from Chapters 4–6 into accurate real-world transcripts *without* blowing up your GPU budget: choose the right **tokenizer** (characters vs. subwords vs. UTF-8 bytes), rescue spelling mistakes with **CTC Prefix Beam Search + Shallow LM Fusion**, and customize giant speech models cheaply using **LoRA** adapters ([`labs/part_02/chapter_07_finetune_decode.py`](../../labs/part_02/chapter_07_finetune_decode.py)). *Note: This module teaches the core modular building blocks; for full end-to-end Whisper LoRA and XLS-R CTC training loops, see [`recipes/01_whisper_lora_fleurs_indic.py`](../../recipes/01_whisper_lora_fleurs_indic.py) and [`recipes/02_xlsr_ctc_indic.py`](../../recipes/02_xlsr_ctc_indic.py).*  
> **Code Module:** [`src/speech_ai/phase2_asr/finetune.py`](../../src/speech_ai/phase2_asr/finetune.py) · **Notebook:** [`notebooks/02_asr_speech_to_text.ipynb`](../../notebooks/02_asr_speech_to_text.ipynb)

---

## Learning Objectives

By the end of Chapter 7, you will be able to:

1. **Beginner:** Explain in plain English how a speech model chops text into tokens, why keeping a small shortlist of candidate spellings (**Beam Search**) beats grabbing the #1 guess on every slice (**Greedy**), and how **LoRA** adapts a huge model with tiny extra weights.
2. **Intermediate:** Run the **3-frame `(p_blank, p_nonblank)` CTC prefix beam search** trace by hand, explain how `CharacterTokenizer` enforces `NFC` normalization, verify `LoRALinear` parameter/memory savings (`18.00 MiB → 2.28 MiB`), and spot common decoding & fine-tuning bugs.
3. **Advanced:** Derive the exact prefix-beam extension rules with shallow LM fusion placement, compute AdamW optimizer-state memory across layers, and analyze why Indic byte-level BPE triggers sequence-length bloat.

---

> **A Real-World Moment:**
> Suppose a hospital voice assistant hears a doctor dictate: *"Prescribe **aspirin** twice daily."* On noisy clinic audio, the acoustic model is slightly unsure on a couple of blurry milliseconds—frame by frame, its single highest guess reads `"as per in"`. Worse, when your team tries to fine-tune the 300-million-parameter speech model on just 10 hours of medical recordings, your laptop or single GPU immediately runs out of memory!

> **Why This Problem Matters:**
> Chapters 4–6 built strong acoustic encoders (**CTC**, **Whisper**, **Wav2Vec 2.0 / HuBERT / XLS-R**). Yet a great encoder alone does *not* make a great product: **how you chop text into tokens**, **how you search candidate transcripts**, and **how you adapt a pretrained model on limited hardware** decide whether real-world transcription succeeds or fails.

> **In Plain English (No Math Needed):**
> Think of this chapter as the **three practical finishing tools** bolted onto any ASR model:
> - **<abbr class="term-tip" tabindex="0" data-term="Tokenizer" data-def="Turns written text into integer IDs—as single characters, common word chunks (subwords), or raw UTF-8 bytes—so a neural network can predict text.">Tokenizer</abbr> (Chopping text into building blocks):** Single letters are tiny and simple, common word chunks (`"speech"`, `"-ing"`) add spelling context, and raw computer bytes never hit `<unknown>` errors—though English-biased byte vocabularies make Hindi and Telugu sentences much longer!
> - **<abbr class="term-tip" tabindex="0" data-term="Prefix Beam Search" data-def="Keeps the top K candidate text spellings alive frame by frame, merging equivalent CTC paths and optionally consulting a language model to pick real words.">Prefix Beam Search</abbr> (Keeping a shortlist):** Instead of blindly committing to the single loudest letter on every frame (*Greedy*), keep the top few candidate spellings alive and combine them with a spelling/grammar helper (**Language Model**).
> - **<abbr class="term-tip" tabindex="0" data-term="LoRA" data-def="Low-Rank Adaptation — freezes the giant pretrained weight matrix and trains two tiny skinny matrices alongside it, often cutting trainable parameters and optimizer memory dramatically.">LoRA</abbr> (Tiny sticky-note adapters):** Instead of rewriting every single setting inside a huge pretrained model, freeze the original weights and attach tiny low-rank updates (`<2%` of layer size!) that train on modest GPUs.

> **Everyday Analogy:**
> Imagine editing a **1,000-page printed encyclopedia** for a local hospital.
> - **Full fine-tuning** reprints the entire 1,000-page book just to tweak medical terms.
> - **LoRA** keeps the original book sealed on the shelf and slides in a **thin pack of sticky-note corrections**—tiny to store, fast to write, and easy to swap back out!
> - And **Beam Search** is like a careful typist who remembers the **top 5 plausible spellings** of a muffled word until the rest of the sentence makes `"aspirin"` clearly beat `"as per in"`.

### How This Chapter Fits the ASR Pipeline

```text
Audio Waveform
  └─► Encoder (Ch. 4 CTC / Ch. 6 SSL / Ch. 5 Whisper)
        └─► Probability Grid [T frames × V tokens]
              └─► [CH. 7] Tokenizer + Prefix Beam Search (+ optional LM) ─► Transcript
        ▲
        └─ [CH. 7] LoRA Adapters (cheaply adapt frozen encoder/decoder weights)
```

| Unit Choice | Typical Vocab Size | Sequence Length `U` | Linguistic Context | Critical Indian-Script (`en` / `hi` / `te`) Impact |
|---|---|---|---|---|
| **Characters** (`CharacterTokenizer`) | `~30–150` per language | Long (`1 tok/char`) | None inside CTC alone | Compact & unambiguous per script; must normalize Unicode (`NFC`) cleanly |
| **Native BPE / SentencePiece** ([Sennrich et al., 2016](https://arxiv.org/abs/1508.07909); [Kudo & Richardson, 2018](https://arxiv.org/abs/1808.06226)) | `1,000–32,000` | Short (`~0.3 tok/char` on roots) | Encodes stems (`-ing`, `करना`) | Best balance when vocabulary learns native Devanagari/Telugu akṣara merges |
| **Byte-Level BPE** (GPT-2 / Whisper) | `~50,000` | Very long for Indic! | Zero `<unk>` tokens ever | **Fertility Trap:** English splits `~1.3` tok/word; unseen Hindi/Telugu decomposes to `3` UTF-8 bytes/char (`3×–5×` longer!) |

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Ready to trace exact CTC Prefix Beam merging, see LoRA's 18 MiB → 2.28 MiB savings, and run verified PyTorch code?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Tokenizers, Prefix Beam Search & LoRA in Practice

### 1.1 How Byte Pair Encoding (BPE) Learns Subwords Intuitively

Split every word in your training text into characters plus an end-of-word marker `</w>`. Count every adjacent pair (`('l', 'o')` appears 400 times, `('e', 'r')` 320 times), **merge the highest-frequency pair into `'lo'`, and iterate** until reaching target vocabulary size ([`BytePairEncoder`](../../src/speech_ai/phase2_asr/finetune.py)). Frequent stems become single IDs while rare words decompose smoothly into shorter pieces—eliminating `<unk>` crashes. **SentencePiece** replaces literal spaces with `▁` (`"speech ai" -> ["▁speech", "▁ai"]`) directly on raw Unicode streams.

### 1.2 Why Greedy Argmax Fails CTC — Tracking `(p_blank, p_nonblank)`

Remember Chapter 4's CTC rule: `ctc_greedy_decode` picks the **single highest-scoring alignment path $\pi^*$**, *not* the **highest-probability output text $\mathbf{y}$** summed across all valid alignments!

To merge equivalent paths while still distinguishing `"app"` from `"ap"`, [`ctc_prefix_beam_search`](../../src/speech_ai/phase2_asr/finetune.py) stores **two probabilities** for every candidate prefix `l`:
1. **`p_blank[l]` (`p_b`):** Probability of all alignments decoding to `l` that currently end on `<blank>` (`"apØ"`).
2. **`p_nonblank[l]` (`p_nb`):** Probability of all alignments decoding to `l` that currently end directly on `l[-1]` (`"app"`).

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
<figcaption><strong>Figure 7.1 — What Happens Inside CTC Prefix Beam Search:</strong> Left cards hold two separate totals for prefix <code>"ap"</code>. Seeing another <code>'p'</code> extends <code>p_nonblank</code> into stretched <code>"ap"</code> (no duplicate) while extending <code>p_blank</code> crosses a blank barrier into <code>"app"</code>! If you merged both totals together, double letters like <code>"apple"</code> would break. On the right, an optional shallow LM scores <em>only</em> newly appended tokens.</figcaption>
</figure>

### 1.3 Worked Numerical Trace: Beam Search Rescuing `"a"` Over Greedy `"o"`

Consider a blurry `3`-frame vowel emission over vocab `{Ø: 0, a: 1, o: 2}`:

| Frame $t$ | $p_t(\varnothing)$ | $p_t(a)$ | $p_t(o)$ | Greedy Pick |
|---|---|---|---|---|
| $t = 0$ | `0.24` | `0.36` | **`0.40`** | **`o`** |
| $t = 1$ | **`0.45`** | `0.40` | `0.15` | **`Ø`** |
| $t = 2$ | **`0.50`** | `0.40` | `0.10` | **`Ø`** |

- **Greedy argmax** picks `[o, Ø, Ø]` $\to$ **`"o"`** (`path prob = 0.40 × 0.45 × 0.50 = 0.0900`).
- **Exact Prefix Beam Search** accumulates:
  1. **After $t = 0$:** `""`: `(0.24, 0.00)`, `"a"`: `(0.00, 0.36)`, `"o"`: `(0.00, 0.40)` (`"o"` initially leads!).
  2. **After $t = 1$:** `"a"` collects `[a, Ø]`, `[a, a]`, and `[Ø, a]` $\implies$ `p_b = 0.1620`, `p_nb = 0.2400`, total **`0.4020`**! (`"o"` drops to `0.2760`.)
  3. **After $t = 2$:** **`"a"` wins with `0.3402`** (`p_b = 0.2010`, `p_nb = 0.1392`), `"oa"` = `0.2544`, **`"o"` = `0.1584`** (`rank #3`), and `"aa"` = `0.0648` (strictly from `p_b["a"] × 0.40`!).

### 1.4 Visualizing LoRA Memory Savings (`d = 1024, r = 8`)

<figure class="editorial-illustration">
  <img src="../assets/images/ch07_lora_vs_full.svg" alt="Comparison of Full Fine-Tuning 18.00 MiB vs LoRA rank 8 2.28 MiB on a 1024x1024 weight matrix">
  <figcaption><strong>Figure 7.2 — Why LoRA Fits Big Models on Modest GPUs:</strong> Left panel updates all <code>1,048,576</code> parameters in AdamW (`18 bytes/param = 18.00 MiB` for one matrix). Right panel freezes <code>W₀</code> in BF16 (<code>2.00 MiB</code>, zero grads/optimizer states) and trains only skinny <code>B (1024×8)</code> + <code>A (8×1024)</code> (<code>16,384</code> weights = <code>0.28 MiB</code>). Because <code>B</code> initializes to <code>0</code>, step 0 starts at the exact intact pretrained model—and after training, <code>ΔW = (α/r)BA</code> merges back into <code>W₀</code> with zero extra inference latency!</figcaption>
</figure>

### 1.5 Try It in Python (Expected Output Verified)

```python
import unicodedata, torch
from speech_ai.phase2_asr.finetune import CharacterTokenizer, ctc_prefix_beam_search

# 1. Explicit Unicode NFC boundary prevents silent Hindi/Telugu token mismatches
tok = CharacterTokenizer(["<blank>", "<unk>", " ", "a", "o", "c", "h", "i", "\u0915", "\u093c"])
s_nfc = unicodedata.normalize("NFC", "\u0915\u093c")
s_nfd = unicodedata.normalize("NFD", "\u0958")
print("NFC==NFD:", tok.encode(s_nfc) == tok.encode(s_nfd))

# 2. 3-frame CTC prefix beam rescues "a" over greedy "o"
probs = torch.tensor([[0.24, 0.36, 0.40], [0.45, 0.40, 0.15], [0.50, 0.40, 0.10]])
log_p = torch.log(probs)
greedy = "".join({0: "", 1: "a", 2: "o"}[i] for i in probs.argmax(-1).tolist())
hyps = ctc_prefix_beam_search(log_p, beam_width=6, blank_id=0)
imap = {1: "a", 2: "o"}
print("Greedy:", greedy, "| Beam top-3:", [("".join(imap[i] for i in h.tokens), round(float(torch.exp(torch.tensor(h.score))), 4)) for h in hyps[:3]])

# 3. Exact LoRA parameter & mixed-precision AdamW memory check (1024x1024, r=8)
d, r = 1024, 8
print(f"LoRA 1024x1024 r=8: full={d*d:,} ({d*d*18/1024**2:.2f} MiB) | lora={2*d*r:,} ({(d*d*2 + 2*d*r*18)/1024**2:.2f} MiB)")
```

```output
NFC==NFD: True
Greedy: o | Beam top-3: [('a', 0.3402), ('oa', 0.2544), ('o', 0.1584)]
LoRA 1024x1024 r=8: full=1,048,576 (18.00 MiB) | lora=16,384 (2.28 MiB)
```

### 1.6 Full CLI Lab

```bash
uv run python labs/part_02/chapter_07_finetune_decode.py --demo
```

```output
From-scratch BPE pieces ('speech search') | ['speech</w>', 's', 'ea', 'r', 'c', 'h</w>']
Greedy CTC on ambiguous emissions         | 'bb' (picked wrong frame path)
CTC Prefix Beam + LM rescue               | 'ab' (score=-1.270)
LoRA adapted projections                  | 12 Linear layers frozen+adapted
Trainable params (Full vs LoRA)           | 211840 -> 6144 (2.819%)
```

### 1.7 Layer & Algorithm Contract Table (`phase2_asr/finetune.py`)

| Component | Operation / Signature | Input | Output | Invariant |
|---|---|---|---|---|
| **`CharacterTokenizer`** | `encode` / `decode` | `str` (`"hi"`) | `list[int]` | Normalizes `NFC` by default (`normalize_nfc=True`), strips outer spaces if `strip_whitespace=True`; operates on Unicode code points (`blank=0`, `unk=1`, space pipe at `2`) |
| **`BytePairEncoder`** | `train(corpus, vocab_size)` | `list[str]` | Ordered merge table + vocab | Eliminates OOV by decomposing back to characters |
| **`BigramCharLM`** | `transition_log_prob(pref, c)` | `tuple[int, ...]`, `int` | Scalar $\log P(c \mid \text{prev})$ | Laplace smoothed (`smoothing=0.25`) over chars |
| **`ctc_prefix_beam_search`** | `(T, V)` log-probs | `[T, V]` | Top-`K` `BeamHypothesis` | Separates `p_blank` and `p_nonblank` log-probs |
| **`LoRALinear` + `inject_lora`** | `base(x) + scale * ((x @ A) @ B)` | `[B, T, D]` | `[B, T, D]` | Validates `rank > 0` & target matches **before** freezing (raises `ValueError` on 0 matches); merges $\Delta W = \frac{\alpha}{r} B A$ post-training |

### 1.8 Common Fine-Tuning & Decoding Traps

| Failure Mode | Symptom | Root Cause & Exact Fix |
|---|---|---|
| **Forgetting `<blank>` at ID 0** | Empty transcripts or dropped leading letters | HF/PyTorch toolkits differ in pad vs. blank IDs; keep `blank_id=0` unified across tokenizer, loss, and decoder |
| **Zero LM weight vs. Giant $\lambda > 1.5$** | Spelling typos (`"wrld"`) or fluent hallucinations ignoring audio | Sweep `lm_weight` (`0.2–0.6`) and positive `length_bonus` on held-out dev sets |
| **Forgetting $B = 0$ init on LoRA** | Initial validation WER jumps sharply at epoch 0 | Zero-init `lora_b` ensures exact identity equivalence with the pretrained checkpoint on step 0 |
| **Silent 0-match LoRA injection** | Optimizer runs with zero trainable parameters | Always validate target module names (`q_proj`, `v_proj`, etc.) *before* freezing (`inject_lora` raises `ValueError` on 0 matches!) |
| **Ignoring Indic UTF-8 byte lengths** | Decoder truncates long Indian sentences mid-word | Use script-native SentencePiece or expanded `max_target_positions` instead of English-only byte-BPE |

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the formal prefix-beam extension equations, shallow LM fusion placement, and LoRA matrix formulation?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Formal Beam Extensions & LoRA Formulation

Whenever a *new* symbol extends a prefix in `ctc_prefix_beam_search`, add an external language-model transition weighted by $\lambda$ plus a word/character insertion bonus $\beta$:

$$\text{Score}(\mathbf{y}) = \log P_{\text{CTC}}(\mathbf{y} \mid \mathbf{x}) + \lambda \log P_{\text{LM}}(\mathbf{y}) + \beta |\mathbf{y}|$$

And for **LoRA** ([Hu et al., 2021](https://arxiv.org/abs/2106.09685)), using column-vector notation $x \in \mathbb{R}^d$, frozen $W_0 \in \mathbb{R}^{d \times d}$, and skinny trainable matrices $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times d}$ ($r \ll d$):

$$h = W_0 x + \frac{\alpha}{r}(B A x)$$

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

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Research Maturity

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Domain Adaptation</div>
    <strong>Medical &amp; Legal Dictation</strong>
    Pair frozen SSL encoders with LoRA + domain KenLM shallow fusion so rare terms (`"aspirin"`, drug names) beat acoustically similar common words.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Low-Cost Fine-Tuning</div>
    <strong>Single-GPU Indic ASR</strong>
    Adapt `whisper-small` or `xls-r-300m` on `8–24 GB` GPUs or Apple Silicon via LoRA + frozen CNN stems (see <code>recipes/01_whisper_lora_fleurs_indic.py</code>).
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Zero Latency Serving</div>
    <strong>Merged Adapter Rollouts</strong>
    Pre-merge `W_0 + (α/r)BA` offline before deploying — swap customer-specific adapters without changing runtime architecture!
  </div>
</div>

**Research Maturity:** <span class="tier-badge tier-established">Established</span> BPE, SentencePiece, CTC Prefix Beam Search, and LoRA are battle-tested industry standards across both academic benchmarks and production ASR.

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>Tokenizer</dt><dd>Maps text into integer IDs (characters, BPE subwords, SentencePiece pieces, or raw UTF-8 bytes).</dd></div>
  <div class="glossary-card"><dt>Fertility Bloat</dt><dd>When an English-biased byte tokenizer splits non-Latin words (Hindi/Telugu) into many extra tokens per word.</dd></div>
  <div class="glossary-card"><dt>Prefix Beam Search</dt><dd>Keeps top-<code>K</code> candidate text prefixes alive while tracking <code>p_blank</code> and <code>p_nonblank</code> separately.</dd></div>
  <div class="glossary-card"><dt>Shallow LM Fusion</dt><dd>Adds <code>λ log P_LM</code> plus length bonus <code>β</code> whenever beam search appends a new symbol.</dd></div>
  <div class="glossary-card"><dt>LoRA</dt><dd>Freezes pretrained weight matrix <code>W₀</code> and trains skinny low-rank matrices <code>B · A</code> (<code>r ≪ d</code>).</dd></div>
  <div class="glossary-card"><dt>Catastrophic Forgetting</dt><dd>Overwriting general pretrained speech knowledge when fine-tuning too aggressively on a small dataset.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Sticky-Note Analogy:** Explain in 2 plain sentences why LoRA lets you adapt a 300M-parameter model on a modest laptop without throwing away what the model already learned.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Trace BPE Fertility Across Scripts:** Encode `"meet at noon"` vs. `"నేను వస్తున్నాను"` and `"मैंने बोला"` using UTF-8 bytes vs. `CharacterTokenizer`, quantifying exact token expansion factors.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Break & Rescue Greedy CTC:** Verify Section 1.3's `3 × 3` matrix numerically inside `ctc_prefix_beam_search`, then attach `BigramCharLM` and sweep `lm_weight` from `0.0` to `2.0`.
4. <span class="tier-badge tier-advanced">Advanced</span> **LoRA Compression Sweep:** Apply `inject_lora` on `TinyWhisperTransformer` across `rank` `[2, 4, 8, 16]`, plot `count_trainable_parameters["trainable_pct"]`, and confirm `ValueError` triggers when passing an unmatched target name.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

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
9. **Q:** *(Numerical)* Continuing Section 1.3's trace after `t = 1` (`"a": p_b=0.1620, p_nb=0.2400`), suppose frame `t = 2` instead gave `[p_2(Ø)=0.10, p_2(a)=0.80, p_2(o)=0.10]`. Compute `P_next("aa")` and `p_nb_next("a")` after `t = 2`!  
   **A:** `"aa"` receives `p_b["a"] * p_2(a) = 0.1620 × 0.80 =` **`0.1296`**, while `"a"` absorbs `p_nb["a"] * p_2(a)` plus `p_tot("") * p_2(a)`: `0.2400 × 0.80 + 0.1080 × 0.80 = 0.1920 + 0.0864 =` **`0.2784`**.
10. **Q:** *(Numerical)* How many trainable parameters are added when injecting `LoRALinear(rank=16)` into BOTH `q_proj` and `v_proj` (`2` projections) across all `32` decoder layers of a model with `d_model = 1280`?  
    **A:** Each `1280 × 1280` matrix adds $2 \times 1280 \times 16 = 40{,}960$ trainable weights. Across $32 \times 2 = 64$ projections, total LoRA weights $= 64 \times 40{,}960 =$ **`2,621,440` parameters** (`~2.62M` out of ~105M projection weights, only `2.5%`!).

---

> **Chapter Summary & Key Takeaways:**
> - **Tokenizers matter:** Choose native subwords for Hindi/Telugu to avoid byte-level bloat, and always normalize text to `NFC`.
> - **Beam > Greedy:** Tracking `(p_blank, p_nonblank)` lets CTC merge equivalent paths cleanly while preserving double letters and adding optional LM guidance.
> - **LoRA makes adaptation accessible:** Freeze `W₀`, train skinny `B·A` (`B=0` init), validate target names before freezing, and merge back for zero extra latency!
> - **Next step:** In **Chapter 8**, we take these exact building blocks into real **multilingual & Indic (`en / hi / te`) code-switching**!

## 7. Further Reading & Verified Research Sources

**Practical Guides & Recipes (Beginner–Intermediate):**
- [Hugging Face Transformers Audio & ASR Docs](https://huggingface.co/docs/transformers/tasks/asr) — Fine-tuning workflows for Wav2Vec 2.0 & Whisper (`huggingface-transformers-docs`)
- [`recipes/01_whisper_lora_fleurs_indic.py`](../../recipes/01_whisper_lora_fleurs_indic.py) & [`recipes/02_xlsr_ctc_indic.py`](../../recipes/02_xlsr_ctc_indic.py) — End-to-end LoRA & CTC training loops

**Primary Research Papers (Advanced):**
- [Neural Machine Translation of Rare Words with Subword Units (Sennrich et al., 2016)](https://arxiv.org/abs/1508.07909) — Subword BPE formulation (`sennrich-bpe-2016`)
- [SentencePiece (Kudo & Richardson, 2018)](https://arxiv.org/abs/1808.06226) — Language-independent lossless tokenization (`kudo-sentencepiece-2018`)
- [Connectionist Temporal Classification (Graves et al., 2006)](https://doi.org/10.1145/1143844.1143891) — Original CTC formulation (`graves-ctc-2006`)
- [Towards End-to-End Speech Recognition with Recurrent Neural Networks (Graves & Jaitly, 2014)](https://proceedings.mlr.press/v32/graves14.html) & [Deep Speech (Hannun et al., 2014)](https://arxiv.org/abs/1412.5567) — Exact CTC prefix beam search + shallow LM fusion (`graves-jaitly-2014`, `hannun-deepspeech-2014`)
- [LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)](https://arxiv.org/abs/2106.09685) — Low-rank fine-tuning of attention projections (`hu-lora-2021`)
