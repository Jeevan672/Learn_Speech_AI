# Chapter 5 — Attention, Speech Transformers, and Whisper

> **Chapter Goal:** Understand *how* modern speech models look back and forth across an entire audio clip to write the next word (even when translating across languages whose word order flips!), explore **Query, Key & Value** through an everyday library analogy, hear a real Hindi speech-to-translation audio clip, and scale up cleanly from **2×3 matrix arithmetic** to **Whisper's 30-second multitask architecture**.  
> **Code Module:** [`src/speech_ai/phase2_asr/whisper_runner.py`](../../src/speech_ai/phase2_asr/whisper_runner.py) · **CLI Lab:** [`labs/part_02/chapter_05_whisper.py`](../../labs/part_02/chapter_05_whisper.py) · **Diagram:** [`diagrams/02-whisper.html`](../../diagrams/02-whisper.html) · **Notebook:** [`notebooks/02_asr_speech_to_text.ipynb`](../../notebooks/02_asr_speech_to_text.ipynb)

---

## Learning Objectives

By the end of Chapter 5, you will be able to:

1. **Beginner:** Explain in plain English how <abbr class="term-tip" tabindex="0" data-term="Attention" data-def="A learned spotlight that lets a model look directly at whichever moments in an audio recording are most relevant for predicting the next word.">Attention</abbr> differs from marching strictly frame-by-frame, why **translating** speech needs reordering (unlike ordinary transcription), and what **Whisper** does inside each 30-second chunk.
2. **Intermediate:** Trace **Query, Key, and Value**, compute a `2×3` scaled dot-product matrix with causal masking, run `TinyWhisperTransformer` in Python, and compare `whisper-tiny` vs. `whisper-large-v3` shapes.
3. **Advanced:** Prove why dividing by $\sqrt{d_k}$ stabilizes softmax variance, analyze sinusoidal positional encodings and Pre-LN residual highways, and reason accurately about Whisper hallucinations, streaming latency, and multilingual tokenizer costs.

---

> **A Real-World Moment:**
> Imagine your friend sends a short Hindi voice note: **`"मैंने खाना खाया"`** (*word-for-word: "I · food · ate"*).
> - If your phone **transcribes** it in Hindi, the output stays in the exact same order you heard: `मैंने → खाना → खाया`.
> - If your phone **translates** it into English, the spoken word order and target word order no longer line up left-to-right: **`"I → ate → food"`**! Intuitively, it feels like glancing at the verb at the end (`खाया` → `"ate"`) before reading the object in the middle (`खाना` → `"food"`). Technically, this illustrates **non-monotonic source-to-target alignment** — the decoder is *not* literally moving a playhead forward and backward inside the audio file; instead, the encoder summarizes the whole clip into memory first, and each decoder step scores soft attention weights over *all* encoded frames at once.

<div class="audio-demo-card">
  <div class="audio-demo-head">
    <strong>Listen to the Real Hindi Voice Note — <code>"मैंने खाना खाया"</code></strong>
    <span class="audio-demo-meta">16 kHz · mono · 1.21 s (38 KB)</span>
    <button class="audio-play-btn" type="button" data-audio-src="../assets/audio/ch05_hindi_s2t.wav">▶ Hear Clip (1.2 s)</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="../assets/audio/ch05_hindi_s2t.wav">
    Your browser does not support embedded audio. Download <a href="../assets/audio/ch05_hindi_s2t.wav">ch05_hindi_s2t.wav</a>.
  </audio>
  <div class="audio-demo-meta" style="margin-top:0.35rem;">Spoken order: <strong>1. मैंने</strong> (I) → <strong>2. खाना</strong> (food) → <strong>3. खाया</strong> (ate). English translation reorders to <strong>1 → 3 → 2</strong>!</div>
</div>

> **Why This Problem Matters:**
> In Chapter 4, **CTC** aligned audio and text monotonically left-to-right — great for ordinary transcription (including monolingual Hindi or Telugu!), but it had two ceilings: **(1)** the basic CTC architecture has no internal autoregressive label-history network conditioning on previously emitted symbols, and **(2)** monotonic alignment cannot naturally reorder phrases during cross-lingual speech translation! Modern sequence-to-sequence models encode the full clip into memory so each decoding step can attend flexibly over every encoded frame while conditioning on already-written tokens.

> **In Plain English (No Math Needed):**
> - **Attention = a smart spotlight:** Instead of locking rigidly to one audio slice at a time, the model asks *"which moments in this recording help me write the next word?"* and blends the best clues together.
> - **Encoder–Decoder = Listener + Speller:** One half (**Listener**) digests the whole audio clip into memory. The second half (**Speller**) writes words one by one, glancing back at the Listener's memory at every step.
> - **Whisper:** Trains that Listener–Speller design on **680,000 hours** of real-world web audio using simple tag switches (`<|hi|>`, `<|transcribe|>`, `<|translate|>`) so one model handles dozens of languages and tasks.

> **Everyday Analogy:**
> Imagine searching a **neatly labeled library shelf** where every book is one tiny slice of the audio clip. You arrive holding a question card (**Query, `Q`**: *"Which sound tells me the verb?"*). Every book spine wears a short label tag (**Key, `K`**: *"loud vowel"*, *"sharp k burst"*, *"closing verb"*). You quickly match your question to the best spine tags, pull those matching books slightly forward, and read the rich clues inside (**Value, `V`**) to write your next word!

<figure class="editorial-fig">
<svg viewBox="0 0 820 226" role="img" aria-labelledby="fig-ch5-lib-title fig-ch5-lib-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch5-lib-title">Library Shelf Analogy for Query, Key, and Value Attention</title>
  <desc id="fig-ch5-lib-desc">A question card Q scans audio-slice books wearing spine label tags K. One strongly matching coral book lifts slightly upward to expose its payload clue V, which feeds the next written word card on the right.</desc>
  <defs>
    <marker id="lib5-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="lib5-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <rect class="ef-zone" x="8" y="10" width="804" height="206" rx="10"/>
  <rect class="ef-card-link" x="24" y="64" width="150" height="96" rx="8"/>
  <text class="ef-eyebrow-link" x="99" y="88" text-anchor="middle">1 · YOUR QUESTION</text>
  <text class="ef-title" x="99" y="116" text-anchor="middle">Query (Q)</text>
  <text class="ef-body" x="99" y="140" text-anchor="middle">"Next word?"</text>
  <line class="ef-edge" marker-end="url(#lib5-arr)" x1="176" y1="112" x2="226" y2="112"/>
  <line class="ef-edge-accent" marker-end="url(#lib5-arr-acc)" x1="176" y1="100" x2="438" y2="70"/>
  <text class="ef-eyebrow" x="394" y="34" text-anchor="middle">2 · AUDIO-SLICE BOOKSHELF (SPINE TAGS = K, INSIDE CLUES = V)</text>
  <rect class="ef-card" x="234" y="68" width="56" height="114" rx="5"/>
  <text class="ef-mono" x="262" y="92" text-anchor="middle">K₁</text>
  <text class="ef-body" x="262" y="128" text-anchor="middle">मैंने</text>
  <text class="ef-mono" x="262" y="164" text-anchor="middle">V₁</text>
  <rect class="ef-card" x="300" y="68" width="56" height="114" rx="5"/>
  <text class="ef-mono" x="328" y="92" text-anchor="middle">K₂</text>
  <text class="ef-body" x="328" y="128" text-anchor="middle">…</text>
  <text class="ef-mono" x="328" y="164" text-anchor="middle">V₂</text>
  <rect class="ef-card" x="366" y="68" width="56" height="114" rx="5"/>
  <text class="ef-mono" x="394" y="92" text-anchor="middle">K₃</text>
  <text class="ef-body" x="394" y="128" text-anchor="middle">खाना</text>
  <text class="ef-mono" x="394" y="164" text-anchor="middle">V₃</text>
  <rect class="ef-card-accent" x="440" y="48" width="66" height="122" rx="6"/>
  <text class="ef-eyebrow-accent" x="473" y="72" text-anchor="middle">MATCH!</text>
  <text class="ef-title" x="473" y="98" text-anchor="middle">K₄</text>
  <text class="ef-body" x="473" y="124" text-anchor="middle">खाया</text>
  <text class="ef-mono" x="473" y="152" text-anchor="middle">V₄ = "ate"</text>
  <rect class="ef-card" x="516" y="68" width="56" height="114" rx="5"/>
  <text class="ef-mono" x="544" y="92" text-anchor="middle">K₅</text>
  <text class="ef-body" x="544" y="128" text-anchor="middle">end</text>
  <text class="ef-mono" x="544" y="164" text-anchor="middle">V₅</text>
  <line class="ef-edge-accent" marker-end="url(#lib5-arr-acc)" x1="508" y1="108" x2="626" y2="112"/>
  <rect class="ef-card" x="634" y="64" width="160" height="96" rx="8"/>
  <text class="ef-eyebrow-accent" x="714" y="88" text-anchor="middle">3 · BLENDED ANSWER</text>
  <text class="ef-title" x="714" y="116" text-anchor="middle">"ate"</text>
  <text class="ef-body" x="714" y="140" text-anchor="middle">Reads V₄ strongly</text>
</svg>
<figcaption><strong>Figure 5.1 — The Library Shelf Analogy for Attention:</strong> Instead of reading pages strictly in order, a Query (<code>Q</code>) checks every Key spine tag (<code>K</code>) at once, spotlights the best matches (here <code>खाया</code>), and blends their Value clues (<code>V</code>) to write the next word.</figcaption>
</figure>

---

## 1. Transcription vs. Translation: Why Spotlighting Matters

One subtle mistake trips up many learners: **Hindi speech recognition does *not* break left-to-right order!** When someone speaks `"मैंने खाना खाया"`, both the sound *and* the Hindi transcript follow `1 → 2 → 3`. Only **translating** that Hindi audio directly into English flips the order to `1 → 3 → 2`.

<figure class="editorial-fig">
<svg viewBox="0 0 820 184" role="img" aria-labelledby="fig-ch5-order-title fig-ch5-order-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch5-order-title">Monolingual Transcription vs. Cross-Lingual Speech Translation</title>
  <desc id="fig-ch5-order-desc">Left panel shows Hindi ASR mapping spoken words 1-2-3 cleanly in order to written words 1-2-3. Right panel shows Hindi-to-English speech translation reordering spoken 1-2-3 into 1-3-2 using cross-attention.</desc>
  <defs>
    <marker id="o5-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="o5-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <rect class="ef-zone" x="8" y="10" width="392" height="164" rx="8"/>
  <text class="ef-eyebrow" x="204" y="34" text-anchor="middle">ORDINARY ASR (HINDI → HINDI) · ORDER KEPT</text>
  <rect class="ef-card" x="28" y="48" width="96" height="36" rx="5"/><text class="ef-body" x="76" y="71" text-anchor="middle">1. मैंने</text>
  <rect class="ef-card" x="156" y="48" width="96" height="36" rx="5"/><text class="ef-body" x="204" y="71" text-anchor="middle">2. खाना</text>
  <rect class="ef-card" x="284" y="48" width="96" height="36" rx="5"/><text class="ef-body" x="332" y="71" text-anchor="middle">3. खाया</text>
  <line class="ef-edge" marker-end="url(#o5-arr)" x1="76" y1="86" x2="76" y2="116"/>
  <line class="ef-edge" marker-end="url(#o5-arr)" x1="204" y1="86" x2="204" y2="116"/>
  <line class="ef-edge" marker-end="url(#o5-arr)" x1="332" y1="86" x2="332" y2="116"/>
  <rect class="ef-card-link" x="28" y="120" width="96" height="36" rx="5"/><text class="ef-body" x="76" y="143" text-anchor="middle">1. मैंने</text>
  <rect class="ef-card-link" x="156" y="120" width="96" height="36" rx="5"/><text class="ef-body" x="204" y="143" text-anchor="middle">2. खाना</text>
  <rect class="ef-card-link" x="284" y="120" width="96" height="36" rx="5"/><text class="ef-body" x="332" y="143" text-anchor="middle">3. खाया</text>
  <rect class="ef-zone" x="420" y="10" width="392" height="164" rx="8"/>
  <text class="ef-eyebrow-accent" x="616" y="34" text-anchor="middle">SPEECH TRANSLATION (HI → EN) · REORDERED!</text>
  <rect class="ef-card" x="440" y="48" width="96" height="36" rx="5"/><text class="ef-body" x="488" y="71" text-anchor="middle">1. मैंने</text>
  <rect class="ef-card" x="568" y="48" width="96" height="36" rx="5"/><text class="ef-body" x="616" y="71" text-anchor="middle">2. खाना</text>
  <rect class="ef-card" x="696" y="48" width="96" height="36" rx="5"/><text class="ef-body" x="744" y="71" text-anchor="middle">3. खाया</text>
  <line class="ef-edge" marker-end="url(#o5-arr)" x1="488" y1="86" x2="488" y2="116"/>
  <path class="ef-edge-accent" marker-end="url(#o5-arr-acc)" d="M 744 86 L 626 118"/>
  <path class="ef-edge-accent" marker-end="url(#o5-arr-acc)" d="M 616 86 L 734 118"/>
  <rect class="ef-card-accent" x="440" y="120" width="96" height="36" rx="5"/><text class="ef-title" x="488" y="143" text-anchor="middle">I</text>
  <rect class="ef-card-accent" x="568" y="120" width="96" height="36" rx="5"/><text class="ef-title" x="616" y="143" text-anchor="middle">ate</text>
  <rect class="ef-card-accent" x="696" y="120" width="96" height="36" rx="5"/><text class="ef-title" x="744" y="143" text-anchor="middle">food</text>
</svg>
<figcaption><strong>Figure 5.2 — Monotonic ASR vs. Non-Monotonic Speech Translation:</strong> Ordinary Hindi transcription keeps spoken order (<code>1→2→3</code>), so CTC handles it cleanly. Direct Hindi-to-English <em>speech translation</em> exhibits non-monotonic source-to-target alignment (<code>1→3→2</code>); cross-attention supports this by scoring every encoded audio frame at each decoder step rather than enforcing a left-to-right cursor.</figcaption>
</figure>

**Whisper** ([Radford et al., 2022](https://arxiv.org/abs/2212.04356)) puts both jobs inside one **Encoder–Decoder** model ([diagrams/02-whisper.html](../../diagrams/02-whisper.html)): you simply tell the decoder which job you want with tiny tag tokens at the start — `<|hi|><|transcribe|>` for Hindi text, or `<|hi|><|translate|>` for English translation!

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Want to see how the Encoder/Decoder, Attention matrices, and Python code actually work?</strong> Open the Intermediate path for the 2×3 hand calculation, real heatmap comparison, and Whisper shape contracts.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 2. Intermediate Path — Architecture, Attention Math & Python Code

### 2.1 How Encoder ("Listener") and Decoder ("Speller") Collaborate

An **Attention-Based Encoder–Decoder (<abbr class="term-tip" tabindex="0" data-term="AED" data-def="Attention-Based Encoder–Decoder — an architecture pairing a full-clip audio Listener (encoder) with a token-by-token text Speller (decoder) linked by soft cross-attention.">AED</abbr>)** speech model ([Chan et al., 2016](https://arxiv.org/abs/1508.01211); [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)) uses attention in **three distinct ways**:
1. **Encoder Self-Attention (Unmasked):** Every audio slice talks to *past and future* audio slices (`attn_mask = None`) to clarify blurry sounds from surrounding context.
2. **Decoder Self-Attention (<abbr class="term-tip" tabindex="0" data-term="Causal Mask" data-def="Filling future positions with negative infinity before softmax so a token being predicted cannot peek ahead at upcoming ground-truth answers during training.">Causal Mask</abbr>):** Upper-triangular `-∞` mask blocks token `u` from peeking at `u + 1` during parallel training.
3. **Cross-Attention (Text → Audio):** Text Queries attend globally across Encoder Keys & Values (`[B, H, U, T_enc]`), forming a flexible alignment map across time.

<figure class="editorial-fig">
<svg viewBox="0 0 820 220" role="img" aria-labelledby="fig-ch5-attn-title fig-ch5-attn-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch5-attn-title">Encoder-Decoder Cross-Attention Architecture in Whisper</title>
  <desc id="fig-ch5-attn-desc">Audio Mel frames pass through 2x Conv1d and bidirectional self-attention to supply Keys K and Values V. Prompted decoder tokens pass through causal self-attention to supply Queries Q into Cross-Attention, outputting the next token.</desc>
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
  <text class="ef-body" x="116" y="88" text-anchor="middle">3000 Mels ➔ 1500 Frames</text>
  <rect class="ef-card" x="296" y="20" width="192" height="84" rx="8"/>
  <text class="ef-eyebrow" x="392" y="42" text-anchor="middle">ENCODER MEMORY</text>
  <text class="ef-title" x="392" y="66" text-anchor="middle">Unmasked Self-Attn</text>
  <text class="ef-body" x="392" y="88" text-anchor="middle">Supplies Keys K &amp; Values V</text>
  <rect class="ef-card-link" x="16" y="120" width="200" height="80" rx="8"/>
  <text class="ef-eyebrow-link" x="116" y="142" text-anchor="middle">PROMPT + PREFIX</text>
  <text class="ef-title" x="116" y="164" text-anchor="middle">Decoder Tokens</text>
  <text class="ef-mono" x="116" y="184" text-anchor="middle">&lt;|sot|&gt;&lt;|hi|&gt;&lt;|transcribe|&gt;</text>
  <rect class="ef-card" x="296" y="120" width="192" height="80" rx="8"/>
  <text class="ef-eyebrow" x="392" y="142" text-anchor="middle">CAUSAL DECODER</text>
  <text class="ef-title" x="392" y="164" text-anchor="middle">Masked Self-Attn</text>
  <text class="ef-body" x="392" y="184" text-anchor="middle">Supplies Text Queries Q</text>
  <rect class="ef-card-accent" x="580" y="34" width="224" height="162" rx="8"/>
  <text class="ef-eyebrow-accent" x="692" y="58" text-anchor="middle">CROSS-ATTENTION</text>
  <text class="ef-title" x="692" y="80" text-anchor="middle">Q(text) · K(audio)ᵀ</text>
  <rect class="ef-zone" x="606" y="94" width="172" height="60" rx="4"/>
  <line class="ef-edge-accent" x1="622" y1="142" x2="762" y2="104"/>
  <text class="ef-mono" x="692" y="178" text-anchor="middle">Next token + timestamps</text>
</svg>
<figcaption><strong>Figure 5.3 — Soft Cross-Attention Pipeline in Whisper:</strong> Audio enters once and stays in memory as <code>K</code> and <code>V</code>. Each decoded text token queries that memory globally instead of enforcing CTC's rigid blank-interleaved path rules.</figcaption>
</figure>

### 2.2 Step-by-Step Numerical Example (`2×3` Matrix Calculation)

Let `d_k = 4` (so `sqrt(d_k) = 2.0`), `2` queries (`Q`), `3` keys (`K`), and `3` values (`V`):
- Raw similarity `Q @ K.T` gives `[[4, 0, 3], [1, 6, 4]]`.
- Dividing by `sqrt(d_k) = 2.0` gives `S = [[2.0, 0.0, 1.5], [0.5, 3.0, 2.0]]` (keeping scores calm before `softmax`!).
- **Unmasked** (Encoder) vs. **Causal Masked** (`j > i → -∞`, Decoder) produces the exact probability weights shown visually in **Figure 5.4**:

<figure class="editorial-illustration">
  <img src="../assets/images/ch05_cross_attention_walkthrough.svg" alt="Heatmap comparing exact 2x3 softmax weights for unmasked encoder vs causal masked decoder">
  <figcaption><strong>Figure 5.4 — Unmasked vs. Causal Masked Attention Weights:</strong> Computed directly from the <code>2×3</code> example above. Notice how masking <code>Key 1</code> and <code>Key 2</code> on <code>Query 0</code> forces 100% weight onto <code>Key 0</code>, preventing future leakage during decoder training.</figcaption>
</figure>

Multiplying masked weights `W @ V` (with `V = [[1, 0], [0, 2], [2, 2]]`) returns `[[1.0000, 0.0000], [0.0759, 1.8483]]` — Query 1 pulls `92.4%` from Key 1 while staying completely blind to Key 2!

### 2.3 Try It in Python (Expected Output Verified)

```python
import math
import torch
import torch.nn.functional as F
from speech_ai.phase2_asr.whisper_runner import TinyWhisperTransformer

# 1. Exact 2x3 scaled dot-product attention trace
Q = torch.tensor([[1., 0., 2., 0.], [0., 2., 1., 1.]])
K = torch.tensor([[2., 0., 1., 0.], [0., 2., 0., 2.], [1., 1., 1., 1.]])
V = torch.tensor([[1., 0.], [0., 2.], [2., 2.]])
scores = (Q @ K.T) / math.sqrt(4)
mask = torch.tensor([[False, True, True], [False, False, True]])
w = F.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
print("Masked weights:", w.round(decimals=4).tolist())
print("Context W @ V: ", (w @ V).round(decimals=4).tolist())

# 2. Verify sqrt(d_k) keeps dot-product variance near 1.0
torch.manual_seed(0)
for d in (64, 1024):
    raw = (torch.randn(1000, d) * torch.randn(1000, d)).sum(dim=-1)
    print(f"d={d:4d}: raw_std={raw.std():.2f}, scaled_std={(raw / math.sqrt(d)).std():.2f}")

# 3. Check TinyWhisperTransformer cross-attention rows sum to 1.0
model = TinyWhisperTransformer(n_mels=80, d_model=128, n_heads=4, num_layers=2, vocab_size=64)
mem = model.encode(torch.randn(1, 80, 100))
logits, attn = model.decode(torch.tensor([[1, 5, 9, 12]]), mem)
print("Shapes -> enc:", tuple(mem.shape), "logits:", tuple(logits.shape), "attn:", tuple(attn.shape))
print("Row sum range:", round(attn.sum(dim=-1).min().item(), 6), "to", round(attn.sum(dim=-1).max().item(), 6))
```

```output
Masked weights: [[1.0, 0.0, 0.0], [0.0759, 0.9241, 0.0]]
Context W @ V:  [[1.0, 0.0], [0.0759, 1.8483]]
d=  64: raw_std=8.02, scaled_std=1.00
d=1024: raw_std=31.76, scaled_std=0.99
Shapes -> enc: (1, 50, 128) logits: (1, 4, 64) attn: (1, 4, 4, 50)
Row sum range: 1.0 to 1.0
```

### 2.4 Whisper Scaling & Tensor Shape Contract

Whisper encodes `30`-second chunks (`10 ms` Mel hop → `3,000` frames → `Conv2 stride=2` → `1,500` frames at `20 ms`/step). Special multitask prompt IDs steer language and mode: `<|startoftranscript|>` (`50258`) → `<|en|>/<|hi|>/<|te|>` (`50259` / `50276` / `50303`) → `<|transcribe|>/<|translate|>` (`50359` / `50358`) → `<|notimestamps|>` (`50363`).

| Stage / Parameter | `TinyWhisperTransformer` (`1 s`) | `openai/whisper-tiny` (`30 s`) | `openai/whisper-large-v3` (`30 s`) |
|---|---|---|---|
| **Mel Spec Input (`10 ms` hop)** | `[B, 80, 100]` | `[B, 80, 3000]` | `[B, 128, 3000]` |
| **Conv Stem (`s=1`, `s=2`)** | `[B, 128, 50]` | `[B, 384, 1500]` | `[B, 1280, 1500]` |
| **Blocks / Heads (`d_head`)** | `2` layers · `4` heads (`32`) | `4` layers · `6` heads (`64`) | `32` layers · `20` heads (`64`) |
| **Cross-Attention Map** | `[B, 4, U, 50]` | `[B, 6, U, 1500]` | `[B, 20, U, 1500]` |
| **LM Head Vocab (`V`)** | `64` | `51,865` | `51,866` *(adds Cantonese `yue`)* |

### 2.5 Full CLI Lab

```bash
uv run python labs/part_02/chapter_05_whisper.py --demo
```

```output
Sinusoidal PE shape (30s Enc)    │ (1500, 128)
Conv1d stem 100 -> Enc frames    │ 100 -> 50
Generated token trace            │ [1, 2]
Cross-attention shape (B,H,U,T') │ (1, 4, 1, 50)
Attention row sum check          │ 1.000000
```

### 2.6 Technical Accuracy Check — Common Engineering Traps

| Issue | Oversimplification | Technically Precise Reality |
|---|---|---|
| **ASR vs. Translation** | "CTC fails on Hindi because Hindi is verb-final" | Monolingual Hindi **ASR** follows spoken order cleanly under CTC. Reordering only happens in **speech translation** (`hi → en`). |
| **Indic Token Counts** | "3 UTF-8 bytes per char = always 3 tokens" | Byte-level <abbr class="term-tip" tabindex="0" data-term="BPE" data-def="Byte-Pair Encoding — a subword tokenizer that iteratively merges frequent byte or character pairs learned from a training corpus.">BPE</abbr> merges frequent byte sequences! Actual tokens per word depend on the specific trained tokenizer (measure directly in Chapters 7 & 8). |
| **Silence Hallucinations** | "Whisper always outputs empty text on silence" | Weak web supervision causes phantom phrases (e.g., *"Thank you for watching!"*) over ambient hiss — always gate with **VAD** first (Ch. 3 & 16). |
| **Streaming Latency** | "Just run Whisper live per word" | Bidirectional 30 s encoders expect chunk boundaries; true sub-`200 ms` turn-taking belongs to streaming **Conformer + RNN-T / TDT** (Ch. 9 & 21). |

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the formal variance proof, sinusoidal positional encoding math, and Pre-LN gradient details?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 3. Advanced Path — Formal Attention Math & Derivations

**Question this equation answers:** *How do we compute a smooth, differentiable weighted average of Value vectors `V`, scaled so large hidden widths never saturate softmax?* ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762))

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M_{\text{mask}}\right) V$$

| Symbol | Meaning | Shape (Single Head) |
|---|---|---|
| $Q$ | Query matrix (what we are searching for) | `[T_q, d_k]` |
| $K$ | Key matrix (searchable frame tags) | `[T_k, d_k]` |
| $V$ | Value matrix (payload content to blend) | `[T_k, d_v]` |
| $d_k$ | Per-head key/query width (`64` in Whisper) | Scalar (`sqrt(64) = 8`) |
| $M_{\text{mask}}$ | `0` for allowed keys, $-\infty$ for blocked future keys | `[T_q, T_k]` |

<details class="quiz-answer">
<summary>Formal Detail — Variance Scaling Proof, Sinusoidal PE &amp; Pre-LN Gradient Highway</summary>
<div class="quiz-answer-body">
<p><strong>1. Why \(\sqrt{d_k}\) stabilizes variance:</strong> If \(q_r, k_r\) are independent zero-mean unit-variance entries, then \(\operatorname{Var}(\sum_{r=1}^{d_k} q_r k_r) = d_k\). Dividing by \(\sqrt{d_k}\) resets variance to \(1.0\) regardless of head dimension.</p>
<p><strong>2. Fixed Sinusoidal PE (<code>sinusoidal_positional_encoding</code>):</strong></p>
$$
\begin{aligned}
PE(t, 2i) &= \sin\!\left(\frac{t}{10000^{2i / d_{\text{model}}}}\right), \\
PE(t, 2i+1) &= \cos\!\left(\frac{t}{10000^{2i / d_{\text{model}}}}\right)
\end{aligned}
$$
<p>Because \(\sin(\theta + \Delta)\) expands linearly in \(\sin(\theta)\) and \(\cos(\theta)\), fixed offsets correspond to linear rotations independent of absolute position.</p>
<p><strong>3. Pre-LN residual stability:</strong> Applying <code>LayerNorm</code> before attention and FFN (<code>x = x + Attn(LN(x))</code>) preserves an unscaled identity skip path from loss to Conv2.</p>
</div>
</details>

### 3.1 Why KV-Caching Matters in Autoregressive Decoders
Without caching, decoding step `u` recomputes attention over every previous token (`O(U²)` total calls for `U` tokens). Caching past `K_{<=u-1}, V_{<=u-1}` makes each new token step read only the new Query `q_u` against cached Keys — crucial for long `200+` token multilingual transcripts!

<!-- level:advanced:end -->

---

## 4. Real-World Applications & Research Maturity

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Multilingual</div>
    <strong>Podcast, Meeting &amp; Video Captions</strong>
    Whisper's 680k-hour weak supervision shines on noisy real-world recordings, music beds, and punctuation across 99 languages.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Cross-Lingual</div>
    <strong>Speech-to-Text Translation</strong>
    Switching one prompt tag (<code>&lt;|translate|&gt;</code>) lets the decoder reorder grammar naturally across language families.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Batch Workflows</div>
    <strong>Offline Archives &amp; Medical Notes</strong>
    When waiting a few seconds per clip is fine, encoder–decoder attention delivers strong contextual spelling and formatting.
  </div>
</div>

**Research Maturity:**  
<span class="tier-badge tier-established">Established</span> **Transformer Attention** ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)) · <span class="tier-badge tier-established">Established</span> **Whisper AED** ([Radford et al., 2022](https://arxiv.org/abs/2212.04356)) · <span class="tier-badge tier-emerging">Emerging Research</span> **Streaming/Long-form Speech-LLMs** (Chapters 23 & 25)

---

## 5. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>Attention</dt><dd>Soft learned spotlight scoring which audio slices matter most for the current output token.</dd></div>
  <div class="glossary-card"><dt>Query / Key / Value (Q, K, V)</dt><dd>Search question (<code>Q</code>), searchable frame label (<code>K</code>), and blended content clue (<code>V</code>).</dd></div>
  <div class="glossary-card"><dt>Causal Mask</dt><dd>Blocks future tokens with <code>−∞</code> so the decoder cannot cheat by reading upcoming answers.</dd></div>
  <div class="glossary-card"><dt>Cross-Attention</dt><dd>Connects decoder text queries (<code>Q</code>) globally to encoder audio memory (<code>K, V</code>).</dd></div>
  <div class="glossary-card"><dt>Whisper Prompt Tokens</dt><dd>Special tags (<code>&lt;|hi|&gt;</code>, <code>&lt;|transcribe|&gt;</code>, <code>&lt;|translate|&gt;</code>) steering task and language.</dd></div>
  <div class="glossary-card"><dt>Hallucination (ASR)</dt><dd>Phantom text generated over silence/noise because autoregressive decoders always expect captions.</dd></div>
</dl>

---

## 6. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Translation Order Check:** Play the Hindi clip above (`"मैंने खाना खाया"`). In your own words, explain why translating it to English requires jumping to the end of the audio before reading the middle — while transcribing it in Hindi does not.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Verify Attention Row Sums & Scaling:** Run the Python snippet in Section 2.3 and test replacing `math.sqrt(4)` with `1.0`. Notice how extreme weights sharpen (`softmax` saturation!).
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Sandbox Exploration:** Toggle `Causal Mask` ON and OFF in the interactive Attention Sandbox above and observe how `Query 0` redistributes probability across keys.
4. <span class="tier-badge tier-advanced">Advanced</span> **KV-Cache Analysis:** Compute exact Query-Key dot-product counts for `U = 200` tokens with vs. without KV caching, and confirm why `whisper-large-v3` scales memory linearly in `U` per cross-attention layer.

---

## 7. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can Whisper naturally handle **speech translation** word reordering (`hi → en`), while monolingual Hindi ASR stays monotonic under CTC?  
   **A:** Monolingual ASR preserves spoken word order and satisfies monotonic alignment, whereas `hi → en` speech translation reorders verb-final clauses; Whisper's decoder cross-attention reads globally across encoder frames in arbitrary order.
2. **Q:** Why does `MultiHeadAttention` divide $Q K^\top$ by $\sqrt{d_k}$ before `softmax`?  
   **A:** Variance of a `d_k`-dimensional unit dot product scales as $d_k$; dividing by $\sqrt{d_k}$ stabilizes variance back to `1.0` so `softmax` does not saturate into near-zero gradients.
3. **Q:** What happens to decoder training if you omit the upper-triangular causal `attn_mask` inside `SpeechDecoderLayer`?  
   **A:** Token position $u$ peeks directly at ground-truth target token $u+1$ during parallel training, yielding fake `~100%` training accuracy while collapsing at inference!
4. **Q:** How many encoder frames per second leave Whisper's `2× Conv1d` stem on `10 ms` Mel frames?  
   **A:** Conv2 uses `stride=2`, turning `100` Mel frames/sec into `50` encoder frames/sec (`20 ms` step; `3,000 → 1,500` over `30 s`).
5. **Q:** Why does Whisper fix input audio chunks to `30` seconds with sinusoidal positional encodings?  
   **A:** Uniform `(B, C, 3000)` shapes avoid complex dynamic padding overhead across batches and anchor deterministic `0.02 s` timestamp token predictions across `0..30.00 s`.
6. **Q:** Why does feeding 25 seconds of fan hiss into Whisper often emit phantom text like `"Thank you for watching!"`?  
   **A:** Weak supervision trained the decoder on web captions where closing subtitles appeared over ambient noise — without VAD gating, the decoder hallucinates probable outro phrases.
7. **Q:** Contrast Encoder Self-Attention vs. Decoder Cross-Attention tensor shapes for `tiny` (`U=20` text tokens, `H=6` heads).  
   **A:** Encoder Self-Attention builds `[B, 6, 1500, 1500]` audio-to-audio weights (`Q=K=V=audio`); Decoder Cross-Attention builds `[B, 6, 20, 1500]` text-to-audio weights (`Q=text, K=V=audio`).
8. **Q:** Why does `large-v3` increase `num_mel_bins` from `80` to `128` and `vocab_size` from `51,865` to `51,866`?  
   **A:** `128` Mel channels increase spectral detail (`conv1` input `80 → 128`), and adding Cantonese (`<|yue|>`) increments special language token count by 1.
9. **Q:** *(Numerical)* Compute the 2-element context vector for row 1 (`weights[1] @ V`) if scaled scores equal `[1.0, 1.0, 4.0]` with causal mask `[False, False, True]` and $V = [[2, 0], [0, 4], [9, 9]]$.  
   **A:** Masking column 2 leaves `[1.0, 1.0]` unmasked, giving softmax weights `[0.5, 0.5, 0.0]`; context row is `0.5*[2, 0] + 0.5*[0, 4] = [1.0, 2.0]`.
10. **Q:** *(Numerical)* Compute the size in **MiB (`float16`, 2 bytes)** of one Decoder Cross-Attention map `(B=1, H=20, U=100, T_enc=1500)` inside `whisper-large-v3`.  
    **A:** Total elements $= 1 \times 20 \times 100 \times 1500 = 3{,}000{,}000$; at `2 bytes` each (`float16`), that single matrix uses $6{,}000{,}000\text{ bytes} \approx \mathbf{5.72\text{ MiB}}$.

---

> **Chapter Summary & Key Takeaways:**
> - **Big idea:** Attention replaces rigid frame-by-frame alignment with a soft spotlight (`Query · Key → Value`) that can look anywhere across the recording.
> - **Why it matters:** Lets the decoder act as a built-in language model *and* reorder phrases during speech translation (`मैंने खाना खाया → "I ate food"`).
> - **Whisper's trade-off:** Unmatched multilingual robustness on offline chunks, **but** needs VAD gating against hallucinations and is not designed for sub-`200 ms` live turn-taking.
> - **Go deeper:** Switch to **Intermediate** for the `2×3` heatmap & Python demo, or **Advanced** for the variance proof, sinusoidal PE math, and KV-cache analysis.

## 8. Further Reading & Verified Research Sources

**Accessible Tutorials & Courses (Beginner–Intermediate):**
- [Hugging Face Transformers Audio & ASR Docs](https://huggingface.co/docs/transformers/tasks/asr) — Practical `WhisperForConditionalGeneration` workflows (`huggingface-transformers-docs`)

**Primary Research Papers (Advanced):**
- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) — Multi-head scaled dot-product attention & sinusoidal PE (`vaswani-2017`)
- [Listen, Attend and Spell (Chan et al., 2016)](https://arxiv.org/abs/1508.01211) — First end-to-end AED neural speech recognizer (`chan-las-2016`)
- [Robust Speech Recognition via Large-Scale Weak Supervision (Radford et al., 2022)](https://arxiv.org/abs/2212.04356) — Whisper architecture, weak supervision & multitask prompting (`whisper-2022`)
