# Chapter 22 — Decoupled Frontier TTS: CosyVoice ($S^3$) & MaskGCT

> **Chapter Goal:** Understand how modern 2024–2026 zero-shot speech synthesizers escape VALL-E's error accumulation and speaker-phoneme entanglement—studying **CosyVoice's Supervised Semantic Speech ($S^3$) Tokenizer** + Conditional Flow Matching ([Du et al., 2024](https://arxiv.org/abs/2407.05407)) alongside **MaskGCT's fully non-autoregressive cosine masked codec Transformer** ([Wang et al., 2024](https://arxiv.org/abs/2409.00750)), verifying semantic purity mathematically, tracing a **3-step cosine unmasking schedule $\gamma(t)$**, and inspecting `[B, T, D]` contracts (`labs/part_06/chapter_22_semantic_tts.py`).  
> **Code Module:** [`src/speech_ai/phase6_frontier/semantic_tts.py`](../../src/speech_ai/phase6_frontier/semantic_tts.py)  
> **Architecture Diagram:** [`diagrams/10-cosyvoice-maskgct.html`](../../diagrams/10-cosyvoice-maskgct.html)  
> **Interactive Notebook:** [`notebooks/06_frontier_speech_llms.ipynb`](../../notebooks/06_frontier_speech_llms.ipynb)

---

## Learning Objectives

By the end of Chapter 22, you can build and compare frontier decoupled TTS pipelines:

1. Why single-stage acoustic codec LMs (`VALL-E`, `Ch. 14`) conflate phonetics with speaker identity and suffer long-sequence AR exposure drift.
2. How **CosyVoice ($S^3$)** ([Du et al., 2024](https://arxiv.org/abs/2407.05407)) inserts a discrete VQ bottleneck inside the **middle of a supervised ASR Transformer**, forcing discrete tokens to carry **clean phonetic content** (`high phoneme purity`) while delegating speaker timbre strictly to Conditional Flow Matching (`Ch. 14`).
3. How **MaskGCT** ([Wang et al., 2024](https://arxiv.org/abs/2409.00750)) removes autoregressive decoding altogether via parallel Bernoulli training under cosine schedule $\gamma(t) = \cos(\pi t / 2)$ and multi-step **confidence-ranked iterative unmasking**.
4. How `compute_code_phoneme_separability` measures $H(\text{phoneme} \mid \text{code})$ and majority-phoneme purity numerically.

> **In Plain English (No Math Needed):**
> Older voice-cloning models tried to predict *words* and *voice timbre* tangled together one tiny token at a time — slow and prone to pronunciation slips. Both **CosyVoice** and **MaskGCT** fix this by **separating "what is said" from "who is speaking"**:
> - **CosyVoice ($S^3$):** Extracts clean "meaning/sound" codes from inside a speech recognizer (stripping away voice color), then uses smooth **Flow Matching** to paint the target speaker's voice onto it.
> - **MaskGCT:** Works like filling in a crossword puzzle in **parallel rounds** — guess the easiest blanks first, lock them in, and repeat until the whole clip is done in just a handful of passes!

---

## 1. CosyVoice & Supervised Semantic Speech ($S^3$) Tokenization

Recall why VALL-E (`Ch. 14`) can stumble on zero-shot pronunciation in cross-lingual prompts (like English + Telugu mixed turns): SoundStream / EnCodec codebooks are trained purely for **waveform reconstruction MSE**, so **Codebook `q = 0` mixes speaker pitch/timbre with phoneme identity**! An LLM sampling `q = 0` must simultaneously predict phrasing, text alignment, and acoustic color at every autoregressive step.

**CosyVoice ([diagrams/10-cosyvoice-maskgct.html](../../diagrams/10-cosyvoice-maskgct.html))** decouples *what is said* from *who is speaking* in two stages:

1. **Supervised Semantic Speech ($S^3$) Tokenizer (`SupervisedSemanticTokenizer`):**
   Take a supervised multilingual ASR encoder, insert a single VQ layer (`codebook_size = 4096` in production) right at the **middle encoder layer**, quantize via Straight-Through Estimator (`z_q = h_mid + (q - h_mid).detach()`), pass `z_q` through upper encoder layers $\to$ ASR CTC/AED loss!
   - *Why it works:* Because only discrete `S^3` codes pass through the bottleneck to predict text transcription, gradient descent **actively prunes away speaker identity and microphone reverb** from `h_mid` while maximizing phoneme separability!
2. **Text $\to S^3$ LM + Optimal-Transport Flow Matching:**
   - First, an LLM maps text tokens $\to S^3$ semantic codes cleanly (zero voice-timbre entanglement!).
   - Second, a speaker-conditioned **OT-CFM (`Ch. 14`)** Transformer transforms `(S³_tokens, x_prompt_speaker, target_emb)` directly into Mel spectrograms in `~8–16` ODE steps along the straight path
     $$x_t = \bigl(1 - (1 - \sigma_{\min}) t\bigr) x_0 + t x_1$$
     and renders audio via HiFi-GAN (`Ch. 12`)!

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch22-dec-title fig-ch22-dec-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch22-dec-title">Decoupled Frontier TTS: CosyVoice S^3 Flow vs MaskGCT Unmasking</title>
  <desc id="fig-ch22-dec-desc">Top row illustrates CosyVoice ASR-supervised S^3 semantic tokens conditioned alongside speaker embeddings inside Optimal-Transport Flow Matching; bottom row illustrates MaskGCT parallel cosine unmasking.</desc>
  <defs>
    <marker id="cm-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="cm-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge-accent" marker-end="url(#cm-arr-acc)" x1="252" y1="54" x2="298" y2="54"/>
  <line class="ef-edge" marker-end="url(#cm-arr)" x1="538" y1="54" x2="584" y2="54"/>
  <line class="ef-edge-accent" marker-end="url(#cm-arr-acc)" x1="252" y1="144" x2="298" y2="144"/>
  <line class="ef-edge" marker-end="url(#cm-arr)" x1="538" y1="144" x2="584" y2="144"/>
  <rect class="ef-card" x="16" y="18" width="236" height="72" rx="8"/>
  <text class="ef-eyebrow" x="134" y="38" text-anchor="middle">COSYVOICE · S^3 TOKENIZER</text>
  <text class="ef-title" x="134" y="58" text-anchor="middle">ASR Middle VQ Codes</text>
  <text class="ef-mono" x="134" y="76" text-anchor="middle">High purity; strips timbre</text>
  <rect class="ef-card-accent" x="302" y="18" width="236" height="72" rx="8"/>
  <text class="ef-eyebrow-accent" x="420" y="38" text-anchor="middle">DECOUPLED ACOUSTICS</text>
  <text class="ef-title" x="420" y="58" text-anchor="middle">OT-CFM + x_spk Prompt</text>
  <text class="ef-mono" x="420" y="76" text-anchor="middle">Continuous Mel ODE flow</text>
  <rect class="ef-card-link" x="588" y="18" width="216" height="72" rx="8"/>
  <text class="ef-title" x="696" y="52" text-anchor="middle">HiFi-GAN Synthesis</text>
  <text class="ef-mono" x="696" y="70" text-anchor="middle">24 kHz zero-shot voice</text>
  <rect class="ef-card" x="16" y="108" width="236" height="72" rx="8"/>
  <text class="ef-eyebrow" x="134" y="128" text-anchor="middle">MASKGCT · NON-AR</text>
  <text class="ef-title" x="134" y="148" text-anchor="middle">[Prompt ; gamma(t) MASK]</text>
  <text class="ef-mono" x="134" y="166" text-anchor="middle">gamma(t) = cos(pi*t / 2)</text>
  <rect class="ef-card-accent" x="302" y="108" width="236" height="72" rx="8"/>
  <text class="ef-eyebrow-accent" x="420" y="128" text-anchor="middle">PARALLEL TRANSFORMER</text>
  <text class="ef-title" x="420" y="148" text-anchor="middle">Confidence Unmasker</text>
  <text class="ef-mono" x="420" y="166" text-anchor="middle">Lock top conf; re-mask low</text>
  <rect class="ef-card-link" x="588" y="108" width="216" height="72" rx="8"/>
  <text class="ef-title" x="696" y="142" text-anchor="middle">0 Masks at Step S</text>
  <text class="ef-mono" x="696" y="160" text-anchor="middle">3-12 parallel passes</text>
</svg>
<figcaption><strong>Figure 22.1 — Two Frontier Zero-Shot Decoupling Paradigms:</strong> CosyVoice separates linguistic semantics via supervised <code>S^3</code> VQ before OT-CFM timbre synthesis, while MaskGCT eliminates sequential token-by-token generation completely via cosine confidence unmasking.</figcaption>
</figure>

<details class="quiz-answer">
<summary>Quantifying Why \(S^3\) Tokens Beat Acoustic Codes: Conditional Entropy \(H(P \mid C)\)</summary>
<div class="quiz-answer-body">
<p>In <code>compute_code_phoneme_separability</code>, let each codebook entry \(c\) group frames across multiple speakers speaking phonemes \(p \in \mathcal{P}\):</p>
\[H(P \mid C) = -\sum_{c} \frac{n_c}{N} \sum_{p} P(p \mid c)\log_2 P(p \mid c), \qquad \text{Purity}(C) = \frac{1}{N}\sum_{c} \max_p \operatorname{count}(c, p)\]
<p>Suppose <code>8</code> frames cover <code>3</code> phonemes <code>[0, 0, 1, 1, 2, 2, 0, 1]</code> spoken across <code>2</code> voices:</p>
<ul>
<li>If speaker-entangled acoustic VQ assigns code <code>1</code> to Speaker A and code <code>2</code> to Speaker B regardless of phoneme (<code>[1, 2, 1, 2, 1, 2, 1, 2]</code>), each bucket contains all phonemes nearly uniformly \(\implies \text{Purity} = \mathbf{0.50}\), \(H(P \mid C) = \mathbf{1.50\text{ bits}}\)!</li>
<li>When supervised <code>S^3</code> VQ clusters frames strictly by phoneme (<code>[10, 10, 22, 22, 31, 31, 10, 22]</code>), each discrete code maps unambiguously to one phoneme \(\implies \text{Purity} = \mathbf{1.00}\), \(H(P \mid C) = \mathbf{0.00\text{ bits}}\)!</li>
</ul>
</div>
</details>

---

## 2. MaskGCT: Zero-Shot Non-Autoregressive Masked Generative TTS

**MaskGCT** ([Wang et al., 2024](https://arxiv.org/abs/2409.00750)) takes decoupling one step further: **eliminate slow sequential AR decoding even for semantic tokens and acoustic codes!** Using a two-stage MaskGIT-style bidirectional codec Transformer:
- **Stage 1 (Text + Semantic Prompt $\to$ Semantic Tokens):** Predicts discrete semantic tokens in parallel given reference speech + target duration (`total_len`) via iterative unmasking.
- **Stage 2 (Semantic Tokens + Acoustic Prompt $\to$ Acoustic Codebooks):** Conditioned cleanly on semantic tokens, fills fine multi-layer acoustic codes in parallel!

### 2.1 Training Loss & Confidence-Ranked Iterative Unmasking (`MaskedGenerativeCodecModel`)

During **training**, sample continuous progress $t \sim \text{Uniform}(0, 1)$, evaluate the **cosine mask schedule**:

$$\gamma(t) = \cos\!\left(\frac{\pi t}{2}\right), \qquad t \in [0, 1]$$

Mask non-prompt target tokens independently with Bernoulli probability $p = \gamma(t)$ (replacing masked tokens with `[MASK] = code_vocab_size`) and minimize bidirectional Transformer cross-entropy strictly on the masked coordinates!

During **inference** over $S$ discrete steps ($s = 1, \dots, S$):
1. Initialize all $N_{\text{gen}}$ target positions (after fixed `prompt_codes`) to `[MASK]`.
2. Pass `[cond_ids; codes]` through the bidirectional Transformer once in parallel, producing probability distributions and confidence scores $c_i = P(y_i = \hat{y}_i)$ at every masked position (`fixed` positions keep confidence $+\infty$).
3. Compute the exact target mask budget $k_{\text{mask}}^{(s)} = \bigl\lfloor N_{\text{gen}} \cdot \gamma(s / S) \bigr\rfloor$, lock the $N_{\text{gen}} - k_{\text{mask}}^{(s)}$ **highest-confidence** positions, and re-mask the $k_{\text{mask}}^{(s)}$ lowest-confidence positions for refinement on step $s + 1$!

### 2.2 Worked Numerical Hand-Trace: 3-Step Cosine Schedule Unmasking ($N = 8$)

Suppose `MaskedGenerativeCodecModel.generate(..., target_len=8, n_steps=3)` generates $N_{\text{gen}} = 8$ codec positions (`idx 0..7`) with zero prompt overlap:

| Inference Step | Normalized $t = s / 3$ | Schedule $\gamma(t) = \cos(\pi t / 2)$ | Re-Masked Budget $\lfloor 8 \cdot \gamma(t) \rfloor$ | Newly Locked Tokens | Suppose Lowest-Confidence Indices Re-Masked (`[MASK]`) |
|---|---|---|---|---|---|
| **Init (`s = 0`)** | `0.0000` | **`1.0000`** | **`8`** | `0` | `[0, 1, 2, 3, 4, 5, 6, 7]` (all `8` masked) |
| **Step `s = 1`** | `0.3333` | $\cos(\pi/6) = \mathbf{0.8660}$ | $\lfloor 8 \times 0.8660 \rfloor = \mathbf{6}$ | **`2` locked!** | Suppose confidences `[0.91, 0.42, 0.38, 0.89, 0.55, 0.61, 0.30, 0.72]` $\to$ locks `idx 0, 3`, re-masks lowest `6` |
| **Step `s = 2`** | `0.6667` | $\cos(\pi/3) = \mathbf{0.5000}$ | $\lfloor 8 \times 0.5000 \rfloor = \mathbf{4}$ | **`2` more (`4` total)** | Locks top `2` among remaining `6` (keeping `idx 0, 3` at `conf = +inf`), re-masks lowest `4` |
| **Step `s = 3`** | `1.0000` | $\cos(\pi/2) = \mathbf{0.0000}$ | $\mathbf{0}$ | **`4` more (`8/8` done!)** | **Zero `[MASK]` remaining!** All `8` positions finalized in just `3` parallel forward passes! |

Compare **`3` sequential refinement iterations** (fixing the number of sequential decoder passes regardless of clip length!) vs. VALL-E's **`T + 7 = 307` sequential passes** (or **`8 × T = 2,400` calls** in a flat single-stream AR codec LM for a `4`-second clip at `75 Hz`)! *Note the exact algorithmic distinction: a fixed iteration count avoids length-linear sequential steps, whereas per-pass Transformer attention/MLP compute and KV memory still grow with sequence length $T$!*

---

## 3. Tensor Shape Contract (`src/speech_ai/phase6_frontier/semantic_tts.py`)

| Module / Function | Input Shapes | Output Shapes / Keys | Frontier Architectural Role |
|---|---|---|---|
| **`SupervisedSemanticTokenizer`** | `mel [B, n_mels, T]` | `h_mid [B, T', D]`, `semantic_codes [B, T']`, `asr_logits [B, T', V_txt]` | Stride-2 stem $\to$ bottom encoder $\to$ STE VQ bottleneck $\to$ top encoder + CTC supervision |
| **`compute_code_phoneme_separability`** | `codes [B, T]`, `phonemes [B, T]` | `{"phoneme_purity", "conditional_entropy_bits", "unique_codes"}` | Audits phonetic separability vs. acoustic entanglement |
| **`MaskedGenerativeCodecModel.mask_for_training`** | `target_codes [B, L_t]`, `t [B]` | `masked_input [B, L_t]`, `mask [B, L_t]`, `t [B]` | Parallel Bernoulli masking at rate $\gamma(t) = \cos(\pi t / 2)$ |
| **`MaskedGenerativeCodecModel.generate`** | `cond_ids [B, L_c]`, `target_len`, `n_steps` | `(codes [B, target_len], history: list[dict])` | Parallel confidence-ranked iterative unmasking (`0` masks left at step `n_steps`) |

---

## 4. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase6_frontier/semantic_tts.py`](../../src/speech_ai/phase6_frontier/semantic_tts.py) and run the frontier TTS lab verifying `S^3` phoneme separability and MaskGCT unmasking convergence:

```bash
uv run python labs/part_06/chapter_22_semantic_tts.py --demo
```

---

## 5. Guided Exercises

1. **Verifying Phonetic Separability Advantage:** Run `SupervisedSemanticTokenizer` before and after `25` synthetic CTC gradient steps on mixed multi-speaker phoneme Mels, tracking `phoneme_purity` and `conditional_entropy_bits` via `compute_code_phoneme_separability`.
2. **Cosine vs. Linear Schedule Sweep:** Override `gamma(t)` with a linear schedule `1 - t` inside `MaskedGenerativeCodecModel.generate(..., n_steps=8)` and compare how early steps allocate masked tokens (`linear` drops aggressively at `s=1` vs. `cosine`'s careful slow start $\cos(\pi/16) = 0.9808$).
3. **Zero-Shot Duration Prompting:** Pass a `4`-token `prompt_codes` prefix into `generate(..., prompt_codes=..., target_len=16)` and assert prompt indices `0..3` remain untouched (`exact equality`) across every unmasking iteration.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why do unsupervised acoustic codecs like EnCodec or SoundStream struggle when used directly inside single-stage TTS LLMs?  
   **A:** Unsupervised reconstruction VQ packs acoustic variance (speaker pitch, room noise, recording channel) into early codebooks alongside phonetic structure, forcing the autoregressive LLM to jointly predict speaker acoustics and text content.
2. **Q:** How does CosyVoice's $S^3$ tokenizer guarantee that discrete codes remain speaker-invariant and phonetically clean?  
   **A:** By inserting the Vector Quantizer inside the middle of a **supervised ASR Transformer** trained on transcription cross-entropy/CTC—any speaker information passing the bottleneck helps nothing on text supervision and is compressed away.
3. **Q:** Once CosyVoice generates clean $S^3$ semantic tokens, how does it re-inject a zero-shot target speaker's voice timbre?  
   **A:** A downstream Conditional Flow Matching (`OT-CFM`) model consumes `[S^3_tokens, speaker_embedding, reference_mel_prompt]` and integrates the Mel spectrogram straight from Gaussian noise (`Ch. 14`).
4. **Q:** Why does MaskGCT compute cross-entropy loss *only* on masked positions `[mask]` during training?  
   **A:** Visible unmasked tokens already appear directly in the bidirectional Transformer's input sequence; predicting them would learn a trivial identity shortcut rather than contextual generative infilling.
5. **Q:** Why does MaskGCT lock previously unmasked tokens (`conf = +inf`) while re-masking only low-confidence predictions?  
   **A:** Freezing high-confidence anchors builds a coherent prosodic skeleton step-by-step so subsequent bidirectional passes refine ambiguous transitions rather than oscillating randomly.
6. **Q:** Why is cosine schedule $\gamma(t) = \cos(\pi t / 2)$ preferred over linear $1 - t$ during early generation steps?  
   **A:** Near $t = 0$, $\cos(\pi t / 2)$ decreases slowly (derivative $\approx 0$), locking only a handful of ultra-confident anchor tokens cleanly before rapidly filling medium-confidence spans once global context exists.
7. **Q:** What architectural constraint enables MaskGCT to achieve zero-shot voice cloning without an explicit phoneme duration predictor (`Ch. 11`)?  
   **A:** Concatenating unmasked reference prompt tokens directly before `[MASK]` target spans lets bidirectional self-attention attend freely across prompt timbre, speaking rate, and target text length simultaneously.
8. **Q:** How does MaskGCT differ fundamentally from FastSpeech 2 (`Ch. 11`) even though both are non-autoregressive?  
   **A:** FastSpeech 2 maps phonemes to deterministic regression Mels (`MSE/L1`, leading to over-smoothing), whereas MaskGCT models sharp multimodal speech distributions iteratively over discrete codec spaces via iterative parallel sampling.
9. **Q:** *(Calculation — Cosine Re-Masking Schedule on $N = 100$ Codec Frames)* Compute the exact remaining masked token count $\lfloor N \cdot \gamma(s / S) \rfloor$ across a **`S = 4`-step** MaskGCT rollout for $N = 100$ frames ($s = 1, 2, 3, 4$).  
   **A:**
   - Step 1 ($t = 0.25$): $\gamma(0.25) = \cos(\pi/8) \approx 0.9239 \implies \lfloor 100 \times 0.9239 \rfloor = \mathbf{92}$ masked (`8` tokens locked).
   - Step 2 ($t = 0.50$): $\gamma(0.50) = \cos(\pi/4) \approx 0.7071 \implies \lfloor 100 \times 0.7071 \rfloor = \mathbf{70}$ masked (`22` more locked).
   - Step 3 ($t = 0.75$): $\gamma(0.75) = \cos(3\pi/8) \approx 0.3827 \implies \lfloor 100 \times 0.3827 \rfloor = \mathbf{38}$ masked (`32` more locked).
   - Step 4 ($t = 1.00$): $\gamma(1.00) = \cos(\pi/2) = 0.0000 \implies \mathbf{0}$ masked (remaining `38` tokens locked; `100/100` complete in just `4` passes!).
10. **Q:** *(Calculation — Phonetic Purity vs. Conditional Entropy)* Suppose a discrete codebook with `10` frames assigns `code A` to `4` `/p/` frames and `1` `/b/` frame, and `code B` to `5` `/k/` frames. Compute `phoneme_purity` and conditional entropy $H(P \mid C)$.  
    **A:** Total hits across majority phonemes $= \max(4, 1) + 5 = 9$, so $\text{Purity} = 9 / 10 = \mathbf{0.90}$. Bucket B is pure ($H_B = 0$), while bucket A has distribution $(0.8, 0.2)$ giving $H_A = -(0.8\log_2 0.8 + 0.2\log_2 0.2) \approx 0.7219\text{ bits}$. Weighted conditional entropy is $H(P \mid C) = 0.5 \times 0.7219 + 0.5 \times 0 = \mathbf{0.3610\text{ bits}}$.

---

## 7. Verified Primary Sources

- [Du et al. (2024) — CosyVoice: A Scalable Multilingual Zero-shot Text-to-speech Synthesizer based on Supervised Semantic Tokens](https://arxiv.org/abs/2407.05407) (`cosyvoice-2024`)
- [Wang et al. (2024) — MaskGCT: Zero-Shot Text-to-Speech with Masked Generative Codec Transformer](https://arxiv.org/abs/2409.00750) (`maskgct-2024`)
- [Lipman et al. (2022) — Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) (`flowmatching-2022`)
- [Wang et al. (2023) — Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers (VALL-E)](https://arxiv.org/abs/2301.02111) (`valle-2023`)
