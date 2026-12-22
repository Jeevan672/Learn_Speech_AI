# Chapter 23 — Full-Duplex Speech-LLMs: Moshi, Mimi Split-RVQ & Indic Adaptation

> **Chapter Goal:** Tear down the turn-taking cascade (`VAD -> ASR -> LLM -> TTS` from `Ch. 20`) and build true **full-duplex speech-to-speech dialogue (`~160–200 ms` theoretical turn latency, overlapping interruptions & backchannels)**—implementing Kyutai's **Mimi Causal Split-RVQ codec (`12.5 Hz` / `1.1 kbps`)**, **Dual-Stream Temporal + Depth Transformer LM**, **Inner Monologue text-audio prefix alignment** ([Défossez et al., 2024](https://arxiv.org/abs/2410.00037)), and **Indic Devanagari/Telugu SentencePiece alignment** (`labs/part_06/chapter_23_full_duplex.py`).  
> **Code Module:** [`src/speech_ai/phase6_frontier/full_duplex.py`](../../src/speech_ai/phase6_frontier/full_duplex.py)  
> **Architecture Diagram:** [`diagrams/11-moshi-mimi.html`](../../diagrams/11-moshi-mimi.html)  
> **Interactive Notebook:** [`notebooks/06_frontier_speech_llms.ipynb`](../../notebooks/06_frontier_speech_llms.ipynb)

---

## Learning Objectives

By the end of Chapter 23, you can engineer full-duplex speech-to-speech foundation models:

1. Why cascaded turn-taking agents (`VAD + ASR + LLM + TTS`, `Ch. 20`) struggle with natural human interruptions, simultaneous backchannels (`"mm-hmm"`), and endpoint hangover pauses (`>= 300–700 ms`).
2. How **Mimi** ([Défossez et al., 2024](https://arxiv.org/abs/2410.00037)) runs causal strided compression down to **`12.5 Hz` (`80 ms` per frame)** while using **Split-RVQ** (`Q0` SSL-distilled semantic branch + parallel `Q1..Q7` acoustic residual stack) at exact **`1.1 kbps`**.
3. How **Moshi** runs a large causal **Temporal Transformer** across `80 ms` frames simultaneously reading `user_audio`, `system_audio`, and **Inner Monologue** text, plus a fast **Depth Transformer** modeling `K` codebook sub-steps within each single frame.
4. Why naive English byte-level Inner Monologue breaks under **Hindi & Telugu speech** (`3×` UTF-8 byte expansion outruns `12.5 Hz` audio slots!)—and how **Indic SentencePiece subwords** restore clean synchronous text-audio alignment!

> **In Plain English (No Math Needed):**
> Traditional voice assistants work like a **walkie-talkie**: wait for you to stop → transcribe → think → speak. **Full-duplex models like Moshi** work like a **real phone call** — listening and speaking *at the same time*, able to laugh, pause, or pause naturally when interrupted.
> - **Mimi codec (`12.5 Hz`):** Packs audio into ultra-compact ticks (just `12.5` ticks per second, `~1.1 kbps`), keeping meaning cleanly in the first layer and fine voice detail in the rest.
> - **Inner Monologue & Indic tip:** The model silently thinks in text tokens right alongside its voice — and using a Hindi/Telugu-friendly tokenizer stops text tokens from lagging behind audio ticks.

---

## 1. Mimi: Causal Streaming Split-RVQ at `12.5 Hz` (`1.1 kbps`)

Recall `EnCodec` (`Ch. 14`): `75 Hz` frames (`13.3 ms` step) $\times 8$ codebooks $\times 10$ bits = `6.0 kbps`—and non-causal convolutions look ahead, while naive sequential RVQ scatters semantics across codebooks!

**Mimi ([diagrams/11-moshi-mimi.html](../../diagrams/11-moshi-mimi.html))** solves both sequence length (critical for feeding a `7B`-scale LLM KV cache!) and semantic/acoustic decoupling simultaneously (`MimiStyleSplitRVQ` in [`full_duplex.py`](../../src/speech_ai/phase6_frontier/full_duplex.py)):

1. **Ultra-Low `12.5 Hz` Temporal Grid:** Causal Conv/Transformer downsampling compresses `24 kHz` raw audio cleanly by **`1920×` (`24,000 / 1,920 = 12.5 frames/s`)**, making every time step exactly **`80 ms`**—matching human syllable perception rhythm while shrinking LLM context `6×` relative to `75 Hz` EnCodec!
2. **Causal Left-Padding (`k - 1, 0`) Streaming:** Every convolution (`Ch. 9`) and Transformer block is strictly causal, keeping codec encoding latency bounded strictly inside **`1` frame (`80 ms`)**.
3. **Split-RVQ Architecture (Distilled Semantic `Q0` vs. Residual Acoustic `Q1..Q7`):**
   - **Semantic Quantizer (`Q0`):** Single codebook (`V = 2048`, `11 bits`) projected from latent $h_t$ and explicitly aligned via cosine similarity loss (`distill_loss = 1 - cos(z_sem, teacher_ssl)`) toward a pretrained SSL speech representation (`WavLM`), isolating **spoken words cleanly inside `Q0`**!
   - **Acoustic Residual Stack (`Q1..Q7`):** `7` sequential RVQ codebooks (`V = 2048` each) modeling residual acoustic structure—timbre, pitch contour, room coloration—whose sum reconstructs natural audio via causal ConvTranspose synthesis: $z_q = z_{q,\text{sem}} + z_{q,\text{ac}}$.

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch23-dp-title fig-ch23-dp-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch23-dp-title">Moshi and Mimi Full-Duplex Dual-Stream Temporal and Depth Architecture</title>
  <desc id="fig-ch23-dp-desc">Simultaneous user and assistant 12.5 Hz Mimi Split-RVQ tokens fuse into a causal Temporal Transformer predicting Inner Monologue text tokens followed by a per-frame Depth Transformer generating Q0 to Q7 audio codes.</desc>
  <defs>
    <marker id="dp-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="dp-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#dp-arr)" x1="184" y1="54" x2="232" y2="82"/>
  <line class="ef-edge" marker-end="url(#dp-arr)" x1="184" y1="142" x2="232" y2="112"/>
  <line class="ef-edge-accent" marker-end="url(#dp-arr-acc)" x1="408" y1="98" x2="452" y2="98"/>
  <line class="ef-edge" marker-end="url(#dp-arr)" x1="628" y1="68" x2="664" y2="54"/>
  <line class="ef-edge-accent" marker-end="url(#dp-arr-acc)" x1="628" y1="126" x2="664" y2="142"/>
  <rect class="ef-card" x="16" y="20" width="168" height="64" rx="8"/>
  <text class="ef-eyebrow" x="100" y="40" text-anchor="middle">USER + SYS MIMI</text>
  <text class="ef-title" x="100" y="60" text-anchor="middle">Q0 Sem + Q1..7 AC</text>
  <rect class="ef-card-link" x="16" y="114" width="168" height="64" rx="8"/>
  <text class="ef-eyebrow-link" x="100" y="134" text-anchor="middle">INNER MONOLOGUE</text>
  <text class="ef-title" x="100" y="154" text-anchor="middle">Text Prefix W_t</text>
  <rect class="ef-card" x="232" y="56" width="176" height="84" rx="8"/>
  <text class="ef-eyebrow" x="320" y="78" text-anchor="middle">CAUSAL 12.5 HZ</text>
  <text class="ef-title" x="320" y="100" text-anchor="middle">Temporal LM</text>
  <text class="ef-mono" x="320" y="120" text-anchor="middle">usr + sys parallel sum</text>
  <rect class="ef-card-accent" x="452" y="56" width="176" height="84" rx="8"/>
  <text class="ef-eyebrow-accent" x="540" y="78" text-anchor="middle">INTRA-FRAME AR</text>
  <text class="ef-title" x="540" y="100" text-anchor="middle">Depth LM</text>
  <text class="ef-mono" x="540" y="120" text-anchor="middle">sub-steps Q0 -&gt; Q7</text>
  <rect class="ef-card-link" x="664" y="20" width="140" height="64" rx="8"/>
  <text class="ef-eyebrow-link" x="734" y="40" text-anchor="middle">TEXT STREAM</text>
  <text class="ef-title" x="734" y="60" text-anchor="middle">Indic SP Tokens</text>
  <rect class="ef-card" x="664" y="114" width="140" height="64" rx="8"/>
  <text class="ef-eyebrow" x="734" y="134" text-anchor="middle">AUDIO STREAM</text>
  <text class="ef-title" x="734" y="154" text-anchor="middle">160 ms Duplex Out</text>
</svg>
<figcaption><strong>Figure 23.1 — Full-Duplex Moshi &amp; Mimi Streaming Loop:</strong> Continuous <code>80 ms</code> user and assistant audio frames enter one causal Temporal Transformer together—emitting Inner Monologue text tokens immediately ahead of delayed intra-frame Depth audio synthesis.</figcaption>
</figure>

### 1.1 Exact `12.5 Hz` Bitrate & Latency Budget Calculation (`DuplexBudget`)

Check every digit of Mimi's compression and Moshi's `160 ms` real-time floor ([Défossez et al., 2024](https://arxiv.org/abs/2410.00037)):

| Metric / Branch | Formula | Exact Value | Notes |
|---|---|---|---|
| **Frame Duration $\Delta t$** | $1{,}000 / f_{\text{frame}} = 1{,}000 / 12.5$ | **`80.0 ms`** | `1920` samples at `24 kHz` |
| **Bits per Codebook Token** | $\log_2(V) = \log_2(2{,}048)$ | **`11 bits`** | Identical across `Q0` and `Q1..Q7` |
| **Semantic Stream (`Q0`)** | $12.5\text{ Hz} \times 1 \times 11\text{ bits}$ | **`137.5 bps`** | SSL-distilled linguistic stream |
| **Acoustic Stream (`Q1..Q7`)** | $12.5\text{ Hz} \times 7 \times 11\text{ bits}$ | **`962.5 bps`** | Fine residual vocal/prosody stack |
| **Total Codec Bitrate (`8` Qs)** | $137.5 + 962.5 = 12.5 \times 8 \times 11$ | **`1,100 bps` (`1.1 kbps`)** | **`349.1×` compression** vs. `384 kbps` `24 kHz` 16-bit PCM! |
| **Theoretical Full-Duplex Floor** | $\Delta t \times (1 + \tau_{\text{delay}}) = 80 \times (1 + 1)$ | **`160.0 ms`** | `1` causal codec frame (`80 ms`) + `1`-frame acoustic delay (`80 ms`); GPU compute brings total to `~200 ms` |

---

## 2. Moshi Dual-Stream Architecture & Inner Monologue

Compare Chapter 20's cascaded voice bot (`VAD -> ASR -> LLM -> TTS`, blind to overlapping speech whenever TTS speaks!) against **Moshi (`DualStreamTemporalDepthLM`)**:

### 2.1 Simultaneous Parallel User + System Streams (Zero VAD Gate!)

At every `80 ms` tick $t = 0, 1, \dots, T-1$:
1. The **user stream** (`user_audio_codes [B, K, T]`) arrives continuously—even while the system is actively speaking!
2. Inside `DualStreamTemporalDepthLM.forward`, the **system stream** (`system_text_ids [B, T]` and `system_audio_codes [B, K, T]`) is shifted **strictly right by `1` frame** (`bos_text_id=0` / `pad_audio_id=0` at `t=0`) before entering the **Temporal Transformer** so frame $t$ cannot leak target system text/audio tokens into `text_logits[:, t]` or `h_temporal[:, t]`!
3. At each step $t$, embeddings from **observed user audio at $t$** plus **previous-step system state ($t - 1$)** sum cleanly at the **Temporal Transformer** input:

$$e_t = E_{\text{text}}(w_{t-1}^{\text{sys}}) + \sum_{q=0}^{K-1} E_{q}^{\text{sys}}(a_{q,t-1}^{\text{sys}}) + \sum_{q=0}^{K-1} E_{q}^{\text{usr}}(a_{q,t}^{\text{usr}})$$

Because $e_t$ listens simultaneously to user audio tokens $a_{:,t}^{\text{usr}}$ while generating system tokens $a_{:,t}^{\text{sys}}$, interrupting mid-sentence (`barge-in`) or outputting natural conversational backchannels happens **end-to-end inside Transformer self-attention weights** with zero brittle silence-timeout heuristics!

### 2.2 Temporal vs. Depth Hierarchy & Inner Monologue Acoustic Delay

How can Moshi generate `1 text token + 8 audio codebooks = 9 tokens` per `80 ms` frame without collapsing sequence throughput `9×` or degrading acoustic reasoning?

- **Causal Temporal Transformer (`7B` scale in production):** Runs **once per `80 ms` frame** across dialogue time `t = 0 .. T - 1` using strict causal attention (`triu(..., diagonal=1) -> -inf`). Predicts hidden state $h_t^{\text{temp}}$ and **Inner Monologue next text token** $\hat{w}_t = \operatorname{text\_head}(h_t^{\text{temp}})$!
- **Causal Depth Transformer (Small, runs per-frame):** Inside frame $t$ alone, unfolds `[h_t^temp + text_t, q_0, ..., q_{K-2}]` across **$K$ intra-frame sub-steps**, autoregressively capturing hierarchical cross-codebook dependencies (`Q0 -> Q1 -> ... -> Q7`)!
- **Inner Monologue & Acoustic Delay (`align_text_audio_delay`):** By shifting acoustic detail codebooks `Q1..Q7` right by **$\tau_{\text{delay}} = 1$ frame (`80 ms`)** behind `Inner Monologue` text & `Q0` semantic codes, Moshi literally "thinks the exact spoken word in text first" at $t$ before committing fine vocal timbre $a_{1..7, t+1}$ at $t + 1$! This reduces hallucinated pronunciation dramatically while capping algorithmic lookahead strictly at `80 + 80 = 160 ms`.

<details class="quiz-answer">
<summary>Checking Strict Temporal Causality Without VAD Delay</summary>
<div class="quiz-answer-body">
<p>In <code>DualStreamTemporalDepthLM</code>:</p>
<ol>
<li>Every Temporal self-attention layer applies upper-triangular mask \(-\infty\) for queries \(t &lt; s\).</li>
<li>The Depth Transformer flattens batch and frame axes together into <code>[B * T, K, d_depth]</code>—sharing <em>zero</em> cross-frame attention keys or queries!</li>
</ol>
<p>Perturbing arbitrary future user barge-in frames <code>user_audio_codes[:, :, t &gt;= t_cut]</code> produces <strong>exact <code>0.0</code> max logit difference</strong> across both <code>text_logits[:, :t_cut]</code> and <code>audio_logits[:, :, :t_cut]</code>. Furthermore, because Temporal inputs are shifted right by 1 step, perturbing target <code>system_text_ids[:, t]</code> or <code>system_audio_codes[:, :, t]</code> leaves <code>text_logits[:, t]</code> unchanged (and perturbing <code>system_audio_codes[:, q:, t]</code> leaves <code>audio_logits[:, :q+1, t]</code> unchanged) with zero same-frame target leakage!</p>
</div>
</details>

---

## 3. Indic Full-Duplex Adaptation (`en` / `hi` / `te`)

Suppose you deploy a Moshi-style model unchanged—using an **English-heavy GPT/Llama byte-fallback BPE tokenizer (`Ch. 7`, `Ch. 8`)**—on live **Hindi or Telugu** full-duplex conversations! Watch what breaks on `12.5 Hz` synchronous time-aligned slots:

1. **The `3×` UTF-8 Byte Lag Trap (`Ch. 7–8`):**
   - Look at Telugu `"నమస్కారం"` spoken quickly across **`0.8 s` (`10` frames at `12.5 Hz`)**:
     - Under naive **unmerged UTF-8 bytes** (the upper bound before learned byte-BPE merges), `"నమస్కారం"` contains `8` Unicode scalars totaling **`24` raw UTF-8 bytes** (`2.40` bytes per `80 ms` slot)! While an actual byte-BPE tokenizer merges frequent byte pairs below raw byte count, an English-centric tokenizer lacking Indic merges still stretches Indic words far past Moshi's **1 text slot (`<pad>` or subword) per `80 ms` frame**, risking text-audio desynchronization—so measure token density on your exact target tokenizer!
   - Under an **Indic-balanced SentencePiece Unigram vocabulary** (`64k` vocab tuned jointly on EN + HI + TE scripts, [`kudo-sentencepiece-2018`](https://arxiv.org/abs/1808.06226)):
     - `"నమస్కారం"` compresses cleanly to **`1–2` subword tokens** (`<= 0.20 tokens/frame`!), leaving generous `<pad>` breathing frames between spoken syllables—just like English!
2. **NFC Canonical Normalization Before Inner Monologue Loss (`Ch. 8`):**
   - Mixed `hi-en` / `te-en` dialogue logs containing composition-excluded `क़` (`U+0915 + U+093C`) or split Telugu vowels `కై` (`U+0C15 + U+0C48`) MUST pass `unicodedata.normalize("NFC", text)` before SentencePiece tokenization so acoustic `Q0` never aligns ambiguously to competing Unicode decompositions.
3. **Code-Switched Acoustic Delay Tuning:** Bilingual Indian speakers switch effortlessly mid-clause (`"hello నమస్కారం..."` at `~5–7` syllables/sec); keeping `Q0` semantic codes SSL-distilled on **multilingual representations (`XLS-R` / `MMS` / polyglot `WavLM`)** prevents English-only `Q0` clusters from collapsing retroflex Hindi `ट/ठ` and Telugu `ట/డ` into generic English alveolar stops!

---

## 4. Tensor Shape Contract (`src/speech_ai/phase6_frontier/full_duplex.py`)

| Module / Helper | Input Shapes | Output Shapes / Keys | Causal / Streaming Contract |
|---|---|---|---|
| **`MimiStyleSplitRVQ`** | `z [B, in_dim, T]` | `z_q [B, D, T]`, `semantic_codes [B, 1, T]`, `acoustic_codes [B, N_ac, T]`, `all_codes [B, 1+N_ac, T]` | Causal `(k-1, 0)` Conv + `Q0` cosine SSL distillation + residual `Q1..Q7` |
| **`align_text_audio_delay`** | `audio_codes [B, K, T]` | `delayed_codes [B, K, T]` | Shifts acoustic `Q1..Q_{K-1}` right by `delay_frames` behind `Q0` / text |
| **`DualStreamTemporalDepthLM`** | `sys_txt [B, T]`, `sys_aud [B, K, T]`, `usr_aud [B, K, T]` | `h_temporal [B, T, D_t]`, `text_logits [B, T, V_t]`, `audio_logits [B, K, T, V_a]` | Causal Temporal attention along `T`; causal Depth sub-steps per frame `t` |
| **`DuplexBudget`** | Codec hyperparameters | `12.5 Hz`, `80 ms`, `1.1 kbps`, `160 ms` floor | Exact semantic/acoustic bitrate & lookahead latency metrics |

---

## 5. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase6_frontier/full_duplex.py`](../../src/speech_ai/phase6_frontier/full_duplex.py) and execute Chapter 23's full-duplex lab verifying Mimi `1.1 kbps` split-RVQ bitrates, `0.0` future-frame leakage across dual streams, and Indic subword vs. byte-BPE alignment rates:

```bash
uv run python labs/part_06/chapter_23_full_duplex.py --demo
```

---

## 6. Guided Exercises

1. **Multi-Rate Bitrate Scaling Sweep:** Evaluate `MimiStyleSplitRVQ.bitrate_breakdown()` across `frame_rate_hz in [12.5, 25.0, 50.0]` and `n_acoustic_q in [3, 7, 15]` and compare total `kbps` against PCM (`384 kbps` at `24 kHz` 16-bit).
2. **Acoustic Delay Shifting Inspection:** Call `align_text_audio_delay(codes, delay_frames=1, pad_id=0)` on a `4 × 6` integer codebook grid and verify row `q = 0` stays unshifted while rows `q >= 1` prepend `pad_id` at `t = 0`.
3. **Zero Barge-In Future Leakage Audit:** Pass alternating user barge-in spikes at `t >= 6` into `DualStreamTemporalDepthLM` and assert `max(|text_logits[:, :6]_clean - text_logits[:, :6]_barge_in|) == 0.0`.

---

## 7. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can a cascaded `VAD -> ASR -> LLM -> TTS` voice pipeline never truly duplicate natural human interruptions without specialized hacks?  
   **A:** A strict silence-based VAD gate forces turn serialization (the bot finishes listening before ASR/LLM/TTS runs), missing overlapping user backchannels (`"yes, right"`) and adding accumulated endpoint + generation wait times (`300–700+ ms`).
2. **Q:** How does Moshi model simultaneous user and assistant audio without turn-taking VAD?  
   **A:** Both streams run continuously side-by-side in parallel tracks fed every `80 ms` into the same Temporal Transformer, letting self-attention hear user overlap immediately while generating system output tokens.
3. **Q:** Why does Mimi compress audio all the way down to `12.5 Hz` (`80 ms` frames) rather than `75 Hz` (`EnCodec`)?  
   **A:** At `12.5 Hz`, `10` seconds of dialogue spans only `125` temporal frames instead of `750`, cutting the Temporal Transformer's KV-cache footprint and sequence computation `6×` while aligning smoothly with word/syllable cadence.
4. **Q:** What is the functional difference between Codebook `0` and Codebooks `1..7` in Mimi's Split-RVQ?  
   **A:** Codebook `0` is explicitly cosine-distilled toward a pretrained SSL speech encoder (`WavLM`) so it isolates linguistic semantics, while Codebooks `1..7` act as residual acoustic quantizers recovering speaker timbre and audio texture.
5. **Q:** How does the Depth Transformer complement the Temporal Transformer inside Moshi?  
   **A:** Running a massive Temporal Transformer once per frame (`12.5 Hz`) captures long-range conversation semantics cheaply, while a tiny fast Depth Transformer unrolls `K` sub-steps *within* each individual frame to model conditional correlations across codebooks `Q0..Q7`.
6. **Q:** What does Inner Monologue (`system_text_ids` + `acoustic_delay_frames >= 1`) accomplish?  
   **A:** It forces Moshi to predict its own time-aligned spoken text token *before* generating the delayed fine acoustic codebooks (`Q1..Q7`), stabilizing reasoning, spelling, and factual consistency.
7. **Q:** Why must semantic distillation (`Q0`) in an Indic full-duplex model use multilingual SSL teachers rather than English-only teachers?  
   **A:** An English-only SSL teacher poorly separates Hindi/Telugu retroflexes, aspirates, and geminate length contrasts, losing phonetic fidelity inside `Q0` before acoustic refinement even runs.
8. **Q:** Why does naive byte-level Inner Monologue fail on spoken Hindi and Telugu dialogue?  
   **A:** Devanagari and Telugu characters expand into `3` UTF-8 bytes per scalar (`~2.4+` bytes per `80 ms` audio frame), outrunning Moshi's `1`-text-token-per-frame slot budget; a shared EN/HI/TE SentencePiece Unigram tokenizer keeps subword density comfortably below `1` token/frame.
9. **Q:** *(Calculation — Mimi Split-RVQ Bitrate & Total Compression Ratio)* Verify exact bitrate (in `bps` and `kbps`) of Mimi at `12.5 Hz`, `1` semantic + `7` acoustic codebooks, each of size `V = 2048`. Compute its compression ratio relative to uncompressed `24 kHz`, `16`-bit mono PCM audio.  
   **A:** Each codebook entry requires $\log_2(2{,}048) = 11\text{ bits}$. Across `8` codebooks at `12.5 Hz`:  
   - Semantic `Q0`: $12.5 \times 1 \times 11 = \mathbf{137.5\text{ bps}}$  
   - Acoustic `Q1..Q7`: $12.5 \times 7 \times 11 = \mathbf{962.5\text{ bps}}$  
   - **Total:** $137.5 + 962.5 = \mathbf{1{,}100\text{ bps}} = \mathbf{1.1\text{ kbps}}$.  
   Uncompressed `24 kHz`, `16`-bit PCM uses $24{,}000 \times 16 = 384{,}000\text{ bps}$ (`384 kbps`), yielding compression ratio $\frac{384{,}000}{1{,}100} = \mathbf{349.1\times}$!
10. **Q:** *(Calculation — Frame Latency & Indic Inner Monologue Slot Budget)* Under `12.5 Hz` Mimi frames (`80 ms` causal frame + `2`-frame acoustic delay) plus `35 ms` GPU forward latency, compute theoretical end-to-end duplex latency. If a Telugu phrase `"నమస్కారం అండి"` (`13` Unicode scalars, `37` UTF-8 bytes) spans `1.2 s` of speech, compare text tokens/frame under unmerged raw UTF-8 bytes (upper bound before learned BPE merges) vs. a `3`-token Telugu SentencePiece encoding.  
    **A:** Total theoretical duplex latency $= 80\text{ ms} + (2 \times 80\text{ ms}) + 35\text{ ms} = 240 + 35 = \mathbf{275\text{ ms}}$ (or **`160 ms`** algorithmic floor at `1`-frame delay before GPU compute). Over `1.2 s × 12.5 Hz = 15` audio frames:  
    - Unmerged UTF-8 bytes require $37 / 15 = \mathbf{2.47\text{ slots/frame}}$ (illustrating why an English-centric tokenizer without native Indic merges overflows single-slot frames; verify on your exact tokenizer!)  
    - SentencePiece (`3` subwords) requires $3 / 15 = \mathbf{0.20\text{ tokens/frame}}$ (fits cleanly inside `12.5 Hz` Inner Monologue alignment with `12` `<pad>` idle frames).

---

## 8. Verified Primary Sources

- [Défossez et al. (2024) — Moshi: a speech-text foundation model for real-time dialogue (Kyutai / Mimi Split-RVQ)](https://arxiv.org/abs/2410.00037) (`moshi-2024`)
- [Défossez et al. (2022) — High Fidelity Neural Audio Compression (EnCodec)](https://arxiv.org/abs/2210.13438) (`encodec-2022`)
- [Zeghidour et al. (2021) — SoundStream: An End-to-End Neural Audio Codec](https://arxiv.org/abs/2107.03312) (`soundstream-2021`)
- [Kudo & Richardson (2018) — SentencePiece: A simple and language independent subword tokenizer](https://arxiv.org/abs/1808.06226) (`kudo-sentencepiece-2018`)
- [Pratap et al. (2023) — Scaling Speech Technology to 1,000+ Languages (MMS)](https://arxiv.org/abs/2305.13516) (`pratap-mms-2023`)
