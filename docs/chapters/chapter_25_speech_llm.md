# Chapter 25 — Audio-Language Models & Speech LLMs: Projectors, Alignment & Instruction Tuning

> **Chapter Goal:** Understand how modern **Speech & Audio LLMs** (`SpeechGPT`, `SALMONN`, `Qwen2-Audio`, `Qwen2.5-Omni`) unify acoustic perception and LLM reasoning inside one Transformer—implementing **Linear / MLP / Conv-subsampling modality projectors**, **Windowed Q-Former** resamplers, exact **prompt-masked instruction-tuning loss (`ignore_index=-100`)**, and quantitative **`O(N²)` audio token-budget arithmetic** (`labs/part_07/chapter_25_speech_llm.py`).  
> **Code Module:** [`src/speech_ai/phase7_understanding/speech_llm.py`](../../src/speech_ai/phase7_understanding/speech_llm.py)

---

## Learning Objectives

By the end of Chapter 25, you can architect and verify multimodal audio-language pipelines:

1. Compare the two major Speech-LLM integration paradigms: **continuous encoder + modality projector** (`SALMONN`, [Tang et al., 2023](https://arxiv.org/abs/2310.13289); `Qwen2-Audio`, [Chu et al., 2024](https://arxiv.org/abs/2407.10759)) vs. **discrete audio-token interleaving** (`SpeechGPT`, [Zhang et al., 2023](https://arxiv.org/abs/2305.11000)).
2. Quantify why temporal compression (`50 Hz -> 12.5 Hz` via strided `Conv1d` or Windowed Q-Former) slashes LLM prefill self-attention FLOPs by **`~15×`** on `30`-second clips!
3. Implement **prompt-masked multimodal instruction tuning** (`TinyAudioLanguageModel`) ensuring cross-entropy gradients backpropagate strictly through assistant response tokens.
4. Distinguish **omni-modal streaming Thinker-Talker architectures** (`Qwen2.5-Omni`, [Xu et al., 2025](https://arxiv.org/abs/2503.20215)) from turn-based audio-chat LLMs and explain audio chain-of-thought reasoning trade-offs.

> **In Plain English (No Math Needed):**
> Text LLMs like ChatGPT only understand words, while speech encoders only understand sound patterns. An **Audio-LLM** connects the two with a **translator bridge (projector)**:
> - **Why compress?** A 10-second clip creates hundreds of tiny audio slices — way too many tokens to feed raw into an LLM without slowing it down. Small conv layers or a **Windowed Q-Former** pack them into fewer, smarter summary tokens.
> - **Smart training:** During instruction tuning, we only grade the model on **its own spoken/text answer**, ignoring the user's prompt so it learns to reply helpfully instead of repeating questions.

---

## 1. Continuous Adapters vs. Discrete Audio Tokens

Every Speech-LLM bridges an **acoustic signal** and a **pretrained text LLM** using one of three interface designs:

| Paradigm | Example Systems | Audio Representation Entering LLM | Main Strength | Primary Limitation |
|---|---|---|---|---|
| **Continuous Encoder + Conv/MLP Projector** | `Qwen2-Audio`, `LLaMA-Omni` | Continuous vectors `[B, T', D_llm]` (`12.5–25 Hz`) | Preserves fine prosody, noise & emotion cues | Requires aligned multimodal training; text-only output unless paired with a talker |
| **Windowed Q-Former Resampler** | `SALMONN` (dual Whisper + BEATs) | Fixed `K` learned queries per window | Tight, controllable token budget across long audio | Slightly blurs fine millisecond phoneme boundaries |
| **Discrete Speech Tokens in Shared Vocab** | `SpeechGPT`, `Moshi` (`Ch. 23`) | Discrete semantic/codec IDs (`<a_12>`) | Native **audio-in / audio-out** in one LM vocabulary | Quantization discards micro-timbre unless paired with acoustic codes |
| **Unified Thinker–Talker Omni** | `Qwen2.5-Omni` | Interleaved A/V encoder -> text *Thinker* + streaming audio *Talker* | Decouples deep reasoning from low-latency speech generation | Higher engineering & memory footprint |

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch25-llm-title fig-ch25-llm-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch25-llm-title">Continuous Audio-Language Model &amp; Prompt-Masked Instruction Tuning</title>
  <desc id="fig-ch25-llm-desc">Continuous audio encoder states are compressed by a stride-4 Conv1d or Windowed Q-Former projector into LLM embedding space, concatenated with user prompt embeddings and assistant response tokens with ignore_index=-100 masking on prefix tokens.</desc>
  <defs>
    <marker id="s25-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="s25-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#s25-arr)" x1="176" y1="62" x2="216" y2="62"/>
  <line class="ef-edge-accent" marker-end="url(#s25-arr-acc)" x1="398" y1="62" x2="438" y2="86"/>
  <line class="ef-edge" marker-end="url(#s25-arr)" x1="398" y1="142" x2="438" y2="112"/>
  <line class="ef-edge-accent" marker-end="url(#s25-arr-acc)" x1="636" y1="99" x2="674" y2="99"/>
  <rect class="ef-card" x="16" y="26" width="160" height="72" rx="8"/>
  <text class="ef-eyebrow" x="96" y="48" text-anchor="middle">AUDIO ENCODER</text>
  <text class="ef-title" x="96" y="70" text-anchor="middle">Whisper / BEATs</text>
  <text class="ef-mono" x="96" y="88" text-anchor="middle">50 Hz [B, T, D_a]</text>
  <rect class="ef-card-accent" x="216" y="26" width="182" height="72" rx="8"/>
  <text class="ef-eyebrow-accent" x="307" y="48" text-anchor="middle">MODALITY ADAPTER</text>
  <text class="ef-title" x="307" y="70" text-anchor="middle">Conv(s=4) / Q-Former</text>
  <text class="ef-mono" x="307" y="88" text-anchor="middle">12.5 Hz [B, T/4, D]</text>
  <rect class="ef-card-link" x="216" y="114" width="182" height="60" rx="8"/>
  <text class="ef-eyebrow-link" x="307" y="136" text-anchor="middle">TEXT EMBEDDINGS</text>
  <text class="ef-title" x="307" y="158" text-anchor="middle">Prompt + Response</text>
  <rect class="ef-card" x="438" y="46" width="198" height="106" rx="8"/>
  <text class="ef-eyebrow" x="537" y="70" text-anchor="middle">CAUSAL LLM BACKBONE</text>
  <text class="ef-title" x="537" y="94" text-anchor="middle">[Audio, Prompt, Resp]</text>
  <text class="ef-mono" x="537" y="116" text-anchor="middle">Mask prefix = -100</text>
  <text class="ef-mono" x="537" y="134" text-anchor="middle">Loss on Resp ONLY</text>
  <rect class="ef-card-accent" x="674" y="54" width="130" height="90" rx="8"/>
  <text class="ef-eyebrow-accent" x="739" y="78" text-anchor="middle">OUTPUTS</text>
  <text class="ef-title" x="739" y="102" text-anchor="middle">QA / Caption</text>
  <text class="ef-mono" x="739" y="122" text-anchor="middle">ASR / CoT / Chat</text>
</svg>
<figcaption><strong>Figure 25.1 — Continuous Modality Projection &amp; Masked Instruction Tuning:</strong> Compressing 50 Hz audio states before concatenating with text prompts cuts quadratic prefill attention dramatically while <code>ignore_index=-100</code> isolates gradients strictly to assistant answer tokens.</figcaption>
</figure>

---

## 2. Worked Numerical Trace: Audio Subsampling & Quadratic Attention Cost

Compute exact LLM prefill length and relative quadratic self-attention matrix size $(N_{\text{raw}} / N_{\text{sub}})^2$ on a **`30.0`-second clip** (`50 Hz` raw Whisper/SSL encoder = **`1,500`** raw audio tokens) plus **`24`** text prompt tokens (`audio_llm_token_budget`):

| Subsample Factor `s` | Effective Audio Rate | Audio Tokens `T'` | Total Prefill `T' + 24` | Relative $N^2$ Attention Cost Reduction |
|---|---|---|---|---|
| **`s = 1`** (Linear / MLP) | `50.0 Hz` (`20 ms`) | `1,500` | `1,524` | **`1.00×`** (baseline) |
| **`s = 2`** (Stride-2 Conv) | `25.0 Hz` (`40 ms`) | `750` | `774` | **`3.88×`** smaller |
| **`s = 4`** (`Qwen2-Audio` style) | `12.5 Hz` (`80 ms`) | `375` | `399` | **`14.59×`** smaller! |
| **`s = 8`** (Aggressive Q-Former) | `6.25 Hz` (`160 ms`) | `188` | `212` | **`51.68×`** smaller! |

<details class="quiz-answer">
<summary>Training Hygiene — Why Next-Token Shift Masking Must Keep <code>labels[:, :T_a + L_p] = -100</code></summary>
<div class="quiz-answer-body">
<p>In <code>TinyAudioLanguageModel.forward</code>, the causal sequence concatenates <code>[audio_embs (T_a), prompt_embs (L_p), response_embs (L_r)]</code>. Setting <code>labels[:, :T_a + L_p] = -100</code> before the standard shift <code>shift_logits = logits[:, :-1]</code>, <code>shift_labels = labels[:, 1:]</code> ensures:</p>
<ol>
<li>Zero meaningless cross-entropy targets are ever computed on continuous audio frames (which have no discrete text token IDs!).</li>
<li>The model never wastes gradient capacity memorizing the user's question wording—position <code>T_a + L_p - 1</code> cleanly predicts response token <code>0</code>, and every loss step optimizes assistant generation strictly!</li>
</ol>
<p>Total supervised target count equals exactly \(B \times L_r\) tokens.</p>
</div>
</details>

### 2.1 Typical Multi-Stage Speech-LLM Training Recipe
1. **Stage 1 — Modality Alignment Pretraining:** Freeze the pretrained LLM and optionally the audio encoder; train only the **projector** (`AudioModalityProjector`) on massive ASR + audio-caption pairs so acoustic representations map cleanly onto text token embeddings.
2. **Stage 2 — Audio Instruction Tuning (SFT):** Unfreeze projector + LoRA adapters on LLM projections (`Ch. 7`), mixing Speech QA, emotion recognition, sound-event reasoning, translation, and multi-turn chat (`ignore_index=-100` on prompts).
3. **Stage 3 — Audio CoT & Preference Alignment (Optional):** Train short intermediate acoustic observations (*"Background traffic siren, urgent tone..."*) before emitting final answers, reducing hallucinated answers on complex multi-event scenes (at the cost of extra decoding latency).

---

## 3. Layer & Component Contract Table (`phase7_understanding/speech_llm.py`)

| Module / Function | Input Shapes | Output Shapes | Key Property |
|---|---|---|---|
| **`AudioModalityProjector`** | `[B, T, D_a]` | `[B, ceil(T/s), D_llm]` | `linear`, `mlp`, or padded `conv_subsample` + `LayerNorm` |
| **`WindowedQFormerProjector`** | `[B, T, D_a]` | `[B, ceil(T/W) * Q, D_llm]` | `Q` learned cross-attention queries per `W`-frame window |
| **`TinyAudioLanguageModel`** | `audio [B, T, D_a]`, `prompt [B, L_p]`, `resp [B, L_r]` | `logits [B, T_a+L_p+L_r, V]`, `loss` | Strict causal mask + `ignore_index=-100` prompt masking |
| **`audio_llm_token_budget`** | `audio_sec`, `raw_frame_hz`, `subsample_factor` | Token & $N^2$ ratio dict | Quantifies prefill compression trade-offs |

---

## 4. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase7_understanding/speech_llm.py`](../../src/speech_ai/phase7_understanding/speech_llm.py) and run the lab demo:

```bash
uv run python labs/part_07/chapter_25_speech_llm.py --demo
```

---

## 5. Guided Exercises

1. **Adapter Compression Check:** Instantiate `AudioModalityProjector` with `adapter_type="conv_subsample"` and `stride=4` on odd length `T = 43`; confirm padding produces exact `ceil(43 / 4) = 11` tokens.
2. **Verify Zero Prompt Gradient Leakage:** In `TinyAudioLanguageModel.forward`, check `valid_target_tokens == B * L_r` and confirm permuting `labels` inside masked prefix leaves `loss` unchanged.
3. **Compare Q-Former vs. Conv Subsampler:** Compute output token count for a `10 s` clip (`500` frames at `50 Hz`) using `WindowedQFormerProjector(window_frames=25, num_queries=4)` vs. `conv_subsample(stride=4)`.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why do Speech-LLMs almost always downsample `50 Hz` encoder features to `12.5 Hz` or fewer before feeding the LLM?  
   **A:** Audio is much longer than text (`1,500` tokens for `30 s` vs. `~75` spoken words); compressing `4×` shrinks prefill self-attention cost roughly `15×` and reduces KV-cache memory proportionally.
2. **Q:** Why does `TinyAudioLanguageModel` apply `ignore_index = -100` on audio and prompt token positions?  
   **A:** Audio prefix positions lack discrete text targets, and masking user prompts prevents wasting optimization capacity memorizing instructions instead of generating answers.
3. **Q:** What advantage does a dual-encoder design like `SALMONN` (`Whisper + BEATs`) offer over a `Whisper`-only Speech-LLM?  
   **A:** `Whisper` excels at speech content/ASR, while `BEATs` retains non-speech acoustic events, music, and environmental sound semantics that ASR encoders partially discard.
4. **Q:** Compare continuous modality adapters vs. discrete speech tokens (`SpeechGPT`).  
   **A:** Continuous adapters preserve fine acoustic/prosodic cues without quantization loss for understanding tasks, whereas discrete speech tokens enable unified autoregressive audio-in/audio-out generation in one vocabulary.
5. **Q:** What is the role of the *Thinker* vs. *Talker* in `Qwen2.5-Omni`?  
   **A:** The *Thinker* LLM performs multimodal reasoning and emits text tokens, while a lightweight streaming *Talker* conditions on those hidden states to synthesize speech frames with low latency.
6. **Q:** Why can aggressive `6.25 Hz` (`160 ms`/token) audio subsampling hurt rapid speech tasks like syllable counting or disfluency detection?  
   **A:** Compressing `160 ms` into one vector merges short consonant bursts and brief hesitation pauses together, losing fine temporal alignment.
7. **Q:** What is a core latency trade-off of Audio Chain-of-Thought (CoT) reasoning?  
   **A:** Generating intermediate observation tokens improves complex multi-event reasoning accuracy, but adds sequential decoding steps that directly raise time-to-first-answer latency.
8. **Q:** Why does Stage 1 alignment typically freeze the LLM backbone while training only the modality projector?  
   **A:** Updating billions of LLM weights on randomly initialized projector outputs destabilizes pretrained reasoning (*catastrophic forgetting*); warming up the projector aligns spaces smoothly first.
9. **Q:** *(Calculation — Q-Former Token Count)* A `20 s` recording at `50 Hz` (`1,000` frames) passes through `WindowedQFormerProjector(window_frames=25, num_queries=2)`. How many LLM tokens are produced, and what is the effective token rate in Hz?  
   **A:** Windows $= 1{,}000 / 25 = 40$; total tokens $= 40 \times 2 = \mathbf{80}$ tokens, yielding an effective rate of $80 / 20 = \mathbf{4.0\text{ Hz}}$.
10. **Q:** *(Calculation — Prefill Attention Reduction)* On a `30 s` clip (`1,500` frames at `50 Hz`) with `24` text tokens, compute exact `attention_cost_ratio` when subsampling `4×` (`375` audio tokens).  
    **A:** $(1500 + 24)^2 / (375 + 24)^2 = 1524^2 / 399^2 = 2{,}322{,}576 / 159{,}201 \approx \mathbf{14.59\times}$ fewer pairwise attention interactions.

---

## 7. Verified Primary Sources

- [Zhang et al. (2023) — SpeechGPT: Empowering Large Language Models with Intrinsic Cross-Modal Conversational Abilities](https://arxiv.org/abs/2305.11000) (`speechgpt-2023`)
- [Tang et al. (2023) — SALMONN: Towards Generic Hearing Abilities for Large Language Models](https://arxiv.org/abs/2310.13289) (`salmonn-2023`)
- [Chu et al. (2024) — Qwen2-Audio Technical Report](https://arxiv.org/abs/2407.10759) (`qwen2-audio-2024`)
- [Xu et al. (2025) — Qwen2.5-Omni Technical Report](https://arxiv.org/abs/2503.20215) (`qwen25-omni-2025`)
