# Chapter 24 — Speech Understanding & Audio Intelligence: AST, CLAP, SLU, Emotion & Sound Events

> **Chapter Goal:** Move beyond *"what words were spoken?"* (`ASR`) to *"what happened, what did the speaker mean, and how did they sound?"*—implementing patchified **Audio Spectrogram Transformers (`AST`)**, symmetric **CLAP** audio-text contrastive retrieval, joint **SLU** intent + BIO slot tagging, **emotion/VAD paralinguistics**, and **hysteresis temporal event localization** with exact IoU-matched `F1` (`labs/part_07/chapter_24_understanding.py`).  
> **Code Module:** [`src/speech_ai/phase7_understanding/audio_understanding.py`](../../src/speech_ai/phase7_understanding/audio_understanding.py)

---

## Learning Objectives

By the end of Chapter 24, you can design, analyze, and implement core audio understanding components:

1. Why **multi-label acoustic scenes** (`AudioSet`, [Gemmeke et al., 2017](https://doi.org/10.1109/ICASSP.2017.7952261)) violate single-label `softmax` assumptions, and how **Audio Spectrogram Transformers (`AST`)** ([Gong et al., 2021](https://arxiv.org/abs/2104.01778)) patchify 2D spectrograms into token grids.
2. How **CLAP** ([Elizalde et al., 2022](https://arxiv.org/abs/2206.04769)) aligns audio clips and natural-language descriptions in a shared unit-hypersphere embedding space via symmetric contrastive InfoNCE (`clap_contrastive_loss`).
3. How **Spoken Language Understanding (`SLU`)** ([SLURP, Bastianelli et al., 2020](https://arxiv.org/abs/2011.13205)), **Speech QA**, **audio captioning**, and **emotion/VAD paralinguistics** ([emotion2vec, Ma et al., 2023](https://arxiv.org/abs/2312.15185)) share frame encoders while outputting distinct temporal vs. pooled predictions.
4. How hysteresis thresholding (`on_threshold` / `off_threshold`) turns frame probabilities into clean **`AudioEventSpan`** intervals evaluated by temporal **IoU-matched `F1`**.

> **In Plain English (No Math Needed):**
> Regular transcription only tells you *what words* were spoken — it misses sirens, laughter, angry tone, or what the speaker actually *wants*. This chapter turns audio into **full understanding**:
> - **AST (Audio Tagging):** Treats a spectrogram like a photo split into puzzle tiles to spot overlapping sounds (dog barking + rain + speech at once).
> - **CLAP (Audio Search):** Maps sounds and text descriptions into the same shared space so you can search recordings using plain sentences (*"glass breaking"*).
> - **SLU, Emotion & Events:** Pulls out user intent, key details (dates/places), emotional tone, and exact start/end times for sound events without flickering.

---

## 1. Beyond Transcription: The Audio Intelligence Stack

A transcript alone throws away half the signal inside a recording. Compare what ASR recovers versus what a modern audio-intelligence pipeline understands:

| Task | Output Granularity | Example Input -> Output | Loss Function |
|---|---|---|---|
| **Sound Event Tagging** (`AudioSet` / `BEATs`) | Clip-level multi-label | *"Dog barking over traffic siren"* -> `[Dog: 0.92, Siren: 0.88]` | `BCEWithLogitsLoss` (overlapping classes!) |
| **Temporal Event Localization (SED)** | Frame / time spans | `siren: [0.02s, 0.10s]`, `speech: [0.06s, 0.12s]` | Framewise `BCE` + hysteresis merge |
| **Zero-Shot Audio-Text Retrieval** (`CLAP`) | Shared vector space | Audio vs. `["glass breaking", "soft rain"]` | Symmetric InfoNCE (`clap_contrastive_loss`) |
| **Spoken Language Understanding** (`SLU`) | Intent + per-token BIO slots | *"Set alarm for 7 am"* -> `intent=alarm_set`, `time=7 am` | `CE(intent) + CE(slot)` |
| **Emotion & Paralinguistics** | Discrete + continuous `VAD` | Shouting urgency -> `angry`, `valence=-0.6, arousal=+0.9` | `CE(emotion) + MSE(VAD)` |
| **Audio Captioning & Speech QA** | Free-form text (`Ch. 25`) | *"Which sound starts first?"* -> *"The siren precedes speech."* | Autoregressive text `CE` |

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch24-und-title fig-ch24-und-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch24-und-title">Audio Intelligence Multi-Task Architecture</title>
  <desc id="fig-ch24-und-desc">Log-Mel spectrogram flows into a patchified AST/SSL encoder branching into four understanding heads: CLAP retrieval, multi-label AudioSet events with temporal localization, Joint SLU intent and BIO slots, and Emotion plus Valence-Arousal-Dominance paralinguistics.</desc>
  <defs>
    <marker id="u24-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="u24-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#u24-arr)" x1="176" y1="99" x2="218" y2="99"/>
  <line class="ef-edge" marker-end="url(#u24-arr)" x1="398" y1="80" x2="452" y2="42"/>
  <line class="ef-edge-accent" marker-end="url(#u24-arr-acc)" x1="398" y1="94" x2="452" y2="86"/>
  <line class="ef-edge" marker-end="url(#u24-arr)" x1="398" y1="108" x2="452" y2="128"/>
  <line class="ef-edge" marker-end="url(#u24-arr)" x1="398" y1="120" x2="452" y2="168"/>
  <rect class="ef-card" x="16" y="60" width="160" height="78" rx="8"/>
  <text class="ef-eyebrow" x="96" y="84" text-anchor="middle">INPUT SIGNAL</text>
  <text class="ef-title" x="96" y="106" text-anchor="middle">Log-Mel [B, F, T]</text>
  <text class="ef-mono" x="96" y="124" text-anchor="middle">Speech + Scene + Noise</text>
  <rect class="ef-card-link" x="218" y="54" width="180" height="90" rx="8"/>
  <text class="ef-eyebrow-link" x="308" y="78" text-anchor="middle">SHARED ENCODER</text>
  <text class="ef-title" x="308" y="100" text-anchor="middle">AST / BEATs Patches</text>
  <text class="ef-mono" x="308" y="120" text-anchor="middle">[CLS] + N_p Tokens</text>
  <rect class="ef-card" x="452" y="14" width="352" height="38" rx="6"/>
  <text class="ef-title" x="468" y="38">CLAP Zero-Shot Audio-Text Retrieval</text>
  <text class="ef-mono" x="790" y="38" text-anchor="end">InfoNCE</text>
  <rect class="ef-card-accent" x="452" y="62" width="352" height="38" rx="6"/>
  <text class="ef-title" x="468" y="86">Event Tagging &amp; Temporal Localization</text>
  <text class="ef-mono" x="790" y="86" text-anchor="end">BCE + IoU</text>
  <rect class="ef-card" x="452" y="110" width="352" height="38" rx="6"/>
  <text class="ef-title" x="468" y="134">Joint SLU: Intent + BIO Slot Tagging</text>
  <text class="ef-mono" x="790" y="134" text-anchor="end">SLURP</text>
  <rect class="ef-card" x="452" y="158" width="352" height="32" rx="6"/>
  <text class="ef-title" x="468" y="179">Emotion &amp; VAD Paralinguistics</text>
  <text class="ef-mono" x="790" y="179" text-anchor="end">CE + MSE</text>
</svg>
<figcaption><strong>Figure 24.1 — Unified Audio Understanding Heads:</strong> One patchified spectrogram or SSL encoder supports simultaneous clip-level semantics (CLAP, emotion, intent) and frame-level localization (sound events, BIO slots).</figcaption>
</figure>

---

## 2. Worked Numerical Hand-Traces

### 2.1 Symmetric `2 × 2` CLAP Contrastive Loss (`clap_contrastive_loss`)

Given two unit-normalized pairs with temperature scale `s = 2.0`:

$$
A = \begin{bmatrix} 1.0 & 0.0 \\ 0.6 & 0.8 \end{bmatrix}, \qquad
T = \begin{bmatrix} 1.0 & 0.0 \\ 0.0 & 1.0 \end{bmatrix}
$$

1. **Scaled Similarity Matrix** $S = s \cdot A T^\top$:

$$
S = 2.0 \begin{bmatrix} 1.0 & 0.0 \\ 0.6 & 0.8 \end{bmatrix} = \begin{bmatrix} 2.0 & 0.0 \\ 1.2 & 1.6 \end{bmatrix}
$$

2. **Audio-to-Text Cross-Entropy (rows):**
   - Row 0 (target col `0`): $-\ln\frac{e^{2.0}}{e^{2.0}+e^{0.0}} = \ln(1 + e^{-2.0}) = \mathbf{0.1269}$
   - Row 1 (target col `1`): $-\ln\frac{e^{1.6}}{e^{1.2}+e^{1.6}} = \ln(1 + e^{-0.4}) = \mathbf{0.5130}$
3. **Text-to-Audio Cross-Entropy (columns):**
   - Col 0 (target row `0`): $\ln(1 + e^{-0.8}) = \mathbf{0.3711}$
   - Col 1 (target row `1`): $\ln(1 + e^{-1.6}) = \mathbf{0.1839}$
4. **Symmetric Mean Loss:**

$$
\mathcal{L}_{\text{CLAP}} = \frac{0.1269 + 0.5130 + 0.3711 + 0.1839}{4} = \mathbf{0.2987}
$$

Notice this matches `clap_contrastive_loss(a, t, logit_scale=2.0)` to `4` decimal places (`0.2987`)!

### 2.2 Hysteresis Event Localization & IoU-Matched `F1`

Single-threshold frame gating (`p >= 0.5`) chatters wildly when a siren dips from `0.51 -> 0.48 -> 0.52`. **Hysteresis gating** (`temporal_event_localization`) opens an event when $p \ge \theta_{\text{on}} = 0.50$, closes it only when $p < \theta_{\text{off}} = 0.35$, and discards blips shorter than `min_duration_ms = 40 ms` (`frame_step_ms = 20 ms`):

| Frame `t` | Time (`s`) | `P(siren)` | `siren` State | `P(speech)` | `speech` State |
|---|---|---|---|---|---|
| `0` | `0.00` | `0.10` | off | `0.05` | off |
| `1` | `0.02` | `0.55` | **ON** (`start=0.02`) | `0.10` | off |
| `2` | `0.04` | `0.80` | on (`peak=0.80`) | `0.20` | off |
| `3` | `0.06` | `0.40` | **stay ON** (`>= 0.35`!) | `0.60` | **ON** (`start=0.06`) |
| `4` | `0.08` | `0.42` | **stay ON** (`>= 0.35`!) | `0.85` | on (`peak=0.85`) |
| `5` | `0.10` | `0.20` | **OFF** (`[0.02, 0.10]`, `80 ms`) | `0.70` | on |
| `6` | `0.12` | `0.10` | off | `0.25` | **OFF** (`[0.06, 0.12]`, `60 ms`) |
| `7` | `0.14` | `0.60` | on (`20 ms < 40 ms`, **dropped**) | `0.10` | off |

Scoring those 2 detected spans against 3 ground-truth events (`siren [0.02, 0.10]`, `speech [0.06, 0.12]`, `dog [0.20, 0.30]`) at `min_iou = 0.50`:
- `TP = 2`, `FP = 0`, `FN = 1` (`dog` missed).
- $\text{Precision} = 2/2 = \mathbf{1.0000}$, $\text{Recall} = 2/3 = \mathbf{0.6667}$, $F_1 = \frac{2 \cdot 1.0 \cdot 0.6667}{1.6667} = \mathbf{0.8000}$!

<details class="quiz-answer">
<summary>Formal Note — AST Patch Grid Count &amp; BEATs Discrete Acoustic Tokenization</summary>
<div class="quiz-answer-body">
<p>Given a log-Mel spectrogram of shape \([B, F, T]\) and non-overlapping patch size \((p_f, p_t)\), <code>Conv2d(1, D, kernel=(p_f, p_t), stride=(p_f, p_t))</code> yields grid dimensions \(G_f = \lfloor F / p_f \rfloor\) and \(G_t = \lfloor T / p_t \rfloor\), producing \(N_p = G_f \cdot G_t\) tokens plus 1 prepended <code>[CLS]</code> token. Unlike Wav2Vec 2.0's contrastive speech loss (Ch. 6), <strong>BEATs</strong> (Chen et al., 2022) trains an iterative acoustic tokenizer with semantic-level targets to capture overlapping environmental sounds, music, and speech jointly.</p>
</div>
</details>

---

## 3. Layer & Component Contract Table (`phase7_understanding/audio_understanding.py`)

| Module / Function | Input Shapes | Output Shapes / Fields | Key Design Choice |
|---|---|---|---|
| **`TinyAudioSpectrogramTransformer`** | `log_mel [B, n_mels, T]` | `logits [B, C]`, `cls_emb [B, D]`, `patch_tokens [B, N_p, D]` | Multi-label `BCE` readiness for overlapping scenes |
| **`DualEncoderCLAP`** | `audio [B, T, D_a]`, `text_ids [B, L]` | `audio_emb`, `text_emb [B, E]`, `similarity [B, B]`, `loss` | L2-normalized vectors + learnable log-temperature |
| **`JointSLUHead`** | `enc_hidden [B, T, D]` | `intent_logits [B, I]`, `slot_logits [B, T, S]`, `attn_weights` | Attention-pooled intent + framewise BIO slots |
| **`EmotionParalinguisticHead`** | `enc_hidden [B, T, D]` | `emotion_logits [B, 4]`, `vad_scores [B, 3]` in `[-1, 1]` | Discrete classes + continuous Valence/Arousal/Dominance |
| **`temporal_event_localization`** | `frame_probs (T, C)` | `list[AudioEventSpan]` | Dual-threshold hysteresis + minimum-duration filter |
| **`event_detection_f1`** | `ref_events`, `hyp_events` | `tp, fp, fn, precision, recall, f1` | Greedy 1-to-1 temporal IoU matching |

---

## 4. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase7_understanding/audio_understanding.py`](../../src/speech_ai/phase7_understanding/audio_understanding.py) and run the lab demo:

```bash
uv run python labs/part_07/chapter_24_understanding.py --demo
```

---

## 5. Guided Exercises

1. **Hysteresis Stability Test:** Feed a noisy probability trace oscillating `[0.52, 0.45, 0.53, 0.47]` into `temporal_event_localization` with `off_threshold=0.50` vs. `off_threshold=0.35`. Count fragmented false-split spans!
2. **Zero-Shot CLAP Matching:** Train `DualEncoderCLAP` for `40` gradient steps on `4` synthetic `(audio_pattern, text_prompt)` pairs and verify top-1 retrieval accuracy climbs to `100%` (loss drops sharply below $\ln 4 = 1.3863$).
3. **AST Patch Budget:** Compare `N_p` and attention matrix size `(N_p + 1)^2` on a `64 × 100` Mel spectrogram with patch sizes `(16, 10)` vs. `(8, 5)`.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why must AudioSet-style sound event tagging use `BCEWithLogitsLoss` rather than `CrossEntropyLoss`?  
   **A:** Real recordings contain overlapping sounds simultaneously (e.g., speech + siren + rain). `softmax` forces class probabilities to sum to `1.0`, penalizing valid co-occurring events, whereas independent sigmoids score each class separately.
2. **Q:** How does CLAP enable zero-shot sound classification on labels never seen during training?  
   **A:** It embeds both audio and arbitrary text prompts into the same L2-normalized vector space; classifying a new event only requires encoding the text label and picking the highest cosine similarity.
3. **Q:** Why does `JointSLUHead` combine attention pooling for intent with framewise outputs for slots?  
   **A:** Intent is an utterance-level decision dominated by key action words (weighted via attention), whereas BIO slot spans (`B-time`, `I-time`, `B-location`) must preserve per-position temporal alignment.
4. **Q:** Why does dimensional `VAD` (Valence, Arousal, Dominance) complement discrete emotion categories (`angry`, `sad`)?  
   **A:** Human affect is continuous and blended; e.g., both *excited joy* and *anger* share high arousal while diverging sharply in valence, making continuous regression more robust to ambiguous speech.
5. **Q:** What problem does dual-threshold hysteresis solve in `temporal_event_localization`?  
   **A:** It prevents probability jitter near a single cutoff (`0.50`) from splitting one continuous event into dozens of fragmented micro-spans.
6. **Q:** How does BEATs differ from Wav2Vec 2.0's pretraining target?  
   **A:** Wav2Vec 2.0 contrasts local masked speech frames via Gumbel quantization (primarily phonetic), whereas BEATs iteratively distills discrete semantic acoustic tokens suited for general audio events, music, and scenes.
7. **Q:** Why must `event_detection_f1` perform 1-to-1 matching (`used_ref`) rather than letting two duplicate detections match the same reference event?  
   **A:** Without 1-to-1 matching, a detector emitting multiple overlapping fragments over one ground-truth event could artificially inflate true positives and precision.
8. **Q:** What is the fundamental difference between Speech QA / SLU and plain cascaded `ASR -> NLU`?  
   **A:** Cascaded `ASR -> NLU` strips away prosody, sarcasm, speaker identity, emotion, and non-speech acoustic context (`siren`, `laughter`) before reasoning begins.
9. **Q:** *(Calculation — AST Patch Sequence Length)* On a `64 × 200` log-Mel spectrogram with non-overlapping patch size `(16, 10)` plus `1` `[CLS]` token, how many tokens enter the AST Transformer encoder?  
   **A:** $G_f = 64 / 16 = 4$, $G_t = 200 / 10 = 20$, giving $N_p = 4 \times 20 = 80$ patches plus `1` `[CLS]` = **`81` tokens**.
10. **Q:** *(Calculation — Symmetric `2 × 2` CLAP Loss)* If `sim = [[2.0, 0.0], [0.0, 2.0]]` (perfect diagonal symmetry), compute exact `clap_contrastive_loss`.  
    **A:** Every row and every column has target logit `2.0` and distractor `0.0`, so each CE term equals $\ln(1 + e^{-2.0}) \approx \mathbf{0.1269}$, making the symmetric average **`0.1269`**.

---

## 7. Verified Primary Sources

- [Gong, Chung, & Glass (2021) — AST: Audio Spectrogram Transformer](https://arxiv.org/abs/2104.01778) (`ast-2021`)
- [Elizalde et al. (2022) — CLAP: Learning Audio Concepts From Natural Language Supervision](https://arxiv.org/abs/2206.04769) (`clap-2022`)
- [Chen et al. (2022) — BEATs: Audio Pre-Training with Acoustic Tokenizers](https://arxiv.org/abs/2212.09058) (`beats-2022`)
- [Bastianelli et al. (2020) — SLURP: A Spoken Language Understanding Resource Package](https://arxiv.org/abs/2011.13205) (`slurp-2020`)
- [Ma et al. (2023) — emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation](https://arxiv.org/abs/2312.15185) (`emotion2vec-2023`)
- [Gemmeke et al. (2017) — Audio Set: An ontology and human-labeled dataset for audio events](https://doi.org/10.1109/ICASSP.2017.7952261) (`audioset-2017`)
