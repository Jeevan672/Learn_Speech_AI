# Chapter 8 — Multilingual ASR, Language Identification, Code-Switching, and Indian-Language Systems (Part V Track)

> **Chapter Goal:** Build the engineering discipline required for genuine multilingual Speech AI—focusing deeply on **English (`en`), Hindi (`hi`), and Telugu (`te`)**—covering programmatic checkpoint manifest audits, Acoustic **Language Identification (`CosinePrototypeLID`)**, concrete **UTF-8 / `NFC` vs. `NFD` Unicode traps**, step-by-step **Code-Mixing Index (`CMI`) arithmetic**, script-fertility engineering, and verified Indic datasets ([`labs/part_02/chapter_08_multilingual.py`](../../labs/part_02/chapter_08_multilingual.py)).  
> **Code Module:** [`src/speech_ai/phase2_asr/multilingual.py`](../../src/speech_ai/phase2_asr/multilingual.py) · [`src/speech_ai/phase5_indic/`](../../src/speech_ai/phase5_indic/__init__.py)  
> **Interactive Notebook:** [`notebooks/02_asr_speech_to_text.ipynb`](../../notebooks/02_asr_speech_to_text.ipynb)

---

## Learning Objectives

By the end of Chapter 8, you will understand how multilingual Indian Speech AI works end-to-end:

1. **The Cardinal Rule of Multilingual Checkpoints:** Never infer language coverage from marketing phrases like `"multilingual"`—always run programmatic manifest checks (`verify_checkpoint_languages`) confirming exact `en`, `hi`, and `te` support.
2. How **Acoustic Language Identification (LID)** distinguishes languages via phoneme acoustics, phonotactics, and **Cosine Prototype Centroids (`CosinePrototypeLID`)**—and why utterance-level routing breaks below `1.0` second.
3. How to inspect **Unicode `NFC` vs. `NFD` bytes and Composition Exclusions** (`क़` `U+0958` and Telugu `కై` `U+0C48`), quantify **UTF-8 byte-BPE vs. SentencePiece fertility**, and compute **`CMI`** & dual **native vs. transliterated CER** on `te-en` and `hi-en` code-switching.
4. Current verified license and loader mechanics for **Google FLEURS (`revision="refs/convert/parquet"`)**, **Mozilla Data Collective (`Common Voice`)**, and **AI4Bharat IndicVoices-R (`CC-BY-4.0`, gated)**.

> **In Plain English (No Math Needed):**
> A model labeled *"multilingual"* can still fail badly on Hindi, Telugu, or Hinglish/Tenglish conversations if you don't check three everyday traps:
> - **Check what it actually supports:** Always inspect a model's real supported-language catalog before building on it.
> - **Invisible Unicode twins:** Two words that look *100% identical* on screen (like decomposed vs. precomposed vowel marks) can look completely different to a computer — **NFC normalization** makes them match cleanly.
> - **Code-switching:** Real speakers mix English right inside Hindi or Telugu sentences (`"kal meeting cancel ayyindi"`), so measure errors carefully by script and language instead of relying on one blind average.

---

## 1. Never Assume Language Support From the Word "Multilingual"

One of the costliest mistakes in applied Speech AI is deploying a `"multilingual"` foundation model without inspecting its actual language table and tokenizer coverage:

- **`Qwen3-ASR`** ([Qwen3-ASR repo](https://github.com/QwenLM/Qwen3-ASR)) explicitly covers **Hindi (`hi`)** yet omits **Telugu (`te`)**.
- **`Qwen3-TTS`** ([Qwen3-TTS repo](https://github.com/QwenLM/Qwen3-TTS)) covers **10 major languages**—none of which are Indian languages (`hi` or `te`)!
- Even inside checkpoints supporting all three (`en`, `hi`, `te`), such as **Whisper** ([Radford et al., 2022](https://arxiv.org/abs/2212.04356)), accuracy varies dramatically by web training hours (`< 5%` WER in English vs. elevated rural/accented Telugu CER).
- Meta's **MMS** (*Massively Multilingual Speech*, [Pratap et al., 2023](https://arxiv.org/abs/2305.13516)) avoids cramming `1,100+` scripts into one brittle softmax head—plugging compact **per-language adapter modules + dedicated vocabulary heads** (`eng`, `hin`, `tel`) onto a shared XLS-R backbone!

Always check candidate checkpoints against our local support registry via [`verify_checkpoint_languages`](../../src/speech_ai/phase2_asr/multilingual.py) before running experiments—and for production deployments, pin model revisions and inspect the live Hugging Face model card and tokenizer config directly.

---

## 2. Acoustic Language Identification (LID)

How does a multi-adapter pipeline route speech when the caller never clicked a language dropdown? **Audio LID cannot read alphabet glyphs**—English with an Indian accent, Hindi, and Telugu all share vocal-tract acoustics between `100–8,000 Hz`. Instead, middle Transformer layers separate languages across three acoustic hierarchies:
1. **Segmental Phoneme Cues:** Retroflex stops (`/ʈ, ɖ/`), aspirated bursts (`pʰ, bʱ`), and Telugu sustained short-vs.-long vowel durations.
2. **Phonotactic Rhythm:** Consonant-cluster English codas (`"strengths"`) contrast sharply with Telugu's open vowel-ending CV-CV cadence (`"తెలుగులో"`, `"నమస్కారం"`).
3. **Cosine Prototype Routing ([`CosinePrototypeLID`](../../src/speech_ai/phase2_asr/multilingual.py)):** L2-normalize pooled utterance embeddings $\hat{x}$, compute similarity against class unit centroids $\mu_\ell$, and calibrate posteriors cleanly with softmax temperature $\tau = 0.15$:
   $$P(\ell \mid x) = \frac{\exp(\hat{x}^\top \mu_\ell / \tau)}{\sum_{\ell'} \exp(\hat{x}^\top \mu_{\ell'} / \tau)}$$

> **Short-Utterance Confidence Calibration:** Under `0.8 s` (`"Okay"`, `"Yes"`, `"అవును"`), acoustic prototypes overlap heavily—lowering top-class softmax margin. Calibrate rejection thresholds on held-out dev clips of your target domain, or route ambiguous short turns cleanly into bilingual decoders.

---

## 3. Concrete Byte-Level Unicode Walk-Through, Fertility & Code-Switching

Real speakers in Hyderabad, Bengaluru, and Delhi alternate mid-sentence seamlessly across scripts (**`te-en` / `hi-en` code-switching**):
> **`"meeting start అయింది let us go"`**

### 3.1 Unicode `NFC` vs. `NFD` Codepoint & Byte-Level Trap

Two strings can render identically pixel-for-pixel on screen yet fail string matching (`ref == hyp`) and inflate CER by `25–50%`! Verify exact codepoints and UTF-8 bytes directly:

| Character | Form | Unicode Scalar Codepoints | UTF-8 Byte Sequence Length | What Breaks Without Normalization? |
|---|---|---|---|---|
| **Hindi `क़`** *(Composition Exclusion!)* | Raw Precomposed | `U+0958` (`1` scalar) | `3` bytes (`[224, 165, 152]`) | Rare legacy keyboard / OCR scalar; `NFC` decomposes it! |
| **Hindi `क़`** | **Standard `NFC` & `NFD`** | **`U+0915 + U+093C`** (`2` scalars) | `6` bytes (`[224,164,149, 224,164,188]`) | Note **`U+0958` is a Unicode Composition Exclusion**: both forms canonicalize to `U+0915 + U+093C` under `NFC`! |
| **Telugu `కై`** | **Standard `NFC`** | **`U+0C15 + U+0C48`** (`2` scalars) | `6` bytes (`[224,176,149, 224,177,136]`) | Canonical composed Telugu syllable; **use this form everywhere!** |
| **Telugu `కై`** | Decomposed `NFD` | `U+0C15 + U+0C46 + U+0C56` (`3` scalars) | `9` bytes (`[224,176,149, 224,177,134, 224,177,150]`) | Breaks exact string lookup & splits one syllable across extra tokens! |

### 3.2 Tokenizer Fertility Comparison (`en` vs. `hi` vs. `te`)

Watch how the exact same greeting explodes differently depending on tokenizer engineering:

| Surface Word | Codepoints (`NFC`) | Raw UTF-8 Bytes | Native `CharacterTokenizer` | Indic SentencePiece (`~16k`, typical) |
|---|---|---|---|---|
| **`"hello"`** (`en`) | `5` scalars | **`5` bytes** | `5` char tokens | `1–2` subwords |
| **`"नमस्ते"`** (`hi`) | `6` scalars | **`18` bytes** (`3 × 6`) | `6` char tokens | `1–2` subwords |
| **`"నమస్తే"`** (`te`) | `6` scalars | **`18` bytes** (`3 × 6`) | `6` char tokens | `1–2` subwords |

> **Critical Distinction — UTF-8 Bytes $\ne$ BPE Token Count:** Raw UTF-8 encodes ASCII Latin in `1` byte vs. `3` bytes for Devanagari/Telugu (`U+0900..U+0C7F`). However, **byte-level BPE** (`GPT-2` / `Whisper`) starts from bytes and learns corpus-dependent byte merges—so an unmerged string yields up to `3` bytes/char, while common words merge shorter. Always measure median and p95 token counts using your checkpoint's actual tokenizer on a representative `en/hi/te` corpus rather than assuming 1 byte = 1 token!

### 3.3 Worked Code-Mixing Index (`CMI`) Arithmetic

Given $N$ language-tagged words with dominant language count $\max_\ell c_\ell$, **`compute_code_switch_metrics`** computes:
$$\text{CMI} = 100 \cdot \left(1 - \frac{\max_{\ell} c_\ell}{N}\right)$$
Trace two real utterances numerically:
1. **`"meeting start అయింది let us go"`**: `N = 6` tagged words (`5` Latin + `1` Telugu), switch points = `2` (`start -> అయింది`, `అయింది -> let`), so $\text{CMI} = 100 \times (1 - 5/6) = \mathbf{16.67\%}$.
2. **`"ఈ audio చాలా clear గా ఉంది"`**: `N = 6` tagged words (`4` Telugu + `2` Latin), switch points = `4`, so $\text{CMI} = 100 \times (1 - 4/6) = \mathbf{33.33\%}$.
Notice for any 2-language sentence ($\max_\ell c_\ell \ge N/2$), **bilingual CMI is bounded in `[0%, 50%]`**—exceeding `50%` only when `3+` languages alternate!

<figure class="editorial-fig">
<svg viewBox="0 0 820 184" role="img" aria-labelledby="fig-ch8-cs-title fig-ch8-cs-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch8-cs-title">Multilingual Audit, Code-Switching &amp; Script Evaluation Flow</title>
  <desc id="fig-ch8-cs-desc">Pipeline auditing checkpoint language support, detecting code-switching spans across Latin, Devanagari, and Telugu blocks, normalizing Unicode to NFC, and scoring both native-script CER and transliterated Roman CER.</desc>
  <defs>
    <marker id="cs-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="cs-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#cs-arr)" x1="186" y1="92" x2="216" y2="92"/>
  <line class="ef-edge-accent" marker-end="url(#cs-arr-acc)" x1="398" y1="92" x2="424" y2="92"/>
  <line class="ef-edge" marker-end="url(#cs-arr)" x1="606" y1="92" x2="634" y2="92"/>
  <rect class="ef-card" x="16" y="30" width="170" height="124" rx="8"/>
  <text class="ef-eyebrow" x="101" y="54" text-anchor="middle">1. AUDIT CHECKPOINT</text>
  <text class="ef-title" x="101" y="78" text-anchor="middle">Verify Lang Support</text>
  <text class="ef-body" x="101" y="100" text-anchor="middle">Never trust "multilingual"</text>
  <text class="ef-mono" x="101" y="122" text-anchor="middle">en · hi · te check</text>
  <rect class="ef-card-accent" x="220" y="30" width="178" height="124" rx="8"/>
  <text class="ef-eyebrow-accent" x="309" y="54" text-anchor="middle">2. SCRIPT SPANNER</text>
  <text class="ef-title" x="309" y="78" text-anchor="middle">Code-Switch Detector</text>
  <text class="ef-body" x="309" y="100" text-anchor="middle">Latin / Deva / Telugu</text>
  <text class="ef-mono" x="309" y="122" text-anchor="middle">CMI &amp; switch-point count</text>
  <rect class="ef-card" x="428" y="30" width="178" height="124" rx="8"/>
  <text class="ef-eyebrow" x="517" y="54" text-anchor="middle">3. NORMALIZER</text>
  <text class="ef-title" x="517" y="78" text-anchor="middle">Unicode NFC + Map</text>
  <text class="ef-body" x="517" y="100" text-anchor="middle">Preserve native matras;</text>
  <text class="ef-body" x="517" y="118" text-anchor="middle">optional phonetic ASCII</text>
  <rect class="ef-card-link" x="638" y="30" width="166" height="124" rx="8"/>
  <text class="ef-eyebrow-link" x="721" y="54" text-anchor="middle">4. DUAL SCORING</text>
  <text class="ef-title" x="721" y="78" text-anchor="middle">Dual Script CER</text>
  <text class="ef-body" x="721" y="100" text-anchor="middle">Native-script CER alongside</text>
  <text class="ef-mono" x="721" y="122" text-anchor="middle">phonetic translit CER</text>
</svg>
<figcaption><strong>Figure 8.1 — Script-Aware Indian Code-Switching Evaluation:</strong> Mixing native scripts and Romanized spellings distorts standard WER unless texts pass Unicode <code>NFC</code> normalization, script-span tracking (<code>CMI</code>), and paired native vs. transliterated CER diagnosis.</figcaption>
</figure>

<details class="quiz-answer">
<summary>Diagnostic Derivation — Separating Acoustic Errors From Orthographic Script Drift (<code>mixed_script_cer</code>)</summary>
<div class="quiz-answer-body">

<p>When scoring code-switched ASR on Indic corpora, an ordinary edit distance lumps two completely unrelated errors together:</p>
<ol>
<li><strong>Native CER (<code>native_cer</code>):</strong> Computed strictly on <code>unicodedata.normalize("NFC", s)</code>. Penalizes <code>"namaste"</code> against <code>"नमस्ते"</code> at <code>100%</code>, catching strict transcription script requirements cleanly.</li>
<li><strong>Romanized Phonetic CER (<code>romanized_cer</code>):</strong> Maps both reference and hypothesis deterministically into ASCII phonetic equivalents (<code>romanize_indic_text</code>) first! If <code>native_cer = 0.85</code> while <code>romanized_cer = 0.08</code>, the acoustic model <em>heard every syllable accurately</em> and only disagreed on Latin vs. Devanagari/Telugu script orthography!</li>
</ol>

</div>
</details>

---

## 4. Contract Table Across [`phase2_asr/multilingual.py`](../../src/speech_ai/phase2_asr/multilingual.py)

| Component / Function | Input | Output | Purpose / Invariant |
|---|---|---|---|
| **`verify_checkpoint_languages`** | `checkpoint_id`, `("en", "hi", "te")` | Coverage dict (`missing`, `all_covered`) | Blocks deployment of checkpoints missing Telugu/Hindi |
| **`CosinePrototypeLID`** | `[N, D]` pooled audio embeddings | Temperature softmax probs over languages | L2 unit-sphere centroids invariant to clip volume |
| **`classify_char_script`** | Single Unicode char | `"latin"`, `"devanagari"`, `"telugu"`, `"other"` | Routes `U+0900..097F` & `U+0C00..0C7F` cleanly |
| **`detect_script_segments`** | Mixed `te-en` / `hi-en` string | `list[ScriptSpan]` | Preserves word-internal spacing per contiguous run |
| **`compute_code_switch_metrics`** | Utterance string | `token_count`, `switch_points`, `cmi` | `cmi = 0.0` monolingual; `<= 50.0` for 2 languages |
| **`mixed_script_cer`** | `ref`, `hyp` | `native_cer`, `romanized_cer` | Normalizes both inputs strictly via `NFC` first |

---

## 5. Multilingual Datasets & Verified Licensing Discipline

Always inspect access gates and data loader formats directly:
1. **[Google FLEURS](https://huggingface.co/datasets/google/fleurs):** `102`-language benchmark (`en_us`, `hi_in`, `te_in`). Under `datasets >= 4.0`, always pass `revision="refs/convert/parquet"` because Python loading scripts are deprecated!
2. **[Mozilla Data Collective](https://mozilladatacollective.com/) ([Common Voice](https://commonvoice.mozilla.org/en/datasets)):** Requires account registration, terms acceptance (prohibiting speaker re-identification and unapproved re-hosting), and an authenticated API key.
3. **[AI4Bharat IndicVoices-R](https://github.com/AI4Bharat/IndicVoices-R) ([Hugging Face repo](https://huggingface.co/datasets/ai4bharat/indicvoices_r)):** `1,704+` hours across `22` Indian languages (`hi`, `te` included), gated under `CC-BY-4.0`.

---

## 6. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase2_asr/multilingual.py`](../../src/speech_ai/phase2_asr/multilingual.py) and run the interactive audit, LID, and `te-en` code-switching demo:

```bash
uv run python labs/part_02/chapter_08_multilingual.py --demo
```

---

## 7. Guided Exercises (Concept → Audit → Code)

1. **Audit Production Checkpoints Before Training:** Run `verify_checkpoint_languages` across `"openai/whisper-large-v3"`, `"facebook/mms-1b-all"`, `"Qwen/Qwen3-ASR-example"`, and `"Qwen/Qwen3-TTS-example"` for `("en", "hi", "te")`.
2. **Test Composition Exclusions & NFD Splits:** Inspect `list("\u0958".encode("utf-8"))` vs. `unicodedata.normalize("NFC", "\u0958").encode("utf-8")` and verify why raw `==` fails until normalized to `NFC`.
3. **Inspect `mixed_script_cer` Divergence:** Score `"ఈ audio బాగుంది"` against Romanized `"ee audio baagundi"` and contrast `native_cer` vs. `romanized_cer`.

---

## 8. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can trusting `"multilingual"` on a model card without inspecting per-language manifests break an Indian deployment?  
   **A:** Coverage varies dramatically—for instance `Qwen3-ASR` supports Hindi yet omits Telugu, and `Qwen3-TTS` omits all Indian languages—making programmatic manifest auditing mandatory.
2. **Q:** How does Meta's MMS cover `1,100+` languages without catastrophic interference across scripts?  
   **A:** MMS freezes a shared XLS-R backbone and activates tiny modular **per-language adapters + dedicated CTC output heads** (`eng`, `hin`, `tel`) cleanly at runtime.
3. **Q:** Why does scoring bilingual Tenglish (`"మీటింగ్ start"`) with raw literal WER distort evaluation?  
   **A:** Orthographic alternation between Roman (`"meeting"`) and Telugu (`"మీటింగ్"`) triggers `100%` literal mismatch even when phonology is identical—requiring NFC normalization plus native vs. transliterated CER diagnostics.
4. **Q:** Explain why precomposed Devanagari `U+0958` (`क़`) turns into two codepoints even after calling `unicodedata.normalize("NFC", s)`.  
   **A:** `U+0958` sits on Unicode's official **Composition Exclusion** list, so standard canonical composition (`NFC`) maps both `U+0958` and `U+0915 + U+093C` identically to `[U+0915, U+093C]`.
5. **Q:** Why do utterance-level LID routers require a confidence gate on clips under `0.8` seconds?  
   **A:** Ultra-short greetings (`"Yes"`, `"Okay"`, `"అవును"`) lack distinguishing rhythmic/phonotactic trajectories, causing noisy similarity ties that risk routing audio to the wrong downstream ASR head.
6. **Q:** Which revision argument loads `google/fleurs` safely in `datasets >= 4.0`?  
   **A:** `revision="refs/convert/parquet"` so Parquet shards stream directly without deprecated dataset builder scripts.
7. **Q:** Why does downloading Mozilla Common Voice now require visiting `mozilladatacollective.com`?  
   **A:** Distribution moved onto the **Mozilla Data Collective** platform enforcing registration, API keys, and non-re-identification compliance terms.
8. **Q:** What makes AI4Bharat `IndicVoices-R` essential alongside read corpora for Indian Speech AI?  
   **A:** Its `1,704+` hours capture spontaneous everyday conversational rhythm, diverse regional acoustics, and natural code-switching across `22` Indian languages including Hindi and Telugu.
9. **Q (Numerical):** Compute exact Code-Mixing Index (`CMI`) and switch-point count on the 5-word Hindi–English utterance `"कल model deployment अच्छा चला"`!  
   **A:** Tagged script sequence: `[hi, en, en, hi, hi]` (`N = 5`, `hi = 3`, `en = 2`, dominant $\max c_\ell = 3$). Switches occur twice (`कल->model`, `deployment->अच्छा`). $\text{CMI} = 100 \times (1 - 3/5) = \mathbf{40.0\%}$!
10. **Q (Numerical):** Compare raw UTF-8 byte count (the upper bound for an unmerged byte tokenizer) vs. `CharacterTokenizer` token count for the `8`-scalar Telugu word `"తెలుగులో"` (`[U+0C24, U+0C46, U+0C32, U+0C41, U+0C17, U+0C41, U+0C32, U+0C4B]`)!  
    **A:** In UTF-8, every Telugu block character (`U+0C00..0C7F`) encodes as **`3` bytes**, giving $8 \times 3 = \mathbf{24}$ raw bytes (`3×` expansion before any learned byte-level BPE merges) vs. **`8`** code-point tokens inside `CharacterTokenizer`. Note that an actual trained BPE tokenizer may merge frequent pairs below `24` tokens, so measure with the target checkpoint tokenizer directly.

---

## 9. Verified Primary Sources

- [Scaling Speech Technology to 1,000+ Languages (Pratap et al., 2023 — MMS)](https://arxiv.org/abs/2305.13516) — Multilingual adapter routing, LID, and Indic alignment (`pratap-mms-2023`)
- [XLS-R (Babu et al., 2021)](https://arxiv.org/abs/2111.09296) — 128-language cross-lingual SSL (`xlsr-2021`)
- [Whisper (Radford et al., 2022)](https://arxiv.org/abs/2212.04356) — Multilingual weak supervision & unequal per-language evaluation (`whisper-2022`)
- [Google FLEURS](https://huggingface.co/datasets/google/fleurs) · [Mozilla Data Collective](https://mozilladatacollective.com/) · [IndicVoices-R](https://github.com/AI4Bharat/IndicVoices-R) · [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) · [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (`google-fleurs`, `mozilla-data-collective`, `indicvoices-r-repo`, `qwen3-asr-repo`, `qwen3-tts-repo`)
