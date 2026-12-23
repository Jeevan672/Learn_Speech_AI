# Chapter 8 — Multilingual ASR, Language Identification, Code-Switching, and Indian-Language Systems (Part V Track)

> **Chapter Goal:** Build the engineering discipline required for genuine multilingual Speech AI—focusing on **English (`en`), Hindi (`hi`), and Telugu (`te`)**—covering programmatic checkpoint manifest audits, Acoustic **Language Identification (`CosinePrototypeLID`)**, **Unicode `NFC` vs. `NFD` byte traps**, **Code-Mixing Index (`CMI`) arithmetic**, script-aware evaluation, and verified Indic datasets ([`labs/part_02/chapter_08_multilingual.py`](../../labs/part_02/chapter_08_multilingual.py)).  
> **Code Module:** [`src/speech_ai/phase2_asr/multilingual.py`](../../src/speech_ai/phase2_asr/multilingual.py) · [`src/speech_ai/phase5_indic/`](../../src/speech_ai/phase5_indic/__init__.py) · **Notebook:** [`notebooks/02_asr_speech_to_text.ipynb`](../../notebooks/02_asr_speech_to_text.ipynb)

---

## Learning Objectives

By the end of Chapter 8, you will be able to:

1. **Beginner:** Explain in plain English why *"multilingual"* never guarantees Hindi or Telugu support, why two **identical-looking Unicode letters** can break computer matching, and how real speakers mix languages mid-sentence (**code-switching**).
2. **Intermediate:** Audit checkpoints via `verify_checkpoint_languages`, normalize `U+0958` and Telugu `కై` cleanly to `NFC`, compute **`CMI`** & dual **native vs. romanized CER**, and load `google/fleurs` safely with `revision="refs/convert/parquet"`.
3. **Advanced:** Analyze **Cosine Prototype LID** confidence decay on ultra-short utterances (`< 0.8 s`), Unicode **Composition Exclusions**, UTF-8 byte-BPE vs. SentencePiece fertility bounds, and per-language adapter routing in **MMS**.

---

> **A Real-World Moment:**
> Imagine a friend in Hyderabad sends a voice note: **`"meeting start అయింది let us go"`**. Your product manager picks a popular open-source model labeled *"Multilingual Voice AI!"*—only to discover on launch day that **(1)** it silently skips **Telugu**, **(2)** scores identical-looking Telugu syllables as **100% wrong** because of invisible byte mismatches, and **(3)** crashes standard WER because English words sit inside Telugu grammar!

> **Why This Problem Matters:**
> Chapters 4–7 treated speech recognition as if every speaker uses one clean language and one alphabet. Real users across India—and worldwide—switch seamlessly between **English, Hindi, and Telugu** inside the same sentence. Multilingual reliability depends as much on **Unicode hygiene, manifest audits, and script-aware metrics** as on neural network depth!

> **In Plain English (No Math Needed):**
> Before training or shipping any multilingual voice system, check three everyday traps:
> - **Don't trust the label *"multilingual"*:** Always verify exact `en`, `hi`, and `te` coverage inside the model's real supported-language list.
> - **Invisible Unicode twins:** Two words that look *identical* on screen can hold completely different underlying bytes. Running **<abbr class="term-tip" tabindex="0" data-term="Unicode NFC" data-def="Normalization Form C — converts visually equivalent sequences into one canonical standard byte representation so strings match reliably.">Unicode NFC</abbr>** forces both onto one standard form.
> - **<abbr class="term-tip" tabindex="0" data-term="Code-Switching" data-def="Switching naturally between two or more languages inside a single utterance or sentence (e.g., Hinglish or Tenglish).">Code-switching</abbr> needs smart grading:** If a model hears `"ఈ audio బాగుంది"` accurately but spells it in Roman letters (`"ee audio baagundi"`), raw spelling error marks it harshly—pairing **native CER** with **phonetic Romanized CER** separates *hearing mistakes* from *script-choice mistakes*!

> **Everyday Analogy:**
> Think of a **multilingual hotel receptionist** checking three things before answering a guest: **(1)** *"Do I actually speak their language?"* (Checkpoint Audit), **(2)** *"Are we both writing dates in the same format?"* (Unicode `NFC`), and **(3)** *"If a guest speaks half-English, half-Telugu, should I grade them fairly on both meaning and spelling?"* (Dual CER scoring).

### The Multilingual ASR Pipeline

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
<figcaption><strong>Figure 8.1 — Script-Aware Indian Code-Switching Pipeline:</strong> Stage 1 confirms the model supports <code>en/hi/te</code> before running. Stage 2 tags contiguous Latin, Devanagari, and Telugu runs to measure code-mixing (<code>CMI</code>). Stage 3 canonicalizes every character to <code>NFC</code>. Stage 4 scores both literal script accuracy and phonetic transliterated accuracy so acoustic vs. spelling errors stay separate.</figcaption>
</figure>

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Want to see exact byte differences for Hindi क़ and Telugu కై, compute CMI by hand, and run the audit script in Python?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Checkpoint Audits, Unicode Bytes & Code-Switching

### 1.1 Never Assume Language Support From the Word "Multilingual"

- **`Qwen3-ASR`** ([Qwen3-ASR repo](https://github.com/QwenLM/Qwen3-ASR)) explicitly covers **Hindi (`hi`)** yet omits **Telugu (`te`)**.
- **`Qwen3-TTS`** ([Qwen3-TTS repo](https://github.com/QwenLM/Qwen3-TTS)) covers **10 major languages**—none of which are Indian languages (`hi` or `te`)!
- Even inside checkpoints supporting all three (`en`, `hi`, `te`), such as **Whisper** ([Radford et al., 2022](https://arxiv.org/abs/2212.04356)), accuracy varies sharply by web training hours.
- Meta's **MMS** (*Massively Multilingual Speech*, [Pratap et al., 2023](https://arxiv.org/abs/2305.13516)) plugs compact **per-language adapter modules + dedicated vocabulary heads** (`eng`, `hin`, `tel`) onto a shared XLS-R backbone rather than cramming `1,100+` scripts into one softmax head.

*(Note: `verify_checkpoint_languages` checks our **local support catalog**—for production deployments, pin model revisions and inspect the live Hugging Face model card and tokenizer config directly!)*

### 1.2 Unicode `NFC` vs. `NFD` — Invisible Byte Traps

<figure class="editorial-illustration">
  <img src="../assets/images/ch08_unicode_nfc_bytes.svg" alt="Unicode NFC normalization merging Hindi U+0958 and U+0915+093C, and Telugu NFC and NFD forms">
  <figcaption><strong>Figure 8.2 — Two Identical-Looking Characters, Different Bytes:</strong> Left shows Hindi <code>क़</code>, where <code>U+0958</code> sits on Unicode's <em>Composition Exclusion</em> list—meaning <code>NFC()</code> canonicalizes both forms to <code>U+0915 + U+093C</code> (6 bytes). Right shows Telugu <code>కై</code>, where decomposed <code>NFD</code> splits into 3 scalars (9 bytes) while <code>NFC</code> merges it cleanly into 2 scalars (6 bytes).</figcaption>
</figure>

| Surface Word | Codepoints (`NFC`) | Raw UTF-8 Bytes | Native `CharacterTokenizer` | Indic SentencePiece (`~16k`, typical) |
|---|---|---|---|---|
| **`"hello"`** (`en`) | `5` scalars | **`5` bytes** | `5` char tokens | `1–2` subwords |
| **`"नमस्ते"`** (`hi`) | `6` scalars | **`18` bytes** (`3 × 6`) | `6` char tokens | `1–2` subwords |
| **`"నమస్తే"`** (`te`) | `6` scalars | **`18` bytes** (`3 × 6`) | `6` char tokens | `1–2` subwords |

> **Critical Distinction — UTF-8 Bytes $\ne$ BPE Token Count:** Raw UTF-8 encodes ASCII Latin in `1` byte vs. `3` bytes for Devanagari/Telugu (`U+0900..U+0C7F`). However, byte-level BPE learns corpus-dependent merges, so always measure actual token counts using your checkpoint's tokenizer!

### 1.3 Worked Code-Mixing Index (`CMI`) Arithmetic

Given $N$ language-tagged words with dominant language count $\max_\ell c_\ell$, **`compute_code_switch_metrics`** computes:
$$\text{CMI} = 100 \cdot \left(1 - \frac{\max_{\ell} c_\ell}{N}\right)$$
- **`"meeting start అయింది let us go"`**: `6` tagged words (`5` Latin + `1` Telugu), `2` switch points $\implies$ $\text{CMI} = 100 \times (1 - 5/6) = \mathbf{16.67\%}$.
- **`"ఈ audio చాలా clear గా ఉంది"`**: `6` tagged words (`4` Telugu + `2` Latin), `4` switch points $\implies$ $\text{CMI} = 100 \times (1 - 4/6) = \mathbf{33.33\%}$.
- For any 2-language utterance ($\max_\ell c_\ell \ge N/2$), **bilingual CMI is bounded in `[0%, 50%]`**—exceeding `50%` only with `3+` languages!

### 1.4 Try It in Python (Expected Output Verified)

```python
import unicodedata
from speech_ai.phase2_asr.multilingual import (
    compute_code_switch_metrics, mixed_script_cer, verify_checkpoint_languages,
)

for raw, name in [("\u0958", "U+0958 raw"), ("\u0915\u093c", "U+0915+093C"), ("\u0c15\u0c48", "Telugu kai NFC"), ("\u0c15\u0c46\u0c56", "Telugu kai NFD")]:
    nfc = unicodedata.normalize("NFC", raw)
    print(f"{name:16s}: raw_len={len(raw)} bytes={len(raw.encode())} | nfc_len={len(nfc)} bytes={len(nfc.encode())}")

print("CMI:", compute_code_switch_metrics("meeting start అయింది let us go"))
print("mixed_script_cer:", mixed_script_cer("ఈ audio బాగుంది", "ee audio baagundi"))
print("Qwen3-TTS check:", verify_checkpoint_languages("Qwen/Qwen3-TTS-example", ("en", "hi", "te"))["missing"])
```

```output
U+0958 raw      : raw_len=1 bytes=3 | nfc_len=2 bytes=6
U+0915+093C     : raw_len=2 bytes=6 | nfc_len=2 bytes=6
Telugu kai NFC  : raw_len=2 bytes=6 | nfc_len=2 bytes=6
Telugu kai NFD  : raw_len=3 bytes=9 | nfc_len=2 bytes=6
CMI: {'token_count': 6, 'switch_points': 2, 'cmi': 16.67, 'script_counts': {'latin': 5, 'telugu': 1}}
mixed_script_cer: {'native_cer': 0.6666666666666666, 'romanized_cer': 0.17647058823529413}
Qwen3-TTS check: ['hi', 'te']
```

Look at that `mixed_script_cer` result: **`native_cer = 0.67`** dropped straight to **`romanized_cer = 0.18`** — proving the model heard almost the whole utterance accurately and mostly disagreed on **script choice**!

### 1.5 Full CLI Lab & Contract Table

```bash
uv run python labs/part_02/chapter_08_multilingual.py --demo
```

| Component / Function (`phase2_asr/multilingual.py`) | Input | Output | Purpose / Invariant |
|---|---|---|---|
| **`verify_checkpoint_languages`** | `checkpoint_id`, `("en", "hi", "te")` | Coverage dict (`missing`, `all_covered`) | Audits against local checkpoint catalog |
| **`CosinePrototypeLID`** | `[N, D]` pooled audio embeddings | Temperature softmax probs | L2 unit-sphere centroids invariant to volume |
| **`classify_char_script`** | Single Unicode char | `"latin"`, `"devanagari"`, `"telugu"`, `"other"` | Routes `U+0900..097F` & `U+0C00..0C7F` cleanly |
| **`detect_script_segments`** | Mixed `te-en` / `hi-en` string | `list[ScriptSpan]` | Preserves word-internal spacing per contiguous run |
| **`compute_code_switch_metrics`** | Utterance string | `token_count`, `switch_points`, `cmi` | `cmi = 0.0` monolingual; `<= 50.0` for 2 languages |
| **`mixed_script_cer`** | `ref`, `hyp` | `native_cer`, `romanized_cer` | Normalizes both inputs strictly via `NFC` first |

### 1.6 Multilingual Datasets & Verified Licensing Discipline

1. **[Google FLEURS](https://huggingface.co/datasets/google/fleurs):** `102`-language benchmark (`en_us`, `hi_in`, `te_in`). Under `datasets >= 4.0`, always pass `revision="refs/convert/parquet"` because Python loading scripts are deprecated!
2. **[Mozilla Data Collective](https://mozilladatacollective.com/) ([Common Voice](https://commonvoice.mozilla.org/en/datasets)):** Requires registration, non-re-identification terms acceptance, and an API key.
3. **[AI4Bharat IndicVoices-R](https://github.com/AI4Bharat/IndicVoices-R) ([Hugging Face repo](https://huggingface.co/datasets/ai4bharat/indicvoices_r)):** `1,704+` hours across `22` Indian languages (`hi`, `te` included), gated under `CC-BY-4.0`.

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the Cosine Prototype LID softmax math and Dual-Script CER error decomposition?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Acoustic LID & Dual-Script Error Decomposition

**Audio LID cannot read alphabet glyphs**—English with an Indian accent, Hindi, and Telugu share vocal-tract acoustics between `100–8,000 Hz`. Middle Transformer layers separate languages across segmental cues (retroflex stops `/ʈ, ɖ/`, aspiration `pʰ, bʱ`, Telugu vowel quantity) and phonotactic rhythm (consonant-cluster codas vs. Telugu CV-CV cadence). **`CosinePrototypeLID`** L2-normalizes pooled utterance embeddings $\hat{x}$ against class unit centroids $\mu_\ell$ with temperature $\tau = 0.15$:

$$P(\ell \mid x) = \frac{\exp(\hat{x}^\top \mu_\ell / \tau)}{\sum_{\ell'} \exp(\hat{x}^\top \mu_{\ell'} / \tau)}$$

> **Short-Utterance Calibration:** Under `0.8 s` (`"Okay"`, `"Yes"`, `"అవును"`), acoustic prototypes overlap heavily—calibrate rejection thresholds on held-out dev clips or route ambiguous short turns into bilingual decoders.

<details class="quiz-answer">
<summary>Diagnostic Derivation — Separating Acoustic Errors From Orthographic Script Drift (<code>mixed_script_cer</code>)</summary>
<div class="quiz-answer-body">

<p>When scoring code-switched ASR on Indic corpora, an ordinary edit distance lumps two completely unrelated errors together:</p>
<ol>
<li><strong>Native CER (<code>native_cer</code>):</strong> Computed strictly on <code>unicodedata.normalize("NFC", s)</code>. Penalizes <code>"namaste"</code> against <code>"नमस्ते"</code> at <code>100%</code>, catching strict transcription script requirements cleanly.</li>
<li><strong>Romanized Phonetic CER (<code>romanized_cer</code>):</strong> Maps both reference and hypothesis deterministically into ASCII phonetic equivalents (<code>romanize_indic_text</code>) first! If <code>native_cer = 0.67</code> while <code>romanized_cer = 0.18</code>, the acoustic model heard most syllables accurately and disagreed primarily on Latin vs. Devanagari/Telugu script orthography!</li>
</ol>

</div>
</details>

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Research Maturity

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Customer Support</div>
    <strong>Bilingual Voice Bots (HI/TE-EN)</strong>
    Code-switching aware scoring catches real speech errors without unfairly penalizing Romanized brand names like `"OTP"` or `"meeting"`.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Model Selection</div>
    <strong>Pre-Flight Language Audits</strong>
    Checking checkpoint language coverage early avoids spending weeks fine-tuning a base model that lacks Telugu or Hindi tokens.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Dataset Hygiene</div>
    <strong>NFC-Clean Training Corpora</strong>
    Canonicalizing transcripts before vocabulary construction eliminates duplicate tokens and invisible exact-match evaluation bugs.
  </div>
</div>

**Research Maturity:** <span class="tier-badge tier-established">Established</span> Unicode NFC, XLS-R, Whisper, and MMS adapter routing · <span class="tier-badge tier-emerging">Emerging Research</span> Seamless native code-switching speech-LLMs and dialect-robust Indian ASR.

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>Unicode NFC</dt><dd>Canonical normalization mapping visually identical scalar sequences to one standard byte form.</dd></div>
  <div class="glossary-card"><dt>Composition Exclusion</dt><dd>Precomposed scalars (like Hindi <code>U+0958</code>) that Unicode <code>NFC()</code> intentionally decomposes into base + mark.</dd></div>
  <div class="glossary-card"><dt>Code-Switching</dt><dd>Alternating between languages inside one sentence (e.g., Hinglish or Tenglish).</dd></div>
  <div class="glossary-card"><dt>CMI (Code-Mixing Index)</dt><dd><code>100 × (1 − max c_ℓ / N)</code>; measures language mix (`0%` = single language, `≤ 50%` = bilingual).</dd></div>
  <div class="glossary-card"><dt>Acoustic LID</dt><dd>Classifying spoken language from sound cues (phonemes & rhythm) without reading text.</dd></div>
  <div class="glossary-card"><dt>Dual Script CER</dt><dd>Pairing native-script CER with phonetic Romanized CER to separate hearing vs. spelling errors.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Why "Multilingual" Needs Checking:** Explain to a product manager in 2 plain sentences why deploying an English/Hindi model on Telugu users fails silently without checking the language list first.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Audit Production Checkpoints:** Run `verify_checkpoint_languages` across `"openai/whisper-large-v3"`, `"facebook/mms-1b-all"`, `"Qwen/Qwen3-ASR-example"`, and `"Qwen/Qwen3-TTS-example"` for `("en", "hi", "te")`.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Composition Exclusion Lab:** Inspect `list("\u0958".encode("utf-8"))` vs. `unicodedata.normalize("NFC", "\u0958").encode("utf-8")` and verify why raw `==` fails before normalization.
4. <span class="tier-badge tier-advanced">Advanced</span> **Dual CER Diagnosis:** Score `"ఈ audio బాగుంది"` against Romanized `"ee audio baagundi"` and build a small confusion table separating orthographic vs. acoustic substitutions.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why can trusting `"multilingual"` on a model card without inspecting per-language manifests break an Indian deployment?  
   **A:** Coverage varies dramatically—for instance `Qwen3-ASR` supports Hindi yet omits Telugu, and `Qwen3-TTS` omits all Indian languages—making manifest auditing mandatory.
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
9. **Q:** *(Numerical)* Compute exact Code-Mixing Index (`CMI`) and switch-point count on the 5-word Hindi–English utterance `"कल model deployment अच्छा चला"`!  
   **A:** Tagged script sequence: `[hi, en, en, hi, hi]` (`N = 5`, `hi = 3`, `en = 2`, dominant $\max c_\ell = 3$). Switches occur twice (`कल->model`, `deployment->अच्छा`). $\text{CMI} = 100 \times (1 - 3/5) = \mathbf{40.0\%}$!
10. **Q:** *(Numerical)* Compare raw UTF-8 byte count (the upper bound for an unmerged byte tokenizer) vs. `CharacterTokenizer` token count for the `8`-scalar Telugu word `"తెలుగులో"` (`[U+0C24, U+0C46, U+0C32, U+0C41, U+0C17, U+0C41, U+0C32, U+0C4B]`)!  
    **A:** In UTF-8, every Telugu block character (`U+0C00..0C7F`) encodes as **`3` bytes**, giving $8 \times 3 = \mathbf{24}$ raw bytes (`3×` expansion before any learned byte-level BPE merges) vs. **`8`** code-point tokens inside `CharacterTokenizer`. Note that an actual trained BPE tokenizer may merge frequent pairs below `24` tokens, so measure with the target checkpoint tokenizer directly.

---

> **Chapter Summary & Key Takeaways:**
> - **Audit first:** Never assume `"multilingual"` includes Hindi and Telugu—always verify exact language coverage!
> - **Normalize to `NFC`:** Stops invisible byte mismatches on Hindi `U+0958` and Telugu `కై`.
> - **Evaluate code-switching smartly:** Combine `CMI` with paired **native + Romanized CER** to separate hearing vs. script-choice errors.
> - **Complete ASR Journey:** You now have the full stack — Ch. 4 (CTC) → Ch. 5 (Attention/Whisper) → Ch. 6 (SSL) → Ch. 7 (Tokenizers/Beam/LoRA) → Ch. 8 (Multilingual/Indic) → Ch. 9 (Streaming Conformer/RNN-T) → Ch. 21 (TDT)!

## 7. Further Reading & Verified Research Sources

**Datasets & Open Ecosystem (Beginner–Intermediate):**
- [Google FLEURS](https://huggingface.co/datasets/google/fleurs) · [Mozilla Data Collective](https://mozilladatacollective.com/) · [IndicVoices-R](https://github.com/AI4Bharat/IndicVoices-R) · [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) · [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (`google-fleurs`, `mozilla-data-collective`, `indicvoices-r-repo`, `qwen3-asr-repo`, `qwen3-tts-repo`)

**Primary Research Papers (Advanced):**
- [Scaling Speech Technology to 1,000+ Languages (Pratap et al., 2023 — MMS)](https://arxiv.org/abs/2305.13516) — Multilingual adapter routing, LID, and Indic alignment (`pratap-mms-2023`)
- [XLS-R (Babu et al., 2021)](https://arxiv.org/abs/2111.09296) — 128-language cross-lingual SSL (`xlsr-2021`)
- [Whisper (Radford et al., 2022)](https://arxiv.org/abs/2212.04356) — Multilingual weak supervision & unequal per-language evaluation (`whisper-2022`)
