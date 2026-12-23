# Part V — Indic & Multilingual Speech AI (`en` / `hi` / `te`)

> **Track Goal:** Understand why **an English-first Speech AI pipeline breaks silently on Indian languages**—and build language-aware engineering across **English (`en`)**, **Hindi (`hi`)**, and **Telugu (`te`)**, covering writing systems, **Unicode `NFC`/`NFD` & UTF-8 bytes**, **native vs. Romanized code-switching**, **multilingual ASR & TTS**, **verified datasets & checkpoints (checked `2026-12-23`)**, **fair per-language evaluation**, and **responsible data ethics** ([`labs/part_05_indic/indic_track_demo.py`](../labs/part_05_indic/indic_track_demo.py)).  
> **Code Modules:** [`src/speech_ai/phase5_indic/`](../src/speech_ai/phase5_indic/__init__.py) · [`phase2_asr/multilingual.py`](../src/speech_ai/phase2_asr/multilingual.py) · [`phase3_tts/text_frontend.py`](../src/speech_ai/phase3_tts/text_frontend.py) · **Interactive Notebook:** [`notebooks/05_indic_multilingual_track.ipynb`](../notebooks/05_indic_multilingual_track.ipynb)  
> **Scope Note:** Part V is a **consolidated thematic track** (not a numbered chapter `29`). It focuses deeply on **`en`, `hi`, and `te`** to illustrate distinct scripts and morphologies—these three languages **do not** represent all 22+ scheduled Indian languages.

---

## Learning Objectives

By the end of Part V, you will be able to:

1. **Beginner:** Explain in plain English why **English, Hindi, and Telugu** need different text and pronunciation rules, what **code-switching** (*Hinglish / Tenglish*) is, why **invisible Unicode differences** break speech models, and why datasets/benchmarks must be **language-aware**.
2. **Intermediate:** Inspect **code points, UTF-8 bytes, `NFC`/`NFD`, and akṣara clusters** in Python, run our unified walkthrough on **`"ఈ audio చాలా clear గా ఉంది"`**, spot **Romanized heuristic failures**, audit **checkpoints & dataset licenses (`2026-12-23`)**, and route mixed text into **G2P**.
3. **Advanced:** Analyze **context-dependent Hindi schwa deletion**, **Telugu vowel-length/gemination**, **Unicode Composition Exclusions (`U+0958`)**, **CMI & switch points**, **cross-lingual representation transfer**, **UTF-8 byte-BPE fertility**, and **ethical dataset governance**.

---

> **A Real-World Moment:**
> Open any Indian voice app or meeting call and listen for ten seconds. Someone casually says: **`"ఈ audio చాలా clear గా ఉంది"`** (*"This audio is very clear"*) — seamlessly mixing **Telugu and English inside one breath**! Send that string into a naive English-first pipeline: Hindi & Telugu words split into **3 bytes per character**, invisible Unicode differences make identical words fail equality checks, and a TTS frontend with no script router simply skips half the sentence.
>
> **Why does multilingual Speech AI require language-aware engineering at every single stage—from raw text bytes to evaluation metrics?**

<div class="audio-demo-card">
  <div class="audio-demo-head">
    <strong>1. English (<code>en_us</code>) — <em>"This audio is very clear."</em> (synthesized macOS <code>Samantha</code>)</strong>
    <span class="audio-demo-meta">1.74 s · 16 kHz mono</span>
    <button class="audio-play-btn" type="button" data-audio-src="assets/audio/p5_en_sample.wav">▶ English</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="assets/audio/p5_en_sample.wav">Download <a href="assets/audio/p5_en_sample.wav">p5_en_sample.wav</a>.</audio>
  <div class="audio-demo-head" style="margin-top:0.75rem;">
    <strong>2. Hindi (<code>hi_in</code>) — <em>"आज मौसम बहुत अच्छा है।"</em> (synthesized macOS <code>Lekha</code>)</strong>
    <span class="audio-demo-meta">1.85 s · 16 kHz mono</span>
    <button class="audio-play-btn" type="button" data-audio-src="assets/audio/p5_hi_sample.wav">▶ Hindi</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="assets/audio/p5_hi_sample.wav">Download <a href="assets/audio/p5_hi_sample.wav">p5_hi_sample.wav</a>.</audio>
  <div class="audio-demo-head" style="margin-top:0.75rem;">
    <strong>3. Telugu (<code>te_in</code>) — <em>"ఈ ఆడియో చాలా క్లియర్ గా ఉంది."</em> (synthesized macOS <code>Geeta</code>)</strong>
    <span class="audio-demo-meta">2.39 s · 16 kHz mono · native-script rendering of walkthrough</span>
    <button class="audio-play-btn" type="button" data-audio-src="assets/audio/p5_te_sample.wav">▶ Telugu</button>
  </div>
  <audio class="demo-audio" controls preload="auto" src="assets/audio/p5_te_sample.wav">Download <a href="assets/audio/p5_te_sample.wav">p5_te_sample.wav</a>.</audio>
</div>

> **Why This Problem Matters:**
> Most speech tutorials quietly assume English: 26 ASCII letters, roughly one-word-per-idea, huge public datasets, and clean `WER` scores. Applying those assumptions blindly to Hindi or Telugu creates **silent accuracy crashes**, unfair benchmarks, broken TTS pronunciation, and models that simply drop languages they never truly learned!

> **In Plain English (No Math Needed):**
> Think of Part V as learning why **one size never fits all languages**:
> - **<abbr class="term-tip" tabindex="0" data-term="Abugida (Indic Scripts)" data-def="A writing system where each consonant letter carries a built-in short vowel sound by default (like 'a' in Hindi/Telugu), modified by attached vowel marks (matras).">Different Scripts &amp; Sounds</abbr>:** English uses an alphabet with weird spelling (`rough` vs. `though`); Hindi drops certain default vowels silently (`कमल` vs. `राम`); Telugu keeps short vs. long vowels strictly distinct (`పలు` *many* vs. `పాలు` *milk*).
> - **<abbr class="term-tip" tabindex="0" data-term="Code-Switching" data-def="Naturally mixing two or more languages inside one sentence or conversation — e.g., Telugu + English ('ఈ audio చాలా clear గా ఉంది') or Hinglish.">Code-Switching</abbr>:** Bilingual speakers casually switch languages mid-sentence — both in native scripts and in Romanized chat (`Tenglish`, `Hinglish`).
> - **<abbr class="term-tip" tabindex="0" data-term="Unicode NFC / NFD" data-def="Two invisible ways computers can store the exact same displayed character (one combined codepoint vs. separate base + mark codepoints). Always normalize to NFC!">Invisible Unicode Twins</abbr>:** The *exact same* Telugu or Hindi letter can be stored with different invisible bytes — breaking search, tokenizers, and evaluation unless normalized to **`NFC`**!
> - **<abbr class="term-tip" tabindex="0" data-term="Checkpoint Manifest Audit" data-def="Checking the exact ISO language codes a model checkpoint actually supports before deploying, rather than guessing from marketing slogans.">Language-Aware Models &amp; Data</abbr>:** Never assume a "multilingual" model actually knows Telugu or Hindi — always check the official model card, license, and **per-language `CER`/`WER`**!

> **Everyday Analogy *(and Its Limit)*:**
> Building multilingual Speech AI with an English-only recipe is like trying to **cook dosa and roti using only a toaster manual**: the kitchen exists, the heat exists, but the rules for texture, timing, and ingredients are fundamentally different! *(Limit: even within Hindi or Telugu, real speakers use dozens of regional dialects and accents that no single standard textbook rule captures completely.)*

### Visual 1 — Three-Language Typology (`en`, `hi`, `te`)

<figure class="editorial-illustration">
  <img src="assets/images/p5_typology_en_hi_te.svg" alt="Comparison of English Latin alphabet, Hindi Devanagari abugida, and Telugu agglutinative abugida showing key ASR and TTS challenges">
  <figcaption><strong>Figure P5.1 — Three-Language Typology Comparison:</strong> Each language breaks a different English-first assumption: irregular spelling (<code>en</code>), context-dependent schwa deletion (<code>hi</code>), and vowel-length + agglutinative suffixes skewing <code>WER</code> (<code>te</code>).</figcaption>
</figure>

### Visual 2 — Why Identical Letters Break Computers (Unicode `NFC` vs. `NFD`)

<figure class="editorial-illustration">
  <img src="assets/images/p5_unicode_nfc_nfd.svg" alt="Unicode NFC and NFD normalization showing Devanagari U+0958 composition exclusion (3 to 6 bytes) and Telugu kai vowel split (6 vs 9 bytes)">
  <figcaption><strong>Figure P5.2 — Same Visual Letter, Different Bytes:</strong> Devanagari <code>U+0958</code> (<code>क़</code>) is a <em>Unicode Composition Exclusion</em> — <code>NFC</code> converts <strong>3 bytes</strong> into <strong>6 bytes</strong> (<code>U+0915 + U+093C</code>). Telugu <code>కై</code> stays <strong>6 bytes</strong> in <code>NFC</code> but splits into <strong>9 bytes</strong> in <code>NFD</code>, breaking naive string matching and <code>CER</code>!</figcaption>
</figure>

### Visual 3 — Native-Script vs. Romanized Code-Switching

<figure class="editorial-illustration">
  <img src="assets/images/p5_codeswitch_native_vs_roman.svg" alt="Visual comparison of native Telugu-English code-switching, Romanized Tenglish, and ambiguous Hinglish word main">
  <figcaption><strong>Figure P5.3 — Native-Script vs. Romanized Code-Switching:</strong> Our walkthrough sentence mixes scripts cleanly (<code>CMI = 33.3%</code>, <code>4</code> switches). In pure ASCII <code>Tenglish</code>/<code>Hinglish</code>, script detection alone fails — and ambiguous words like <strong><code>"main"</code></strong> (English <em>primary</em> vs. Hindi <em>मैं / I</em>) fool simple word-list heuristics!</figcaption>
</figure>

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Ready to walk through `"ఈ audio చాలా clear గా ఉంది"` stage by stage in Python, inspect UTF-8 bytes, check verified datasets &amp; checkpoints (`2026-12-23`), and connect to ASR/TTS?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Engineering Pipelines, Unified Walkthrough & Verified Resources

### 1.1 Unified End-to-End Walkthrough: `"ఈ audio చాలా clear గా ఉంది"`

Follow the **exact same sentence** through all 9 production stages (using [`src/speech_ai/phase5_indic/`](../src/speech_ai/phase5_indic/__init__.py) — zero API keys or gated downloads needed):

| Stage | Input / Operation | Verified Output | What Breaks Without Language Awareness |
|---|---|---|---|
| **1. Raw Text** | `"ఈ audio చాలా clear గా ఉంది"` | `26` chars, `48` UTF-8 bytes | Telugu chars cost `3 bytes` each vs. `1 byte` ASCII |
| **2. Unicode Check** | `inspect_unicode_normalization("కై")` | `NFC: ['U+0C15','U+0C48']` (`6 B`) vs `NFD: 3 cps` (`9 B`) | `NFD == NFC` returns `False` (`len 30 ≠ 29`)! |
| **3. `NFC` Normalize** | `unicodedata.normalize("NFC", text)` | Canonical byte sequence | Prevents `<unk>` drops & inflated `CER` |
| **4. Script Split** | `detect_script_segments(text)` | `5` spans (`te`, `latin`, `te`, `latin`, `te`) | Single-language tokenizer splits poorly |
| **5. Token Lang Hints** | `tag_codeswitched_tokens(text)` | `4 te (native-script)`, `2 en (latin-default)` | Heuristic only — fails on ambiguous Romanized text! |
| **6. Transliteration** | `transliterate_with_backend(...)` | Pure-Python fallback *(drops some vowels — see §1.4)* | Needs `indicnlp` or neural G2P for production quality |
| **7. Routed G2P (Ch. 10)** | `multilingual_text_to_phonemes(text)` | `25` mixed IPA/ARPAbet tokens (`iː <sp> AE1 ...`) | Wrong G2P garbles pronunciation completely |
| **8. ASR / TTS Interface** | `audit_all_checkpoints(("en","hi","te"))` | Whisper/MMS cover `te`; Qwen3-TTS omits `hi`/`te` | Unchecked model cards silently drop languages |
| **9. Evaluation (Ch. 17)** | `mixed_script_cer(ref, hyp)` | `NFC`-normalized per-language `CER` + `WER` | Raw `WER` hides Telugu stem vs. suffix progress |

### 1.2 Visual 4 & 5 — Multilingual ASR & TTS Pipelines

<figure class="editorial-illustration">
  <img src="assets/images/p5_multilingual_asr_pipeline.svg" alt="Multilingual ASR pipeline connecting 16 kHz audio, LID/lang tokens, shared encoder, NFC decoding, and per-language CER evaluation">
  <figcaption><strong>Figure P5.4 — Multilingual ASR Pipeline (Connects Ch. 4–9 &amp; 17):</strong> Verify checkpoint manifest support <em>before</em> passing language prompts, account for `3×` UTF-8 byte expansion on Devanagari/Telugu (`Ch. 5, 8`), and always slice evaluation by language (`en`/`hi`/`te`).</figcaption>
</figure>

<figure class="editorial-illustration">
  <img src="assets/images/p5_multilingual_tts_pipeline.svg" alt="Multilingual TTS pipeline on Telugu-English code-switched text through NFC, script splitting, language-routed G2P, and speaker-conditioned synthesis">
  <figcaption><strong>Figure P5.5 — Multilingual TTS Pipeline (Connects Ch. 10–15):</strong> Normalize to `NFC`, split scripts, route each token to its own ITN/G2P rules (English CMUdict, Hindi schwa rules, Telugu phonology), and condition on a shared speaker embedding (`Ch. 15`) so the voice timbre stays smooth across language switches!</figcaption>
</figure>

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-p5-ind-title fig-p5-ind-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-p5-ind-title">Unified Part V English, Hindi, and Telugu Processing Stack</title>
  <desc id="fig-p5-ind-desc">Multilingual audio and mixed EN/HI/TE transcripts enter Unicode NFC hygiene and script/Romanized code-switching detection, branching cleanly into Checkpoint Audits for ASR, language-aware G2P for TTS, and per-language CER/WER benchmarks.</desc>
  <defs>
    <marker id="p5-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="p5-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#p5-arr)" x1="176" y1="100" x2="214" y2="54"/>
  <line class="ef-edge-accent" marker-end="url(#p5-arr-acc)" x1="176" y1="100" x2="214" y2="146"/>
  <line class="ef-edge" marker-end="url(#p5-arr)" x1="418" y1="54" x2="458" y2="54"/>
  <line class="ef-edge-accent" marker-end="url(#p5-arr-acc)" x1="418" y1="146" x2="458" y2="146"/>
  <line class="ef-edge" marker-end="url(#p5-arr)" x1="636" y1="54" x2="668" y2="92"/>
  <line class="ef-edge-accent" marker-end="url(#p5-arr-acc)" x1="636" y1="146" x2="668" y2="108"/>

  <rect class="ef-card-accent" x="16" y="42" width="160" height="116" rx="8"/>
  <text class="ef-eyebrow-accent" x="96" y="66" text-anchor="middle">UNICODE HYGIENE</text>
  <text class="ef-title" x="96" y="92" text-anchor="middle">NFC Normalize</text>
  <text class="ef-mono" x="96" y="114" text-anchor="middle">inspect_unicode_norm</text>
  <text class="ef-mono" x="96" y="134" text-anchor="middle">U+0958 / U+0C48 safe</text>

  <rect class="ef-card" x="218" y="18" width="200" height="72" rx="8"/>
  <text class="ef-title" x="318" y="42" text-anchor="middle">Akṣara + Code-Switch</text>
  <text class="ef-mono" x="318" y="62" text-anchor="middle">Native te-en / hi-en</text>
  <text class="ef-mono" x="318" y="78" text-anchor="middle">+ Tenglish / Hinglish tags</text>

  <rect class="ef-card-accent" x="218" y="110" width="200" height="72" rx="8"/>
  <text class="ef-title" x="318" y="134" text-anchor="middle">Language-Routed G2P</text>
  <text class="ef-mono" x="318" y="154" text-anchor="middle">EN CMU | HI Schwa | TE</text>
  <text class="ef-mono" x="318" y="170" text-anchor="middle">Ch.10 + Ch.15 cloning</text>

  <rect class="ef-card" x="462" y="18" width="174" height="72" rx="8"/>
  <text class="ef-title" x="549" y="42" text-anchor="middle">Checkpoint Audit</text>
  <text class="ef-mono" x="549" y="62" text-anchor="middle">MMS &amp; Whisper OK (te)</text>
  <text class="ef-mono" x="549" y="78" text-anchor="middle">Qwen3-TTS lacks hi/te</text>

  <rect class="ef-card" x="462" y="110" width="174" height="72" rx="8"/>
  <text class="ef-title" x="549" y="134" text-anchor="middle">Dataset Sources</text>
  <text class="ef-mono" x="549" y="154" text-anchor="middle">FLEURS Parquet | MDC</text>
  <text class="ef-mono" x="549" y="170" text-anchor="middle">IndicVoices-R | IndicTTS</text>

  <rect class="ef-card-link" x="672" y="42" width="132" height="116" rx="8"/>
  <text class="ef-eyebrow-link" x="738" y="66" text-anchor="middle">EVALUATION</text>
  <text class="ef-title" x="738" y="92" text-anchor="middle">Per-Lang CER</text>
  <text class="ef-mono" x="738" y="114" text-anchor="middle">native + romanized</text>
  <text class="ef-mono" x="738" y="134" text-anchor="middle">Bootstrap 95% CI</text>
</svg>
<figcaption><strong>Figure P5.6 — Consolidated Language-Aware Data, Model &amp; Evaluation Stack:</strong> Ties Unicode hygiene, code-switching, verified open checkpoints, and dataset selection into one auditable EN/HI/TE architecture.</figcaption>
</figure>

### 1.3 Verified Indic Datasets & Checkpoints (Checked `2026-12-23`)

**Datasets (`src/speech_ai/phase5_indic/datasets_catalog.py`):**

| Dataset | Access Tier | License | Verified `en`/`hi`/`te` | Key Notes & Limitations |
|---|---|---|---|---|
| **[Google FLEURS](https://huggingface.co/datasets/google/fleurs)** | **Open / Public** | `CC-BY-4.0` | `en_us`, `hi_in`, `te_in` (102 langs) | Evaluation benchmark; with `datasets>=4.0` pass `revision="refs/convert/parquet"` (`build_fleurs_load_kwargs`) |
| **[AI4Bharat Indic-TTS](https://github.com/AI4Bharat/Indic-TTS)** | **Open Repo** *(verify weight terms)* | MIT / CC-BY-4.0 | `hi`, `te` | Studio multi-speaker FastPitch + HiFi-GAN; formal read style |
| **[IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r)** | **Gated** (`hf login` + accept terms) | `CC-BY-4.0` | `hi`, `te` (22 Indian langs, `1,704 h`) | Restored speech for ASR/TTS (`10,496+` speakers; `9–175 h`/lang) |
| **[Common Voice (MDC)](https://mozilladatacollective.com/)** | **Gated Account + API Key** *(moved `2025-10-31`)* | `CC0 1.0` (core Scripted Speech) | `en`, `hi`, `te` | Hosted on **Mozilla Data Collective**; crowd accents vary widely, follow MDC Terms |

**Model Checkpoints (`audit_all_checkpoints`):**
- **Verified `en`, `hi`, `te`:** [`openai/whisper-small` / `whisper-large-v3`](https://arxiv.org/abs/2212.04356), [`facebook/mms-1b-all`](https://arxiv.org/abs/2305.13516) (`eng`, `hin`, `tel` adapters), `facebook/wav2vec2-xls-r-300m`, [`AI4Bharat Indic-TTS`](https://github.com/AI4Bharat/Indic-TTS), [`AI4Bharat IndicF5`](https://github.com/AI4Bharat/IndicF5).
- **Important Gaps (Never Infer From Marketing Counts!):** [`Qwen3-ASR`](https://github.com/QwenLM/Qwen3-ASR) lists 52 languages/dialects (companion aligner: 11 languages) — our local audit fixture `Qwen/Qwen3-ASR-example` models a partial-coverage check reminding you to verify exact target ISO codes before deploying; [`Qwen3-TTS`](https://github.com/QwenLM/Qwen3-TTS) officially lists **10 baseline languages** (`zh, en, ja, ko, de, fr, ru, pt, es, it`) — **`hi` and `te` are NOT built into the official baseline** (separate community fine-tunes exist).

### 1.4 Try It in Python (Expected Output Verified)

Run our exact Unicode byte check, `"ఈ audio చాలా clear గా ఉంది"` walkthrough, and ambiguous Romanized failure demo:

```python
import unicodedata
from speech_ai.phase5_indic import analyze_bilingual_utterance, transliterate_with_backend

for label, s in [("HI U+0958", "\u0958"), ("TE కై NFC", unicodedata.normalize("NFC", "కై")), ("TE కై NFD", unicodedata.normalize("NFD", "కై"))]:
    b = s.encode("utf-8")
    print(f"{label:10s} | cps={[f'U+{ord(c):04X}' for c in s]} | {len(b)} bytes ({b.hex(' ')})")

walk = analyze_bilingual_utterance("ఈ audio చాలా clear గా ఉంది")
print("Walkthrough CMI:", walk["word_cmi_including_romanized"], "switches:", walk["word_switch_points"], "tags:", [(t, l) for t, l, _ in walk["word_tags"]])
amb = analyze_bilingual_utterance("main menu open karo")
print("Ambiguous trap:", [(t, l, src) for t, l, src in amb["word_tags"]])
print("Fallback translit note:", transliterate_with_backend("నమస్కారం తెలుగు", lang="te")["romanized"])
```

```output
HI U+0958  | cps=['U+0958'] | 3 bytes (e0 a5 98)
TE కై NFC  | cps=['U+0C15', 'U+0C48'] | 6 bytes (e0 b0 95 e0 b1 88)
TE కై NFD  | cps=['U+0C15', 'U+0C46', 'U+0C56'] | 9 bytes (e0 b0 95 e0 b1 86 e0 b1 96)
Walkthrough CMI: 33.33 switches: 4 tags: [('ఈ', 'te'), ('audio', 'en'), ('చాలా', 'te'), ('clear', 'en'), ('గా', 'te'), ('ఉంది', 'te')]
Ambiguous trap: [('main', 'en', 'latin-default'), ('menu', 'en', 'latin-default'), ('open', 'en', 'latin-default'), ('karo', 'hi', 'romanized-lexicon')]
Fallback translit note: nmskaarm telugu
```

*(Honest note: the built-in pure-Python fallback transliterator drops inherent `'a'` vowels inside `నమస్కారం -> nmskaarm` — install optional `indic-nlp-library` for full linguistic transliteration!)*

### 1.5 Full CLI Lab

```bash
uv run python labs/part_05_indic/indic_track_demo.py --demo
```

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the phonological analysis (Hindi schwa, Telugu gemination, UTF-8 byte-BPE lag), CMI math, fair evaluation rules, and responsible data ethics?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Phonology, Cross-Lingual Transfer, Fairness & Ethics

### 2.1 Phonological & Orthographic Edge Cases (`en`, `hi`, `te`)

- **Hindi Context-Dependent Schwa Deletion ([Choudhury et al., 2004](https://aclanthology.org/W04-0103/); [Narasimhan et al., 2004](https://doi.org/10.1023/B:IJST.0000037075.71599.62)):** `कमल` → `/kəməl/` (final schwa drops), `कमला` → `/kəmlɑː/` (medial schwa drops before long vowel), `राम` → `/rɑːm/` — **never** a universal blanket rule (compounds, poetry, and halant clusters like `सत्य` preserve schwa!).
- **Telugu Vowel Length & Agglutination:** `పలు` (`/palu/`, *many*) vs. `పాలు` (`/paːlu/`, *milk*), plus geminates (`అక్క`) and multi-morpheme suffixes mean **wide SpecAugment time masks (`Ch. 3`) erase phonemic contrasts** and **single-character slips fail whole words under `WER`**!
- **Grapheme Clusters (`akṣaras`) vs. Code Points:** `split_indic_aksharas("నమస్కారం")` returns `['న', 'మ', 'స్కా', 'రం']` (`4` visual clusters built from `8` Unicode code points!).
- **Code-Mixing Index (`CMI`):** `CMI = 100 * (1 - max_lang_count / total_lang_tokens)` reaches `50%` for balanced bilingual switching (exceeding `50%` only with `3+` languages). Distinguish **borrowing** (established loanwords like *"bus"*, *"phone"*) from dynamic **code-switching**.
- **Cross-Lingual Transfer & Low-Resource Adaptation:** Shared encoders (`XLS-R`, `MMS`, `Whisper`) transfer acoustic features across languages, while **UTF-8 byte-BPE (`Ch. 5, 8`)** spends `~3×` more tokens per Devanagari/Telugu character than ASCII — causing **decoder lag** in streaming/full-duplex models (`Ch. 23`). Use LoRA (`Ch. 7`), language-specific SentencePiece, or adapter heads (`MMS`).

### 2.2 Evaluation Fairness & Responsible Multilingual Data Engineering

- **Why One `WER` Fails:** Always slice `WER` **and** `CER` per language (`en`/`hi`/`te`) with `NFC` parity, paired bootstrap `95%` CIs (`Ch. 17`), accent/dialect buckets, speaker diversity, and separate **code-switched vs. monolingual** test slices!
- **Ethics & Governance Checklist:** Obtain explicit **speaker consent** (especially before voice cloning, `Ch. 15`), obey dataset terms (MDC `no re-identification / re-hosting`, `IndicVoices-R CC-BY-4.0`), represent regional dialects fairly rather than only urban studio speakers, document low-resource data scarcity honestly, and include community reviewers when building public-facing tools.

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Where This Connects Next

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Multilingual ASR (Ch. 4–9)</div>
    <strong>Code-Switched Assistants</strong>
    Handles `te-en` &amp; `hi-en` customer calls without Unicode corruption or missing Telugu vocab.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Indic TTS (Ch. 10–15)</div>
    <strong>Natural Bilingual Voices</strong>
    Pairs script-routed G2P with shared speaker conditioning (`IndicF5` / `Indic-TTS`).
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Next Frontier (Ch. 22–28)</div>
    <strong>Indic Speech-LLMs &amp; Agents</strong>
    Avoid `3×` UTF-8 text lag in Moshi (`Ch. 23`) and preserve regional speech in Voice Agents (`Ch. 27–28`).
  </div>
</div>

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>Akṣara</dt><dd>Visual Indic orthographic syllable cluster combining consonants, virama conjuncts, and vowel matras.</dd></div>
  <div class="glossary-card"><dt>Composition Exclusion</dt><dd>Unicode code point like <code>U+0958</code> that always decomposes (<code>U+0915 + U+093C</code>) even under <code>NFC</code>.</dd></div>
  <div class="glossary-card"><dt>Schwa Deletion</dt><dd>Context-dependent omission of the inherent Hindi <code>/ə/</code> vowel (absent word-finally in standard Telugu).</dd></div>
  <div class="glossary-card"><dt>Code-Mixing Index (CMI)</dt><dd>Percentage of non-dominant language tokens in an utterance (<code>0%</code> monolingual, up to <code>50%</code> bilingual).</dd></div>
  <div class="glossary-card"><dt>Hinglish / Tenglish</dt><dd>Hindi or Telugu typed in Latin/ASCII letters — ambiguous for script-only language detectors.</dd></div>
  <div class="glossary-card"><dt>FLEURS Parquet Revision</dt><dd><code>revision="refs/convert/parquet"</code> required for <code>google/fleurs</code> on <code>datasets&gt;=4.0</code>.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Listen &amp; Compare:** Play all 3 synthesized samples (`English`, `Hindi`, `Telugu`) above and note in 2 plain sentences why a single English G2P dictionary cannot read all three.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Unicode Byte Detective:** Run `inspect_unicode_normalization` on both `"\u0958"` and `unicodedata.normalize("NFD", "కై")` and verify their UTF-8 byte lengths.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Break the Heuristic:** Test `tag_codeswitched_tokens` on `"main menu open karo"` vs. `"main ghar ja raha hoon"` and explain why lexicon tagging misses `"main"`.
4. <span class="tier-badge tier-advanced">Advanced</span> **Offline-First Dataset Plan:** Draft a reproducible evaluation plan (`Ch. 19` template) comparing `openai/whisper-small` zero-shot vs. LoRA on `google/fleurs` (`te_in`, `hi_in`, `en_us`) sliced by `CER` and `WER` with `95%` bootstrap CIs.

---

> **Part V Summary & Key Takeaways:**
> - **Language-aware everywhere:** Normalize to **`NFC`** at every boundary, respect Hindi schwa & Telugu vowel length, and never trust script-only heuristics on Romanized text.
> - **Verify before deploying:** Check real checkpoint cards (`Qwen3-TTS` omits `hi`/`te`; `Whisper`/`MMS` cover both!) and pin dataset licenses (`FLEURS` Parquet, gated `IndicVoices-R`, MDC `Common Voice`).
> - **Continue reading:** Jump to **[Part VI · Chapter 22 — CosyVoice & MaskGCT](chapters/chapter_22_cosyvoice_maskgct.md)** or **[Notebook 5](../notebooks/05_indic_multilingual_track.ipynb)**!

## 6. Further Reading & Verified Research Sources

- **Linguistics & Phonology:** [Choudhury et al. (2004) — Schwa Deletion](https://aclanthology.org/W04-0103/) · [Narasimhan et al. (2004) — Hindi TTS Schwa](https://doi.org/10.1023/B:IJST.0000037075.71599.62)
- **Multilingual Models:** [Whisper (Radford et al., 2022)](https://arxiv.org/abs/2212.04356) · [MMS (Pratap et al., 2023)](https://arxiv.org/abs/2305.13516) · [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) · [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) · [Indic-TTS](https://github.com/AI4Bharat/Indic-TTS) · [IndicF5](https://github.com/AI4Bharat/IndicF5)
- **Datasets (verified `2026-12-23`):** [Google FLEURS](https://huggingface.co/datasets/google/fleurs) · [IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r) · [Mozilla Data Collective](https://mozilladatacollective.com/) · [Common Voice Portal](https://commonvoice.mozilla.org/en/datasets)
