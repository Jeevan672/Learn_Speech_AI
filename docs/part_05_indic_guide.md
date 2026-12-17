# Part V — Consolidated Multilingual & Indic Speech Track (`en` / `hi` / `te`)

> **Track Goal:** Pull together **English (`en`)**, **Hindi (`hi`)**, and **Telugu (`te`)** linguistics, Unicode pitfall defenses, script segmentation, **`te-en` / `hi-en` code-switching**, checkpoint manifest audits, and current **Indian-language datasets** across every chapter of Parts I–IV (`labs/part_05_indic/indic_track_demo.py`).  
> **Code Modules:** [`src/speech_ai/phase5_indic/`](../src/speech_ai/phase5_indic/__init__.py) · [`phase2_asr/multilingual.py`](../src/speech_ai/phase2_asr/multilingual.py) · [`phase3_tts/text_frontend.py`](../src/speech_ai/phase3_tts/text_frontend.py)  
> **Interactive Notebook:** [`notebooks/05_indic_multilingual_track.ipynb`](../notebooks/05_indic_multilingual_track.ipynb)

---

## 1. Three-Language Typology Matrix (`en`, `hi`, `te`)

Designing robust Speech AI across English, Hindi, and Telugu means respecting three distinct writing systems and phonological structures instead of assuming Latin ASCII conventions apply globally:

| Language | Code (`FLEURS`) | Script & Block | Writing System | Key ASR / TTS Traps |
|---|---|---|---|---|
| **English** | `en` (`en_us`) | Latin (`U+0041–U+007A`) | Deep Alphabet | Non-phonemic spelling, abbreviations (`Dr.`, `$25`, `16 kHz`), stress-timed reduction |
| **Hindi** | `hi` (`hi_in`) | Devanagari (`U+0900–U+097F`) | Abugida (schwa default) | Context-dependent **schwa deletion** (`कमल` `/kəməl/` vs. `राम` `/raːm/`), `क़` Composition Exclusion (`U+0958` $\to$ `U+0915 + U+093C`) |
| **Telugu** | `te` (`te_in`) | Telugu (`U+0C00–U+0C7F`) | Agglutinative Abugida | **No final schwa deletion**, strict vowel length (`ఎ/ఏ`, `ఒ/ఓ`), long suffixes skew **WER $\gg$ CER**, `కై` `NFC/NFD` split (`U+0C48` vs `U+0C46+U+0C56`) |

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
  <text class="ef-mono" x="549" y="78" text-anchor="middle">Qwen3 lacks te / Indic</text>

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
<figcaption><strong>Figure P5.1 — Consolidated Part V EN / HI / TE Architecture:</strong> Bridges Unicode normalization, native and Romanized code-switching, verified open checkpoints, and Parquet/gated Indic datasets across the entire curriculum.</figcaption>
</figure>

---

## 2. Verified Unicode Hygiene, Transliteration & Code-Switching

Two critical bugs silently break naive Indian-language speech pipelines:
1. **Canonical Equivalence & Composition Exclusions (`inspect_unicode_normalization`):**
   - Devanagari `क़` has both a precomposed codepoint `U+0958` and decomposed `U+0915 + U+093C`. Because `U+0958` sits on the Unicode **Composition Exclusion** list, **NFC normalizes both forms to `U+0915 + U+093C`**!
   - Telugu `కై` is `U+0C15 + U+0C48` under `NFC`, but splits into `U+0C15 + U+0C46 + U+0C56` under `NFD`! Always run `unicodedata.normalize("NFC", ...)` at ingestion, tokenization, and CER scoring.
2. **Native-Script vs. Romanized Code-Switching (`tag_codeswitched_tokens`):**
   - Real bilingual speakers switch smoothly across scripts (*`"ఈ audio చాలా clear గా ఉంది"`*, *`"आज model training अच्छा चला"`*) **AND** inside pure ASCII Tenglish/Hinglish chat (*`"nenu audio record chestunnanu"`*, *`"aaj speech model achha hai"`*).
   - `phase5_indic/code_switching.py` detects script spans alongside lexical Romanized markers, computes **Code-Mixing Index (CMI)** + switch-point counts, and routes each token cleanly to `multilingual_text_to_phonemes`.

---

## 3. Dataset Access & Checkpoint Manifest Rules (Current Verification)

Always verify **exact language coverage and access policies**—never infer coverage from marketing phrases:

- **Checkpoint Audits (`audit_all_checkpoints`):**
  - **Covers `en`, `hi`, `te`:** [`openai/whisper-large-v3`](https://arxiv.org/abs/2212.04356), [`facebook/mms-1b-all`](https://arxiv.org/abs/2305.13516) (`eng`, `hin`, `tel` adapter heads), [`AI4Bharat Indic-TTS`](https://github.com/AI4Bharat/Indic-TTS), [`AI4Bharat IndicF5`](https://github.com/AI4Bharat/IndicF5).
  - **Verified Gaps:** [`Qwen/Qwen3-ASR`](https://github.com/QwenLM/Qwen3-ASR) lists Hindi without Telugu; [`Qwen/Qwen3-TTS`](https://github.com/QwenLM/Qwen3-TTS) lists 10 languages omitting Indic languages (`hi`, `te`).
- **Datasets (`src/speech_ai/phase5_indic/datasets_catalog.py`):**
  - **Mozilla Common Voice $\to$ [Mozilla Data Collective](https://mozilladatacollective.com/):** Now distributed via [Mozilla Data Collective](https://mozilladatacollective.com/) ([dataset portal](https://commonvoice.mozilla.org/en/datasets)), requiring account sign-in, updated terms acceptance (prohibiting speaker re-identification and dataset re-hosting), and an API key.
  - **[AI4Bharat IndicVoices-R](https://github.com/AI4Bharat/IndicVoices-R):** Over `1,704` hours across `22` Indian languages including Hindi and Telugu (`CC-BY-4.0`); [Hugging Face dataset](https://huggingface.co/datasets/ai4bharat/indicvoices_r) is gated (`huggingface-cli login` + license terms acceptance).
  - **[Google FLEURS](https://huggingface.co/datasets/google/fleurs):** Open `en_us` / `hi_in` / `te_in` benchmark; with `datasets>=4.0`, always pass `revision="refs/convert/parquet"` (`build_fleurs_load_kwargs`) because legacy Python loading scripts are deprecated.

---

## 4. Code Walkthrough & Lab Execution

Run the consolidated English / Hindi / Telugu engineering walkthrough:

```bash
uv run python labs/part_05_indic/indic_track_demo.py --demo
```

And review verified linguistics & dataset references:
- [A Diachronic Approach for Schwa Deletion in Indo Aryan Languages (Choudhury et al., 2004)](https://aclanthology.org/W04-0103/) · [Schwa-deletion in Hindi TTS (Narasimhan et al., 2004)](https://doi.org/10.1023/B:IJST.0000037075.71599.62)
- [Scaling Speech Technology to 1,000+ Languages — MMS (Pratap et al., 2023)](https://arxiv.org/abs/2305.13516)
- [Mozilla Data Collective](https://mozilladatacollective.com/) · [IndicVoices-R](https://github.com/AI4Bharat/IndicVoices-R) · [Google FLEURS](https://huggingface.co/datasets/google/fleurs) · [Indic-TTS](https://github.com/AI4Bharat/Indic-TTS) · [IndicF5](https://github.com/AI4Bharat/IndicF5)
