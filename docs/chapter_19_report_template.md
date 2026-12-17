# Chapter 19 Experimental Report Template — Speech AI Ablation & Reproduction

> Copy or fill this structured template for any fine-tuning, TTS quality, or streaming serving study in **Part IV / Part V**. Ground every metric delta in SHA-256 config hashes ([`repro.py`](../src/speech_ai/phase4_prod/repro.py)) and paired bootstrap confidence intervals ([`benchmark.py`](../src/speech_ai/phase4_prod/benchmark.py)).

---

## 1. Experiment Hypothesis & Objective

- **Experiment Name:** `<e.g., whisper_small_lora_telugu_fleurs>`
- **Primary Hypothesis:** `<State one falsifiable prediction: e.g., Adding LoRA (r=8) on attention projections with NFC normalization cuts Telugu CER by >= 20% relative vs. zero-shot Whisper baseline without regressing English WER.>`
- **Target Languages Covered:** `en` / `hi` / `te` *(Verify checkpoint coverage first via `verify_checkpoint_languages`!)*

---

## 2. Reproducibility Manifest & Checkpoint Audit

| Field | Value |
|---|---|
| Base Checkpoint ID | `<e.g., openai/whisper-small or facebook/mms-1b-all>` |
| Manifest Coverage Audit | `<all_covered: True / False — explicitly note missing languages>` |
| Dataset & Version | `<e.g., google/fleurs (revision="refs/convert/parquet") or ai4bharat/indicvoices_r>` |
| Split Hygiene | `<Speaker-disjoint train / dev / test speaker counts>` |
| Global Seed | `42` (`set_global_seed(42)`) |
| ExperimentConfig SHA-256 | `<12-char config_hash()>` |
| Text Normalization Policy | `unicodedata.normalize("NFC", text)` + `<punctuation / spoken-number policy>` |

---

## 3. Controlled Ablation Results Table

*(Generate programmatically using `format_ablation_markdown_table(runs)` from [`repro.py`](../src/speech_ai/phase4_prod/repro.py). Vary ONE knob per row.)*

| Run | Hash | WER | CER | MCD (dB) | RTF | Trainable Params | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| Baseline (Zero-Shot) | `a1b2c3d4e5f6` | `—` | `—` | `—` | `—` | `0` | Unadapted baseline with NFC normalization |
| + Controlled Intervention 1 | `...` | `—` | `—` | `—` | `—` | `...` | Single variable changed |
| + Controlled Intervention 2 | `...` | `—` | `—` | `—` | `—` | `...` | Second single-variable ablation |

### Per-Language Breakdown (`en`, `hi`, `te`) & Paired Bootstrap Significance

- **English (`en`):** `WER: base -> cand (95% CI: [low, high], p_cand_better = ...)`
- **Hindi (`hi`):** `WER / CER: base -> cand (95% CI: [low, high], p_cand_better = ...)`
- **Telugu (`te`):** `WER / CER: base -> cand (95% CI: [low, high], p_cand_better = ...)`

---

## 4. Qualitative Failure Analysis (Mandatory Concrete Examples)

List at least **3–5 concrete misrecognized or mispronounced validation utterances** (never hide behind aggregate tables):

1. **Reference (`NFC`):** `<e.g., ఈ audio చాలా clear గా ఉంది>`  
   **Hypothesis:** `<system output>`  
   **Diagnosis:** `<e.g., Code-switching boundary dropped English vowel, or missing schwa deletion in Hindi word>`
2. **Reference (`NFC`):** `<utterance 2>`  
   **Hypothesis:** `<system output>`  
   **Diagnosis:** `<acoustic noise / speaker overlap / short vs. long Telugu vowel confusion>`

---

## 5. Production Readiness & Ethical Checklist

- [ ] **No Speaker Leakage:** Verified train/test `speaker_id` sets have zero intersection.
- [ ] **No Unicode Drift:** Verified both `ref` and `hyp` pass `NFC` normalization prior to edit distance (`Ch. 8`, `Part V`).
- [ ] **Serving Footprint Tested:** Measured INT8 quantization compression & Apple Silicon / x86 fallback (`Ch. 18`).
- [ ] **Licensing & Consent Attested:** Complies with **Mozilla Data Collective**, **IndicVoices-R (`CC-BY-4.0`)**, and **voice-cloning consent gating** (`Ch. 15`).
