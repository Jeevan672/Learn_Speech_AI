# Chapter 19 — Reproducibility, Controlled Ablations & Experiment Hygiene

> **Chapter Goal:** Build the habits that separate trustworthy Speech AI engineers from lucky tinkerers—locking **seeds & deterministic modes**, pinning **datasets / dependencies / code commits**, stamping immutable **SHA-256 `ExperimentConfig` manifests**, isolating **single-variable ablations**, and reusing our structured **[Experiment Report Template](../chapter_19_report_template.md)** ([`labs/part_04/chapter_19_repro.py`](../../labs/part_04/chapter_19_repro.py)).  
> **Code Module:** [`src/speech_ai/phase4_prod/repro.py`](../../src/speech_ai/phase4_prod/repro.py) · **Report Template:** [`docs/chapter_19_report_template.md`](../chapter_19_report_template.md) · **Notebook:** [`notebooks/04_production_speech_ai.ipynb`](../../notebooks/04_production_speech_ai.ipynb)

---

## Learning Objectives

By the end of Chapter 19, you will be able to:

1. **Beginner:** Explain in plain English why the same speech script gives **different numbers on Monday vs. Friday**, why **speaker-disjoint splits** matter, and why **changing one knob at a time** proves what actually worked.
2. **Intermediate:** Pin **seeds, dataset revisions (`refs/convert/parquet`), dependency lockfiles (`uv.lock`), checkpoints, and SHA-256 config hashes**, generate **controlled ablation tables**, and reuse the Chapter 19 report template.
3. **Advanced:** Distinguish **controlled repeatability (`warn_only=True`)** from cross-GPU bitwise determinism, verify **paired bootstrap CIs (Ch. 17)**, and audit the **5 classic speech research traps**.

---

> **A Real-World Moment:**
> On Monday, your Telugu-English Whisper fine-tune drops CER from `18.2%` down to `14.1%`! You celebrate and send the script to a teammate. On Wednesday, **they re-run the exact same command and get `17.9%`!** Nobody knows which data split, seed, Unicode policy, or package version produced Monday's miracle.
>
> **How do Speech AI teams make every training run, checkpoint, and evaluation result honestly reproducible?**

> **Why This Problem Matters:**
> Without experiment hygiene, teams waste weeks chasing phantom gains caused by **speaker leakage**, silent **normalizer changes**, unpinned **dependency updates**, or **simultaneous hyperparameter edits**. Good engineering turns every experiment into an auditable scientific record before you assemble your Capstone (**Ch. 20**).

> **In Plain English (No Math Needed):**
> Think of Chapter 19 as **kitchen-recipe discipline** for Speech AI:
> - **<abbr class="term-tip" tabindex="0" data-term="Speaker-Disjoint Split" data-def="Putting every recording from the same speaker exclusively into train, dev, OR test — never splitting one person's voice across train and test.">Lock the Split (No Leakage)</abbr>:** Never let the same speaker's voice appear in both **practice (train)** and **exam (test)** — otherwise the model memorizes voices instead of learning language!
> - **<abbr class="term-tip" tabindex="0" data-term="Random Seed" data-def="A starting integer handed to random-number generators so data shuffling, masks, and weight initializations repeat identically.">Pin the Seeds & Versions</abbr>:** Save the exact **random seed**, **dataset revision**, **model checkpoint**, **code commit**, and **package lockfile (`uv.lock`)**.
> - **<abbr class="term-tip" tabindex="0" data-term="SHA-256 Config Hash" data-def="A compact unique fingerprint computed from sorted JSON settings; changing even one hyperparameter produces a completely different hash.">Stamp Every Run (Config Hash)</abbr>:** Fingerprint all settings into a 12-character **SHA-256 hash** so you never overwrite or confuse two runs (`model_best_v2_final.pt` is banned!).
> - **<abbr class="term-tip" tabindex="0" data-term="Controlled Ablation" data-def="Comparing a baseline against a candidate that changes ONLY ONE setting (e.g., adding LoRA r=8) so cause and effect stay unambiguous.">One Knob at a Time</abbr>:** Change *only one* thing per experiment so you know with certainty what helped!

> **Everyday Analogy *(and Its Limit)*:**
> Think of **reproducibility** like **baking bread for a competition**: weigh every ingredient (config JSON), use the same flour batch (pinned dataset revision), keep oven temp constant (locked seed), and change *only* yeast amount between loaves (single-knob ablation). *(Limit: even with identical recipes, different ovens — CPU vs. Apple M4 vs. NVIDIA GPU — differ slightly in floating-point rounding!)*

### Visual Loop: Reproducible Speech Engineering Workflow

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch19-rep-title fig-ch19-rep-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch19-rep-title">Reproducible Speech Experimentation Loop and Leakage Guardrails</title>
  <desc id="fig-ch19-rep-desc">Four-stage reproducible workflow: Freeze dataset splits by speaker and NFC policy, lock seeds and SHA-256 ExperimentConfig hash, vary one hypothesis knob per AblationRun, and validate with paired bootstrap CI and Markdown report export.</desc>
  <defs>
    <marker id="r19-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="r19-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#r19-arr)" x1="186" y1="100" x2="220" y2="100"/>
  <line class="ef-edge-accent" marker-end="url(#r19-arr-acc)" x1="396" y1="100" x2="430" y2="100"/>
  <line class="ef-edge" marker-end="url(#r19-arr)" x1="606" y1="100" x2="640" y2="100"/>

  <rect class="ef-card" x="16" y="28" width="170" height="144" rx="8"/>
  <text class="ef-eyebrow" x="101" y="52" text-anchor="middle">STEP 1 · DATA HYGIENE</text>
  <text class="ef-title" x="101" y="76" text-anchor="middle">Speaker-Disjoint Splits</text>
  <text class="ef-body" x="101" y="102" text-anchor="middle">Group by speaker_id</text>
  <text class="ef-mono" x="101" y="124" text-anchor="middle">NFC normalize text</text>
  <text class="ef-mono" x="101" y="144" text-anchor="middle">Verify FLEURS / IV-R</text>

  <rect class="ef-card-accent" x="224" y="28" width="172" height="144" rx="8"/>
  <text class="ef-eyebrow-accent" x="310" y="52" text-anchor="middle">STEP 2 · IMMUTABILITY</text>
  <text class="ef-title" x="310" y="76" text-anchor="middle">Seed + SHA-256 Hash</text>
  <text class="ef-body" x="310" y="102" text-anchor="middle">set_global_seed(42)</text>
  <text class="ef-mono" x="310" y="124" text-anchor="middle">ExperimentConfig.to_json</text>
  <text class="ef-mono" x="310" y="144" text-anchor="middle">hash -&gt; 12-char ID</text>

  <rect class="ef-card" x="434" y="28" width="172" height="144" rx="8"/>
  <text class="ef-eyebrow" x="520" y="52" text-anchor="middle">STEP 3 · ABLATIONS</text>
  <text class="ef-title" x="520" y="76" text-anchor="middle">One Knob Per Run</text>
  <text class="ef-body" x="520" y="102" text-anchor="middle">Baseline vs LoRA r=8</text>
  <text class="ef-mono" x="520" y="124" text-anchor="middle">+ SpecAugment / LM</text>
  <text class="ef-mono" x="520" y="144" text-anchor="middle">Slice EN / HI / TE</text>

  <rect class="ef-card-link" x="644" y="28" width="160" height="144" rx="8"/>
  <text class="ef-eyebrow-link" x="724" y="52" text-anchor="middle">STEP 4 · PUBLISH</text>
  <text class="ef-title" x="724" y="76" text-anchor="middle">Stat Audit + Report</text>
  <text class="ef-body" x="724" y="102" text-anchor="middle">Bootstrap 95% CI</text>
  <text class="ef-mono" x="724" y="124" text-anchor="middle">format_ablation_table</text>
  <text class="ef-mono" x="724" y="144" text-anchor="middle">Ch.19 report template</text>
</svg>
<figcaption><strong>Figure 19.1 — Reproducible Speech Engineering Loop:</strong> Speaker-disjoint splits prevent acoustic leakage, SHA-256 config hashes prevent undocumented drift, and single-knob ablations isolate real improvements.</figcaption>
</figure>

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Ready to stamp manifests, run controlled ablations, see real SHA-256 digests, and grab the reusable report template?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Manifests, Ablations, Artifacts & Python

Every trustworthy Speech AI run logs these **7 required fields** (already built into `ExperimentConfig` inside [`repro.py`](../../src/speech_ai/phase4_prod/repro.py)):
1. **Dataset & Revision:** e.g., `google/fleurs` with `revision="refs/convert/parquet"` (`datasets>=4.0` compatibility!), [IndicVoices-R](https://github.com/AI4Bharat/IndicVoices-R), or [Mozilla Data Collective](https://mozilladatacollective.com/) — plus license (`CC-BY-4.0`) and speaker counts.
2. **Train / Dev / Test Hygiene:** Split strictly by `speaker_id` (zero overlap!).
3. **Checkpoint & Tokenizer Audit:** Base checkpoint ID + `verify_checkpoint_languages` manifest check (`Ch. 8`).
4. **Preprocessing Policy:** Sample rate, `n_mels`, `NFC` Unicode normalization, punctuation policy.
5. **Dependencies & Hardware:** Git `code_commit`, `uv.lock` SHA-256 (`lockfile_sha256`), OS/CPU/GPU metadata.
6. **Seeds & Determinism:** `set_global_seed(42)` covering Python `random`, `numpy`, and `torch`.
7. **Artifacts & Error Analysis:** Checkpoint checksum, `format_ablation_markdown_table`, paired bootstrap CI (`Ch. 17`), and **3–5 concrete failure utterances** inside [`docs/chapter_19_report_template.md`](../chapter_19_report_template.md).

### 1.1 Component Contract Table (`src/speech_ai/phase4_prod/repro.py`)

| Component | Inputs | Outputs | Invariant / Audit Guard |
|---|---|---|---|
| **`set_global_seed`** | `seed=42`, `deterministic=bool` | `int` seed | Syncs `random`, `np.random`, `torch.manual_seed`, CUDA, deterministic flags |
| **`ExperimentConfig`** | Typed fields + `languages` tuple | Sorted JSON / `from_json` / `config_hash` | Exact 12-char SHA-256 digest catching any hyperparameter drift |
| **`compare_ablation_runs`** | `baseline: AblationRun`, `candidate: AblationRun` | `wer_delta`, `wer_rel_pct`, `cer_delta`, `rtf_delta`, `param_delta` | Exact `(cand - base) / base * 100` delta calculation |
| **`verify_reproducibility`** | `fn: () -> np.ndarray`, `seed=42`, `atol=1e-6` | `bool` | Re-seeds twice and verifies shape & `np.allclose` parity |

### 1.2 Try It in Python (Expected Output Verified)

Verify exact SHA-256 sensitivity across `lora_rank = 0 / 8 / 16` and compute an exact single-knob delta:

```python
import numpy as np
from speech_ai.phase4_prod.repro import (
    AblationRun, ExperimentConfig, compare_ablation_runs, verify_reproducibility,
)

cfg0 = ExperimentConfig(experiment_name="te_en_whisper_lora", lora_rank=0)
cfg8 = ExperimentConfig(experiment_name="te_en_whisper_lora", lora_rank=8)
cfg16 = ExperimentConfig(experiment_name="te_en_whisper_lora", lora_rank=16)
repro_ok = verify_reproducibility(lambda: np.random.randn(4), seed=42)
base = AblationRun("baseline", cfg0.config_hash(), 0.24, 0.095, None, 0.14, 0, "zero-shot")
cand = AblationRun("lora_r8", cfg8.config_hash(), 0.172, 0.061, None, 0.142, 1572864, "+LoRA r=8")
delta = compare_ablation_runs(base, cand)
print(f"hashes: r0={cfg0.config_hash()} r8={cfg8.config_hash()} r16={cfg16.config_hash()} repro={repro_ok}")
print("delta:", {k: round(v, 4) for k, v in delta.items()})
```

```output
hashes: r0=dfaf3a564bbc r8=d0d3fc700fce r16=a633f33a6180 repro=True
delta: {'wer_delta': -0.068, 'wer_rel_pct': -28.33, 'cer_delta': -0.034, 'rtf_delta': 0.002, 'param_delta': 1572864.0}
```

### 1.3 Reusable Experiment Table Preview & Full CLI Lab

| Run | Hash | WER | CER | MCD (dB) | RTF | Trainable Params | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `baseline_whisper_small` | `dfaf3a564bbc` | `0.2400` | `0.0950` | — | `0.1400` | `0` | Zero-shot baseline |
| `plus_lora_r8` | `d0d3fc700fce` | `0.1720` | `0.0610` | — | `0.1420` | `1,572,864` | `+LoRA r=8` *(only change)* |

```bash
uv run python labs/part_04/chapter_19_repro.py --demo
```

Copy [`docs/chapter_19_report_template.md`](../chapter_19_report_template.md) for any fine-tuning, TTS, or streaming study!

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the leakage fraction math, canonical JSON sorting rationale, and GPU determinism trade-offs?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Leakage Math, Canonical JSON & GPU Determinism

- **Speaker-Disjoint vs. Utterance-Random Leakage (`4` speakers × `5` clips = `20` utterances):**
  - **Random `80/20` clip split:** Places `~1` clip from each speaker into test while leaving their other `4` clips in train $\implies$ **`100%` test-speaker identity leakage**!
  - **Speaker-Disjoint `75/25` split:** Holds out speaker `S3` (`5` clips) entirely for test $\implies$ **`0%` speaker overlap**, measuring real unseen-voice generalization.
- **5 Classic Speech Research Traps:** (1) Speaker leakage, (2) mismatched text normalizers, (3) cherry-picked audio demos, (4) multi-change "kitchen-sink" ablations, (5) unverified checkpoint language manifests (`Ch. 8`).
- **Controlled Repeatability vs. Hardware Determinism:** Setting `torch.use_deterministic_algorithms(True, warn_only=True)` avoids crashing on non-deterministic GPU/MPS ops (`atomicAdd` scatter) while still surfacing warnings loudly!

<details class="quiz-answer">
<summary>Engineering Note — Why Canonical Key Sorting Matters Before Hashing Config Manifests</summary>
<div class="quiz-answer-body">
<p>Two semantically identical Python dictionaries constructed in different insertion orders (e.g., loading YAML vs. overriding CLI flags) serialize to different raw strings unless keys are sorted. Calling <code>json.dumps(asdict(self), sort_keys=True, indent=2)</code> guarantees bit-identical UTF-8 bytes before SHA-256 hashing so repeated reproductions match <code>config_hash()</code> cleanly across machines.</p>
</div>
</details>

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Where This Connects Next

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Team Science</div>
    <strong>Auditable Fine-Tuning</strong>
    Compare LoRA ranks, SpecAugment widths, and beam weights on locked `en`/`hi`/`te` splits.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Model Governance</div>
    <strong>Versioned Checkpoints &amp; Licenses</strong>
    Pair SHA-256 manifests with dataset licenses (`CC-BY-4.0`) and consent attestations (`Ch. 15`).
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Next Step (Ch. 20)</div>
    <strong>Full Capstone Assembly</strong>
    Put Parts I–V together into one measured, quantized, observable Voice AI pipeline!
  </div>
</div>

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>Speaker-Disjoint Split</dt><dd>Partitioning train/dev/test by <code>speaker_id</code> so test voices are truly unseen.</dd></div>
  <div class="glossary-card"><dt><code>ExperimentConfig</code> Hash</dt><dd>12-char SHA-256 digest of canonically sorted JSON settings identifying every run.</dd></div>
  <div class="glossary-card"><dt>Controlled Ablation</dt><dd>Changing exactly one hypothesis variable between baseline and candidate runs.</dd></div>
  <div class="glossary-card"><dt>Lockfile Pinning</dt><dd>Recording exact <code>uv.lock</code> hash and git commit so library upgrades never drift results silently.</dd></div>
  <div class="glossary-card"><dt>Determinism (<code>warn_only</code>)</dt><dd>Locking RNGs &amp; deterministic ops while warning on unavoidable GPU/MPS scatter jitter.</dd></div>
  <div class="glossary-card"><dt>Report Template</dt><dd>Reusable Markdown report pairing hashes, metrics, bootstrap CIs, and failure utterances.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Fill the Checklist:** Open [`chapter_19_report_template.md`](../chapter_19_report_template.md) and write one falsifiable hypothesis for improving Telugu ASR without hurting English.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Hash Sensitivity Check:** Construct `ExperimentConfig` with `lora_rank=8` vs `16` and confirm `config_hash()` changes while `from_json(to_json())` round-trips identically.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Determinism Audit:** Run `verify_reproducibility` on a synthetic LoRA initialization function (`atol=1e-6`).
4. <span class="tier-badge tier-advanced">Advanced</span> **3-Row Ablation Table:** Export `Baseline → +SpecAugment → +LoRA r=8` using `format_ablation_markdown_table` paired with `Ch. 17` bootstrap CIs.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why does naive utterance-level random splitting ruin evaluation validity on small multi-speaker datasets?  
   **A:** The same speaker's voice and room acoustics appear in both `train` and `test`, rewarding memorization instead of generalization.
2. **Q:** Why hash `ExperimentConfig` with SHA-256 rather than saving `model_best_v2.pt`?  
   **A:** Filenames hide LR, seed, Unicode policy, and data splits; hashing sorted JSON detects even tiny drift automatically.
3. **Q:** What happens when two experiments change both text normalizers *and* learning rate?  
   **A:** Gains become confounded — you cannot tell optimization apart from scoring changes.
4. **Q:** Why run a zero-shot baseline *before* LoRA fine-tuning?  
   **A:** Without a baseline on identical splits/normalizers, you cannot measure improvement or catch catastrophic forgetting.
5. **Q:** Why record `revision="refs/convert/parquet"` for `google/fleurs`?  
   **A:** `datasets>=4.0` deprecated custom loading scripts; exact revisions guarantee identical Parquet shards years later.
6. **Q:** Why inspect 3–5 concrete error utterances alongside aggregate CER tables?  
   **A:** Separates fixable frontend bugs (`NFD` vs `NFC`, Telugu suffix rules) from acoustic noise or capacity limits.
7. **Q:** Why can deterministic GPU kernels slightly slow throughput?  
   **A:** Deterministic reductions forbid non-associative parallel `atomicAdd` scheduling on GPUs.
8. **Q:** What licensing/ethical field belongs inside every reproduction report?  
   **A:** Dataset license (`CC-BY-4.0`, MDC terms), gated status, and speaker-consent compliance (`Ch. 15`).
9. **Q:** *(Calculation — Leakage Fraction)* `4` speakers × `5` clips (`20` total). Putting `1` clip per speaker in test (`4` test, `16` train) yields what test-speaker leakage percentage vs holding out `S3`?  
   **A:** Random clip splitting yields **`100%` test-speaker leakage**; holding out `S3` yields **`0%` speaker overlap**.
10. **Q:** *(Calculation — Relative Error Reduction)* Dropping WER from `0.2400` (`dfaf3a564bbc`) to `0.1720` (`d0d3fc700fce`) while RTF moves `0.1400 → 0.1420`. Compute `wer_delta`, `wer_rel_pct`, and `rtf_delta`.  
    **A:** `wer_delta = -0.0680`, `wer_rel_pct = -28.33%`, `rtf_delta = +0.0020`.

---

> **Chapter Summary & Key Takeaways:**
> - **Pin everything:** Speaker-disjoint splits, `NFC` policy, RNG seeds, `uv.lock`, git commit, and SHA-256 `ExperimentConfig` hashes.
> - **Test honestly:** Change one knob per ablation and verify deltas with paired bootstrap CIs (`Ch. 17`).
> - **Next step:** In **Chapter 20**, we assemble the **entire End-to-End Voice AI Capstone** uniting Parts I–V!

## 7. Further Reading & Verified Research Sources

**Primary Papers & Multilingual Datasets:**
- [Bisani & Ney (2004)](https://doi.org/10.1109/ICASSP.2004.1326009) (`bisani-bootstrap-2004`) · [LoRA (Hu et al., 2021)](https://arxiv.org/abs/2106.09685) (`hu-lora-2021`) · [AI4Bharat IndicVoices-R](https://github.com/AI4Bharat/IndicVoices-R) (`indicvoices-r-repo`) · [Google FLEURS](https://huggingface.co/datasets/google/fleurs) (`google-fleurs`) · [Mozilla Data Collective](https://mozilladatacollective.com/) (`mozilla-data-collective`)
