# Chapter 19 — Research Reproduction, Controlled Ablations & Experiment Engineering

> **Chapter Goal:** Build habits that separate trustworthy speech scientists from hyperparameter gamblers—locking **deterministic seeds**, hashing immutable **`ExperimentConfig` manifests (SHA-256)**, verifying single-feature **controlled ablations** with paired bootstrap tests (`Ch. 17`), and writing crisp **Experimental Reports** ([`chapter_19_report_template.md`](../chapter_19_report_template.md)) (`labs/part_04/chapter_19_repro.py`).  
> **Code Module:** [`src/speech_ai/phase4_prod/repro.py`](../../src/speech_ai/phase4_prod/repro.py)  
> **Report Template:** [`docs/chapter_19_report_template.md`](../chapter_19_report_template.md)  
> **Interactive Notebook:** [`notebooks/04_production_speech_ai.ipynb`](../../notebooks/04_production_speech_ai.ipynb)

---

## Learning Objectives

By the end of Chapter 19, you will run reproducible ASR, TTS, and Indic fine-tuning experiments:

1. Lock repeatable random seeds via **`set_global_seed`** and **`verify_reproducibility`**, distinguishing **controlled repeatability** (`warn_only=True` emits warnings on non-deterministic GPU/MPS ops like `atomicAdd`) from guaranteed cross-hardware determinism.
2. Hash seeds, dataset/checkpoint revisions, split IDs, preprocessing settings, tokenizer versions, code commits, and lockfile hashes into immutable **`ExperimentConfig` configuration fingerprints** (`config_hash`).
3. Design **single-variable controlled ablations** comparing baseline vs. candidate (`AblationRun`, `compare_ablation_runs`, `format_ablation_markdown_table`) using statistical intervals ([Bisani & Ney, 2004](https://doi.org/10.1109/ICASSP.2004.1326009)).
4. Spot and avoid the **5 classic speech research traps** (speaker leakage across train/test splits, mismatched normalizers, cherry-picked clips, multi-change ablations, and unverified checkpoint manifests).

> **In Plain English (No Math Needed):**
> Have you ever gotten a great result on Monday and been unable to recreate it on Friday? This chapter teaches **kitchen-recipe discipline** for speech experiments:
> - **Lock the split:** Never let the same speaker appear in both training *and* test sets — otherwise the model memorizes voices instead of learning speech.
> - **Stamp every run:** Hash your config settings (and record dataset/code/dependency versions) so you always know exactly what produced a score.
> - **Change one knob at a time:** Run controlled ablations so you can prove what actually helped instead of guessing.

---

## 1. Why Speech Experiments Fail to Reproduce

Imagine improving a Telugu-English ASR model from `18.2%` CER down to `14.1%` CER—only for your teammate to re-run your script and measure `17.9%`! Almost every reproduction failure stems from one of four silent culprits:
1. **Unpinned Random Seeds:** Data shuffling, SpecAugment mask draws (`Ch. 3`), and LoRA adapter initialization (`Ch. 7`) drift when `random`, `numpy`, and `torch` seeds stay unset (`set_global_seed`).
2. **Untracked Preprocessing Drift:** Changing `NFC` normalization, punctuation stripping, or audio resampling filter cutoffs quietly alters test-set difficulty without touching model weights!
3. **Speaker Leakage Between Splits:** Shuffling utterances *randomly* instead of grouping by `speaker_id` leaks the exact test talkers' vocal tracts and room mics into `train`—making validation WER look artificially `2x` better than real production!
4. **Simultaneous Changes ("Kitchen-Sink Ablations"):** Swapping LoRA rank, SpecAugment width, and beam size in one run makes it impossible to tell which knob actually helped—or which knob silently degraded Hindi!

---

## 2. Config Manifests & Controlled Ablation Engineering

[`repro.py`](../../src/speech_ai/phase4_prod/repro.py) enforces scientific hygiene in lightweight code:
- **`ExperimentConfig` Configuration Fingerprint (SHA-256):** Serialize `seed`, `dataset_name`, `dataset_revision`, `split_id`, `checkpoint_revision`, `preprocessing_config`, `tokenizer_version`, `code_commit`, `lockfile_sha256`, `languages`, `learning_rate`, `batch_size`, `lora_rank`, and notes into sorted JSON and compute a 12-char `config_hash()`. Pair this configuration fingerprint with explicit git commit & `uv.lock` pinning for full experiment reproducibility.
- **Baselines Before Complexity:** Measure a frozen zero-shot baseline (`Qwen3` vs. `Whisper` vs. `MMS` checkpoint manifest audit from `Ch. 8`) *before* training a single epoch of LoRA.
- **Structured Ablation Tables (`format_ablation_markdown_table`):** Every claim in your Chapter 19 report pairs exact config hashes, parameter counts, `WER`, `CER`, `MCD`, and `RTF` side-by-side—plus paired bootstrap `p`-values (`Ch. 17`).

### 2.1 Worked Numerical Traces: Leakage Math, SHA-256 Drift & Ablation Table

1. **Speaker-Disjoint vs. Utterance-Random Leakage Check (`4` speakers `S0..S3` × `5` clips = `20` utterances):**
   - **Utterance-Random `80/20` Split:** Draws `16` train / `4` test utterances uniformly across clips (typically leaving `~1` clip from each of `S0..S3` in test while the other `4` clips from *every* test speaker stay in train—**`100%` test-speaker identity leakage** into train!).
   - **Speaker-Disjoint `75/25` Split:** Assigns `S0, S1, S2` (`15` clips) to `train` and held-out `S3` (`5` clips) to `test` (**`0%` speaker identity overlap**), measuring genuine unseen-voice generalization.

2. **Canonical JSON SHA-256 Digest Sensitivity (`ExperimentConfig.config_hash()`):**
   - `ExperimentConfig(experiment_name="te_en_whisper_lora", lora_rank=0)` $\implies$ **`734d94a4345d`**.
   - Changing ONLY `lora_rank=8` (and leaving JSON key order permuted before `from_json`) re-sorts keys via `json.dumps(..., sort_keys=True)` and deterministically hashes to **`ec2a8d35b839`**.
   - Changing `lora_rank=16` immediately produces **`27540cf7c41a`**, catching hyperparameter drift automatically.

3. **Paired Single-Knob Ablation Decision Output (`compare_ablation_runs` + `format_ablation_markdown_table`):**

| Run | Hash | WER | CER | MCD (dB) | RTF | Trainable Params | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `baseline_whisper_small` | `734d94a4345d` | `0.2400` | `0.0950` | — | `0.1400` | `0` | Zero-shot baseline |
| `plus_lora_r8` | `ec2a8d35b839` | `0.1720` | `0.0610` | — | `0.1420` | `1,572,864` | `+LoRA r=8` *(only change)* |

   Calling `compare_ablation_runs(baseline, candidate)` computes `wer_delta = -0.068`, relative change **`wer_rel_pct = -28.33%`**, `cer_delta = -0.034`, `rtf_delta = +0.002`, and `param_delta = +1,572,864`.

<details class="quiz-answer">
<summary>Engineering Note — Why Canonical Key Sorting Matters Before Hashing Config Manifests</summary>
<div class="quiz-answer-body">
<p>Two semantically identical Python dictionaries constructed in different insertion orders (e.g., loading YAML vs. overriding CLI flags) serialize to different raw strings if keys are not sorted. Calling <code>json.dumps(asdict(self), sort_keys=True, indent=2)</code> guarantees bit-identical UTF-8 bytes before SHA-256 hashing so repeated reproductions match <code>config_hash()</code> cleanly across machines.</p>
</div>
</details>

### 2.2 Component Contract Table (`src/speech_ai/phase4_prod/repro.py`)

| Component | Inputs | Outputs | Invariant / Audit Guard |
|---|---|---|---|
| **`set_global_seed`** | `seed=42`, `deterministic=bool` | `int` seed | Synchronizes Python `random`, `np.random`, `torch.manual_seed`, CUDA, and deterministic algorithms |
| **`ExperimentConfig`** | Typed fields + `languages: tuple[str, ...]` | Sorted JSON / `from_json` / `config_hash` | Exact 12-char SHA-256 digest invalidating stale checkpoint runs on any change |
| **`compare_ablation_runs`** | `baseline: AblationRun`, `candidate: AblationRun` | `wer_delta`, `wer_rel_pct`, `cer_delta`, `rtf_delta`, `param_delta` | Computes exact `(cand - base) / base * 100` relative reduction |
| **`verify_reproducibility`** | `fn: () -> np.ndarray`, `seed=42`, `atol=1e-6` | `bool` parity check | Re-seeds twice and compares array shapes and `np.allclose` parity |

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
<figcaption><strong>Figure 19.1 — Reproducible Speech Engineering Loop:</strong> Splitting by speaker prevents acoustic leakage, SHA-256 config hashes prevent undocumented drift, and single-variable ablations isolate genuine gains.</figcaption>
</figure>

---

## 3. Experimental Report Workflow

Use [`docs/chapter_19_report_template.md`](../chapter_19_report_template.md) whenever documenting a fine-tuning or synthesis study (e.g., LoRA adapting Whisper/MMS on Telugu **FLEURS** `te_in` or **IndicVoices-R**). Always report:
1. Exact checkpoint ID + language manifest audit (`Ch. 8`).
2. Dataset version (`google/fleurs` with `revision="refs/convert/parquet"`, [IndicVoices-R](https://github.com/AI4Bharat/IndicVoices-R), or [Mozilla Data Collective](https://mozilladatacollective.com/)) and train/dev/test speaker counts.
3. Paired bootstrap deltas across both overall metrics and per-language slices (`en`, `hi`, `te`).
4. Honest error analysis showing 3–5 concrete misrecognized/mispronounced failure utterances (including code-switching or schwa-deletion mistakes) before proposing next iterations.

---

## 4. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase4_prod/repro.py`](../../src/speech_ai/phase4_prod/repro.py) and [`docs/chapter_19_report_template.md`](../chapter_19_report_template.md), then run Chapter 19's reproducible ablation demo:

```bash
uv run python labs/part_04/chapter_19_repro.py --demo
```

---

## 5. Guided Exercises

1. **Config Hash Sensitivity:** Create two `ExperimentConfig` objects differing only by `lora_rank` (`8` vs `16`) and confirm `config_hash()` yields completely distinct SHA-256 digests, whereas serialized `from_json(to_json())` round-trips identically.
2. **Determinism Verification Check:** Pass a synthetic forward-pass + LoRA initialization function into `verify_reproducibility` and verify repeated draws match within `atol=1e-6` under locked seeds.
3. **Draft a Mini Report:** Export a 3-row Markdown table (`Baseline` $\to$ `+SpecAugment` $\to$ `+LoRA r=8`) using `format_ablation_markdown_table` and fill one full ablation section in `chapter_19_report_template.md`.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why does naive utterance-level random splitting ruin evaluation validity on small multi-speaker datasets?  
   **A:** The same speaker's voice timbre and room acoustics appear in both `train` and `test`, rewarding speaker memorization instead of unseen-speaker generalization. Split strictly by `speaker_id`.
2. **Q:** Why hash `ExperimentConfig` with SHA-256 rather than saving only model filenames like `model_best_v2.pt`?  
   **A:** Filenames omit learning rate, seed, Unicode policy, and data split filters; hashing canonical sorted JSON detects even tiny hyperparameter drift automatically.
3. **Q:** What happens when two experiments change both text normalizers *and* learning rate simultaneously?  
   **A:** Observed WER/CER shifts become confounded—it is impossible to attribute gains to optimization versus scoring string transformations.
4. **Q:** Why run a baseline benchmark *before* adding LoRA adapters, beam search, or neural vocoder tweaks?  
   **A:** Without an unadapted baseline on exact test splits and normalizers, you cannot measure whether fine-tuning actually beat the stock checkpoint—or broke an existing language via catastrophic forgetting.
5. **Q:** Why verify `datasets` loading kwargs (`revision="refs/convert/parquet"` for `google/fleurs`) inside experiment manifests?  
   **A:** `datasets>=4.0` deprecated custom loading scripts; documenting exact revision tags guarantees other researchers can load identical Parquet data shards years later.
6. **Q:** What makes failure-case qualitative error inspection just as valuable as aggregate CER tables?  
   **A:** Inspecting concrete errors distinguishes fixable frontend/text issues (e.g., `NFD` vs. `NFC` mismatch or missing Telugu retroflex rules) from acoustic noise or capacity limits.
7. **Q:** Why can deterministic GPU kernels slightly slow throughput compared to default kernels?  
   **A:** Deterministic reduction trees forbid non-associative parallel `atomicAdd` scheduling on GPUs, trading slight throughput overhead during reproducibility verification runs for exact repeatability.
8. **Q:** What ethical and licensing field must accompany datasets like **IndicVoices-R** or **Common Voice (Mozilla Data Collective)** inside reproduction reports?  
   **A:** Dataset license (`CC-BY-4.0`, MDC terms), gated approval status, and explicit speaker-consent / non-re-identification compliance notes (`Ch. 15`, `Part V`).
9. **Q:** *(Calculation — Leakage Fraction)* A corpus contains `4` speakers (`5` utterances each, `20` total). If naive random splitting selects `1` utterance per speaker into test (`4` test, `16` train), what percentage of test clips share a seen training speaker? How does splitting `3` speakers vs `1` held-out speaker change that overlap?  
   **A:** Naive utterance splitting leaves all `4` test clips sharing their speaker's `4` other utterances in training (**`100%` test-speaker leakage**), whereas speaker-disjoint splitting puts `S3` (`5` clips) solely in test (**`0%` speaker overlap**).
10. **Q:** *(Calculation — Relative Error Reduction)* Applying LoRA `r = 8` drops WER from `0.2400` (`baseline`, `734d94a4345d`) to `0.1720` (`plus_lora_r8`, `ec2a8d35b839`) while increasing RTF from `0.1400` to `0.1420`. Compute exact `wer_delta`, `wer_rel_pct`, and `rtf_delta`.  
    **A:** `wer_delta = 0.1720 - 0.2400 = -0.0680`; relative reduction is `(-0.0680 / 0.2400) * 100 = -28.33%`; latency ratio cost is `rtf_delta = +0.0020`.

---

## 7. Verified Primary Sources

- [Bootstrap estimates for confidence intervals in ASR evaluation (Bisani & Ney, 2004)](https://doi.org/10.1109/ICASSP.2004.1326009) — Statistical ablation verification (`bisani-bootstrap-2004`)
- [LoRA: Low-Rank Adaptation (Hu et al., 2021)](https://arxiv.org/abs/2106.09685) — Parameter-efficient adaptation & reproducibility comparisons (`hu-lora-2021`)
- [AI4Bharat IndicVoices-R](https://github.com/AI4Bharat/IndicVoices-R) · [Google FLEURS](https://huggingface.co/datasets/google/fleurs) · [Mozilla Data Collective](https://mozilladatacollective.com/) — Multilingual evaluation datasets & access terms (`indicvoices-r-repo`, `google-fleurs`, `mozilla-data-collective`)
