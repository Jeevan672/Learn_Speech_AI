# Chapter 20 — End-to-End Voice AI Architecture & Capstone System

> **Chapter Goal:** Unite **every module across Parts I–V** into one runnable, quantized, observable, multilingual Voice AI project—flowing from raw audio (`16 kHz` norm, Wiener, VAD, **Ch. 1–3**) → **Diarization (`Ch. 16`)** → **CTC Decoding (`Ch. 4–9`)** → **EN/HI/TE Text Frontend & G2P (`Ch. 8, 10`)** → **INT8 FastSpeech 2 + HiFi-GAN Vocoder (`Ch. 11–12, 18`)** with per-stage telemetry ([`labs/part_04/chapter_20_capstone.py`](../../labs/part_04/chapter_20_capstone.py)).  
> **Code Module:** [`src/speech_ai/phase4_prod/capstone.py`](../../src/speech_ai/phase4_prod/capstone.py) · **Notebook:** [`notebooks/04_production_speech_ai.ipynb`](../../notebooks/04_production_speech_ai.ipynb)

---

## Learning Objectives

By the end of Chapter 20, you will be able to:

1. **Beginner:** Trace how all previous chapters click together like Lego blocks from **spoken microphone input → understood text → spoken reply**, and understand why **latency budgets** keep conversations feeling natural.
2. **Intermediate:** Run the complete `EndToEndVoiceCapstone` in Python, verify **cross-part tensor/Unicode contracts**, measure per-stage latencies (`preprocess`, `diarization`, `asr`, `tts`), and check our final launch checklist.
3. **Advanced:** Budget **full-scale streaming TTFB** (Apple M4 vs. RTX 4060 vs. `600 ms` turn-taking floor), analyze **hybrid INT8 compression floors**, and plan production scaling (**Ch. 21–28**).

---

> **A Real-World Moment:**
> Congratulations—you now know how audio becomes spectrograms (**Ch. 1–3**), how ASR transcribes words (**Ch. 4–9**), how TTS speaks them (**Ch. 10–15**), and how production engineers diarize, evaluate, optimize, and reproduce (**Ch. 16–19**). Yet when teams wire all of them together for the first time, **silent hand-off mismatches** break everything: wrong sample rates, `NFD` Telugu dropping vowels, or `1.7-second` paragraph TTS waits!
>
> **How do you wire every piece cleanly into one reliable, measurable Voice AI system?**

> **Why This Problem Matters:**
> Real voice apps rarely fail inside one isolated neural layer—they fail at **interfaces** between stages. This capstone teaches you how to enforce one strict config contract (`VoicePipelineConfig`), measure every millisecond (`CapstoneTrace`), and know honestly what separates a laptop classroom pipeline from a cloud-scale service.

> **In Plain English (No Math Needed):**
> Think of the Capstone as **building one complete robot receptionist** out of Lego kits you already mastered:
> 1. **Ears (Ch. 1–3):** Clean microphone audio & detect when someone talks.
> 2. **Voice Tags (Ch. 16):** Separate who spoke (`SPEAKER_00` vs. `SPEAKER_01`).
> 3. **Speech-to-Text (Ch. 4–9):** Turn sound into words (`en` / `hi` / `te`) using a strict **<abbr class="term-tip" tabindex="0" data-term="Interface Parity" data-def="Keeping sample rate, amplitude scale, Mel filterbank config, and NFC Unicode identical across every stage hand-off.">interface contract</abbr>**.
> 4. **Pronunciation & Voice (Ch. 10–15):** Prepare text cleanly & speak a reply via **<abbr class="term-tip" tabindex="0" data-term="Sentence Chunking" data-def="Starting speech synthesis on the very first clause while remaining sentences generate invisibly underneath live playback.">sentence chunking</abbr>**.
> 5. **Engine Tune-Up & Dashboard (Ch. 17–19):** Shrink weights with **<abbr class="term-tip" tabindex="0" data-term="Hybrid INT8 Floor" data-def="Unquantized FP32 embeddings, convolutions, and norms that remain even after Linear layers shrink to INT8, capping total compression on tiny models.">INT8</abbr>**, log timing per stage against your **<abbr class="term-tip" tabindex="0" data-term="Latency Budget" data-def="A per-stage millisecond allowance (VAD + Diarize + ASR + LLM + TTS + Vocoder) keeping total response pause under ~600 ms.">latency budget</abbr>**, and lock reproducible configs!
> *(Honest note: our runnable demo uses compact classroom models so it executes in milliseconds on any laptop; production swaps in large checkpoints like Whisper, ECAPA-TDNN, and HiFi-GAN/Vocos!)*

> **Everyday Analogy *(and Its Limit)*:**
> Think of a **voice pipeline** like a **relay race**: even four Olympic sprinters lose if someone fumbles the baton hand-off (mismatched `sample_rate`, `n_mels`, or Unicode `NFC`)! *(Limit: real full-duplex models like **Moshi, Ch. 23** eventually replace strict turn-by-turn relays with simultaneous streaming ears+mouth!)*

### Visual Architecture: End-to-End Capstone (`EndToEndVoiceCapstone`)

<figure class="editorial-fig">
<svg viewBox="0 0 820 218" role="img" aria-labelledby="fig-ch20-cap-title fig-ch20-cap-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch20-cap-title">End-to-End Voice AI Capstone Architecture Integrating Parts I–V</title>
  <desc id="fig-ch20-cap-desc">End-to-end signal flow from raw waveform through Part I DSP preprocessing, Chapter 16 speaker diarization, Part II CTC acoustic decoding, Part V multilingual EN/HI/TE routing, Chapter 18 INT8 quantized FastSpeech 2, HiFi-GAN vocoder, and Prometheus latency telemetry.</desc>
  <defs>
    <marker id="c20-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="c20-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#c20-arr)" x1="154" y1="62" x2="188" y2="62"/>
  <line class="ef-edge" marker-end="url(#c20-arr)" x1="344" y1="62" x2="378" y2="62"/>
  <line class="ef-edge-accent" marker-end="url(#c20-arr-acc)" x1="534" y1="62" x2="568" y2="62"/>
  <line class="ef-edge" marker-end="url(#c20-arr)" x1="654" y1="104" x2="654" y2="128"/>
  <line class="ef-edge-accent" marker-end="url(#c20-arr-acc)" x1="568" y1="166" x2="534" y2="166"/>
  <line class="ef-edge" marker-end="url(#c20-arr)" x1="378" y1="166" x2="344" y2="166"/>
  <line class="ef-edge" marker-end="url(#c20-arr)" x1="188" y1="166" x2="154" y2="166"/>

  <rect class="ef-card" x="16" y="20" width="138" height="84" rx="8"/>
  <text class="ef-eyebrow" x="85" y="42" text-anchor="middle">PART I · DSP</text>
  <text class="ef-title" x="85" y="64" text-anchor="middle">Front-End</text>
  <text class="ef-mono" x="85" y="84" text-anchor="middle">norm + Wiener + VAD</text>

  <rect class="ef-card" x="192" y="20" width="152" height="84" rx="8"/>
  <text class="ef-eyebrow" x="268" y="42" text-anchor="middle">CH. 16 · SPEAKERS</text>
  <text class="ef-title" x="268" y="64" text-anchor="middle">Diarization</text>
  <text class="ef-mono" x="268" y="84" text-anchor="middle">SPEAKER_00 / 01</text>

  <rect class="ef-card-accent" x="382" y="20" width="152" height="84" rx="8"/>
  <text class="ef-eyebrow-accent" x="458" y="42" text-anchor="middle">PART II · ASR</text>
  <text class="ef-title" x="458" y="64" text-anchor="middle">Mel + CTC</text>
  <text class="ef-mono" x="458" y="84" text-anchor="middle">TinyCTCEncoder</text>

  <rect class="ef-card-link" x="572" y="20" width="232" height="84" rx="8"/>
  <text class="ef-eyebrow-link" x="688" y="42" text-anchor="middle">PART V · EN / HI / TE</text>
  <text class="ef-title" x="688" y="64" text-anchor="middle">Multilingual Router</text>
  <text class="ef-mono" x="688" y="84" text-anchor="middle">NFC + Schwa / Tel G2P</text>

  <rect class="ef-card-accent" x="572" y="128" width="232" height="74" rx="8"/>
  <text class="ef-eyebrow-accent" x="688" y="148" text-anchor="middle">PART III + CH. 18 INT8</text>
  <text class="ef-title" x="688" y="170" text-anchor="middle">Quantized Acoustic</text>
  <text class="ef-mono" x="688" y="188" text-anchor="middle">FastSpeech2 INT8 weights</text>

  <rect class="ef-card" x="382" y="128" width="152" height="74" rx="8"/>
  <text class="ef-eyebrow" x="458" y="148" text-anchor="middle">CH. 12 · VOCODER</text>
  <text class="ef-title" x="458" y="170" text-anchor="middle">HiFi-GAN</text>
  <text class="ef-mono" x="458" y="188" text-anchor="middle">Mel -&gt; 16 kHz wav</text>

  <rect class="ef-card" x="192" y="128" width="152" height="74" rx="8"/>
  <text class="ef-eyebrow" x="268" y="148" text-anchor="middle">CH. 17–18 · SLA</text>
  <text class="ef-title" x="268" y="170" text-anchor="middle">Telemetry</text>
  <text class="ef-mono" x="268" y="188" text-anchor="middle">per-stage ms + RTF</text>

  <rect class="ef-card-link" x="16" y="128" width="138" height="74" rx="8"/>
  <text class="ef-eyebrow-link" x="85" y="150" text-anchor="middle">RESPONSE OUT</text>
  <text class="ef-title" x="85" y="172" text-anchor="middle">Audio + Audit</text>
  <text class="ef-mono" x="85" y="190" text-anchor="middle">consent &amp; WER safe</text>
</svg>
<figcaption><strong>Figure 20.1 — End-to-End Voice AI Capstone (<code>EndToEndVoiceCapstone</code>):</strong> Connects Parts I–V along one strict <code>VoicePipelineConfig</code> contract with INT8 acoustic quantization and per-stage latency telemetry.</figcaption>
</figure>

### Latency Budget Visual: Staying Under the `600 ms` Human Turn Floor

<figure class="editorial-illustration">
  <img src="../assets/images/ch20_capstone_latency_bars.svg" alt="Stacked latency bars comparing illustrative full-scale Apple M4 (315 ms) and RTX 4060 (188 ms) Voice AI TTFB budgets against the 600 ms conversational floor">
  <figcaption><strong>Figure 20.2 — Full-Scale TTFB Budget (Architectural Sizing Estimates):</strong> With sentence-chunked streaming, both Apple M4 (<strong><code>315 ms</code></strong>) and RTX 4060 (<strong><code>188 ms</code></strong>) clear the <code>600 ms</code> conversational turn-taking floor. <em>Contrast with our tiny classroom demo below (~<code>9 ms</code> total compute, <code>RTF ≈ 0.008</code>) — always benchmark target checkpoints before setting customer SLAs!</em></figcaption>
</figure>

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Ready to run the complete Voice AI Capstone in Python, inspect cross-part tensor contracts, and check the launch checklist?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Working Implementation, Contracts & Checklist

### 1.1 Try It in Python (Expected Output Verified)

Run a complete multilingual turn (`"hello namaste నమస్కారం"`) through our DSP → Diarization → Mel+CTC → G2P → INT8 FastSpeech 2 → HiFi-GAN capstone on CPU:

```python
import numpy as np
from speech_ai.phase4_prod.capstone import EndToEndVoiceCapstone, VoicePipelineConfig
from speech_ai.phase4_prod.repro import set_global_seed

set_global_seed(42)
cap = EndToEndVoiceCapstone(VoicePipelineConfig(quantize_tts_int8=True))
t = np.arange(int(1.25 * 16000), dtype=np.float32) / 16000.0
sig = np.zeros_like(t)
sig[:8500] = 0.2 * np.sin(2 * np.pi * 135 * t[:8500])
sig[11500:] = 0.2 * np.sin(2 * np.pi * 260 * t[11500:])
trace = cap.process_turn(sig, response_text="hello namaste నమస్కారం")
print("quant:", cap.quant_stats)
print("turns:", len(trace.diarization_turns), "phonemes:", len(trace.response_phonemes), "wav:", trace.synthesized_waveform.shape)
print("stages:", {k: round(v, 3) for k, v in trace.stage_latencies_ms.items()})
```

```output
quant: {'fp32_bytes': 895908.0, 'int8_bytes': 646160.0, 'compression_ratio': 1.387, 'layers_quantized': 16.0, 'mean_weight_mae': 0.000223}
turns: 1 phonemes: 22 wav: (736,)
stages: {'preprocess_ms': 2.022, 'diarization_ms': 2.95, 'asr_ms': 1.765, 'tts_ms': 2.482, 'vad_segments': 2.0}
```

### 1.2 Full CLI Lab & Cross-Part Tensor Contract

```bash
uv run python labs/part_04/chapter_20_capstone.py --demo
```

| Stage / Object | Input Tensor / Arguments | Output Tensor / Artifact | Cross-Part Contract Check |
|---|---|---|---|
| **`VoicePipelineConfig`** | `sample_rate=16000`, `n_mels=40`, `quantize_tts_int8=True` | Frozen config dataclass | Locks Mel bin & SR agreement across Parts I–IV |
| **Stage 1–2 (DSP + Diar)** | `raw_audio (N,)` (`16 kHz`) | `cleaned (N,)`, `turns: list[DiarizationTurn]` | `-20 dBFS` norm + Wiener + VAD (`Ch. 1, 3, 16`) |
| **Stage 3 (ASR)** | `mel_t [1, 40, T]` (`n_mels=40`) | `decoded_asr_tokens: list[int]` | `TinyCTCEncoder → ctc_greedy_decode` (`Ch. 2, 4`) |
| **Stage 4 (TTS + Vocoder)** | `"hello namaste నమస్కారం"` (`str`) | `syn_wav (T_wav,)` + `CapstoneTrace` | `NFC` + G2P + INT8 `TinyFastSpeech2` + `TinyHiFiGANGenerator` |

### 1.3 Final Production Readiness Checklist

- **Verified Interface Parity:** Exact `sample_rate`, `float32 [-1, 1]`, `n_mels`, and `htk`/`slaney` match across Parts I–III.
- **Multilingual Safety (`Part V`):** `verify_checkpoint_languages` passes for `en`/`hi`/`te`, and `NFC` normalization runs everywhere before G2P, tokenization, or CER scoring.
- **Privacy & Consent (`Ch. 15–16`):** `verify_voice_cloning_consent` blocks unauthorized voices; no raw speaker embeddings or PII dumped to logs.
- **Known Limitations of Classroom Demo:** Uses synthetic sine-pair / macOS reference speech and tiny untrained models (`TinyCTCEncoder`, `TinyFastSpeech2`, `TinyHiFiGANGenerator`) to validate wiring & latency telemetry — real deployments swap in trained `Whisper`/`Conformer`, `ECAPA-TDNN`, `ORT INT8`, and `FastAPI` (`Ch. 18`).

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the full M4 vs. RTX 4060 table, sentence-chunked streaming math, and extensions toward Frontier Speech-LLMs (Ch. 21–28)?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Hardware Latency Table & Scaling Extensions

### 2.1 Illustrative Full-Scale Production TTFB Budget

*(Architectural sizing estimates across hypothetical production-scale models — streaming Conformer-RNNT, quantized LLM first sentence, chunked INT8 TTS + Vocoder; benchmark target models before sizing SLAs.)*

| Pipeline Stage | Apple M4 (`24 GB`, `arm64` INT8/ORT) | NVIDIA RTX 4060 (`8 GB`, CUDA FP16/ORT) | Latency Reduction Lever |
|---|---|---|---|
| **Preprocess + VAD Endpoint** | `15 ms` | `12 ms` | Streaming chunked STFT (`Ch. 3`) |
| **Diarization Window Update** | `25 ms` | `18 ms` | Reuse cached ECAPA window (`Ch. 16`) |
| **Streaming ASR Final Chunk** | `55 ms` | `30 ms` | Causal Conformer / RNN-T (`Ch. 9`) |
| **LLM First-Sentence Token** | `140 ms` | `85 ms` | Emit clause at comma/period |
| **Chunked INT8 Acoustic TTS** | `45 ms` | `25 ms` | FastSpeech 2 / 4-step CFM (`Ch. 11, 14, 18`) |
| **Vocoder First Audio Frame** | `35 ms` | `18 ms` | Vocos iSTFT / HiFi-GAN (`Ch. 12`) |
| **Total Turn TTFB / Steady RTF** | **`315 ms` (`RTF ≈ 0.14`)** | **`188 ms` (`RTF ≈ 0.06`)** | Clears `300–600 ms` floor |

<details class="quiz-answer">
<summary>Design Note — Why Sentence-Chunked Streaming Beats Paragraph Wait Even on Slow Hardware</summary>
<div class="quiz-answer-body">
<p>Suppose a reply contains three sentences totaling \(6.0\text{ s}\) of audio and TTS+Vocoder runs at \(\text{RTF} = 0.25\). Synthesizing the whole paragraph before playback waits \(6.0 \times 0.25 = 1{,}500\text{ ms}\) just for TTS, pushing TTFB past \(1.7\text{ s}\)! Splitting after clause #1 (\(1.6\text{ s}\) audio \(\to 400\text{ ms}\) synthesis) begins speaking immediately while sentences #2 and #3 synthesize underneath playback time because \(\text{RTF} &lt; 1.0\).</p>
</div>
</details>

- **Scaling Beyond Part IV:** Replace `TinyCTCEncoder` with **TDT Frame-Skipping Transducers (`Ch. 21`)**, `TinyFastSpeech2` with **CosyVoice / MaskGCT (`Ch. 22`)**, and turn-by-turn relays with **Moshi full-duplex streams (`Ch. 23`)** and **WebRTC / VAP barge-in (`Ch. 27–28`)**!

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Where This Connects Next

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Support &amp; Meeting Bots</div>
    <strong>Multilingual Voice Agents</strong>
    Connects real calls across `en`/`hi`/`te` with speaker attribution and bounded latency.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Edge Assistants</div>
    <strong>Offline-First Speech AI</strong>
    Safe `arm64`/CPU quantization lets core prototypes run privately on laptops.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Next Frontier (Ch. 21–28)</div>
    <strong>TDT, CosyVoice, Moshi &amp; WebRTC</strong>
    Part VI–VIII jump into frontier Speech-LLMs, Audio Understanding, and full-duplex Voice Agents!
  </div>
</div>

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt><code>VoicePipelineConfig</code></dt><dd>Single frozen dataclass locking sample rate, Mel bins, and INT8 options across all parts.</dd></div>
  <div class="glossary-card"><dt><code>CapstoneTrace</code></dt><dd>Structured audit object holding diarized turns, phonemes, waveform, and per-stage millisecond timers.</dd></div>
  <div class="glossary-card"><dt>Sentence Chunking</dt><dd>Synthesizing the first clause immediately while later sentences generate underneath live playback.</dd></div>
  <div class="glossary-card"><dt>Hybrid INT8 Floor</dt><dd>Unquantized FP32 embeddings, convs, and norms capping total compression below <code>~3.9×</code> on small nets.</dd></div>
  <div class="glossary-card"><dt>Interface Parity</dt><dd>Exact agreement of SR, amplitude scale, Mel config, and NFC text across every module hand-off.</dd></div>
  <div class="glossary-card"><dt>Full-Duplex Frontier</dt><dd>Simultaneous listening + speaking architectures (<code>Moshi</code>, Ch. 23) beyond turn-by-turn relays.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Trace a Hand-Off:** Pick any two adjacent boxes in Figure 20.1 and describe in 2 plain sentences what breaks if their settings disagree.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Ablating Denoising & Quantization:** Toggle `VoicePipelineConfig(enable_denoise=False, quantize_tts_int8=False)` vs. defaults on noisy audio and compare `stage_latencies_ms` and `quant_stats`.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Multilingual Check:** Pass `"hello नमस्ते నమస్కారం"` into `process_turn(...)` and inspect `response_phonemes` plus synthesized waveform shape.
4. <span class="tier-badge tier-advanced">Advanced</span> **FastAPI Telemetry Wrapper:** Wrap `EndToEndVoiceCapstone.process_turn` inside `ProductionInferenceMetrics` and print `to_prometheus_text()` after 5 requests.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why does `CapstoneTrace` report separate `preprocess_ms`, `diarization_ms`, `asr_ms`, and `tts_ms` instead of one total timer?  
   **A:** Per-stage timers expose real bottlenecks immediately instead of hiding them inside one aggregate number.
2. **Q:** Why must `sample_rate`, `n_mels`, and amplitude scaling stay pinned across DSP, ASR, and Vocoder modules?  
   **A:** Mismatches silently distort pitch, formants, and silence thresholds without necessarily crashing tensor shapes.
3. **Q:** How does INT8 weight quantization shrink deployment footprint and help decoding?  
   **A:** Cuts `Linear` weight bytes nearly `4×`, slashing DRAM streaming during autoregressive decoding.
4. **Q:** What fails silently if `NFD` Telugu enters G2P lookup?  
   **A:** Decomposed vowels (e.g., `U+0C46 + U+0C56`) miss composed keys (`U+0C48`), dropping vowels or emitting `<unk>`.
5. **Q:** Why run VAD + Diarization before analytics or personalized replies?  
   **A:** Keeps caller (`SPEAKER_00`) separate from agent (`SPEAKER_01`) so sentiment/timbre never mix.
6. **Q:** How does sentence-chunked TTS lower conversational latency?  
   **A:** Starts playback right after clause #1, hiding later sentence synthesis under live playback (`RTF < 1`).
7. **Q:** How can one codebase deploy cleanly on Linux x86 and Apple Silicon `arm64`?  
   **A:** Detect backends (`check_quantization_backends`) and lazy-import optional extras cleanly.
8. **Q:** If Telugu degrades inside a multilingual model, what 4-step diagnosis loop should you run?  
   **A:** Audit checkpoint manifest (`Ch. 8`) → verify `NFC` → inspect per-language CER & errors → run controlled ablations with bootstrap CIs (`Ch. 17, 19`).
9. **Q:** *(Calculation — End-to-End TTFB)* Sum Apple M4 budgets (`15 + 25 + 55 + 140 + 45 + 35`). What happens if TTS waits for a full `6.0 s` reply (`RTF = 0.25`) instead of chunking?  
   **A:** Chunked TTFB = **`315 ms`**. Waiting for `6.0 s` replaces `80 ms` with `1,500 ms` (`235 + 1,500 = 1,735 ms`), blowing past `600 ms`!
10. **Q:** *(Calculation — Hybrid Compression)* `TinyFastSpeech2` shrinks `895,908 → 646,160` bytes (`1.387×`). Why isn't it `~3.8×`?  
    **A:** Saving `249,748` bytes (~`3/4` of quantized Linear weights) implies `~333 KB` FP32 Linear shrank to `~83 KB` INT8, leaving `~563 KB` of unquantized FP32 embeddings/convs/norms/biases/scales!

---

> **Chapter Summary & Key Takeaways:**
> - **Integration is engineering:** Pin one config contract across Parts I–V, test `NFC` across `en`/`hi`/`te`, quantize safely for your CPU/GPU, and time every stage individually.
> - **You finished Part IV!** Next, jump to **[Chapter 21 — TDT Frame-Skipping Transducers](chapter_21_tdt_transducers.md)** (**Part VI · Frontier Speech-LLMs**) or explore the **Part V Indic Guide**.

## 7. Further Reading & Verified Research Sources

**Primary Papers & Production References:**
- [Whisper (Radford et al., 2022)](https://arxiv.org/abs/2212.04356) (`whisper-2022`) · [MMS (Pratap et al., 2023)](https://arxiv.org/abs/2305.13516) (`pratap-mms-2023`) · [pyannote.audio (Bredin et al., 2020)](https://arxiv.org/abs/1911.01255) (`bredin-pyannote-2020`) · [WhisperX (Bain et al., 2023)](https://arxiv.org/abs/2303.00747) (`bain-whisperx-2023`) · [FastSpeech 2 (Ren et al., 2020)](https://arxiv.org/abs/2006.04558) (`fastspeech2-2020`) · [HiFi-GAN (Kong et al., 2020)](https://arxiv.org/abs/2010.05646) (`hifigan-2020`) · [ONNX Runtime Quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) (`onnxruntime-quant-docs`) · [FastAPI](https://fastapi.tiangolo.com/) (`fastapi-docs`)
