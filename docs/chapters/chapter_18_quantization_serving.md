# Chapter 18 — INT8 Quantization, Dynamic Batching & Production Voice Serving

> **Chapter Goal:** Turn an accurate but bulky model into a fast, affordable, observable service—mastering **symmetric per-channel INT8 quantization**, **Apple Silicon (`arm64`) vs. GPU serving**, **length-bucketed dynamic batching**, **streaming FastAPI REST/WebSocket scaffolds**, and **bounded Prometheus monitoring** ([`labs/part_04/chapter_18_serving.py`](../../labs/part_04/chapter_18_serving.py)).  
> **Code Module:** [`src/speech_ai/phase4_prod/serving.py`](../../src/speech_ai/phase4_prod/serving.py) · **Notebook:** [`notebooks/04_production_speech_ai.ipynb`](../../notebooks/04_production_speech_ai.ipynb)

---

## Learning Objectives

By the end of Chapter 18, you will be able to:

1. **Beginner:** Explain in plain English why **inference** differs from **training**, how **INT8 quantization** shrinks model weights nearly `4×`, why **dynamic batching** cuts wasted compute, and why **monitoring** catches failures early.
2. **Intermediate:** Measure exact **storage compression** (`MLP 3.89×` vs `hybrid TTS 1.39×`), distinguish **storage savings from real kernel speedups**, avoid **Apple Silicon (`arm64`) `fbgemm` crashes**, and wire FastAPI + bounded Prometheus `/metrics`.
3. **Advanced:** Derive **per-channel symmetric INT8 quantization**, compare **PTQ vs. QAT & calibration**, analyze **CPU vs. GPU memory-bandwidth limits**, and preserve PyTorch `MultiheadAttention` `.weight` compatibility.

---

> **A Real-World Moment:**
> Your Speech AI model wins every benchmark from Chapter 17—then you try deploying it! One request hogs `2 GB` of memory, short `"Yes"` clips wait behind `15 s` uploads filled with blank padding zeros, and server RAM creeps upward until it crashes overnight.
>
> **How do engineers shrink, batch, serve, and monitor Speech AI reliably on real laptops and GPUs?**

> **Why This Problem Matters:**
> Training runs once; **inference runs millions of times!** Memory bandwidth, padding waste, caching, concurrency, and safe error handling decide whether your product feels instant and affordable—or bankrupts your cloud bill.

> **In Plain English (No Math Needed):**
> Think of Chapter 18 as **packing and running a fast restaurant kitchen**:
> - **<abbr class="term-tip" tabindex="0" data-term="INT8 Quantization" data-def="Storing neural network weights as compact 8-bit integers (-127..127) instead of bulky 32-bit floats — almost 4× smaller weight storage!">Quantization (INT8)</abbr>:** Shrink bulky 32-bit decimal weights into compact 8-bit integers — almost **`4×` smaller**! Use one scale per row (*per-channel*) so one huge number doesn't squash quiet numbers to zero. *(Important: real speedups also need fused INT8 compute kernels like ONNX Runtime or `torchao`!)*
> - **<abbr class="term-tip" tabindex="0" data-term="Dynamic Batching" data-def="Grouping requests of similar length together inside a short wait window so GPUs spend compute on real audio instead of blank zero padding.">Dynamic Batching</abbr>:** Seat small orders together so short clips aren't stuck padded out to long ones.
> - **<abbr class="term-tip" tabindex="0" data-term="Streaming & Caching" data-def="Sending audio chunks over persistent WebSockets and keeping KV/encoder caches warm instead of restarting per frame.">Streaming & Caching</abbr>:** Keep a persistent **WebSocket** open for live voice instead of re-dialing HTTP every `100 ms`.
> - **<abbr class="term-tip" tabindex="0" data-term="Bounded Telemetry" data-def="Tracking live request counts, errors, and p95 latency inside fixed-size memory (deque) so long-running servers never leak RAM.">Monitoring &amp; Failures</abbr>:** Track request counts, error rates, and **`p95` latency** in fixed-size memory so metrics never leak RAM!

> **Everyday Analogy *(and Its Limit)*:**
> Think of **quantization** like rounding grocery bills to the nearest dollar instead of fractions of a cent: your notebook gets much smaller and almost just as accurate! *(Limit: rounding **too** aggressively, or using one giant rounding rule for both diamonds and pencils, wipes out tiny details!)*

### Measured Before-and-After: Storage Compression & Padding Waste

<figure class="editorial-illustration">
  <img src="../assets/images/ch18_int8_vs_fp32_bar.svg" alt="Measured INT8 weight storage compression for pure 3-layer Linear MLP (3.89x) versus hybrid TinyFastSpeech2 (1.387x), plus mixed (58.3%) vs bucketed (3.8%) padding waste">
  <figcaption><strong>Figure 18.1 — Measured Storage &amp; Padding Savings in This Repo:</strong> Left: real <code>quantize_model_int8()</code> byte counts comparing a pure Linear MLP (<code>401.6 KB → 103.2 KB</code>, <strong><code>3.890×</code></strong>) against hybrid <code>TinyFastSpeech2</code> (<code>874.9 KB → 631.0 KB</code>, <strong><code>1.387×</code></strong> because embeddings/convs stay FP32!). Right: zero-padding waste on <code>[20, 30, 200]</code> frames drops from <strong><code>58.3%</code> → <code>3.8%</code></strong> when bucketed by length.</figcaption>
</figure>

<div class="level-teaser" data-teaser-for="intermediate">
  <span><strong>Ready to compare PTQ vs. QAT, Apple Silicon vs. GPU serving, dynamic batching, and run the Python quantization lab?</strong> Open the Intermediate path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="intermediate">Open Intermediate →</button>
</div>

<!-- level:intermediate:start -->

## 1. Intermediate Path — Quantization, Serving Topology & Python

### 1.1 Inference vs. Training, PTQ vs. QAT & Hardware Reality

- **Training vs. Inference:** Training stores activations, gradients, and optimizer states (`3–6×` model size!). Inference drops gradients (`torch.no_grad()`), becoming **memory-bandwidth-bound** during autoregressive decoding (`>70%` of time moving weights from DRAM).
- **PTQ vs. QAT:** **Post-Training Quantization (PTQ)** quantizes a finished model using a small **calibration** set (fast, easy; **dynamic INT8** needs zero calibration!). **Quantization-Aware Training (QAT)** inserts fake rounding during fine-tuning when PTQ drops accuracy too much.
- **CPU vs. GPU & Apple Silicon (`arm64`) Trap:** Legacy PyTorch eager quantization defaults to x86 **`fbgemm`**, which fails on macOS M-series chips! Use **`qnnpack`**, **[ONNX Runtime Dynamic INT8](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)**, **[`torchao`](https://github.com/pytorch/ao)**, or our portable `Int8QuantizedLinear`.
- **Storage Compression ≠ Wall-Clock Speedup:** Portable `Int8QuantizedLinear` is an **INT8 weight-storage demonstration** that dequantizes weights to FP32 before `F.linear()`. Real latency speedups require **fused INT8 GEMM kernels** (`ONNX Runtime`, `torchao`, or `qnnpack`) benchmarked on your target hardware!

### 1.2 Production Serving Topology (REST, WebSocket & Bounded Metrics)

<figure class="editorial-fig">
<svg viewBox="0 0 820 198" role="img" aria-labelledby="fig-ch18-srv-title fig-ch18-srv-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="fig-ch18-srv-title">Production Speech Serving Stack: FastAPI, Dynamic Batching, INT8 Runtime, and Telemetry</title>
  <desc id="fig-ch18-srv-desc">Shows REST file uploads and WebSocket streaming frames entering length-sorted dynamic batch queue, executing INT8 quantized inference safely across CPU or Apple Silicon, and emitting Prometheus metrics.</desc>
  <defs>
    <marker id="s18-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow"/></marker>
    <marker id="s18-arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 2 L 8 5 L 1 8 z" class="ef-arrow-accent"/></marker>
  </defs>
  <line class="ef-edge" marker-end="url(#s18-arr)" x1="176" y1="54" x2="216" y2="86"/>
  <line class="ef-edge-accent" marker-end="url(#s18-arr-acc)" x1="176" y1="146" x2="216" y2="114"/>
  <line class="ef-edge" marker-end="url(#s18-arr)" x1="398" y1="100" x2="438" y2="100"/>
  <line class="ef-edge-accent" marker-end="url(#s18-arr-acc)" x1="628" y1="100" x2="664" y2="100"/>

  <rect class="ef-card" x="16" y="20" width="160" height="66" rx="8"/>
  <text class="ef-title" x="96" y="46" text-anchor="middle">POST /v1/transcribe</text>
  <text class="ef-mono" x="96" y="66" text-anchor="middle">Async REST upload</text>

  <rect class="ef-card-accent" x="16" y="114" width="160" height="66" rx="8"/>
  <text class="ef-title" x="96" y="140" text-anchor="middle">WS /v1/stream-asr</text>
  <text class="ef-mono" x="96" y="160" text-anchor="middle">PCM chunk stream</text>

  <rect class="ef-card" x="220" y="34" width="178" height="132" rx="8"/>
  <text class="ef-eyebrow" x="309" y="58" text-anchor="middle">DYNAMIC BATCHER</text>
  <text class="ef-title" x="309" y="84" text-anchor="middle">Length Sorting</text>
  <text class="ef-body" x="309" y="108" text-anchor="middle">Bucket similar T_i</text>
  <text class="ef-mono" x="309" y="130" text-anchor="middle">(B, T_max, D) + mask</text>
  <text class="ef-mono" x="309" y="148" text-anchor="middle">slash padding FLOPs</text>

  <rect class="ef-card-accent" x="442" y="34" width="186" height="132" rx="8"/>
  <text class="ef-eyebrow-accent" x="535" y="58" text-anchor="middle">QUANTIZED RUNTIME</text>
  <text class="ef-title" x="535" y="84" text-anchor="middle">INT8 Per-Channel</text>
  <text class="ef-body" x="535" y="108" text-anchor="middle">ONNX / torchao / arm64</text>
  <text class="ef-mono" x="535" y="130" text-anchor="middle">~3.8x smaller Linear</text>
  <text class="ef-mono" x="535" y="148" text-anchor="middle">safe qnnpack / portable</text>

  <rect class="ef-card-link" x="668" y="34" width="136" height="132" rx="8"/>
  <text class="ef-eyebrow-link" x="736" y="58" text-anchor="middle">OBSERVABILITY</text>
  <text class="ef-title" x="736" y="86" text-anchor="middle">/metrics</text>
  <text class="ef-mono" x="736" y="110" text-anchor="middle">requests_total</text>
  <text class="ef-mono" x="736" y="128" text-anchor="middle">audio_sec_total</text>
  <text class="ef-mono" x="736" y="146" text-anchor="middle">latency_p95_ms</text>
</svg>
<figcaption><strong>Figure 18.2 — Production Voice Inference Topology:</strong> Async FastAPI endpoints feed length-bucketed batches into INT8 models while thread-safe counters export bounded Prometheus telemetry. Default <code>transcribe_fn=None</code> runs in honest <code>"mode": "scaffold"</code> validation mode until an ASR model is attached!</figcaption>
</figure>

### 1.3 Component Contract Table (`src/speech_ai/phase4_prod/serving.py`)

| Class / Function | Input Signature & Shapes | Output Signature & Shapes | Safety / Serving Guarantee |
|---|---|---|---|
| **`Int8QuantizedLinear.from_float`** | `nn.Linear(in_f, out_f)` | `q_weight [out_f, in_f]` (`int8`), `weight_scale [out_f]` (`fp32`) | **INT8 weight-storage demo** (dequantizes to FP32 `F.linear`); exposes `.weight` for MHA parity |
| **`quantize_model_int8`** | `nn.Module` | `(q_model, stats_dict)` | Reports `fp32_bytes`, `int8_bytes`, `compression_ratio`, `mean_weight_mae` |
| **`DynamicBatchQueue.pop_batch`** | Queued `(T_i, D)` tensors | `(ids, padded_batch [B, T_max, D], lengths [B])` | Length-sorts queued requests cleanly in memory |
| **`SpeechServiceRouter` / `create_fastapi_app`** | REST JSON / WS PCM bytes | `/health`, `/metrics`, HTTP `400` or JSON transcript | `"mode": "scaffold"` unless `transcribe_fn` attached + bounded `deque` history |

### 1.4 Try It in Python (Expected Output Verified)

```python
import torch, torch.nn as nn
from speech_ai.phase4_prod.serving import DynamicBatchQueue, quantize_model_int8

torch.manual_seed(0)
mlp = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 32))
_, qstats = quantize_model_int8(mlp)
q = DynamicBatchQueue(max_batch_size=3)
for rid, T in [("r1", 200), ("r2", 20), ("r3", 30)]:
    q.enqueue(rid, torch.zeros(T, 40))
ids, batch, lengths = q.pop_batch()
print("INT8 MLP:", {k: round(v, 6) if "mae" in k else round(v, 3) for k, v in qstats.items()})
print("Batch ids:", ids, "shape:", tuple(batch.shape), "lengths:", lengths)
```

```output
INT8 MLP: {'fp32_bytes': 411264.0, 'int8_bytes': 105728.0, 'compression_ratio': 3.89, 'layers_quantized': 3.0, 'mean_weight_mae': 0.000138}
Batch ids: ['r2', 'r3', 'r1'] shape: (3, 200, 40) lengths: tensor([ 20,  30, 200])
```

### 1.5 Full CLI Lab

```bash
uv run python labs/part_04/chapter_18_serving.py --demo
```

<!-- level:intermediate:end -->

<div class="level-teaser" data-teaser-for="advanced">
  <span><strong>Want the formal per-channel INT8 formula, outlier matrix trace, and exact byte-ratio derivation?</strong> Switch to the Advanced path.</span>
  <button class="level-jump-btn" type="button" data-jump-level="advanced">Open Advanced →</button>
</div>

<!-- level:advanced:start -->

## 2. Advanced Path — Symmetric Per-Channel INT8 Math & Padding Arithmetic

For each output row $W_{o,:}$ of a `Linear` layer (`Int8QuantizedLinear`):

$$
\begin{aligned}
s_o &= \frac{\max\bigl(\max_i |W_{o,i}|,\, \epsilon\bigr)}{127}, \qquad \hat{W}_{o,i} = s_o \, Q_{o,i}, \\
Q_{o,i} &= \text{clip}\!\left(\text{round}\!\left(\frac{W_{o,i}}{s_o}\right), -127, 127\right) \in \{-127, \dots, 127\}
\end{aligned}
$$

*(Clamping by $\epsilon = 10^{-8}$ prevents division-by-zero on dead all-zero rows.)*

### 2.1 Worked Matrix Trace: Per-Tensor vs. Per-Channel (`2 × 4` Outlier Matrix)

| Scheme | Scale(s) | Quantized `Q` (`int8`) | Dequantized Row 1 | Row 1 MAE | Matrix MAE |
|---|---|---|---|---|---|
| **Per-Tensor INT8** | Shared $s = 10.0/127 = 0.07874$ | `[[127,-64,32,0], [1,-1,0,0]]` | `[0.07874,-0.07874,0,0]` *(erases `0.02`!)* | `0.017500` | `0.016132` |
| **Per-Channel INT8** | $s_0=0.07874,\; s_1=0.0007874$ | `[[127,-64,32,0], [127,-64,25,0]]` | `[0.10000,-0.05039,0.01969,0]` | **`0.000177`** (`98.9×` cleaner!) | **`0.007470`** |

<details class="quiz-answer">
<summary>Derivation — Why Pure Linear Layers Compress ~3.9× While Hybrid Acoustic Models Compress ~1.4×–2.8×</summary>
<div class="quiz-answer-body">
<p>Each replaced <code>nn.Linear(D_in, D_out)</code> swaps <code>4 &middot; (D_in + 1) &middot; D_out</code> FP32 weight+bias bytes for <code>(D_in + 8) &middot; D_out</code> bytes (<code>D_in</code> INT8 weights + FP32 <code>weight_scale</code> + FP32 bias). At <code>D_in = 256</code>, the theoretical byte ratio is <code>4(D_in + 1) / (D_in + 8) = 3.894&times;</code>. Hybrid acoustic stacks keeping FP32 <code>Embedding</code>, <code>Conv1d</code>, and <code>LayerNorm</code> tensors retain a fixed FP32 floor (e.g., <code>1.387&times;</code> on tiny Chapter 20 models).</p>
</div>
</details>

- **Dynamic-Batch Padding Waste (`[20, 30, 200]` frames):** Single mixed `[3, 200, 40]` wastes `350 / 600 = 58.33%`; bucketed into `[20, 30]` + `[200]` wastes only `10 / 260 = 3.85%` (**`15.2×`** less wasted compute!).
- **Bounded Memory Telemetry:** `ProductionInferenceMetrics` stores latencies inside a fixed-size `collections.deque(maxlen=10000)` protected by thread locks.

<!-- level:advanced:end -->

---

## 3. Real-World Applications & Where This Connects Next

<div class="use-case-grid">
  <div class="use-case-card">
    <div class="use-case-eyebrow">Edge &amp; Laptop Serving</div>
    <strong>Apple Silicon Safe INT8</strong>
    Run ONNX Runtime / `torchao` / `qnnpack` without x86 `fbgemm` crashes.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Live Assistants (Ch. 27–28)</div>
    <strong>WebSockets + Backpressure</strong>
    Stream chunks persistently while guarding queues with timeouts and `/metrics`.
  </div>
  <div class="use-case-card">
    <div class="use-case-eyebrow">Next Step (Ch. 19)</div>
    <strong>Proving It Reproduces</strong>
    Before wiring the Capstone (Ch. 20), Chapter 19 locks seeds, manifests, and ablations!
  </div>
</div>

---

## 4. Key Terms Glossary

<dl class="glossary-grid">
  <div class="glossary-card"><dt>Per-Channel INT8</dt><dd>One FP32 scale per output row so outlier neurons don't crush quiet rows to zero.</dd></div>
  <div class="glossary-card"><dt>PTQ vs. QAT</dt><dd>Post-training quantization (fast, calibration) vs. quantization-aware training (robust accuracy).</dd></div>
  <div class="glossary-card"><dt>Fused INT8 Kernels</dt><dd>Low-level GEMM routines (ORT / <code>torchao</code> / <code>qnnpack</code>) required for actual wall-clock speedups.</dd></div>
  <div class="glossary-card"><dt>Dynamic Batching</dt><dd>Length-sorting queued requests inside a short window to slash zero-padding FLOPs.</dd></div>
  <div class="glossary-card"><dt>Bounded Metrics</dt><dd>Fixed-capacity <code>deque</code> latency buffers preventing memory leaks over millions of requests.</dd></div>
  <div class="glossary-card"><dt>Serving Scaffold</dt><dd>API shell validating audio &amp; timing before attaching a real <code>transcribe_fn</code> ASR model.</dd></div>
</dl>

---

## 5. Guided Exercises (Beginner · Intermediate · Advanced)

1. <span class="tier-badge tier-beginner">Beginner</span> **Outlier Experiment:** Drag the interactive outlier slider below from `1.0` to `20.0` and describe in 2 sentences what happens to Row 1 under Per-Tensor vs. Per-Channel INT8.
2. <span class="tier-badge tier-intermediate">Intermediate</span> **Compression Audit:** Run `quantize_model_int8` on a 3-layer MLP and verify `compression_ratio` and `mean_weight_mae`.
3. <span class="tier-badge tier-intermediate">Intermediate</span> **Padding Savings:** Measure zero-padding ratio before and after length-bucketing `[10, 25, 250]`.
4. <span class="tier-badge tier-advanced">Advanced</span> **Optional FastAPI Test:** With `uv sync --extra prod`, verify `TestClient(create_fastapi_app())` increments Prometheus `/metrics` counters across `/v1/transcribe`.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why does INT8 weight quantization accelerate autoregressive decoding disproportionately?  
   **A:** Single-token decoding is memory-bandwidth-bound; moving 1 byte per weight instead of 4 cuts DRAM reads nearly `4×`.
2. **Q:** Why does per-channel scaling beat a single per-tensor scale?  
   **A:** Sharing one max scale crushes low-variance output rows down to `-1/0/+1`; per-row scales preserve full 8-bit resolution per neuron.
3. **Q:** What fails on Apple Silicon (`arm64`) if you blindly invoke x86 `fbgemm` eager quantization?  
   **A:** `fbgemm` targets x86 AVX instructions and errors on ARM; use `qnnpack`, ONNX Runtime INT8, `torchao`, or portable `Int8QuantizedLinear`.
4. **Q:** Why did adding `@property def weight` fix `nn.TransformerEncoder` on `Int8QuantizedLinear`?  
   **A:** `MultiheadAttention`'s fast-path reads `.out_proj.weight` directly during forward checks.
5. **Q:** How does length-sorting inside `DynamicBatchQueue` save compute without changing outputs?  
   **A:** Lowering `T_max` per bucket removes wasted zero-padded attention/conv work while masks preserve exact math.
6. **Q:** Why use WebSockets instead of polling HTTP `POST /v1/transcribe` every `100 ms`?  
   **A:** Avoids repeated TCP/TLS handshakes and stateless recomputation while feeding streaming caches (`Ch. 9`).
7. **Q:** Why must inference counters use thread-safe locks or atomics?  
   **A:** Concurrent workers race on unguarded counters, causing lost increments or torn reads.
8. **Q:** How can enlarging `max_batch_size` boost throughput while hurting latency?  
   **A:** Higher throughput processes more audio/sec globally, but forces early requests to wait longer for a full batch (`TTFB` rises!).
9. **Q:** *(Calculation — Per-Tensor vs Per-Channel)* Given row 0 `[10, -5, 2.5, 0]` and row 1 `[0.10, -0.05, 0.02, 0]`, compute `Q[1]` under Per-Tensor (`s = 0.07874`) vs Per-Channel (`s_1 = 0.0007874`).  
   **A:** Per-Tensor gives `[1, -1, 0, 0]` (`0.02` vanishes!); Per-Channel gives `[127, -64, 25, 0]` (MAE drops from `0.0175` to `0.000177`).
10. **Q:** *(Calculation — Padding Waste)* Lengths `[20, 30, 200]` in one mixed `3 × 200` batch vs. `[20, 30]` + `[200]`. Compute both waste percentages.  
    **A:** Mixed: `350 / 600 = 58.33%`; bucketed: `10 / 260 = 3.85%`.

---

> **Chapter Summary & Key Takeaways:**
> - **Compression ≠ Speedup:** Per-channel INT8 slashes Linear weight storage (`3.89×` measured!), while real speedups need fused kernels (`ORT`/`torchao`/`qnnpack`).
> - **Batch & observe cleanly:** Length-bucketing slashes padding waste (`58.3% → 3.8%`), WebSockets preserve streaming state, and bounded `deque` counters keep `/metrics` leak-free.
> - **Next step:** In **Chapter 19**, we lock down **reproducibility, seeds, SHA-256 manifests, and controlled ablations**!

## 7. Further Reading & Verified Research Sources

**Official Deployment & Framework Docs:**
- [ONNX Runtime Quantization Guide](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) (`onnxruntime-quant-docs`) · [torchao (PyTorch)](https://github.com/pytorch/ao) (`torchao-repo`) · [FastAPI Documentation](https://fastapi.tiangolo.com/) (`fastapi-docs`)
