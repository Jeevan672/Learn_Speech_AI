# Chapter 18 — Quantization, Dynamic Batching & Production Voice Serving

> **Chapter Goal:** Shrink speech models onto commodity CPUs and Apple Silicon (`arm64`) safely via **symmetric per-channel INT8 quantization**, maximize GPU/CPU utilization via **length-bucketed dynamic batching**, expose **FastAPI REST & WebSocket streaming endpoints**, and wire Prometheus **observability metrics** (`labs/part_04/chapter_18_serving.py`).  
> **Code Module:** [`src/speech_ai/phase4_prod/serving.py`](../../src/speech_ai/phase4_prod/serving.py)  
> **Interactive Notebook:** [`notebooks/04_production_speech_ai.ipynb`](../../notebooks/04_production_speech_ai.ipynb)

---

## Learning Objectives

By the end of Chapter 18, you will deploy efficient, observable speech services without hardware traps:

1. Derive **Symmetric Per-Channel INT8 Quantization**, compute exact memory savings (`FP32` vs `INT8`), and explain why PyTorch `MultiheadAttention` fast-paths expect a `.weight` property on quantized linear wrappers.
2. Avoid the **Apple Silicon (`arm64`) Quantization Trap**—using portable weight quantization, **ONNX Runtime Dynamic INT8 Quantization** ([ONNX Runtime Docs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)), or **[`torchao`](https://github.com/pytorch/ao)** rather than x86-only `fbgemm` eager backends.
3. Build a **length-sorting `DynamicBatchQueue`** reducing zero-padding FLOPs across mixed utterance lengths.
4. Expose `/health`, Prometheus `/metrics`, `POST /v1/transcribe`, and bi-directional **WebSocket `/v1/stream-asr`** via **[FastAPI](https://fastapi.tiangolo.com/)** (`create_fastapi_app`).

> **In Plain English (No Math Needed):**
> Huge neural models can run sluggishly or run out of memory on everyday laptops and phones. This chapter shows three practical tricks for **serving voice AI efficiently**:
> - **Quantization (INT8):** Shrink bulky 32-bit decimal weights into compact 8-bit integers (almost `4×` smaller storage!), using one scale per row (*per-channel*) so a single giant outlier doesn't squash quiet numbers to zero. *(Note: real speedups also require fused INT8 compute kernels like ONNX Runtime.)*
> - **Dynamic Batching:** Group similar-length clips together so short requests aren't stuck waiting on long ones filled with blank padding.
> - **Clean API & Bounded Metrics:** Expose REST/WebSocket endpoints with fixed-size latency history so long-running servers never leak memory.

---

## 1. Quantization & Memory Bandwidth: Why Speech Models Are Memory-Bound

Speech Transformers spend `> 70%` of autoregressive decode time **streaming weight matrices from DRAM into registers**, not computing arithmetic! Cutting weights from `32-bit float` (`4 bytes`) down to `8-bit integer` (`1 byte`) cuts DRAM traffic nearly **`4x`** with tiny accuracy loss.

Given output channel row $W_{o,:}$ of a `Linear` layer (`Int8QuantizedLinear` in [`serving.py`](../../src/speech_ai/phase4_prod/serving.py)):

$$
\begin{aligned}
s_o &= \frac{\max\bigl(\max_i |W_{o,i}|,\, \epsilon\bigr)}{127}, \qquad \hat{W}_{o,i} = s_o \, Q_{o,i}, \\
Q_{o,i} &= \text{clip}\!\left(\text{round}\!\left(\frac{W_{o,i}}{s_o}\right), -127, 127\right) \in \{-127, \dots, 127\}
\end{aligned}
$$

*(Clamping the row maximum below by $\epsilon = 10^{-8}$ prevents division-by-zero on dead all-zero rows.)* Notice the critical distinction between **INT8 weight storage** and **INT8 compute kernels**: portable `Int8QuantizedLinear` is an **INT8 weight-storage demonstration** that dequantizes `int8` weights back to `fp32` before calling `F.linear()`—it gives `~3.8x` storage compression and numerical verification anywhere, while actual wall-clock latency speedups require dispatching packed integers to fused INT8 GEMM kernels (`ONNX Runtime`, `torchao`, or `qnnpack`) and benchmarking end-to-end against `FP16`/`FP32`.

> **Why Per-Channel Scales Beat Per-Tensor Scales:** Different output heads in attention and Conformer layers have wildly different magnitudes (`10x` spread). One shared tensor scale crushes quiet channels into `-1/0/+1`, whereas per-row scales keep almost full 8-bit dynamic range per neuron at negligible overhead!

> **Apple Silicon (`arm64`) Safety Rule:** Deprecated PyTorch eager quantization defaults to x86 `fbgemm` kernels, throwing `NotImplementedError` or crashing on macOS M-series chips! In production:
> - On `arm64`, select `"qnnpack"` if using legacy PyTorch engines, OR better yet:
> - Export to **ONNX Runtime** ([quantization docs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)) / **[`torchao`](https://github.com/pytorch/ao)**, OR wrap weights in portable `Int8QuantizedLinear` (`check_quantization_backends`)! Notice in Chapter 20 our `TinyFastSpeech2` uses `nn.TransformerEncoder` whose fast-path directly accesses `.self_attn.out_proj.weight`—exposing `@property def weight` on `Int8QuantizedLinear` guarantees seamless PyTorch drop-in compatibility!

### 1.1 Worked Numerical Trace: Per-Tensor vs. Per-Channel INT8 Quantization
Quantize a `2 × 4` Linear weight matrix mixing one outlier neuron row with one quiet neuron row:
$$W = \begin{bmatrix} 10.0 & -5.0 & 2.5 & 0.0 \\ 0.10 & -0.05 & 0.02 & 0.00 \end{bmatrix}$$

| Scheme | Scale(s) | Quantized `Q` (`int8`) | Dequantized Row 1 (`W_hat[1]`) | Row 1 MAE | Total Matrix MAE |
|---|---|---|---|---|---|
| **Per-Tensor INT8** | Shared $s = \frac{10.0}{127} = 0.07874$ | `[[127,-64,32,0], [1,-1,0,0]]` | `[0.07874, -0.07874, 0.0, 0.0]` *(erases `0.02`!)* | `0.017500` | `0.016132` |
| **Per-Channel INT8** (`Int8QuantizedLinear`) | $s_0 = 0.07874$, $s_1 = \frac{0.10}{127} = 0.0007874$ | `[[127,-64,32,0], [127,-64,25,0]]` | `[0.100000, -0.050394, 0.019685, 0.0]` | **`0.000177`** (`98.9×` cleaner!) | **`0.007470`** |

Running `quantize_model_int8` over a 3-layer `256`-dim Linear MLP compresses weight+buffer storage from `789,504` bytes (`FP32`) down to `202,752` bytes (`INT8`) — a **`3.894×`** reduction with `mean_weight_mae = 0.000122`!

<details class="quiz-answer">
<summary>Derivation — Why Pure Linear Layers Compress ~3.9× While Hybrid Acoustic Models Compress ~1.4×–2.8×</summary>
<div class="quiz-answer-body">
<p>Each replaced <code>nn.Linear(D_in, D_out)</code> swaps <code>4 &middot; (D_in + 1) &middot; D_out</code> FP32 weight+bias bytes for <code>(D_in + 8) &middot; D_out</code> bytes (<code>D_in</code> INT8 weights + FP32 <code>weight_scale</code> + FP32 bias). When all parameters are uniform <code>Linear</code> projections, byte ratio approaches <code>4(D_in + 1) / (D_in + 8) = 3.894&times;</code> at <code>D_in = 256</code>. Hybrid acoustic stacks keeping FP32 <code>Embedding</code>, <code>Conv1d</code>, and <code>LayerNorm</code> tensors retain a fixed FP32 floor (e.g., <code>1.387&times;</code> on tiny Chapter 20 models, scaling higher as attention/FFN <code>Linear</code> layers dominate parameter counts).</p>
</div>
</details>

---

## 2. Dynamic Batching & Padding Waste

Users do not upload uniform `5.0 s` clips—one WebSocket call is `1.2 s` while an upload is `14.8 s`. Padding a naive FIFO batch to `14.8 s` wastes **`> 70%`** of GPU compute on zero frames!

**Length-Bucketed Dynamic Batching (`DynamicBatchQueue`):**
1. Accumulate requests up to `max_batch_size` (or a tight `5–15 ms` queue window).
2. Sort queued requests by frame count $T_i$ before assembling padded `(B, T_max, D)` tensors + explicit sequence lengths mask `lengths`.
3. Route sorted micro-batches cleanly so `1 s` queries never stall waiting on `15 s` padded arrays!

### 2.1 Worked Arithmetic: Dynamic-Batch Padding Waste (`[20, 30, 200]` Frames)
Suppose requests arrive in order `['r1': 200, 'r2': 20, 'r3': 30]` (`250` real active frames total):
- **Single Mixed Batch `[3, 200, 40]` (`pop_batch` drains all 3 into one tensor, ordered `['r2', 'r3', 'r1']`, `lengths = [20, 30, 200]`):** Total time slots = $3 \times 200 = 600$; wasted zero-padded compute = $(600 - 250) / 600 = 350 / 600 = \mathbf{58.33\%}$.
- **Length-Bucketed Dispatch (`[20, 30]` + `[200]`):** Micro-batch 1 allocates `2 × 30 = 60` slots (`10` pad frames); micro-batch 2 allocates `1 × 200 = 200` slots (`0` pad). Zero-padding drops to $10 / 260 = \mathbf{3.85\%}$ (**`15.2×`** less wasted compute)!

### 2.2 Component Contract Table (`src/speech_ai/phase4_prod/serving.py`)

| Class / Function | Input Signature & Shapes | Output Signature & Shapes | Safety / Serving Guarantee |
|---|---|---|---|
| **`Int8QuantizedLinear.from_float`** | `nn.Linear(in_f, out_f)` | `q_weight [out_f, in_f]` (`int8`), `weight_scale [out_f]` (`fp32`) | **INT8 weight-storage demo** (dequantizes to FP32 `F.linear`); exposes `.weight` for MHA parity |
| **`quantize_model_int8`** | `nn.Module` | `(q_model, stats_dict)` | Copies model safely; reports `fp32_bytes`, `int8_bytes`, `compression_ratio`, `mean_weight_mae` |
| **`DynamicBatchQueue.pop_batch`** | Queued `(T_i, D)` items | `(ids, padded_batch [B, T_max, D], lengths [B])` | **Dynamic batching demo** sorting lengths in memory (prod adds timeouts/backpressure) |
| **`SpeechServiceRouter` / `create_fastapi_app`** | REST metadata/`waveform` or WS bytes | Health/metrics Prometheus text or HTTP `400` / JSON partials | **Serving scaffold** (`mode="scaffold"` telemetry unless `transcribe_fn` attached) + bounded rolling history (`deque`) |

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
<figcaption><strong>Figure 18.1 — Production Voice Inference Topology:</strong> Asynchronous FastAPI endpoints feed length-bucketed batches into cross-platform INT8 models while thread-safe counters export live Prometheus telemetry.</figcaption>
</figure>

---

## 3. HTTP REST, WebSocket Streaming & Telemetry

- **Serving Scaffold (`POST /v1/transcribe` & `WS /v1/stream-asr`):** By default (`transcribe_fn=None`), `SpeechServiceRouter` and `create_fastapi_app` act as an API **serving scaffold** (`"mode": "scaffold"`): validating payload size/sample rate (`HTTP 400` on empty/bad input), timing requests, and echoing chunk metadata over WebSockets. Attaching a real `transcribe_fn(waveform, sample_rate)` + passing `"waveform"` switches `/v1/transcribe` to `"mode": "asr"` with real transcripts!
- **Bounded Prometheus Telemetry (`ProductionInferenceMetrics`):** Thread-safe locks guard request counters, audio-seconds throughput, and `p50/p95/p99` gauges exposed on `GET /metrics`, storing latencies in a **bounded rolling `collections.deque(maxlen=max_latency_history)`** (`10,000` default) so server memory stays strictly constant over millions of requests!

---

## 4. Code Walkthrough & Lab Execution

Inspect [`src/speech_ai/phase4_prod/serving.py`](../../src/speech_ai/phase4_prod/serving.py) and run the quantization + batching + service metrics lab:

```bash
uv run python labs/part_04/chapter_18_serving.py --demo
```

---

## 5. Guided Exercises

1. **Per-Channel INT8 Compression Measurement:** Construct an acoustic decoder MLP with `Linear` hidden layers, run `quantize_model_int8`, and report `fp32_bytes`, `int8_bytes`, `compression_ratio`, and `mean_weight_mae`.
2. **Batch Padding Efficiency Audit:** Compute the fraction of padded zero elements before vs. after length-sorting inside `DynamicBatchQueue` when requests span `10` to `250` frames.
3. **Optional FastAPI Client Check:** If `[prod]` extras are installed (`uv sync --extra prod`), call `TestClient(create_fastapi_app())` against `/health`, `POST /v1/transcribe`, and `GET /metrics` and verify counters increment identically.

---

## 6. Self-Check Quiz (10 Questions With Worked Answers)

1. **Q:** Why does INT8 weight quantization speed up autoregressive Whisper/VALL-E decoding disproportionately compared to compute FLOPs?  
   **A:** Generating one token at a time is memory-bandwidth-bound rather than compute-bound; moving 1 byte per weight instead of 4 bytes cuts DRAM memory reads nearly `4x`.
2. **Q:** Why does per-channel weight scaling outperform a single per-tensor scale across Transformer `Linear` projections?  
   **A:** Output neurons vary widely in weight variance; sharing one max scale across every row rounds small-magnitude neurons down to zero, whereas per-row scales preserve quantization precision per neuron.
3. **Q:** What fails on Apple Silicon (`M1/M2/M3/M4` macOS `arm64`) if you blindly invoke legacy PyTorch eager quantization (`fbgemm`)?  
   **A:** `fbgemm` targets x86 AVX2/AVX512 instructions and throws runtime errors on ARM; production macOS stacks select `qnnpack`, ONNX Runtime dynamic INT8, `torchao`, or portable `Int8QuantizedLinear`.
4. **Q:** Why did adding `@property def weight` fix `nn.TransformerEncoder` fast-path execution on `Int8QuantizedLinear`?  
   **A:** PyTorch's `MultiheadAttention` fast-path reads `self.out_proj.weight` directly during forward checks rather than strictly calling `self.out_proj.forward()`; exposing `.weight` preserves drop-in compatibility.
5. **Q:** How does length-sorting inside `DynamicBatchQueue` save compute without changing exact math outputs?  
   **A:** Grouping clips of similar frame lengths lowers `T_max` within each sub-batch, slashing wasted zero-padded attention and convolution computations while attention/length masks preserve identical outputs.
6. **Q:** Why use **WebSockets (`/v1/stream-asr`)** instead of polling `POST /v1/transcribe` every `100 ms`?  
   **A:** Repeated HTTP requests incur repeated TCP/TLS handshakes, header overhead, and stateless encoder re-computation, whereas WebSockets stream continuous frames into stateful Conformer/RNN-T caches (`Ch. 9`).
7. **Q:** Why must server inference counters use thread-safe locks or atomic increments?  
   **A:** Asynchronous worker threads and request handlers update `requests_total`, `errors_total`, and latency lists concurrently; unguarded updates cause race-condition lost writes or torn reads.
8. **Q:** What distinguishes **latency** from **throughput**, and why can optimizing batch size hurt latency?  
   **A:** Bigger `max_batch_size` increases aggregate audio-seconds processed per GPU-second (throughput), but forcing early callers to wait while filling a batch increases individual request latency and `TTFB`.
9. **Q:** *(Calculation — Per-Tensor vs Per-Channel Quantization)* Given weight matrix row 0 `[10.0, -5.0, 2.5, 0.0]` and row 1 `[0.10, -0.05, 0.02, 0.00]`, compute the exact `int8` integers `Q[1]` emitted by Per-Tensor scaling ($s = 10.0 / 127 = 0.07874$) versus Per-Channel scaling ($s_1 = 0.10 / 127 = 0.0007874$). Why does `0.02` vanish under Per-Tensor?  
   **A:** Under Per-Tensor, `[0.10, -0.05, 0.02, 0.0] / 0.07874 = [1.27, -0.635, 0.254, 0.0]`, rounding to **`[1, -1, 0, 0]`** (`0.02` becomes `0`!). Under Per-Channel, dividing by `0.0007874` yields **`[127, -64, 25, 0]`**, cutting row-1 MAE from `0.0175` down to `0.000177`.
10. **Q:** *(Calculation — Padding Waste)* Three queued utterances have frame lengths `[20, 30, 200]`. Compare exact percentage zero-padding waste in one `3 × 200` batch versus splitting into length-bucketed batches `[20, 30]` and `[200]`.  
    **A:** In one mixed batch (`600` slots, `250` active frames), waste is `350 / 600 = 58.33%`. Bucketed into `(2 × 30) + (1 × 200) = 260` slots, only `10` slots are padded: `10 / 260 = 3.85%`.

---

## 7. Verified Primary Sources

- [ONNX Runtime Quantization Guide](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) — Dynamic & static INT8 quantization across x86 & Apple Silicon (`onnxruntime-quant-docs`)
- [torchao: PyTorch Architecture Optimization](https://github.com/pytorch/ao) — Native PyTorch quantization replacing deprecated `torch.ao.quantization` (`torchao-repo`)
- [FastAPI Official Documentation](https://fastapi.tiangolo.com/) — Async REST uploads, Pydantic validation, and WebSocket streaming (`fastapi-docs`)
