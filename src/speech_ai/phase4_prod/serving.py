"""Chapter 18: Safe cross-platform INT8 quantization (Apple Silicon safe), dynamic batching, observability, and FastAPI serving."""

from __future__ import annotations

import copy
import importlib.util
import platform
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from speech_ai.common.metrics import latency_percentiles


class Int8QuantizedLinear(nn.Module):
    """INT8 weight-storage demonstration (symmetric per-channel INT8 weights, FP32 dequantize-before-GEMM).

    Avoids deprecated ``torch.ao.quantization`` eager backends (``fbgemm`` fails on macOS
    arm64) and demonstrates ~3.8x weight-memory compression and numerical quantization error.
    Note: Forward execution dequantizes weights back to FP32 and calls ``F.linear``—it does
    NOT execute fused INT8 matrix-multiply kernels (for wall-clock speedup, compile/export to
    ONNX Runtime QLinear or ``torchao`` INT8 kernels).
    """

    def __init__(self, in_features: int, out_features: int, has_bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("q_weight", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones((out_features,), dtype=torch.float32))
        if has_bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros((out_features,), dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_float(cls, linear: nn.Linear) -> Int8QuantizedLinear:
        q_layer = cls(linear.in_features, linear.out_features, has_bias=linear.bias is not None)
        with torch.no_grad():
            w = linear.weight.detach().to(torch.float32)
            max_abs = w.abs().amax(dim=1).clamp(min=1e-8)
            scale = max_abs / 127.0
            q_w = torch.round(w / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
            q_layer.q_weight.copy_(q_w)
            q_layer.weight_scale.copy_(scale)
            if linear.bias is not None and q_layer.bias is not None:
                q_layer.bias.copy_(linear.bias.detach().to(torch.float32))
        return q_layer

    def dequantized_weight(self) -> torch.Tensor:
        return self.q_weight.to(torch.float32) * self.weight_scale.unsqueeze(1)

    @property
    def weight(self) -> torch.Tensor:
        """Expose dequantized weight so PyTorch MultiheadAttention fast-paths work seamlessly."""
        return self.dequantized_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequantized_weight(), self.bias)


def _replace_linear_with_int8(module: nn.Module, errors: list[float]) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            q_child = Int8QuantizedLinear.from_float(child)
            with torch.no_grad():
                mae = float((child.weight.detach().to(torch.float32) - q_child.dequantized_weight()).abs().mean().item())
                errors.append(mae)
            setattr(module, name, q_child)
        else:
            _replace_linear_with_int8(child, errors)


def _tensor_storage_bytes(module: nn.Module) -> int:
    total = 0
    for p in module.parameters():
        total += p.numel() * p.element_size()
    for b in module.buffers():
        total += b.numel() * b.element_size()
    return int(total)


def quantize_model_int8(module: nn.Module) -> tuple[nn.Module, dict[str, float]]:
    """Quantize every ``nn.Linear`` layer in a model copy to symmetric per-channel INT8 weights."""
    fp32_bytes = _tensor_storage_bytes(module)
    q_model = copy.deepcopy(module)
    errors: list[float] = []
    _replace_linear_with_int8(q_model, errors)
    int8_bytes = _tensor_storage_bytes(q_model)
    ratio = fp32_bytes / max(int8_bytes, 1)
    return q_model, {
        "fp32_bytes": float(fp32_bytes),
        "int8_bytes": float(int8_bytes),
        "compression_ratio": round(float(ratio), 3),
        "layers_quantized": float(len(errors)),
        "mean_weight_mae": round(float(sum(errors) / max(len(errors), 1)), 6),
    }


def check_quantization_backends() -> dict[str, object]:
    """Inspect host architecture and safe quantization backends (ONNX Runtime, torchao, qnnpack)."""
    arch = platform.machine().lower()
    supported = list(getattr(torch.backends.quantized, "supported_engines", []))
    recommended_pytorch_engine = "qnnpack" if ("arm" in arch or "aarch64" in arch) and "qnnpack" in supported else (
        supported[0] if supported else "none"
    )
    return {
        "machine": arch,
        "torch_quantized_engines": supported,
        "recommended_pytorch_engine": recommended_pytorch_engine,
        "onnxruntime_available": importlib.util.find_spec("onnxruntime") is not None,
        "torchao_available": importlib.util.find_spec("torchao") is not None,
        "portable_int8_weight_only": True,
    }


@dataclass
class BatchItem:
    request_id: str
    features: torch.Tensor  # shape (T, D)


class DynamicBatchQueue:
    """Dynamic batching demonstration grouping variable-length requests and sorting by length.

    Illustrates length-sorted padding reduction in single-process memory. Production serving
    schedulers additionally enforce queue capacity backpressure, wait timeouts, request
    cancellation, and worker pool coordination.
    """

    def __init__(self, max_batch_size: int = 8) -> None:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        self.max_batch_size = max_batch_size
        self._queue: list[BatchItem] = []

    def enqueue(self, request_id: str, features: torch.Tensor) -> None:
        if features.ndim != 2:
            raise ValueError(f"Expected 2D (T, D) features, got shape {features.shape}")
        self._queue.append(BatchItem(request_id=request_id, features=features.detach()))

    def pending_count(self) -> int:
        return len(self._queue)

    def pop_batch(self) -> tuple[list[str], torch.Tensor, torch.Tensor] | None:
        """Pop up to ``max_batch_size`` items sorted by length and return ``(ids, padded_BTD, lengths_B)``."""
        if not self._queue:
            return None
        take = min(self.max_batch_size, len(self._queue))
        items = self._queue[:take]
        self._queue = self._queue[take:]
        # Sort within the batch by sequence length so shorter items cluster cleanly
        items.sort(key=lambda item: item.features.shape[0])

        t_max = max(item.features.shape[0] for item in items)
        feat_dim = items[0].features.shape[1]
        batch = torch.zeros((len(items), t_max, feat_dim), dtype=items[0].features.dtype)
        lengths = torch.zeros((len(items),), dtype=torch.long)
        ids: list[str] = []
        for idx, item in enumerate(items):
            t_cur = item.features.shape[0]
            batch[idx, :t_cur, :] = item.features
            lengths[idx] = t_cur
            ids.append(item.request_id)
        return ids, batch, lengths


@dataclass
class ProductionInferenceMetrics:
    """Thread-safe observability counters with bounded rolling latency history for speech APIs."""

    max_latency_history: int = 10000
    requests_total: int = 0
    errors_total: int = 0
    audio_seconds_processed: float = 0.0
    latencies_ms: deque[float] = field(init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if self.max_latency_history <= 0:
            raise ValueError(f"max_latency_history must be > 0, got {self.max_latency_history}")
        self.latencies_ms = deque(maxlen=self.max_latency_history)

    def record_success(self, audio_sec: float, latency_ms: float) -> None:
        with self._lock:
            self.requests_total += 1
            self.audio_seconds_processed += max(0.0, float(audio_sec))
            self.latencies_ms.append(max(0.0, float(latency_ms)))

    def record_error(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.errors_total += 1

    def snapshot(self) -> dict[str, float | int]:
        with self._lock:
            lat_list = list(self.latencies_ms)
            lat_stats = (
                latency_percentiles(lat_list)
                if lat_list
                else {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
            )
            return {
                "requests_total": self.requests_total,
                "errors_total": self.errors_total,
                "audio_seconds_processed": round(self.audio_seconds_processed, 3),
                **{k: round(v, 3) for k, v in lat_stats.items()},
            }

    def to_prometheus_text(self) -> str:
        snap = self.snapshot()
        return "\n".join(
            [
                "# TYPE speech_requests_total counter",
                f"speech_requests_total {snap['requests_total']}",
                "# TYPE speech_errors_total counter",
                f"speech_errors_total {snap['errors_total']}",
                "# TYPE speech_audio_seconds_total counter",
                f"speech_audio_seconds_total {snap['audio_seconds_processed']}",
                "# TYPE speech_latency_p95_ms gauge",
                f"speech_latency_p95_ms {snap['p95_ms']}",
            ]
        )


class SpeechServiceRouter:
    """Serving API scaffold with health, telemetry, and pluggable ASR callback (no built-in ASR model).

    When ``transcribe_fn`` and a ``waveform`` payload are provided, ``transcribe_waveform`` executes
    the injected ASR callable and returns ``transcript`` with ``mode="asr"``; otherwise it operates
    explicitly as a serving-telemetry scaffold (``mode="scaffold"``) computing audio duration and
    request timing without running speech recognition.
    """

    def __init__(
        self,
        metrics: ProductionInferenceMetrics | None = None,
        transcribe_fn: Callable[[list[float], int], str] | None = None,
    ) -> None:
        self.metrics = metrics or ProductionInferenceMetrics()
        self.transcribe_fn = transcribe_fn

    def health(self) -> dict[str, object]:
        return {
            "status": "ok",
            "mode": "asr" if self.transcribe_fn is not None else "scaffold",
            "backends": check_quantization_backends(),
        }

    def transcribe_waveform(
        self,
        num_samples: int = 0,
        sample_rate: int = 16000,
        waveform: list[float] | None = None,
    ) -> dict[str, object]:
        t0 = time.perf_counter()
        eff_samples = len(waveform) if waveform is not None else num_samples
        if eff_samples <= 0 or sample_rate <= 0:
            self.metrics.record_error()
            raise ValueError("Audio payload must contain at least one sample and sample_rate > 0")
        audio_sec = eff_samples / float(sample_rate)
        transcript: str | None = None
        mode = "scaffold"
        if self.transcribe_fn is not None and waveform is not None:
            transcript = self.transcribe_fn(waveform, sample_rate)
            mode = "asr"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.record_success(audio_sec=audio_sec, latency_ms=elapsed_ms)
        return {
            "mode": mode,
            "transcript": transcript,
            "duration_sec": round(audio_sec, 4),
            "sample_rate": sample_rate,
            "latency_ms": round(elapsed_ms, 4),
        }


def create_fastapi_app(router: SpeechServiceRouter | None = None) -> object:
    """Build a FastAPI serving scaffold (REST + WebSocket) when ``fastapi`` extra is installed."""
    try:
        from fastapi import FastAPI, HTTPException, Response, WebSocket
    except ImportError as exc:
        raise ImportError("fastapi is required for HTTP serving. Install optional extra `uv sync --extra prod`.") from exc

    svc = router or SpeechServiceRouter()
    app = FastAPI(title="Learn Speech AI Serving Scaffold", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, object]:
        return svc.health()

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=svc.metrics.to_prometheus_text(), media_type="text/plain")

    @app.post("/v1/transcribe")
    async def transcribe(payload: dict[str, object]) -> dict[str, object]:
        try:
            raw_wave = payload.get("waveform")
            wave_list = [float(v) for v in raw_wave] if isinstance(raw_wave, list) else None
            raw_n = payload.get("num_samples", 0)
            n_samples = int(raw_n) if isinstance(raw_n, int | float | str) else 0
            raw_sr = payload.get("sample_rate", 16000)
            sr = int(raw_sr) if isinstance(raw_sr, int | float | str) else 16000
            return svc.transcribe_waveform(
                num_samples=n_samples,
                sample_rate=sr,
                waveform=wave_list,
            )
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err

    @app.websocket("/v1/stream-asr")
    async def stream_asr(ws: WebSocket) -> None:
        await ws.accept()
        chunks = 0
        try:
            while True:
                data = await ws.receive_bytes()
                chunks += 1
                await ws.send_json({"mode": "scaffold", "chunk": chunks, "bytes": len(data), "partial": f"chunk_{chunks}"})
        except Exception:
            await ws.close()

    return app
