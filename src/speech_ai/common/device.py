"""Apple Silicon (MPS) / CUDA / CPU device resolution and safe fallback helpers."""

from __future__ import annotations

import platform
from collections.abc import Callable
from typing import Any

import torch


def select_device(prefer_mps: bool = True) -> torch.device:
    """Return the best available torch device (CUDA -> MPS -> CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_report() -> dict[str, Any]:
    """Return host architecture, PyTorch, and accelerator availability metadata."""
    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": mps_available,
        "selected_device": str(select_device()),
    }


def _move_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.cpu()
    if isinstance(obj, torch.nn.Module):
        return obj.cpu()
    if isinstance(obj, tuple):
        return tuple(_move_to_cpu(x) for x in obj)
    if isinstance(obj, list):
        return [_move_to_cpu(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_to_cpu(v) for k, v in obj.items()}
    return obj


def run_with_cpu_fallback[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Execute ``fn(*args, **kwargs)``, falling back to CPU if an MPS kernel is unsupported."""
    try:
        return fn(*args, **kwargs)
    except (RuntimeError, NotImplementedError) as exc:
        msg = str(exc).lower()
        if "mps" not in msg and "not implemented" not in msg:
            raise
        cpu_args = _move_to_cpu(args)
        cpu_kwargs = _move_to_cpu(kwargs)
        return fn(*cpu_args, **cpu_kwargs)
