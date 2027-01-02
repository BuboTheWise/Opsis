"""GPU smoke test: 256x256 matmul on CUDA, ROCm, or XPU."""

from __future__ import annotations

import json
import sys
from typing import Any

KINDS = ("cuda", "rocm", "xpu")


def _torch_module(torch_module: Any | None) -> Any | None:
    if torch_module is not None:
        return torch_module
    try:
        import torch
    except ImportError:
        return None
    return torch


def gpu_smoke(kind: str, *, torch_module: Any | None = None) -> dict[str, Any]:
    """Run a 256x256 matmul and return ``{ok, device, torch, error}``."""
    result: dict[str, Any] = {"ok": False, "device": kind, "torch": None, "error": ""}
    if kind not in KINDS:
        result["error"] = f"kind must be one of {', '.join(KINDS)}"
        return result

    torch = _torch_module(torch_module)
    if torch is None:
        result["error"] = "PyTorch is not installed"
        return result

    result["torch"] = getattr(torch, "__version__", None)
    device = "xpu" if kind == "xpu" else "cuda"

    try:
        if kind == "rocm":
            hip = getattr(getattr(torch, "version", None), "hip", None)
            if not hip:
                result["error"] = "ROCm smoke test requires torch.version.hip"
                return result
        if kind == "xpu":
            xpu = getattr(torch, "xpu", None)
            available = bool(xpu is not None and xpu.is_available())
        else:
            cuda = getattr(torch, "cuda", None)
            available = bool(cuda is not None and cuda.is_available())
        if not available:
            result["error"] = f"{kind} device is not available"
            return result

        tensor_kwargs: dict[str, Any] = {"device": device}
        dtype = getattr(torch, "float32", None)
        if dtype is not None:
            tensor_kwargs["dtype"] = dtype
        left = torch.randn(256, 256, **tensor_kwargs)
        right = torch.randn(256, 256, **tensor_kwargs)
        product = torch.matmul(left, right)
        shape = tuple(getattr(product, "shape", ()))
        if shape != (256, 256):
            result["error"] = f"matmul produced shape {shape}, expected (256, 256)"
            return result
        result["ok"] = True
        result["device"] = device if kind != "rocm" else "rocm"
        result["error"] = ""
        return result
    except Exception as exc:  # noqa: BLE001 - smoke test reports any device failure
        result["error"] = str(exc)
        return result


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0] not in KINDS:
        print("Usage: python -m opsis.gpu_smoke cuda|rocm|xpu", file=sys.stderr)
        return 1
    result = gpu_smoke(args[0])
    print(json.dumps(result))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
