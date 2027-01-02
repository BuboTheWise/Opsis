"""GPU smoke test with an injected fake torch module."""

from __future__ import annotations

import json
from types import SimpleNamespace

from opsis.gpu_smoke import gpu_smoke, main


class _Tensor:
    def __init__(self, shape: tuple[int, int]) -> None:
        self.shape = shape


class FakeTorch:
    def __init__(
        self,
        *,
        cuda: bool = True,
        xpu: bool = False,
        hip: str | None = None,
        version: str = "2.7.0",
        fail: bool = False,
    ) -> None:
        self.__version__ = version
        self.float32 = "float32"
        self.cuda = SimpleNamespace(is_available=lambda: cuda)
        self.xpu = SimpleNamespace(is_available=lambda: xpu)
        self.version = SimpleNamespace(hip=hip)
        self.fail = fail
        self.calls: list[tuple[str, tuple[int, int], str | None]] = []

    def randn(self, rows: int, cols: int, device: str | None = None, dtype: object = None) -> _Tensor:
        self.calls.append(("randn", (rows, cols), device))
        if self.fail:
            raise RuntimeError("device matmul failed")
        return _Tensor((rows, cols))

    def matmul(self, left: _Tensor, right: _Tensor) -> _Tensor:
        self.calls.append(("matmul", left.shape, None))
        return _Tensor(left.shape)


def test_cuda_matmul_success() -> None:
    torch = FakeTorch(cuda=True)
    result = gpu_smoke("cuda", torch_module=torch)
    assert result == {"ok": True, "device": "cuda", "torch": "2.7.0", "error": ""}
    assert ("randn", (256, 256), "cuda") in torch.calls
    assert any(call[0] == "matmul" for call in torch.calls)


def test_rocm_requires_hip() -> None:
    torch = FakeTorch(cuda=True, hip=None)
    result = gpu_smoke("rocm", torch_module=torch)
    assert result["ok"] is False
    assert "hip" in result["error"]
    assert result["torch"] == "2.7.0"


def test_rocm_matmul_on_cuda_device() -> None:
    torch = FakeTorch(cuda=True, hip="6.2.0")
    result = gpu_smoke("rocm", torch_module=torch)
    assert result["ok"] is True
    assert result["device"] == "rocm"
    assert ("randn", (256, 256), "cuda") in torch.calls


def test_xpu_matmul_success() -> None:
    torch = FakeTorch(cuda=False, xpu=True)
    result = gpu_smoke("xpu", torch_module=torch)
    assert result["ok"] is True
    assert result["device"] == "xpu"
    assert ("randn", (256, 256), "xpu") in torch.calls


def test_missing_torch_fails(monkeypatch) -> None:
    monkeypatch.setattr("opsis.gpu_smoke._torch_module", lambda torch_module: None)
    result = gpu_smoke("cuda")
    assert result["ok"] is False
    assert result["error"] == "PyTorch is not installed"


def test_unavailable_device_fails() -> None:
    torch = FakeTorch(cuda=False)
    result = gpu_smoke("cuda", torch_module=torch)
    assert result["ok"] is False
    assert result["error"]


def test_cli_exit_codes(monkeypatch, capsys) -> None:
    monkeypatch.setattr("opsis.gpu_smoke.gpu_smoke", lambda kind: {"ok": True, "device": kind, "torch": "x", "error": ""})
    assert main(["cuda"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True

    monkeypatch.setattr("opsis.gpu_smoke.gpu_smoke", lambda kind: {"ok": False, "device": kind, "torch": None, "error": "nope"})
    assert main(["rocm"]) == 1
    assert main([]) == 1
