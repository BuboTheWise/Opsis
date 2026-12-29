"""Optional prop QA with mocked detector and embedder."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from opsis import prop_qa

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)


def _files(tmp_path: Path) -> tuple[Path, Path, dict]:
    image = tmp_path / "keyframe.png"
    ref = tmp_path / "ref.png"
    image.write_bytes(PNG)
    ref.write_bytes(PNG)
    prop = {"id": "lantern", "name": "lantern", "detect_labels": ["lantern"]}
    return image, ref, prop


def test_present_and_similar_is_ok(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image, ref, prop = _files(tmp_path)
    monkeypatch.setattr(prop_qa, "detect_prop", lambda *_a, **_k: {"score": 0.8, "bbox": [0, 0, 1, 1]})
    monkeypatch.setattr(prop_qa, "embed_image", lambda _image: [1.0, 0.0])
    monkeypatch.setattr(prop_qa, "_import_runtime", lambda: (None, None, _FakeImage()))
    result = prop_qa.check_prop(image, prop, ref, state="resting")
    assert result["reason"] == "OK"
    assert result["status"] == "passed"
    assert result["prop_id"] == "lantern"
    assert result["state"] == "resting"
    assert result["bbox"] == [0.0, 0.0, 1.0, 1.0]


def test_not_detected_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image, ref, prop = _files(tmp_path)
    monkeypatch.setattr(prop_qa, "detect_prop", lambda *_a, **_k: None)
    result = prop_qa.check_prop(image, prop, ref)
    assert result["reason"] == "PROP_MISSING"
    assert result["status"] == "failed"


def test_low_similarity_is_off_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image, ref, prop = _files(tmp_path)
    monkeypatch.setattr(prop_qa, "detect_prop", lambda *_a, **_k: {"score": 0.9, "bbox": [0, 0, 1, 1]})
    vectors = iter([[1.0, 0.0], [0.0, 1.0]])
    monkeypatch.setattr(prop_qa, "embed_image", lambda _image: next(vectors))
    monkeypatch.setattr(prop_qa, "_import_runtime", lambda: (None, None, _FakeImage()))
    result = prop_qa.check_prop(image, prop, ref)
    assert result["reason"] == "PROP_OFF_MODEL"
    assert result["status"] == "failed"
    assert result["similarity"] == 0.0


def test_missing_dependency_is_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image, ref, prop = _files(tmp_path)

    def boom(*_a, **_k):
        raise prop_qa.PropQAUnavailable("missing torch")

    monkeypatch.setattr(prop_qa, "detect_prop", boom)
    result = prop_qa.check_prop(image, prop, ref)
    assert result["reason"] == "PROP_QA_UNAVAILABLE"
    assert result["status"] == "skipped"
    assert "torch" in result["detail"]


def test_import_does_not_load_torch_or_transformers() -> None:
    script = (
        "import sys\n"
        "import opsis.prop_qa\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'transformers' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": "src"},
    )
    assert proc.returncode == 0, proc.stderr


class _FakeImage:
    def open(self, _path):
        return self

    def convert(self, _mode):
        return self

    def crop(self, _box):
        return self
