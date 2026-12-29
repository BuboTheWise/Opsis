"""Prop review contact sheet."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from opsis.contact_sheet import make_prop_review
from opsis.keyframes import generate_keyframes

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def _fixture(tmp_path: Path) -> tuple[Path, dict, dict]:
    out = tmp_path / "keyframes"
    out.mkdir()
    refs = tmp_path / "props" / "references"
    refs.mkdir(parents=True)
    (refs / "lantern.png").write_bytes(PNG)
    (tmp_path / "props" / "props.json").write_text(json.dumps({
        "schema": "opsis-props/2",
        "props": {
            "lantern": {
                "name": "lantern",
                "tier": "hero",
                "canonical_refs": ["references/lantern.png"],
            }
        },
    }), encoding="utf-8")
    for sid in ("shot-001", "shot-002", "shot-003"):
        (out / f"{sid}.png").write_bytes(PNG)
    board = {
        "props_bible": "props/props.json",
        "shots": [
            {"id": "shot-001", "props": [{"id": "lantern"}]},
            {"id": "shot-002", "props": [{"id": "lantern"}]},
            {"id": "shot-003", "props": [{"id": "lantern"}]},
        ],
    }
    manifest = {
        "keyframes": {
            "shot-001": {"prop_qa": {"results": [{"prop_id": "lantern", "status": "passed", "reason": "OK", "bbox": [0, 0, 1, 1]}]}},
            "shot-002": {"prop_qa": {"results": [{"prop_id": "lantern", "status": "failed", "reason": "PROP_MISSING", "bbox": None}]}},
            "shot-003": {"prop_qa": {"results": [{"prop_id": "lantern", "status": "passed", "reason": "OK", "warnings": ["PROP_SCALE_DRIFT"], "bbox": [0, 0, 1, 1]}]}},
        }
    }
    return out, board, manifest


def test_prop_review_rows_and_manifest(tmp_path: Path) -> None:
    out, board, manifest = _fixture(tmp_path)
    one = dict(board)
    one["shots"] = board["shots"][:1]
    path = make_prop_review(out, one, manifest)
    assert path is not None and path.name == "prop-review.png"
    _width, height_one = _png_size(path)
    path = make_prop_review(out, board, manifest)
    assert path is not None
    _width, height_three = _png_size(path)
    assert height_three > height_one


def test_no_prop_shots_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "keyframes"
    out.mkdir()
    assert make_prop_review(out, {"shots": [{"id": "shot-001"}]}, {"keyframes": {}}) is None
    assert not (out / "prop-review.png").exists()


def test_generate_records_review_and_survives_drawing_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    story = tmp_path / "story"
    refs = story / "props" / "references"
    refs.mkdir(parents=True)
    (refs / "lantern.png").write_bytes(PNG)
    (story / "props" / "props.json").write_text(json.dumps({
        "schema": "opsis-props/2",
        "props": {"lantern": {"name": "lantern", "tier": "supporting", "canonical_refs": ["references/lantern.png"]}},
    }), encoding="utf-8")
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 5.0,
        "fps": 24,
        "width": 64,
        "height": 64,
        "props_bible": "props/props.json",
        "shots": [{
            "id": "shot-001",
            "start_s": 0.0,
            "end_s": 5.0,
            "duration_s": 5.0,
            "seed": 1,
            "mode": "i2v",
            "keyframe_prompt": "a lantern on the table",
            "motion_prompt": "slow camera move",
            "props": [{"id": "lantern", "role": "supporting"}],
        }],
    }
    (story / "shots.json").write_text(json.dumps(board), encoding="utf-8")
    out = tmp_path / "keyframes"
    manifest, code = generate_keyframes(story / "shots.json", out, backend_name="mock", unload_ollama=False, prop_qa=False)
    assert code == 0
    assert (out / "prop-review.png").is_file()
    assert manifest["outputs"]["prop_review"] == "prop-review.png"

    def boom(*_a, **_k):
        raise RuntimeError("draw failed")

    monkeypatch.setattr("opsis.contact_sheet.make_prop_review", boom)
    manifest, code = generate_keyframes(
        story / "shots.json", out, backend_name="mock", unload_ollama=False, prop_qa=False, overwrite=True
    )
    assert code == 0
    assert "draw failed" in str(manifest.get("prop_review_warning"))
