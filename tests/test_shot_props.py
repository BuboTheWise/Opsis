"""Per-shot props declarations and lint checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from opsis.continuity import lint_storyboard
from opsis.schema import SchemaError, validate_storyboard

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)


def _board(props=None) -> dict:
    shot = {
        "id": "shot-001",
        "start_s": 0.0,
        "end_s": 5.0,
        "duration_s": 5.0,
        "seed": 1,
        "mode": "i2v",
        "keyframe_prompt": "a lantern on the table",
        "motion_prompt": "slow camera move",
    }
    if props is not None:
        shot["props"] = props
    return {
        "schema": "opsis-storyboard/1",
        "duration_s": 5.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "shots": [shot],
    }


def _write_project(tmp_path: Path, board: dict, *, bible: dict | None, ref: bool = True) -> Path:
    story = tmp_path / "story"
    story.mkdir(parents=True)
    (story / "keyframes").mkdir()
    (story / "keyframes" / "shot-001.png").write_bytes(PNG)
    if bible is not None:
        refs = story / "props" / "references"
        refs.mkdir(parents=True)
        if ref:
            (refs / "lantern.png").write_bytes(PNG)
        (story / "props" / "props.json").write_text(json.dumps(bible), encoding="utf-8")
        board = dict(board)
        board["props_bible"] = "props/props.json"
    (story / "shots.json").write_text(json.dumps(board), encoding="utf-8")
    return story


def _bible() -> dict:
    return {
        "schema": "opsis-props/2",
        "props": {
            "lantern": {
                "name": "lantern",
                "tier": "supporting",
                "canonical_refs": [{"path": "references/lantern.png", "angle": "side"}],
                "states": {"resting": {"prompt": "a lantern resting on the table", "ref_key": "side"}},
            }
        },
    }


def test_valid_declaration_passes_lint(tmp_path: Path) -> None:
    story = _write_project(tmp_path, _board([{"id": "lantern", "state": "resting"}]), bible=_bible())
    board = json.loads((story / "shots.json").read_text())
    validate_storyboard(board)
    assert lint_storyboard(board, storyboard_dir=story) == []


@pytest.mark.parametrize(
    "props",
    [
        "lantern",
        [{"state": "resting"}],
        [{"id": "lantern", "state": 3}],
        [{"id": "lantern", "role": "lead"}],
    ],
)
def test_bad_props_types_fail_schema(props) -> None:
    with pytest.raises(SchemaError):
        validate_storyboard(_board(props))


def test_lint_errors_for_unknown_missing_and_absent_bible(tmp_path: Path) -> None:
    story = _write_project(tmp_path, _board([{"id": "missing-prop"}]), bible=_bible())
    board = json.loads((story / "shots.json").read_text())
    assert "shot-001: unknown prop id missing-prop" in lint_storyboard(board, storyboard_dir=story)

    story2 = _write_project(tmp_path / "state", _board([{"id": "lantern", "state": "held"}]), bible=_bible())
    board2 = json.loads((story2 / "shots.json").read_text())
    assert "shot-001: prop lantern has no state held; known states: resting" in lint_storyboard(board2, storyboard_dir=story2)

    story3 = _write_project(tmp_path / "ref", _board([{"id": "lantern", "state": "resting"}]), bible=_bible(), ref=False)
    board3 = json.loads((story3 / "shots.json").read_text())
    assert "shot-001: prop lantern reference not found: references/lantern.png" in lint_storyboard(board3, storyboard_dir=story3)

    story4 = _write_project(tmp_path / "nobible", _board([{"id": "lantern"}]), bible=None)
    board4 = json.loads((story4 / "shots.json").read_text())
    assert "shot-001: props declared but no props bible found; add props.json or set props_bible" in lint_storyboard(
        board4, storyboard_dir=story4
    )


def test_relative_bible_reference_resolves_from_bible_dir(tmp_path: Path, monkeypatch) -> None:
    story = _write_project(tmp_path, _board([{"id": "lantern", "state": "resting"}]), bible=_bible())
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    board = json.loads((story / "shots.json").read_text())
    assert lint_storyboard(board, storyboard_dir=story) == []


def test_legacy_prop_images_still_validate() -> None:
    board = _board()
    board["shots"][0]["prop_images"] = ["props/tool.png"]
    validate_storyboard(board)
