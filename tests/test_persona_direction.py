"""Project-level persona direction, named presets, and mood-adjective lint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from opsis.continuity import lint_warnings
from opsis.persona_direction import assign_beats, load_preset, resolve_direction, shot_shows_face_or_body
from opsis.schema import SchemaError, validate_storyboard
from opsis.storyboard import prepare_board

BEATS = [
    "holds the lens for two beats, then a slow one-sided half-smile",
    "dips her chin and looks up at the lens through her lashes",
    "lifts one eyebrow slightly; the rest of her face stays calm",
]


def _shot(sid: str, prompt: str, **extra) -> dict:
    shot = {
        "id": sid,
        "start_s": 0.0,
        "end_s": 6.0,
        "duration_s": 6.0,
        "seed": 1,
        "mode": "i2v",
        "keyframe_prompt": prompt,
        "motion_prompt": "Slow push-in. She stays in frame.",
    }
    shot.update(extra)
    return shot


def _board(**extra) -> dict:
    board = {
        "schema": "opsis-storyboard/1",
        "fps": 24,
        "width": 160,
        "height": 96,
        "persona": "claudia",
        "persona_direction": {
            "baseline": "she stays still, shoulders relaxed, upright and easy, and does not fidget",
            "beats": BEATS,
            "closer": "she holds still, then a slow closed-mouth smile spreads",
        },
        "shots": [
            _shot("shot-001", "medium shot of the singer at a workbench, her face visible", scene_id="scene-a"),
            _shot("shot-002", "tight close-up of her face facing the camera", scene_id="scene-a"),
            _shot(
                "shot-003",
                "close-up of her hands on the bench, no face or head in frame",
                persona=None,
            ),
            _shot(
                "shot-004",
                "medium shot of the singer standing by the window, her face visible",
                beat="closer",
            ),
        ],
    }
    board.update(extra)
    return board


def test_older_storyboard_without_direction_still_validates():
    board = _board()
    del board["persona_direction"]
    validate_storyboard(board)


def test_preset_name_and_inline_direction_validate():
    validate_storyboard(_board())
    validate_storyboard(_board(persona_direction="claudia/composed-play"))
    bad = _board(persona_direction={"baseline": "", "beats": BEATS})
    with pytest.raises(SchemaError, match="baseline"):
        validate_storyboard(bad)
    bad = _board(persona_direction="composed play")
    with pytest.raises(SchemaError, match="persona_direction"):
        validate_storyboard(bad)


def test_bundled_composed_play_preset_loads_without_changing_identity():
    preset = load_preset("claudia/composed-play")
    assert preset["id"] == "composed-play"
    assert len(preset["beats"]) == 11
    assert "blinks naturally" in preset["closer"]
    assert "young" not in json.dumps(preset)
    root = Path(__file__).resolve().parents[1] / "src" / "opsis" / "data" / "personas" / "claudia"
    persona = json.loads((root / "persona.json").read_text(encoding="utf-8"))
    assert persona["identity_full"].startswith("a 28-year-old")
    canon = (root / "CANON.md").read_text(encoding="utf-8")
    assert "describe what she does" in canon
    assert "mood adjectives" in canon


def test_beats_do_not_repeat_inside_a_scene_and_closer_is_assignable():
    board = _board()
    direction = resolve_direction(board)
    assigned = assign_beats(board, direction)
    assert assigned["shot-001"] != assigned["shot-002"]
    assert assigned["shot-004"] == board["persona_direction"]["closer"]
    assert "shot-003" not in assigned


def test_hands_only_and_opted_out_shots_are_skipped():
    board = _board()
    assert shot_shows_face_or_body(board["shots"][0], board)
    assert not shot_shows_face_or_body(board["shots"][2], board)


def test_preset_reaches_keyframe_and_video_prompts(tmp_path: Path):
    board = _board(persona_direction="claudia/composed-play")
    board["shots"][3]["beat"] = "closer"
    prepared, _ = prepare_board(board, storyboard_dir=tmp_path)
    first = prepared["shots"][0]
    assert "shoulders relaxed" in first["composed_keyframe_prompt"]
    assert "blinks naturally" in first["composed_prompt"]
    assert first["_opsis"]["persona_direction_preset"] == "claudia/composed-play"
    hands = prepared["shots"][2]
    assert "persona_direction" not in (hands.get("_opsis") or {})
    closer = prepared["shots"][3]
    assert "looking up through her lashes" in closer["composed_prompt"]
    assert "looking up through her lashes" in closer["composed_keyframe_prompt"]
    assert closer["_opsis"]["persona_beat"].startswith("she holds the lens")


def test_lint_warns_on_mood_adjectives_and_ignores_actions():
    board = _board()
    board["shots"][0]["keyframe_prompt"] = "medium shot, a sultry knowing look, deadpan"
    warnings = lint_warnings(board)
    assert any("sultry" in item and "knowing" in item and "deadpan" in item for item in warnings)
    clean = _board()
    assert not any("mood adjective" in item for item in lint_warnings(clean))
    dry = _board()
    dry["shots"][0]["motion_prompt"] = "She gives a dry smile and looks away."
    assert any("dry" in item for item in lint_warnings(dry))
    direction = _board()
    direction["persona_direction"]["beats"] = ["a seductive glance"]
    assert any(item.startswith("persona_direction:") for item in lint_warnings(direction))
