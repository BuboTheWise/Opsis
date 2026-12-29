"""Storyboard craft statistics."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.cli import main
from opsis.craft_stats import classify_framing, classify_motion, craft_stats, hands_are_main_subject


def _shot(**kwargs):
    shot = {
        "id": "shot-001",
        "index": 0,
        "start_s": 0.0,
        "end_s": 7.2,
        "duration_s": 7.2,
        "seed": 11,
        "keyframe_prompt": "medium close-up of the lead",
        "motion_prompt": "Slow push-in.",
        "mode": "i2v",
        "lip_sync": False,
        "model": "wan2.2-ti2v-5b",
    }
    shot.update(kwargs)
    return shot


def _board(shots, **kwargs):
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": shots[-1]["end_s"],
        "fps": 24,
        "width": 832,
        "height": 480,
        "aspect": "16:9",
        "profile": "24gb-3090",
        "bpm": 120,
        "shots": shots,
    }
    board.update(kwargs)
    return board


def test_framing_prefers_medium_close_up_over_close_up() -> None:
    assert classify_framing(_shot(keyframe_prompt="medium close-up of the lead")) == "mcu"
    assert classify_framing(_shot(keyframe_prompt="extreme macro close-up of a lamp")) == "ecu"
    assert classify_framing(_shot(keyframe_prompt="wide establishing shot of a hall")) == "ws"
    assert classify_framing(_shot(
        keyframe_prompt="Medium shot focused on the lead",
        motion_prompt="Slow dolly-in from medium to medium close-up.",
    )) == "ms"
    assert classify_framing(_shot(framing="cu", keyframe_prompt="wide shot")) == "cu"


def test_motion_detects_single_move_and_mixed() -> None:
    assert classify_motion(_shot(motion_prompt="Slow push-in.")) == "push-in"
    assert classify_motion(_shot(motion_prompt="Slow pull-back through the doorway.")) == "pull-back"
    assert classify_motion(_shot(motion_prompt="Slow arc around the bench.")) == "orbit"
    assert classify_motion(_shot(motion_prompt="Static frame with subtle drift.")) == "static"
    assert classify_motion(_shot(motion_prompt="Tracking shot, then a push-in.")) == "mixed"


def test_hands_subject_detects_hands_only_insert() -> None:
    hands = _shot(
        persona=None,
        keyframe_prompt="Tight close-up of a woman's two hands cutting a cable, no face or head in frame",
        motion_prompt="Her left hand anchors the cable; her right hand drives the knife down.",
    )
    face = _shot(
        persona="lead",
        keyframe_prompt="medium close-up of the lead, one hand resting on the bench",
    )
    assert hands_are_main_subject(hands) is True
    assert hands_are_main_subject(face) is False


def test_craft_stats_reports_mix_hands_median_beats_and_anchor_returns() -> None:
    shots = [
        _shot(id="shot-001", start_s=0.0, end_s=6.0, duration_s=6.0, setting="lab",
              keyframe_prompt="close-up of the lead in the lab", motion_prompt="Slow push-in."),
        _shot(id="shot-002", index=1, start_s=6.0, end_s=13.0, duration_s=7.0, setting="street",
              keyframe_prompt="medium shot of the lead on the street", motion_prompt="Slow tracking shot."),
        _shot(id="shot-003", index=2, start_s=13.0, end_s=20.2, duration_s=7.2, setting="lab",
              keyframe_prompt="medium close-up of the lead in the lab", motion_prompt="Slow pull-back.",
              lip_sync=True, mode="s2v"),
        _shot(id="shot-004", index=3, start_s=20.2, end_s=27.4, duration_s=7.2, setting="lab",
              persona=None,
              keyframe_prompt="close-up of two hands on the bench, no face or head in frame",
              motion_prompt="Slow push-in."),
    ]
    board = _board(shots, duration_s=27.4, anchor_set="lab", beat_grid={"beats_s": [0.0, 6.0, 13.0, 20.0, 27.5]})
    report = craft_stats(board)
    assert report["median_shot_s"] == 7.1
    assert report["framing_mix"]["counts"]["cu"] == 2
    assert report["framing_mix"]["counts"]["mcu"] == 1
    assert report["framing_mix"]["counts"]["ms"] == 1
    assert report["hands_subject_shots"] == ["shot-004"]
    assert report["hands_subject_share"] == 0.25
    assert report["lip_sync_share"] == 0.25
    assert report["cuts_not_on_beat_grid_count"] == 1
    assert report["cuts_not_on_beat_grid"][0]["id"] == "shot-004"
    assert report["anchor_set"] == "lab"
    assert report["anchor_set_return_count"] == 1
    assert report["anchor_set_returns"][0]["id"] == "shot-003"


def test_beat_grid_halves_reconstruct_beats() -> None:
    shots = [
        _shot(id="shot-001", start_s=0.0, end_s=6.0, duration_s=6.0),
        _shot(id="shot-002", index=1, start_s=6.0, end_s=12.0, duration_s=6.0),
    ]
    # 120 bpm, period 0.5 s. Cut at 6.0 is on grid. Cut at 6.1 would miss.
    board = _board(
        shots,
        duration_s=12.0,
        beat_grid={"first_half": {"until_s": 12.0, "bpm": 120, "phase_s": 0.0}},
    )
    report = craft_stats(board)
    assert report["beat_grid_present"] is True
    assert report["cuts_not_on_beat_grid_count"] == 0


def test_cli_craft_stats_json(tmp_path: Path, capsys) -> None:
    shots = [
        _shot(id="shot-001", start_s=0.0, end_s=7.2, duration_s=7.2),
        _shot(id="shot-002", index=1, start_s=7.2, end_s=14.4, duration_s=7.2,
              motion_prompt="Slow pull-back."),
    ]
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(_board(shots, duration_s=14.4)), encoding="utf-8")
    code = main(["craft-stats", str(path), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["shot_count"] == 2
    assert payload["median_shot_s"] == 7.2
