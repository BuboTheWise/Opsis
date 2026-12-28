"""Renderer progress parsing and health/anomaly summaries."""

from opsis.ui_progress import (
    anomaly_alerts,
    format_clip_column,
    format_inner_progress,
    format_render_column,
    health_counts,
    parse_renderer_progress,
)
from opsis.ui_state import make_item, make_state


def test_parse_wangp_denoise_line() -> None:
    info = parse_renderer_progress("[5/12] Sliding Window 1/2 - Denoising | Phase 2/2 Low Noise")
    assert info is not None
    assert info["step"] == 5
    assert info["steps"] == 12
    assert info["window"] == 1
    assert info["windows"] == 2
    assert "Low Noise" in info["phase_name"]
    text = format_inner_progress(info)
    assert "window 1/2" in text
    assert "denoise 5/12" in text
    assert "Low Noise" in text


def test_health_and_consecutive_mismatch_alert() -> None:
    items = [
        make_item("shot-001", status="failed", error="RESOLUTION_MISMATCH (got 832x464, expected 832x480)"),
        make_item("shot-002", status="failed", error="RESOLUTION_MISMATCH (got 832x464, expected 832x480)"),
        make_item("shot-003", status="running", attempt=2),
        make_item("shot-004", status="queued"),
        make_item("shot-005", status="passed"),
        make_item("shot-006", status="reused"),
    ]
    state = make_state(
        {"name": "demo", "input": "shots.json", "out_dir": "renders", "hardware_profile": "auto"},
        [
            {"number": 1, "id": "storyboard", "label": "Plan", "status": "passed"},
            {"number": 2, "id": "keyframes", "label": "Keyframes + contact sheet", "status": "queued"},
            {"number": 3, "id": "produce", "label": "Video production + contact sheet", "status": "running"},
            {"number": 4, "id": "assemble", "label": "Assemble", "status": "queued"},
        ],
        items,
        "produce",
    )
    counts = health_counts(state)
    assert counts["failed"] == 2
    assert counts["retrying"] == 1
    assert counts["active"] == 1
    assert counts["pending"] == 1
    assert counts["passed"] == 1
    assert counts["skipped"] == 1
    alerts = anomaly_alerts(state)
    joined = " ".join(alerts)
    assert "RESOLUTION_MISMATCH" in joined
    assert "consecutive" in joined
    assert "attempt 2/3" in joined
    assert "systemic problem" in joined


def test_clip_and_render_column_formatting() -> None:
    queued = make_item("shot-001", duration_s=6.94, expected_duration_s=6.94, status="queued")
    assert format_clip_column(queued) == "6.94s / --"
    assert format_render_column(queued) == "--"

    matched = make_item(
        "shot-002",
        duration_s=6.94,
        expected_duration_s=6.94,
        measured_duration_s=6.94,
        render_s=674,
        status="passed",
    )
    assert format_clip_column(matched) == "6.94s / 6.94s"
    assert format_render_column(matched) == "11m 14s"

    mismatch = make_item(
        "shot-003",
        duration_s=6.94,
        expected_duration_s=6.94,
        measured_duration_s=4.80,
        status="failed",
        render_s=90,
    )
    assert format_clip_column(mismatch) == "6.94s / 4.80s !"

    running = make_item(
        "shot-004",
        duration_s=6.94,
        expected_duration_s=6.94,
        status="running",
        render_s=12,
        attempt=1,
    )
    running["render_started_elapsed_s"] = 10
    assert format_render_column(running, {"elapsed_s": 262}) == "4m 12s"

    reused = make_item("shot-005", duration_s=6.94, measured_duration_s=6.94, status="reused", render_s=400)
    assert format_clip_column(reused) == "6.94s / 6.94s"
    assert format_render_column(reused) == "reused"

    keyframe = make_item("shot-006", duration_s=6.94, stage="keyframes", status="queued")
    assert format_clip_column(keyframe) == "--"


def test_single_retry_banner_stays_calm() -> None:
    items = [
        make_item("shot-008", status="passed"),
        make_item(
            "shot-009",
            status="running",
            attempt=2,
            error="RESOLUTION_MISMATCH (got 832x464, expected 832x480)",
        ),
        make_item("shot-010", status="queued"),
    ]
    state = make_state(
        {"name": "demo", "input": "shots.json", "out_dir": "renders", "hardware_profile": "auto"},
        [
            {"number": 1, "id": "storyboard", "label": "Plan", "status": "passed"},
            {"number": 2, "id": "keyframes", "label": "Keyframes + contact sheet", "status": "queued"},
            {"number": 3, "id": "produce", "label": "Video production + contact sheet", "status": "running"},
            {"number": 4, "id": "assemble", "label": "Assemble", "status": "queued"},
        ],
        items,
        "produce",
    )
    alerts = anomaly_alerts(state)
    assert alerts == [
        "Retrying shot-009 (attempt 2/3) — RESOLUTION_MISMATCH (got 832x464, expected 832x480)"
    ]
    assert "systemic problem" not in " ".join(alerts)


def test_repeated_retry_banner_is_systemic() -> None:
    items = [
        make_item("shot-009", status="running", attempt=3, error="FROZEN_CLIP"),
    ]
    state = make_state(
        {"name": "demo", "input": "shots.json", "out_dir": "renders", "hardware_profile": "auto"},
        [
            {"number": 1, "id": "storyboard", "label": "Plan", "status": "passed"},
            {"number": 2, "id": "keyframes", "label": "Keyframes + contact sheet", "status": "queued"},
            {"number": 3, "id": "produce", "label": "Video production + contact sheet", "status": "running"},
            {"number": 4, "id": "assemble", "label": "Assemble", "status": "queued"},
        ],
        items,
        "produce",
    )
    joined = " ".join(anomaly_alerts(state))
    assert "attempt 3/3" in joined
    assert "FROZEN_CLIP" in joined
    assert "systemic problem" in joined
