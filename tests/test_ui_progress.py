"""Renderer progress parsing and health/anomaly summaries."""

from opsis.ui_progress import (
    anomaly_alerts,
    format_clip_cell,
    format_inner_progress,
    format_render_cell,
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


def test_clip_and_render_formatting() -> None:
    assert format_clip_cell(6.94, None) == "6.94s / --"
    assert format_clip_cell(6.94, 6.94) == "6.94s / 6.94s"
    assert format_clip_cell(6.94, 4.80) == "6.94s / 4.80s !"
    assert format_clip_cell(None, None) == "-- / --"

    queued = make_item("shot-001", status="queued", duration_s=6.94)
    assert format_render_cell(queued) == "--"

    reused = make_item("shot-002", status="reused", duration_s=6.94, render_s=120)
    assert format_render_cell(reused) == "reused"

    running = make_item("shot-003", status="running", render_started_elapsed_s=10)
    assert format_render_cell(running, {"elapsed_s": 262}) == "4m 12s"

    finished = make_item("shot-004", status="passed", render_s=674)
    assert format_render_cell(finished) == "11m 14s"


def _alert_state(items: list[dict]) -> dict:
    return make_state(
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


def test_single_retry_banner_is_calm() -> None:
    state = _alert_state([
        make_item("shot-008", status="passed"),
        make_item(
            "shot-009",
            status="running",
            attempt=2,
            error="RESOLUTION_MISMATCH (got 832x464, expected 832x480)",
        ),
        make_item("shot-010", status="queued"),
    ])
    alerts = anomaly_alerts(state)
    joined = " ".join(alerts)
    assert "Retrying shot-009 (attempt 2/3)" in joined
    assert "RESOLUTION_MISMATCH" in joined
    assert "systemic problem" not in joined


def test_repeated_retry_banner_is_systemic() -> None:
    state = _alert_state([
        make_item("shot-009", status="running", attempt=3, error="FROZEN_CLIP"),
    ])
    joined = " ".join(anomaly_alerts(state))
    assert "attempt 3/3" in joined
    assert "systemic problem" in joined
