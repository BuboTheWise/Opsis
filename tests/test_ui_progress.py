"""Renderer progress parsing and health/anomaly summaries."""

from opsis.ui_progress import anomaly_alerts, format_inner_progress, health_counts, parse_renderer_progress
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
