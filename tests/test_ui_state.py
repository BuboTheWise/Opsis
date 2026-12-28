"""ui-state/1 and ui-event/1 primitives."""

from __future__ import annotations

from pathlib import Path

import pytest

from opsis.ui_state import (
    EventReader,
    EventWriter,
    apply_event,
    make_item,
    make_state,
    validate_state,
)


def _state() -> dict:
    return make_state(
        {"name": "demo", "input": "/tmp/shots.json", "out_dir": "/tmp/renders", "hardware_profile": "auto"},
        [
            {"number": 1, "id": "storyboard", "label": "Plan", "status": "passed"},
            {"number": 2, "id": "keyframes", "label": "Keyframes + contact sheet", "status": "queued"},
            {"number": 3, "id": "produce", "label": "Video production + contact sheet", "status": "queued"},
            {"number": 4, "id": "assemble", "label": "Assemble", "status": "queued"},
        ],
        [make_item("shot-001", duration_s=6.5, seed=1000)],
        "produce",
    )


def test_validate_rejects_bad_status() -> None:
    state = _state()
    state["items"][0]["status"] = "done"
    with pytest.raises(ValueError):
        validate_state(state)


def test_event_round_trip_partial_and_truncate(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    writer = EventWriter(path, "produce")
    writer.emit("run_started")
    writer.emit("item", item={"id": "shot-001", "status": "running", "stage": "produce", "attempt": 1, "seed": 1, "artifact": None, "error": None})
    reader = EventReader(path)
    first = reader.poll()
    assert [e["type"] for e in first] == ["run_started", "item"]
    with path.open("ab") as handle:
        handle.write(b'{"schema":"ui-event/1"')
    assert reader.poll() == []
    with path.open("ab") as handle:
        handle.write(b',"app":"opsis","run_id":"%s","seq":3,"type":"run_finished","step":"produce","elapsed_s":1,"eta_s":0,"item_ids":[],"item":null,"exit_code":0,"cancelled":false,"message":null}\n' % writer.run_id.encode())
    finished = reader.poll()
    assert finished and finished[0]["type"] == "run_finished"
    path.write_text("", encoding="utf-8")
    writer2 = EventWriter(path, "produce")
    writer2.emit("run_started")
    again = reader.poll()
    assert again and again[0]["type"] == "run_started"


def test_reader_skips_malformed_lines(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_bytes(b"not-json\n{\"schema\":\"ui-event/1\",\"app\":\"opsis\",\"type\":\"nope\"}\n")
    reader = EventReader(path)
    assert reader.poll() == []
    assert reader.warnings


def test_apply_start_item_finish_and_cancel() -> None:
    state = _state()
    apply_event(state, {
        "schema": "ui-event/1", "app": "opsis", "run_id": "abc", "seq": 1, "type": "run_started",
        "step": "produce", "elapsed_s": 0, "eta_s": None, "item_ids": ["shot-001"], "item": None,
        "exit_code": None, "cancelled": False, "message": None,
    })
    assert state["run"]["status"] == "running"
    assert state["items"][0]["status"] == "queued"
    apply_event(state, {
        "schema": "ui-event/1", "app": "opsis", "run_id": "abc", "seq": 2, "type": "item",
        "step": "produce", "elapsed_s": 1, "eta_s": None, "item_ids": [],
        "item": {"id": "shot-001", "status": "running", "stage": "produce", "attempt": 1, "seed": 1000, "artifact": None, "error": None},
        "exit_code": None, "cancelled": False, "message": None,
    })
    apply_event(state, {
        "schema": "ui-event/1", "app": "opsis", "run_id": "abc", "seq": 3, "type": "run_finished",
        "step": "produce", "elapsed_s": 2, "eta_s": None, "item_ids": [], "item": None,
        "exit_code": 130, "cancelled": True, "message": None,
    })
    assert state["run"]["status"] == "failed"
    assert state["run"]["cancelled"] is True
    assert state["items"][0]["status"] == "failed"
    assert state["items"][0]["error"] == "cancelled"
    assert state["run"]["completed"] == 1


def test_retry_keeps_previous_qa_error() -> None:
    state = _state()
    apply_event(state, {
        "schema": "ui-event/1", "app": "opsis", "run_id": "abc", "seq": 1, "type": "run_started",
        "step": "produce", "elapsed_s": 0, "eta_s": None, "item_ids": ["shot-001"], "item": None,
        "exit_code": None, "cancelled": False, "message": None,
    })
    apply_event(state, {
        "schema": "ui-event/1", "app": "opsis", "run_id": "abc", "seq": 2, "type": "item",
        "step": "produce", "elapsed_s": 1, "eta_s": None, "item_ids": [],
        "item": {"id": "shot-001", "status": "running", "stage": "produce", "attempt": 1, "seed": 1000, "artifact": None, "error": None},
        "exit_code": None, "cancelled": False, "message": None,
    })
    apply_event(state, {
        "schema": "ui-event/1", "app": "opsis", "run_id": "abc", "seq": 3, "type": "item",
        "step": "produce", "elapsed_s": 8, "eta_s": None, "item_ids": [],
        "item": {
            "id": "shot-001", "status": "failed", "stage": "produce", "attempt": 1, "seed": 1000,
            "artifact": None, "error": "RESOLUTION_MISMATCH (got 832x464, expected 832x480)",
        },
        "exit_code": None, "cancelled": False, "message": None,
    })
    apply_event(state, {
        "schema": "ui-event/1", "app": "opsis", "run_id": "abc", "seq": 4, "type": "item",
        "step": "produce", "elapsed_s": 9, "eta_s": None, "item_ids": [],
        "item": {"id": "shot-001", "status": "running", "stage": "produce", "attempt": 2, "seed": 1001, "artifact": None, "error": None},
        "exit_code": None, "cancelled": False, "message": None,
    })
    item = state["items"][0]
    assert item["status"] == "running"
    assert item["attempt"] == 2
    assert "RESOLUTION_MISMATCH" in (item["error"] or "")
    assert item["render_started_elapsed_s"] == 1
    apply_event(state, {
        "schema": "ui-event/1", "app": "opsis", "run_id": "abc", "seq": 5, "type": "item",
        "step": "produce", "elapsed_s": 20, "eta_s": None, "item_ids": [],
        "item": {
            "id": "shot-001", "status": "passed", "stage": "produce", "attempt": 2, "seed": 1001,
            "artifact": None, "error": None, "measured_duration_s": 6.94, "render_s": 19,
        },
        "exit_code": None, "cancelled": False, "message": None,
    })
    item = state["items"][0]
    assert item["status"] == "passed"
    assert item["error"] is None
    assert item["measured_duration_s"] == 6.94
    assert item["render_s"] == 19


def test_eta_uses_last_five_and_skips_reused(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    clock = {"t": 0.0}

    def now() -> float:
        return clock["t"]

    writer = EventWriter(path, "produce", clock=now)
    writer.emit("run_started", item_ids=["a", "b", "c", "d", "e", "f", "g"])
    assert writer.emit("item", item={"id": "a", "status": "running", "stage": "produce"})["eta_s"] is None
    clock["t"] = 10
    writer.emit("item", item={"id": "a", "status": "passed", "stage": "produce"})
    clock["t"] = 11
    writer.emit("item", item={"id": "b", "status": "reused", "stage": "produce"})
    for idx, item_id in enumerate(["c", "d", "e", "f"], start=1):
        clock["t"] = 11 + idx * 10
        writer.emit("item", item={"id": item_id, "status": "running", "stage": "produce"})
        clock["t"] += 10
        event = writer.emit("item", item={"id": item_id, "status": "failed", "stage": "produce"})
    # last five completed durations: a=10, c=10, d=10, e=10, f=10; remaining targeted not done: g
    assert event["eta_s"] == 10
