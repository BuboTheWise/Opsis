"""Status for running or detached Opsis jobs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from opsis.paths import fish_quote
from opsis.run_guard import PRODUCE_LOCK, TUI_JOB, _pid_alive, _read_json
from opsis.schema import load_json, validate_storyboard


def _last_log_line(out_dir: Path) -> str | None:
    for name in (".tui-job.log", "produce.log"):
        path = out_dir / name
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            if line.strip():
                return line.strip()[:240]
    return None


def job_status(
    storyboard: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    board_path = Path(storyboard).expanduser().resolve() if storyboard else (Path.cwd() / "shots.json")
    renders = Path(out_dir).expanduser().resolve() if out_dir else (
        board_path.parent / "renders" if board_path.exists() else Path.cwd() / "renders"
    )
    board: dict[str, Any] = {}
    if board_path.is_file():
        try:
            board = validate_storyboard(load_json(board_path))
        except Exception:  # noqa: BLE001
            board = {}
    manifest = _read_json(renders / "manifest.json")
    shots = list(board.get("shots") or [])
    selected = manifest.get("selected_clips") if isinstance(manifest.get("selected_clips"), dict) else {}
    passed = failed = pending = 0
    current = None
    for shot in shots:
        sid = str(shot.get("id"))
        rec = selected.get(sid) if isinstance(selected, dict) else None
        status = rec.get("status") if isinstance(rec, dict) else None
        if status == "passed":
            passed += 1
        elif status == "failed":
            failed += 1
            current = current or sid
        else:
            pending += 1
            current = current or sid
    pid = 0
    lock = _read_json(renders / PRODUCE_LOCK)
    if lock.get("pid"):
        pid = int(lock.get("pid") or 0)
    job = _read_json(renders / TUI_JOB)
    if not pid and job.get("pid"):
        pid = int(job.get("pid") or 0)
    alive = _pid_alive(pid) if pid else False
    total = len(shots) or (passed + failed + pending)
    done = passed + failed
    eta_s = None
    walls: list[float] = []
    remaining_units = 0
    scenes = manifest.get("scenes") if isinstance(manifest.get("scenes"), dict) else {}
    quality = str(manifest.get("quality") or "draft")
    backend_name = str(manifest.get("backend") or "wangp-cli")
    try:
        from opsis.scenes import group_scenes, plan_scene_segments

        units_total = 0
        units_done = 0
        for scene in group_scenes(board) if board.get("shots") else []:
            plan = plan_scene_segments(scene, quality=quality, backend=backend_name, board=board)
            units_total += max(1, len(plan))
            rec = scenes.get(scene["id"]) if isinstance(scenes, dict) else None
            if scene["chained"] and isinstance(rec, dict):
                units_done += sum(
                    1 for seg in (rec.get("segments") or [])
                    if isinstance(seg, dict) and seg.get("status") == "passed"
                )
            else:
                sid = scene["id"]
                rec_clip = selected.get(sid) if isinstance(selected, dict) else None
                if isinstance(rec_clip, dict) and rec_clip.get("status") == "passed":
                    units_done += 1
        remaining_units = max(0, units_total - units_done)
    except Exception:  # noqa: BLE001
        remaining_units = pending
    for attempt in manifest.get("attempts") or []:
        if isinstance(attempt, dict) and isinstance(attempt.get("wall_s"), (int, float)):
            if attempt.get("segment") != "joined":
                walls.append(float(attempt["wall_s"]))
    if not walls:
        metrics = _read_json(renders / "metrics.json")
        for row in metrics.get("shots") or []:
            if isinstance(row, dict) and isinstance(row.get("wall_s"), (int, float)):
                walls.append(float(row["wall_s"]))
    if walls and remaining_units:
        eta_s = round((sum(walls) / len(walls)) * remaining_units, 1)
    storyboard_s = str(board_path) if board_path else None
    out_s = str(renders)
    reattach = f"opsis tui {fish_quote(storyboard_s or 'shots.json')} --out-dir {fish_quote(out_s)}"
    stop = f"kill {pid}" if pid and alive else None
    payload = {
        "ok": True,
        "storyboard": storyboard_s,
        "out_dir": out_s,
        "status": manifest.get("status") or ("running" if alive else "idle"),
        "current_shot": current,
        "current_segment": None,
        "progress": {"done": done, "total": total, "passed": passed, "failed": failed, "pending": pending},
        "eta_s": eta_s,
        "worker_pid": pid or None,
        "worker_alive": alive,
        "last_log_line": _last_log_line(renders),
        "reattach_command": reattach,
        "stop_command": stop,
        "next_command": reattach if alive else "opsis produce shots.json --resume --quality draft",
    }
    scenes = manifest.get("scenes")
    if isinstance(scenes, dict):
        for scene_id, scene in scenes.items():
            if isinstance(scene, dict) and scene.get("status") == "running":
                payload["current_segment"] = scene.get("current_segment") or scene_id
                break
    return payload


def format_status(payload: dict[str, Any]) -> str:
    prog = payload.get("progress") or {}
    alive = "PASS" if payload.get("worker_alive") else "SKIP"
    lines = [
        "Step 1/3  read job files",
        "Step 2/3  summarize progress",
        f"{'field':<18} {'status':<6} value",
        f"{'worker':<18} {alive:<6} pid={payload.get('worker_pid')} alive={payload.get('worker_alive')}",
        f"{'current_shot':<18} {'PASS':<6} {payload.get('current_shot') or '-'}",
        f"{'passed':<18} {'PASS':<6} {prog.get('passed')}",
        f"{'failed':<18} {'FAIL' if prog.get('failed') else 'PASS':<6} {prog.get('failed')}",
        f"{'pending':<18} {'SKIP':<6} {prog.get('pending')}",
        f"{'eta_s':<18} {'PASS':<6} {payload.get('eta_s')}",
        f"{'last_log':<18} {'PASS':<6} {payload.get('last_log_line') or '-'}",
        "Step 3/3  next command to run",
        f"next: {payload.get('next_command')}",
        f"reattach: {payload.get('reattach_command')}",
    ]
    if payload.get("stop_command"):
        lines.append(f"stop: {payload.get('stop_command')}")
    return "\n".join(lines)
