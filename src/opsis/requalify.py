"""Re-run QA on failed shots already on disk, without rendering."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from opsis.contact_sheet import auto_contact_sheet, read_manifest
from opsis.provenance import redact_text, sha256_file, utc_now, write_manifest
from opsis.qa import collect_qa_stats, evaluate_shot, resolved_qa_bars
from opsis.qa_loop import ShotSelectionError, resolve_shot_id
from opsis.run_guard import live_render_worker
from opsis.schema import load_json, validate_storyboard


class RequalifyError(ValueError):
    """Raised when requalify cannot run."""


def _latest_failed_attempt(manifest: dict[str, Any], sid: str) -> dict[str, Any] | None:
    latest = None
    for attempt in manifest.get("attempts") or []:
        if not isinstance(attempt, dict) or str(attempt.get("shot_id")) != sid:
            continue
        if latest is None or int(attempt.get("attempt") or 0) >= int(latest.get("attempt") or 0):
            latest = attempt
    return latest


def _shot_failed(manifest: dict[str, Any], sid: str) -> bool:
    failed = {str(x) for x in manifest.get("failed_shots") or []}
    if sid in failed:
        return True
    selected = (manifest.get("selected_clips") or {}).get(sid)
    if isinstance(selected, dict) and selected.get("status") == "failed":
        return True
    latest = _latest_failed_attempt(manifest, sid)
    return bool(latest and latest.get("status") == "failed")


def requalify_shots(
    storyboard_path: str | Path,
    out_dir: str | Path,
    *,
    shot_ids: list[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    board_path = Path(storyboard_path)
    out = Path(out_dir)
    board = validate_storyboard(load_json(board_path))
    manifest_path = out / "manifest.json"
    if not manifest_path.is_file():
        raise RequalifyError(f"no manifest.json in {out.name}")
    alive = live_render_worker(out)
    if alive:
        raise RequalifyError(
            f"refusing to requalify while {alive}. Wait until the render finishes, then retry."
        )
    manifest = read_manifest(manifest_path)
    if not manifest:
        raise RequalifyError(f"could not read {manifest_path.name}")

    shots = list(board["shots"])
    wanted: list[str] | None = None
    if shot_ids:
        wanted = []
        unknown: list[str] = []
        for token in shot_ids:
            match = resolve_shot_id(str(token), shots)
            if match is None:
                unknown.append(str(token))
            elif match not in wanted:
                wanted.append(match)
        if unknown:
            known = ", ".join(str(shot["id"]) for shot in shots)
            raise ShotSelectionError("unknown shot id: " + ", ".join(unknown) + ". Known shot ids: " + known)

    results: list[dict[str, Any]] = []
    changed: list[str] = []
    bars = resolved_qa_bars()
    updated = copy.deepcopy(manifest)

    for shot in shots:
        sid = str(shot["id"])
        if wanted is not None and sid not in wanted:
            continue
        selected = (manifest.get("selected_clips") or {}).get(sid)
        if isinstance(selected, dict) and selected.get("status") == "passed":
            results.append({
                "id": sid,
                "skipped": True,
                "reason": "already passed",
                "ok": True,
            })
            continue
        if not _shot_failed(manifest, sid):
            results.append({
                "id": sid,
                "skipped": True,
                "reason": "not a failed shot",
                "ok": True,
            })
            continue
        from opsis.cli import _qa_stats_clip, _qa_stats_expectations

        clip = _qa_stats_clip(sid, out, manifest)
        if clip is None:
            results.append({
                "id": sid,
                "ok": False,
                "skipped": False,
                "reason": "missing clip",
                "failure_codes": ["INVALID_VIDEO"],
            })
            continue
        report = evaluate_shot(clip, shot=shot, **_qa_stats_expectations(shot, board, manifest))
        stats = collect_qa_stats(report, shot)
        ok = bool(report.get("ok"))
        entry = {
            "id": sid,
            "ok": ok,
            "skipped": False,
            "clip": clip.name,
            "failure_codes": list(report.get("failure_codes") or []),
            "warning_codes": list(report.get("warning_codes") or []),
            "qa_stats": stats,
            "requalified": ok,
        }
        results.append(entry)
        if not ok:
            continue
        changed.append(sid)
        latest = _latest_failed_attempt(updated, sid)
        if latest is not None:
            latest["status"] = "passed"
            latest["failure_codes"] = []
            latest["failure_details"] = []
            latest["warnings"] = list(report.get("warning_codes") or [])
            latest["qa_stats"] = stats
            latest["qa_probe"] = dict(report.get("probe") or {})
            latest["hints"] = []
            latest["requalified"] = True
        selected_clips = updated.setdefault("selected_clips", {})
        selected_clips[sid] = {
            "output": latest.get("output") if latest and latest.get("output") else f"shots/{clip.name}",
            "status": "passed",
            "sha256": sha256_file(clip) if clip.is_file() else None,
        }

    failed_shots = [
        str(shot["id"]) for shot in shots
        if str(shot["id"]) in {str(x) for x in updated.get("failed_shots") or []}
        and str(shot["id"]) not in set(changed)
    ]
    # Keep failed shots that were not in this requalify selection.
    for sid in updated.get("failed_shots") or []:
        if str(sid) not in failed_shots and str(sid) not in set(changed):
            failed_shots.append(str(sid))
    # Drop shots that now pass.
    failed_shots = [sid for sid in failed_shots if sid not in set(changed)]
    # Recompute from selected_clips so a previously failed shot that now passes is cleared.
    recomputed: list[str] = []
    for shot in shots:
        sid = str(shot["id"])
        rec = (updated.get("selected_clips") or {}).get(sid) or {}
        if rec.get("status") != "passed":
            if sid in {str(x) for x in manifest.get("failed_shots") or []} or rec.get("status") == "failed":
                recomputed.append(sid)
    updated["failed_shots"] = recomputed
    if not recomputed:
        updated["status"] = "passed"
        updated["next_actions"] = [
            "All previously failed shots now pass QA. Run opsis assemble to build the cut."
        ]
    elif updated.get("status") == "passed":
        updated["status"] = "failed"

    note = {
        "utc": utc_now(),
        "dry_run": bool(dry_run),
        "thresholds": bars,
        "shots": list(changed),
        "note": "Requalified existing attempt clips with the current QA thresholds. No clips were re-rendered.",
    }
    history = list(updated.get("requalify") or [])
    if not isinstance(updated.get("requalify"), list):
        history = [updated["requalify"]] if updated.get("requalify") else []
    history.append(note)
    updated["requalify"] = history
    updated["qa_thresholds"] = bars

    payload = {
        "ok": not recomputed,
        "dry_run": bool(dry_run),
        "changed": changed,
        "failed_shots": recomputed,
        "thresholds": bars,
        "shots": results,
        "manifest": str(manifest_path.name),
    }
    if dry_run:
        payload["text"] = (
            f"dry-run: would requalify {len(changed)} shot(s)"
            + (": " + ", ".join(changed) if changed else "")
        )
        return payload

    if changed:
        try:
            auto_contact_sheet(updated, out, out, board=board)
        except Exception:  # noqa: BLE001
            pass
    write_manifest(json.loads(redact_text(json.dumps(updated))), manifest_path)
    payload["text"] = (
        f"requalified {len(changed)} shot(s)"
        + (": " + ", ".join(changed) if changed else "")
        + (f"; still failed: {', '.join(recomputed)}" if recomputed else "")
    )
    return payload
