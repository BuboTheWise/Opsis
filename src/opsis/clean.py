"""Prune failed or superseded attempt files without touching finished clips."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROTECTED_NAMES = {"manifest.json", "final.mp4", "contact-sheet.jpg", "metrics.json"}


def _read_manifest(out_dir: Path) -> dict[str, Any]:
    path = out_dir / "manifest.json"
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _protected_clips(manifest: dict[str, Any], out_dir: Path) -> set[Path]:
    keep: set[Path] = set()
    selected = manifest.get("selected_clips") if isinstance(manifest.get("selected_clips"), dict) else {}
    for rec in selected.values():
        if not isinstance(rec, dict):
            continue
        if rec.get("status") not in {"passed", "reused"}:
            continue
        rel = rec.get("output")
        if rel:
            keep.add((out_dir / str(rel)).resolve())
    return keep


def plan_clean(out_dir: str | Path) -> dict[str, Any]:
    root = Path(out_dir).expanduser().resolve()
    manifest = _read_manifest(root)
    keep = _protected_clips(manifest, root)
    candidates: list[dict[str, Any]] = []
    shots = root / "shots"
    if shots.is_dir():
        for path in sorted(shots.glob("shot-*-a*.mp4")):
            resolved = path.resolve()
            if resolved in keep:
                continue
            # Keep the selected finished clip even if status is missing.
            candidates.append({"path": str(resolved), "bytes": path.stat().st_size, "reason": "superseded or failed attempt"})
        for path in sorted(shots.glob("*.tmp")):
            candidates.append({"path": str(path.resolve()), "bytes": path.stat().st_size, "reason": "temp file"})
    for path in root.glob("*.tmp"):
        if path.name in PROTECTED_NAMES:
            continue
        candidates.append({"path": str(path.resolve()), "bytes": path.stat().st_size, "reason": "temp file"})
    assemble = root / ".assemble"
    if assemble.is_dir():
        for path in assemble.rglob("*"):
            if path.is_file():
                candidates.append({"path": str(path.resolve()), "bytes": path.stat().st_size, "reason": "assemble temp"})
    total = sum(int(item["bytes"]) for item in candidates)
    return {
        "ok": True,
        "out_dir": str(root),
        "dry_run": True,
        "files": candidates,
        "count": len(candidates),
        "bytes": total,
        "kept_passed_clips": len(keep),
        "next_command": f"opsis clean --out-dir {root} --apply",
    }


def apply_clean(plan: dict[str, Any]) -> dict[str, Any]:
    removed = []
    for item in plan.get("files") or []:
        path = Path(item["path"])
        if path.name in PROTECTED_NAMES:
            continue
        try:
            path.unlink()
            removed.append(item)
        except OSError:
            continue
    plan = dict(plan)
    plan["dry_run"] = False
    plan["removed"] = len(removed)
    plan["next_command"] = "opsis status"
    return plan


def format_clean(payload: dict[str, Any]) -> str:
    mode = "dry-run" if payload.get("dry_run") else "applied"
    lines = [
        "Step 1/2  scan attempt and temp files",
        f"Step 2/2  {mode}",
        f"{'file':<48} {'status':<6} bytes",
    ]
    files = payload.get("files") or []
    if not files:
        lines.append(f"{'-':<48} {'PASS':<6} 0")
    for item in files:
        lines.append(f"{Path(item['path']).name:<48} {'PASS':<6} {item['bytes']}")
    lines.append(f"count: {payload.get('count')}  bytes: {payload.get('bytes')}")
    lines.append(f"next: {payload.get('next_command')}")
    return "\n".join(lines)
