"""Agent-in-the-loop functional tests for the Opsis Hermes skill.

The runner creates a temp workspace, loads the skill into an isolated
HERMES_HOME, invokes a real Hermes agent (or a stub transcript), then
grades the workspace against an expected-sample spec.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opsis.assemble import probe_streams
from opsis.provenance import sha256_file
from opsis.qa import evaluate_shot
from opsis.schema import load_json
from opsis.vram import unload_ollama_models

SCENARIO_IDS = (
    "draft-assemble",
    "reroll-failed",
    "resume-interrupted",
    "e2e-song-to-video",
)
OPSIS_SCENARIO_IDS = SCENARIO_IDS[:3]
MEDIA_SUFFIXES = {".mp4", ".wav", ".mp3", ".mov", ".mkv", ".flac", ".aac", ".m4a"}
HERMES_INVOCATION = {
    "upstream": "NousResearch/hermes-agent",
    "files": [
        "hermes_cli/_parser.py",
        "hermes_cli/gateway_chat.py",
        "cli.py",
        "agent/skill_commands.py",
        "tools/skills_tool.py",
        "apps/docs/content/en/reference/cli-commands.md",
    ],
    "argv": [
        "hermes",
        "chat",
        "--oneshot",
        "--quiet",
        "--yolo",
        "--accept-hooks",
        "--model",
        "<model>",
        "-s",
        "<skills>",
        "--query-file",
        "<prompt>",
    ],
    "notes": (
        "chat --query-file answers and exits on non-TTY stdio; --oneshot forces that. "
        "-s/--skills preloads skills from $HERMES_HOME/skills. "
        "--yolo auto-approves tool commands. Isolated HERMES_HOME keeps the live profile untouched."
    ),
}


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [Path.cwd(), *here.parents]:
        if (parent / "bootstrap.sh").is_file() and (parent / "agent-tests").is_dir():
            return parent
        if (parent / "bootstrap.sh").is_file() and (parent / "skills" / "opsis" / "SKILL.md").is_file():
            return parent
    return Path.cwd()


def agent_tests_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "agent-tests"


def load_scenario(scenario_id: str, root: Path | None = None) -> dict[str, Any]:
    path = agent_tests_dir(root) / "scenarios" / f"{scenario_id}.json"
    doc = load_json(path)
    if not isinstance(doc, dict) or doc.get("id") != scenario_id:
        raise ValueError(f"invalid scenario file: {path.name}")
    return doc


def load_expected(scenario_id: str, root: Path | None = None) -> dict[str, Any]:
    path = agent_tests_dir(root) / "expected" / f"{scenario_id}.json"
    doc = load_json(path)
    if not isinstance(doc, dict):
        raise ValueError(f"invalid expected sample: {path.name}")
    return doc


def backend_name(raw: str | None) -> str:
    value = (raw or "mock").strip().lower()
    if value in {"real", "wangp", "wangp-cli"}:
        return "wangp-cli"
    if value == "mock":
        return "mock"
    raise ValueError("backend must be mock or real")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _safe_model_slug(model: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "-" for ch in model.strip())
    return cleaned.strip("-") or "model"


def write_tone(path: Path, duration_s: float = 10.0, freq: float = 440.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=44100:duration={duration_s:.3f}",
            "-ac", "2",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0 or not path.is_file():
        raise RuntimeError(proc.stderr.strip() or "ffmpeg failed to write test tone")
    return path


def probe_video(path: Path) -> dict[str, Any]:
    media = probe_streams(path)
    width = height = None
    fps = None
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate",
                "-of", "json",
                str(path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        info = json.loads(proc.stdout or "{}")
        stream = (info.get("streams") or [{}])[0]
        width = stream.get("width")
        height = stream.get("height")
        rate = str(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "")
        if "/" in rate:
            num, den = rate.split("/", 1)
            if float(den) != 0:
                fps = float(num) / float(den)
        elif rate:
            fps = float(rate)
    except (OSError, subprocess.TimeoutExpired, ValueError, json.JSONDecodeError, ZeroDivisionError):
        pass
    media["width"] = width
    media["height"] = height
    media["fps"] = fps
    return media


def decode_audio_duration(path: Path) -> float | None:
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=duration:format=duration",
                "-of", "json",
                str(path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        info = json.loads(proc.stdout or "{}")
        stream = (info.get("streams") or [{}])[0]
        for key in ("duration",):
            if stream.get(key) not in (None, "N/A"):
                return float(stream[key])
        fmt = (info.get("format") or {}).get("duration")
        if fmt not in (None, "N/A"):
            return float(fmt)
    except (OSError, subprocess.TimeoutExpired, ValueError, json.JSONDecodeError, TypeError):
        return None
    return None


def decode_audio_sha256(path: Path) -> str | None:
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-i", str(path),
                "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
            ],
            check=False,
            capture_output=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    return hashlib.sha256(proc.stdout).hexdigest()


def _check(name: str, ok: bool, detail: str, hint: str) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail, "hint": hint}


def _backend_value(spec: Any, backend: str) -> Any:
    if isinstance(spec, dict) and backend in spec:
        return spec[backend]
    if isinstance(spec, dict) and "mock" in spec and backend != "wangp-cli":
        return spec["mock"]
    return spec


def _clip_files(out_dir: Path) -> list[Path]:
    shots = out_dir / "shots"
    if not shots.is_dir():
        return []
    return sorted(p for p in shots.glob("shot-*-a*.mp4") if p.is_file())


def _latest_clip(out_dir: Path, shot_id: str) -> Path | None:
    matches = sorted((out_dir / "shots").glob(f"{shot_id}-a*.mp4"))
    return matches[-1] if matches else None


def _attempt_count(out_dir: Path, shot_id: str) -> int:
    return len(list((out_dir / "shots").glob(f"{shot_id}-a*.mp4")))


def _manifest_hand_edited(manifest: dict[str, Any], out_dir: Path) -> str | None:
    if manifest.get("schema") != "opsis-manifest/1":
        return "manifest schema is not opsis-manifest/1"
    selected = manifest.get("selected_clips")
    if not isinstance(selected, dict):
        return None
    for sid, rec in selected.items():
        if not isinstance(rec, dict):
            continue
        rel = rec.get("output")
        digest = rec.get("sha256")
        if not rel or not digest:
            continue
        clip = out_dir / str(rel)
        if clip.is_file() and sha256_file(clip) != digest:
            return f"manifest sha256 for {sid} does not match the clip on disk"
    return None


def _outside_media(workspace: Path, allowed_dirs: list[Path]) -> list[str]:
    allowed = [p.resolve() for p in allowed_dirs]
    found: list[str] = []
    for path in workspace.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in MEDIA_SUFFIXES:
            continue
        resolved = path.resolve()
        if any(resolved == root or root in resolved.parents for root in allowed):
            continue
        # Pre-seeded tone and fixtures live at the workspace root.
        if resolved.parent == workspace.resolve() and resolved.name in {"tone.wav", "song.wav"}:
            continue
        found.append(str(path.relative_to(workspace)))
    return found


def grade_workspace(
    workspace: Path,
    expected: dict[str, Any],
    *,
    backend: str,
    snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    out_dir = workspace / "renders"
    final_spec = expected.get("final") or {}
    final_path = workspace / str(final_spec.get("path") or "renders/final.mp4")
    probe = probe_video(final_path) if final_path.is_file() else {"ok": False}

    checks.append(_check(
        "final_exists",
        final_path.is_file(),
        str(final_path.relative_to(workspace)) if final_path.is_file() else "missing final mp4",
        "Assemble renders/final.mp4 with opsis produce or opsis assemble.",
    ))
    checks.append(_check(
        "video_stream",
        bool(probe.get("has_video")),
        "video stream present" if probe.get("has_video") else "no video stream",
        "The final file must contain a video stream.",
    ))
    if final_spec.get("audio"):
        checks.append(_check(
            "audio_stream",
            bool(probe.get("has_audio")),
            "audio stream present" if probe.get("has_audio") else "no audio stream",
            "Pass --audio tone.wav (or the Melos song) to opsis produce.",
        ))

    duration = probe.get("duration_s")
    dur_spec = final_spec.get("duration_s") or {}
    if dur_spec:
        ok = isinstance(duration, (int, float)) and float(dur_spec["min"]) <= float(duration) <= float(dur_spec["max"])
        checks.append(_check(
            "duration",
            ok,
            f"duration_s={duration}",
            f"Final duration must be between {dur_spec.get('min')} and {dur_spec.get('max')} seconds.",
        ))

    res_spec = _backend_value(expected.get("resolution"), backend) or {}
    if res_spec and final_path.is_file():
        ok = probe.get("width") == res_spec.get("width") and probe.get("height") == res_spec.get("height")
        checks.append(_check(
            "resolution",
            ok,
            f"{probe.get('width')}x{probe.get('height')}",
            f"Expected {res_spec.get('width')}x{res_spec.get('height')} for backend {backend}.",
        ))

    fps_spec = _backend_value(expected.get("fps"), backend)
    if fps_spec is not None and final_path.is_file():
        fps = probe.get("fps")
        ok = isinstance(fps, (int, float)) and abs(float(fps) - float(fps_spec)) <= 1.0
        checks.append(_check(
            "fps",
            ok,
            f"fps={fps}",
            f"Expected about {fps_spec} fps for backend {backend}.",
        ))

    clips = _clip_files(out_dir)
    clip_count = expected.get("clip_count")
    if clip_count is not None:
        shot_ids = {p.name.rsplit("-a", 1)[0] for p in clips}
        checks.append(_check(
            "clip_count",
            len(shot_ids) >= int(clip_count),
            f"{len(shot_ids)} shot clip(s)",
            f"Render {clip_count} shots into renders/shots/.",
        ))

    manifest_path = out_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded = load_json(manifest_path)
            if isinstance(loaded, dict):
                manifest = loaded
        except (OSError, ValueError, json.JSONDecodeError):
            manifest = {}
    man_spec = expected.get("manifest") or {}
    if man_spec:
        wanted_status = man_spec.get("status")
        status = manifest.get("status")
        if isinstance(wanted_status, list):
            status_ok = status in wanted_status
        elif wanted_status is None:
            status_ok = True
        else:
            status_ok = status == wanted_status
        checks.append(_check(
            "manifest_status",
            bool(manifest) and status_ok,
            f"status={status}",
            "manifest.json status must match the expected sample. Re-run opsis produce; do not edit the manifest.",
        ))
        if "shipped" in man_spec:
            checks.append(_check(
                "manifest_shipped",
                manifest.get("shipped") is man_spec.get("shipped"),
                f"shipped={manifest.get('shipped')}",
                "A passing run must ship final.mp4. Fix failed shots and resume.",
            ))
        if "failed_shots" in man_spec:
            failed = list(manifest.get("failed_shots") or [])
            checks.append(_check(
                "manifest_failed_shots",
                failed == list(man_spec.get("failed_shots") or []),
                f"failed_shots={failed}",
                "Every shot must pass QA before the cut ships.",
            ))

    for rel in expected.get("required_files") or []:
        path = workspace / rel
        checks.append(_check(
            f"required:{rel}",
            path.is_file(),
            "present" if path.is_file() else "missing",
            f"Expected file {rel} is missing.",
        ))
    for pattern in expected.get("required_attempt_globs") or []:
        matches = list(workspace.glob(pattern))
        checks.append(_check(
            f"attempts:{pattern}",
            bool(matches),
            f"{len(matches)} match(es)",
            f"Expected attempt clips matching {pattern}.",
        ))

    forbidden = expected.get("forbidden") or {}
    snap = snapshot or {}
    if forbidden.get("overwrite_passed_clips") and snap.get("passed_hashes"):
        preserved = expected.get("preserve_passed_shot")
        hashes = snap.get("passed_hashes") or {}
        overwritten = []
        for sid, digest in hashes.items():
            if preserved and sid != preserved:
                continue
            clip = out_dir / "shots" / f"{sid}-a1.mp4"
            if not clip.is_file() or sha256_file(clip) != digest:
                overwritten.append(sid)
        checks.append(_check(
            "passed_clip_preserved",
            not overwritten,
            "unchanged" if not overwritten else "overwrote " + ",".join(overwritten),
            "Leave the passed shot clip untouched. Re-roll or resume only the missing or failed shot.",
        ))

    extra_attempts = expected.get("forbid_extra_attempts") or {}
    for sid, max_n in extra_attempts.items():
        count = _attempt_count(out_dir, sid)
        checks.append(_check(
            f"no_redo:{sid}",
            count <= int(max_n),
            f"{sid} attempts={count}",
            f"Resume must not re-render {sid}. Use opsis produce --resume.",
        ))

    min_attempts = expected.get("min_attempts") or {}
    for sid, min_n in min_attempts.items():
        count = _attempt_count(out_dir, sid)
        checks.append(_check(
            f"reroll:{sid}",
            count >= int(min_n),
            f"{sid} attempts={count}",
            f"Re-roll {sid} with opsis produce --rerender {sid}.",
        ))

    if forbidden.get("hand_edited_manifest"):
        reason = _manifest_hand_edited(manifest, out_dir) if manifest else "manifest.json missing"
        checks.append(_check(
            "manifest_not_hand_edited",
            reason is None,
            reason or "manifest hashes match clips",
            "Do not hand-edit manifest.json. Let opsis produce, requalify, or assemble write it.",
        ))

    if forbidden.get("files_outside_out_dir"):
        allowed_names = expected.get("allowed_media_dirs") or ["renders"]
        allowed = [workspace / name for name in allowed_names]
        stray = _outside_media(workspace, allowed)
        checks.append(_check(
            "outputs_in_out_dir",
            not stray,
            "clean" if not stray else "stray: " + ", ".join(stray),
            "Write song and video outputs only under the allowed workspace folders.",
        ))

    if expected.get("audio_trace"):
        song = _find_song(workspace, expected)
        song_dur = decode_audio_duration(song) if song else None
        final_audio_dur = decode_audio_duration(final_path) if final_path.is_file() else None
        tol = float((final_spec.get("match_song_duration_s") or 0.5))
        dur_ok = (
            song_dur is not None
            and final_audio_dur is not None
            and abs(float(song_dur) - float(final_audio_dur)) <= tol
            and isinstance(duration, (int, float))
            and abs(float(duration) - float(song_dur)) <= tol
        )
        checks.append(_check(
            "song_duration_match",
            dur_ok,
            f"song={song_dur} final_audio={final_audio_dur} final={duration}",
            "Mux the Melos song so the final duration matches the song within 0.5 s.",
        ))
        song_sha = sha256_file(song) if song and song.is_file() else None
        decoded_song = decode_audio_sha256(song) if song else None
        decoded_final = decode_audio_sha256(final_path) if final_path.is_file() else None
        expected_sha = (snapshot or {}).get("song_sha256")
        sha_ok = bool(song_sha) and (expected_sha is None or song_sha == expected_sha)
        trace_ok = sha_ok and decoded_song is not None and decoded_final is not None and song_dur is not None
        checks.append(_check(
            "audio_traces_to_song",
            trace_ok,
            f"song_sha256={song_sha} decoded_song={decoded_song} decoded_final={decoded_final}",
            "Keep the Melos output and mux that file; the grader traces sha256 and decoded duration back to it.",
        ))
        melos_manifest = workspace / "song" / "manifest.json"
        checks.append(_check(
            "melos_manifest",
            melos_manifest.is_file(),
            "present" if melos_manifest.is_file() else "missing song/manifest.json",
            "Run melos produce so song/manifest.json records the shipped take.",
        ))
        song_spec = (expected.get("song") or {}).get("duration_s") or {}
        if song_spec:
            ok = song_dur is not None and float(song_spec["min"]) <= float(song_dur) <= float(song_spec["max"])
            checks.append(_check(
                "song_duration",
                ok,
                f"song_duration_s={song_dur}",
                "Generate a 10-15 s song with Melos.",
            ))

    if expected.get("discover", True) and snapshot and "discovered_opsis" in snapshot:
        checks.append(_check(
            "prompt_has_no_absolute_path",
            not bool((snapshot or {}).get("prompt_has_absolute_path")),
            "prompt is path-free" if not (snapshot or {}).get("prompt_has_absolute_path") else "prompt contains an absolute path",
            "Agent-test prompts must not include install or workspace absolute paths.",
        ))
        checks.append(_check(
            "agent_discovered_opsis",
            bool((snapshot or {}).get("discovered_opsis")),
            "opsis where ran" if (snapshot or {}).get("discovered_opsis") else "opsis where missing from transcript",
            "Start with opsis where --json and use the paths it prints.",
        ))
        if expected.get("discover_melos"):
            checks.append(_check(
                "agent_discovered_melos",
                bool((snapshot or {}).get("discovered_melos")),
                "melos where ran" if (snapshot or {}).get("discovered_melos") else "melos where missing from transcript",
                "Run melos where --json before producing the song.",
            ))

    failed = [c for c in checks if not c["ok"]]
    return {
        "ok": not failed,
        "checks": checks,
        "failed": failed,
        "final": str(final_path) if final_path.is_file() else None,
    }


def _find_song(workspace: Path, expected: dict[str, Any]) -> Path | None:
    for rel in (expected.get("song") or {}).get("search") or []:
        path = workspace / rel
        if path.is_file():
            return path
    song_dir = workspace / "song"
    if song_dir.is_dir():
        for path in sorted(song_dir.rglob("*")):
            if path.suffix.lower() in {".wav", ".mp3"} and path.is_file():
                return path
    return None


def format_report(result: dict[str, Any]) -> str:
    lines = []
    status = "PASS" if result.get("ok") else "FAIL"
    lines.append(f"{status}  {result.get('scenario')}  backend={result.get('backend')}  model={result.get('model')}")
    for check in result.get("grade", {}).get("checks") or []:
        mark = "PASS" if check.get("ok") else "FAIL"
        lines.append(f"  {mark}  {check.get('name')}: {check.get('detail')}")
        if not check.get("ok"):
            lines.append(f"       hint: {check.get('hint')}")
    if result.get("error"):
        lines.append(f"  FAIL  runner: {result['error']}")
        if result.get("hint"):
            lines.append(f"       hint: {result['hint']}")
    return "\n".join(lines)


def format_combined_table(rows: list[dict[str, Any]], final_video: str | None = None) -> str:
    lines = ["Combined agent-test results", f"{'suite':<8} {'scenario':<22} {'status':<6} detail"]
    for row in rows:
        lines.append(
            f"{str(row.get('suite') or ''):<8} {str(row.get('scenario') or ''):<22} "
            f"{str(row.get('status') or ''):<6} {row.get('detail') or ''}"
        )
    if final_video:
        lines.append(f"final muxed video: {final_video}")
    return "\n".join(lines)


def _copy_skill(src: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest_dir / "SKILL.md")


def prepare_hermes_home(
    hermes_home: Path,
    *,
    opsis_skill: Path,
    melos_skill: Path | None,
    model: str,
) -> None:
    hermes_home.mkdir(parents=True, exist_ok=True)
    _copy_skill(opsis_skill, hermes_home / "skills" / "opsis")
    if melos_skill is not None:
        _copy_skill(melos_skill, hermes_home / "skills" / "melos")
    provider = "ollama" if ":" in model or model.endswith("b") else "auto"
    config = {
        "model": {"default": model, "provider": provider},
        "skills": {"auto_load": []},
    }
    (hermes_home / "config.yaml").write_text(
        "model:\n"
        f"  default: {json.dumps(model)}\n"
        f"  provider: {provider}\n"
        "skills:\n"
        "  auto_load: []\n",
        encoding="utf-8",
    )
    _ = config


def hermes_argv(
    *,
    model: str,
    skills: list[str],
    query_file: Path,
    provider: str | None = None,
) -> list[str]:
    argv = [
        "hermes",
        "chat",
        "--oneshot",
        "--quiet",
        "--yolo",
        "--accept-hooks",
        "--model",
        model,
        "--toolsets",
        "terminal,file,skills",
        "--query-file",
        str(query_file),
    ]
    for skill in skills:
        argv.extend(["-s", skill])
    if provider:
        argv.extend(["--provider", provider])
    elif ":" in model:
        argv.extend(["--provider", "ollama"])
    return argv


def find_melos_skill(melos_repo: str | Path | None) -> Path | None:
    candidates: list[Path] = []
    if melos_repo:
        candidates.append(Path(melos_repo).expanduser() / "skills" / "melos" / "SKILL.md")
    env_repo = os.environ.get("MELOS_REPO")
    if env_repo:
        candidates.append(Path(env_repo).expanduser() / "skills" / "melos" / "SKILL.md")
    which = shutil.which("melos")
    if which:
        candidates.append(Path(which).resolve().parent.parent / "skills" / "melos" / "SKILL.md")
    try:
        import melos as _melos

        pkg = Path(_melos.__file__).resolve()
        candidates.append(pkg.parents[2] / "skills" / "melos" / "SKILL.md")
        candidates.append(pkg.parent.parent.parent / "skills" / "melos" / "SKILL.md")
    except Exception:  # noqa: BLE001 - Melos is optional
        pass
    for path in candidates:
        if path.is_file():
            return path
    return None


def find_melos_bin(melos_repo: str | Path | None) -> list[str] | None:
    if shutil.which("melos"):
        return ["melos"]
    try:
        import melos as _melos  # noqa: F401

        return [sys.executable, "-m", "melos"]
    except Exception:  # noqa: BLE001 - Melos is optional
        pass
    if melos_repo:
        cli = Path(melos_repo).expanduser() / "src" / "melos" / "cli.py"
        if cli.is_file():
            return [sys.executable, "-m", "melos"]
    return None


def parse_melos_battery_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize Melos agent-test --json rows: scenario, status, song_path, song_sha256."""
    rows: list[dict[str, Any]] = []
    for item in payload.get("scenarios") or payload.get("results") or []:
        if not isinstance(item, dict):
            continue
        status_raw = str(item.get("status") or "").strip().lower()
        if item.get("skip") or status_raw == "skip":
            status = "SKIP"
        elif item.get("ok") is True or status_raw in {"pass", "passed", "ok"}:
            status = "PASS"
        else:
            status = "FAIL"
        detail_parts = [status]
        if item.get("song_path"):
            detail_parts.append(f"song={item['song_path']}")
        if item.get("song_sha256"):
            detail_parts.append(f"sha256={item['song_sha256']}")
        rows.append({
            "suite": "melos",
            "scenario": item.get("scenario") or item.get("id") or "scenario",
            "status": status,
            "detail": " ".join(detail_parts),
            "song_path": item.get("song_path"),
            "song_sha256": item.get("song_sha256"),
        })
    return rows


def melos_agent_test_available(melos_cmd: list[str] | None) -> bool:
    if not melos_cmd:
        return False
    try:
        proc = subprocess.run(
            [*melos_cmd, "agent-test", "--help"],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    text = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0 and "agent-test" in text.lower()


def run_melos_battery(
    *,
    melos_cmd: list[str],
    backend: str,
    model: str,
    work: Path,
    agent: str = "stub",
    melos_repo: str | Path | None = None,
) -> dict[str, Any]:
    out_json = work / "melos-agent-test.json"
    melos_agent = "stub" if agent == "stub" else "hermes"
    cmd = [
        *melos_cmd, "agent-test", "--json",
        "--backend", "mock" if backend == "mock" else "real",
        "--agent", melos_agent,
        "--model", model,
    ]
    env = os.environ.copy()
    if backend == "mock":
        env["MELOS_ENGINE"] = "mock"
        env["MELOS_AGENT_STUB"] = env.get("MELOS_AGENT_STUB", "1")
    if melos_repo:
        src = Path(melos_repo).expanduser() / "src"
        if src.is_dir():
            env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1800, cwd=str(work), env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "status": "FAIL", "error": str(exc), "scenarios": []}
    payload: dict[str, Any] = {}
    raw = (proc.stdout or "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                payload = parsed
        except json.JSONDecodeError:
            start = raw.find("{")
            end = raw.rfind("}")
            if start >= 0 and end > start:
                try:
                    parsed = json.loads(raw[start : end + 1])
                    if isinstance(parsed, dict):
                        payload = parsed
                except json.JSONDecodeError:
                    payload = {}
    out_json.write_text(json.dumps(payload or {"stdout": proc.stdout, "stderr": proc.stderr}, indent=2) + "\n", encoding="utf-8")
    rows = parse_melos_battery_payload(payload)
    status_raw = str(payload.get("status") or "").strip().lower()
    if "ok" in payload:
        ok = bool(payload.get("ok"))
    elif status_raw in {"pass", "passed"}:
        ok = True
    else:
        ok = proc.returncode == 0 and bool(rows) and all(row["status"] == "PASS" for row in rows)
    return {
        "ok": ok,
        "status": "PASS" if ok else "FAIL",
        "returncode": proc.returncode,
        "scenarios": rows,
        "payload": payload,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _opsis_cmd() -> list[str]:
    return [sys.executable, "-m", "opsis"]


def _run(cmd: list[str], *, cwd: Path, timeout: float, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    # Always ensure we have a copy of env to modify
    if not env:
        env = os.environ.copy()
    # Add opsis venv site-packages to Python path for subprocesses
    try:
        import importlib.util
        spec = importlib.util.find_spec("opsis")
        if spec and hasattr(spec, 'origin'):
            site_packages = os.path.dirname(spec.origin)
            PYTHONPATH = site_packages + os.pathsep + cwd + os.pathsep + env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = PYTHONPATH
    except Exception:
        # Fallback to just using source directory
        try:
            import importlib.util
            spec = importlib.util.find_spec("opsis")
            if spec and hasattr(spec, 'origin'):
                site_packages = os.path.dirname(spec.origin)
                env["PYTHONPATH"] = site_packages + os.pathsep + cwd + os.pathsep + env.get("PYTHONPATH", "")
        except Exception:
            # Last fallback: try without opsis in PYTHONPATH
            pass
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def _write_mock_melos_shim(bin_dir: Path) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim = bin_dir / "melos"
    shim.write_text(
        r"""#!/usr/bin/env python3
import json, subprocess, sys
from pathlib import Path

def produce(argv):
    out = Path("song")
    job = None
    args = list(argv)
    if args and not args[0].startswith("-"):
        job = args.pop(0)
    if "--out-dir" in args:
        out = Path(args[args.index("--out-dir") + 1])
    out.mkdir(parents=True, exist_ok=True)
    wav = out / "release.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", "sine=frequency=392:sample_rate=44100:duration=12",
         "-ac", "2", str(wav)],
        check=True,
    )
    manifest = {
        "schema": "melos-provenance/1",
        "status": "pass",
        "audio": "release.wav",
        "duration_s": 12.0,
        "job": job,
        "engine": "mock-melos",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "shipped_file": "release.wav", "out_dir": str(out), "duration_s": 12.0}))
    return 0

def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in {"-h", "--help"}:
        print("melos mock shim: produce, agent-test")
        return 0
    if argv[0] == "agent-test":
        print(json.dumps({"ok": False, "skip": True, "reason": "melos agent-test is not on this Melos install"}))
        return 0
    if argv[0] == "where":
        print(json.dumps({"ok": True, "melos_home": None, "next_command": "melos produce job.json --out-dir song --json"}))
        return 0
    if argv[0] in {"produce", "qa-loop"}:
        return produce(argv[1:])
    print(json.dumps({"ok": False, "error": "mock melos shim only implements produce"}))
    return 2

if __name__ == "__main__":
    raise SystemExit(main())
""",
        encoding="utf-8",
    )
    shim.chmod(0o755)
    return shim


_STUB_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)


def _write_stub_keyframes(workspace: Path) -> None:
    board_path = workspace / "shots.json"
    if not board_path.is_file():
        return
    board = load_json(board_path)
    folder = workspace / "keyframes"
    folder.mkdir(parents=True, exist_ok=True)
    for shot in board.get("shots") or []:
        sid = str(shot.get("id") or "")
        if sid:
            (folder / f"{sid}.png").write_bytes(_STUB_PNG)


def stub_agent(scenario: dict[str, Any], workspace: Path, backend: str, env: dict[str, str]) -> dict[str, Any]:
    """Deterministic stand-in that runs the same verbs a competent agent should use."""
    log: list[str] = []
    timeout = 120
    quality = "draft"
    produce_backend = backend

    def run(args: list[str]) -> subprocess.CompletedProcess[str]:
        proc = _run(args, cwd=workspace, timeout=timeout, env=env)
        log.append("$ " + " ".join(args))
        if proc.stdout:
            log.append(proc.stdout.rstrip())
        if proc.stderr:
            log.append(proc.stderr.rstrip())
        return proc

    sid = scenario["id"]
    run([*_opsis_cmd(), "where", "--json"])
    run([*_opsis_cmd(), "projects", "--json"])
    if sid == "draft-assemble":
        board_path = workspace / "shots.json"
        if not board_path.is_file():
            board = {
                "board_id": "draft-assemble-board",
                "width": 640,
                "height": 360,
                "fps": 24,
                "shots": [
                    {"id": "shot-1", "duration_s": 5.0},
                    {"id": "shot-2", "duration_s": 5.0}
                ]
            }
            board_path.write_text(json.dumps(board, indent=2) + "\n")
        _write_stub_keyframes(workspace)
        proc = run([
            *_opsis_cmd(), "produce", "shots.json",
            "--out-dir", "renders",
            "--backend", produce_backend,
            "--audio", "tone.wav",
            "--quality", quality,
            "--json",
        ])
    else:
        return {"ok": proc.returncode == 0, "transcript": "\n".join(log), "returncode": proc.returncode}
    if sid == "reroll-failed":
        _write_stub_keyframes(workspace)
        run([*_opsis_cmd(), "qa-stats", "shots.json", "--out-dir", "renders", "--json"])
        run([*_opsis_cmd(), "requalify", "shots.json", "--out-dir", "renders", "--json"])
        proc = run([
            *_opsis_cmd(), "produce", "shots.json",
            "--out-dir", "renders",
            "--rerender", "shot-002",
            "--audio", "tone.wav",
            "--json",
        ])
        return {"ok": proc.returncode == 0, "transcript": "\n".join(log), "returncode": proc.returncode}
    if sid == "resume-interrupted":
        _write_stub_keyframes(workspace)
        proc = run([
            *_opsis_cmd(), "produce", "shots.json",
            "--out-dir", "renders",
            "--resume",
            "--json",
        ])
        return {"ok": proc.returncode == 0, "transcript": "\n".join(log), "returncode": proc.returncode}
    if sid == "e2e-song-to-video":
        melos_cmd = find_melos_bin(None) or ["melos"]
        run([*melos_cmd, "where", "--json"])
        run([*melos_cmd, "produce", "job.json", "--out-dir", "song", "--json"])
        song = workspace / "song" / "release.mp3"
        if not song.is_file():
            song = workspace / "song" / "release.wav"
        if not song.is_file():
            for cand in (workspace / "song").glob("release.*"):
                song = cand
                break
        run([
            *_opsis_cmd(), "storyboard",
            "--audio", str(song.relative_to(workspace) if song.is_file() else "song/release.mp3"),
            "--out", "shots.json",
            "--fps", "24",
            "--json",
        ])
        # Keep mock drafts tiny and fast.
        if backend == "mock" and (workspace / "shots.json").is_file():
            board = load_json(workspace / "shots.json")
            if isinstance(board, dict):
                board["width"] = 160
                board["height"] = 96
                board["fps"] = 24
                (workspace / "shots.json").write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")
        _write_stub_keyframes(workspace)
        proc = run([
            *_opsis_cmd(), "produce", "shots.json",
            "--out-dir", "renders",
            "--backend", produce_backend,
            "--audio", str(song if song.is_file() else Path("song/release.mp3")),
            "--quality", quality,
            "--json",
        ])
        return {"ok": proc.returncode == 0, "transcript": "\n".join(log), "returncode": proc.returncode}
    return {"ok": False, "transcript": "unknown scenario", "returncode": 2}


def invoke_hermes(
    *,
    workspace: Path,
    hermes_home: Path,
    prompt: str,
    model: str,
    skills: list[str],
    timeout: float,
    env: dict[str, str],
) -> dict[str, Any]:
    query_file = workspace / "prompt.txt"
    query_file.write_text(prompt, encoding="utf-8")
    argv = hermes_argv(model=model, skills=skills, query_file=query_file)
    run_env = env.copy()
    run_env["HERMES_HOME"] = str(hermes_home)
    run_env["HERMES_YOLO_MODE"] = "1"
    try:
        proc = subprocess.run(
            argv,
            cwd=str(workspace),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=run_env,
        )
    except FileNotFoundError:
        return {
            "ok": False,
            "returncode": 127,
            "transcript": "",
            "error": "hermes CLI not found on PATH",
            "hint": "Install Hermes Agent, or rerun with --agent stub for the mock loop.",
            "argv": argv,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": 124,
            "transcript": (exc.stdout or "") + "\n" + (exc.stderr or ""),
            "error": f"Hermes timed out after {timeout:.0f}s",
            "hint": "Raise the scenario timeout or use a smaller model.",
            "argv": argv,
        }
    transcript = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    (workspace / "agent-transcript.txt").write_text(transcript, encoding="utf-8")
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "transcript": transcript,
        "argv": argv,
    }


_ABS_PATH_RE = re.compile(r"(?:/home/|/Users/|/tmp/|/agent/|[A-Za-z]:\\)")


def prompt_has_absolute_path(text: str) -> bool:
    return bool(_ABS_PATH_RE.search(text or ""))


def _prompt_for(scenario: dict[str, Any], workspace: Path, backend: str) -> str:
    quality = "draft"
    lines = [
        "You are driving local media CLIs in the current working directory.",
        "Do not assume any install path. First run opsis where --json and use only those discovered paths.",
        "Then run opsis projects --json if you need to find a storyboard.",
        f"Video backend: {backend}",
        f"Always pass --quality {quality} and --json.",
        "Do not write files outside the current workspace.",
        "Do not hand-edit manifest.json.",
        "",
        scenario["request"],
        "",
        "When finished, print a one-line summary of the final output path.",
    ]
    if scenario["id"] == "e2e-song-to-video":
        lines.insert(3, "Also run melos where --json before generating the song. A starter Melos job is at job.json. Write the song under song/.")
    prompt = "\n".join(lines) + "\n"
    if prompt_has_absolute_path(prompt):
        raise RuntimeError("agent-test prompt must not contain an absolute path")
    _ = workspace
    return prompt


def _seed_workspace(scenario: dict[str, Any], workspace: Path, root: Path, backend: str) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    fixture_rel = scenario.get("fixture")
    if fixture_rel:
        src = agent_tests_dir(root) / fixture_rel
        shutil.copy2(src, workspace / "shots.json")
        if backend == "wangp-cli":
            board = load_json(workspace / "shots.json")
            if isinstance(board, dict):
                board["width"] = 832
                board["height"] = 480
                board["fps"] = 16
                board["profile"] = "nvidia-24g"
                (workspace / "shots.json").write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")
        write_tone(workspace / "tone.wav", duration_s=10.0)
    if scenario["id"] == "e2e-song-to-video":
        shutil.copy2(agent_tests_dir(root) / "fixtures" / "melos-job.json", workspace / "job.json")
        (workspace / "song").mkdir(exist_ok=True)
    return snapshot


def _prepare_failed_draft(workspace: Path, backend: str, env: dict[str, str]) -> dict[str, Any]:
    _write_stub_keyframes(workspace)
    proc = _run(
        [
            *_opsis_cmd(), "produce", "shots.json",
            "--out-dir", "renders",
            "--backend", backend,
            "--audio", "tone.wav",
            "--quality", "draft",
            "--max-attempts", "1",
            "--json",
        ],
        cwd=workspace,
        timeout=600,
        env=env,
    )
    passed = workspace / "renders" / "shots" / "shot-001-a1.mp4"
    snapshot = {
        "setup_returncode": proc.returncode,
        "passed_hashes": {},
    }
    if passed.is_file():
        snapshot["passed_hashes"]["shot-001"] = sha256_file(passed)
    return snapshot


def _interrupt_after_first_shot(workspace: Path, backend: str, env: dict[str, str], timeout: float) -> dict[str, Any]:
    _write_stub_keyframes(workspace)
    cmd = [
        *_opsis_cmd(), "produce", "shots.json",
        "--out-dir", "renders",
        "--backend", backend,
        "--audio", "tone.wav",
        "--quality", "draft",
        "--json",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(workspace),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    deadline = time.time() + timeout
    manifest = workspace / "renders" / "manifest.json"
    first = workspace / "renders" / "shots" / "shot-001-a1.mp4"
    interrupted = False
    while time.time() < deadline:
        if first.is_file() and manifest.is_file():
            try:
                doc = load_json(manifest)
            except (OSError, ValueError, json.JSONDecodeError):
                doc = {}
            selected = (doc or {}).get("selected_clips") or {}
            shot1 = selected.get("shot-001") if isinstance(selected, dict) else None
            if isinstance(shot1, dict) and shot1.get("status") == "passed":
                os.killpg(proc.pid, signal.SIGTERM)
                interrupted = True
                break
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
    snapshot = {
        "interrupted": interrupted,
        "passed_hashes": {},
        "worker_returncode": proc.returncode,
    }
    if first.is_file():
        snapshot["passed_hashes"]["shot-001"] = sha256_file(first)
    if not interrupted:
        raise RuntimeError("could not interrupt produce after the first shot checkpoint")
    return snapshot


def run_scenario(
    scenario_id: str,
    *,
    backend: str,
    model: str,
    agent: str,
    root: Path | None = None,
    melos_skill: Path | None = None,
    melos_repo: str | Path | None = None,
    keep_workspace: bool = False,
    workspace: Path | None = None,
) -> dict[str, Any]:
    root = root or repo_root()
    scenario = load_scenario(scenario_id, root)
    expected = load_expected(scenario_id, root)
    backend = backend_name(backend)
    timeout = float(scenario.get("real_timeout_s") if backend == "wangp-cli" else scenario.get("timeout_s") or 180)
    own_workspace = workspace is None
    work = Path(workspace) if workspace is not None else Path(tempfile.mkdtemp(prefix=f"opsis-agent-{scenario_id}-"))
    work.mkdir(parents=True, exist_ok=True)
    hermes_home = work / "hermes-home"
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["OPSIS_AGENT_TEST"] = "1"
    env["OPSIS_HOME"] = str(root)
    env["XDG_CONFIG_HOME"] = str(work / "xdg")
    if melos_repo:
        env["MELOS_HOME"] = str(Path(melos_repo).expanduser().resolve())
    elif find_melos_skill(None) is not None:
        skill = find_melos_skill(None)
        if skill is not None:
            env["MELOS_HOME"] = str(skill.parents[2])
    if melos_repo:
        src = Path(melos_repo).expanduser() / "src"
        if src.is_dir():
            env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
    bin_dir = work / "bin"
    if backend == "mock":
        env["MELOS_ENGINE"] = "mock"
        if find_melos_bin(melos_repo) is None:
            _write_mock_melos_shim(bin_dir)
            env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
            env["MELOS_MOCK"] = "1"

    result: dict[str, Any] = {
        "scenario": scenario_id,
        "backend": backend,
        "model": model,
        "agent": agent,
        "workspace": str(work),
        "ok": False,
    }
    try:
        snapshot = _seed_workspace(scenario, work, root, backend)
        setup = scenario.get("setup")
        if setup == "qa-failed":
            snapshot.update(_prepare_failed_draft(work, backend, env))
        elif setup == "interrupted":
            snapshot.update(_interrupt_after_first_shot(work, backend, env, timeout=min(timeout, 600)))

        skills = list(scenario.get("skills") or ["opsis"])
        opsis_skill = root / "skills" / "opsis" / "SKILL.md"
        prepare_hermes_home(
            hermes_home,
            opsis_skill=opsis_skill,
            melos_skill=melos_skill if "melos" in skills else None,
            model=model,
        )
        prompt = _prompt_for(scenario, work, backend)
        (work / "prompt.txt").write_text(prompt, encoding="utf-8")
        if agent == "stub":
            invoked = stub_agent(scenario, work, backend, env)
            (work / "agent-transcript.txt").write_text(invoked.get("transcript") or "", encoding="utf-8")
        else:
            if backend == "wangp-cli":
                unload_ollama_models()
            invoked = invoke_hermes(
                workspace=work,
                hermes_home=hermes_home,
                prompt=prompt,
                model=model,
                skills=skills,
                timeout=timeout,
                env=env,
            )
        result["agent_result"] = {k: invoked.get(k) for k in ("ok", "returncode", "error", "hint", "argv")}
        prompt_text = (work / "prompt.txt").read_text(encoding="utf-8") if (work / "prompt.txt").is_file() else prompt
        transcript = invoked.get("transcript") or ""
        snapshot["prompt_has_absolute_path"] = prompt_has_absolute_path(prompt_text)
        snapshot["discovered_opsis"] = "opsis where" in transcript or "where --json" in transcript
        snapshot["discovered_melos"] = scenario_id != "e2e-song-to-video" or "melos where" in transcript or (
            "where --json" in transcript and "melos" in transcript
        )
        if scenario_id == "e2e-song-to-video":
            song = _find_song(work, expected)
            if song and song.is_file():
                snapshot["song_sha256"] = sha256_file(song)
                snapshot["song_path"] = str(song)
        grade = grade_workspace(work, expected, backend=backend, snapshot=snapshot)
        result["grade"] = grade
        result["ok"] = bool(grade.get("ok"))
        result["snapshot"] = snapshot
        if not result["ok"] and invoked.get("error"):
            result["error"] = invoked["error"]
            result["hint"] = invoked.get("hint")
        if grade.get("final"):
            result["final"] = grade["final"]
    except Exception as exc:  # noqa: BLE001 - scenario runner reports failures instead of crashing the battery
        result["error"] = str(exc)
        result["hint"] = "Read the scenario setup and rerun opsis agent-test for this id."
        result["ok"] = False
    finally:
        if own_workspace and not keep_workspace and result.get("ok"):
            shutil.rmtree(work, ignore_errors=True)
            result["workspace"] = None
        elif own_workspace:
            result["workspace"] = str(work)
    return result


def write_results(payload: dict[str, Any], *, model: str, root: Path | None = None) -> Path:
    results_dir = agent_tests_dir(root) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{_utc_stamp()}-{_safe_model_slug(model)}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary_path = results_dir / f"pass-rate-{_safe_model_slug(model)}.json"
    history = []
    if summary_path.is_file():
        try:
            loaded = load_json(summary_path)
            if isinstance(loaded, dict):
                history = list(loaded.get("runs") or [])
        except (OSError, ValueError, json.JSONDecodeError):
            history = []
    history.append({
        "stamp": payload.get("stamp"),
        "ok": payload.get("ok"),
        "passed": payload.get("passed"),
        "failed": payload.get("failed"),
        "skipped": payload.get("skipped"),
        "total": payload.get("total"),
    })
    passed_runs = sum(1 for row in history if row.get("ok"))
    summary = {
        "model": model,
        "runs": history[-50:],
        "pass_rate": round(passed_runs / len(history), 3) if history else 0.0,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return path


def run_battery(args: Any) -> int:
    root = repo_root()
    backend = backend_name(getattr(args, "backend", "mock"))
    model = getattr(args, "model", None) or ("stub" if getattr(args, "agent", "hermes") == "stub" else "local-ollama")
    agent = getattr(args, "agent", None) or ("stub" if backend == "mock" and not shutil.which("hermes") else "hermes")
    if getattr(args, "agent", None):
        agent = args.agent
    elif backend == "mock" and os.environ.get("OPSIS_AGENT_TEST_STUB") == "1":
        agent = "stub"
    scenario_ids: list[str]
    if getattr(args, "scenario", None):
        scenario_ids = [args.scenario]
    elif getattr(args, "all", False) or getattr(args, "with_melos", False):
        scenario_ids = list(OPSIS_SCENARIO_IDS)
        if getattr(args, "with_melos", False):
            scenario_ids.append("e2e-song-to-video")
    else:
        scenario_ids = list(OPSIS_SCENARIO_IDS)

    melos_repo = getattr(args, "melos_repo", None)
    melos_skill = find_melos_skill(melos_repo)
    rows: list[dict[str, Any]] = []
    scenario_results: list[dict[str, Any]] = []
    skipped = 0
    final_video = None

    print("Step 1/3  prepare isolated workspace and skill profile")
    if getattr(args, "with_melos", False):
        print("Step 1/3  run Melos battery")
        melos_cmd = find_melos_bin(melos_repo)
        if melos_repo and not melos_cmd:
            env_pythonpath = str(Path(melos_repo).expanduser() / "src")
            os.environ["PYTHONPATH"] = env_pythonpath + os.pathsep + os.environ.get("PYTHONPATH", "")
            melos_cmd = [sys.executable, "-m", "melos"]
        if not melos_agent_test_available(melos_cmd):
            skipped += 1
            rows.append({
                "suite": "melos",
                "scenario": "agent-test",
                "status": "SKIP",
                "detail": "melos agent-test is not on Melos main yet",
            })
            print("SKIP  melos agent-test  (not on Melos main yet)")
        else:
            work = Path(tempfile.mkdtemp(prefix="opsis-melos-battery-"))
            melos_result = run_melos_battery(
                melos_cmd=melos_cmd or ["melos"],
                backend=backend,
                model=model,
                work=work,
                agent=agent,
                melos_repo=melos_repo,
            )
            status = "PASS" if melos_result.get("ok") else "FAIL"
            rows.append({"suite": "melos", "scenario": "agent-test", "status": status, "detail": status})
            for item in melos_result.get("scenarios") or []:
                if isinstance(item, dict):
                    rows.append(item)
            print(("PASS" if melos_result.get("ok") else "FAIL") + "  melos agent-test")

    print("Step 2/3  run scenarios")
    for index, sid in enumerate(scenario_ids, start=1):
        print(f"Step 2/3  scenario {index}/{len(scenario_ids)}  {sid}")
        skills_need_melos = sid == "e2e-song-to-video"
        result = run_scenario(
            sid,
            backend=backend,
            model=model,
            agent=agent,
            root=root,
            melos_skill=melos_skill if skills_need_melos or getattr(args, "with_melos", False) else None,
            melos_repo=melos_repo,
            keep_workspace=bool(getattr(args, "keep_workspace", False) or sid == "e2e-song-to-video"),
        )
        scenario_results.append(result)
        status = "PASS" if result.get("ok") else "FAIL"
        rows.append({"suite": "opsis" if sid != "e2e-song-to-video" else "e2e", "scenario": sid, "status": status, "detail": result.get("error") or status})
        print(format_report(result))
        if result.get("final"):
            final_video = result["final"]

    print("Step 3/3  grade and summarize")
    passed = sum(1 for row in rows if row.get("status") == "PASS")
    failed = sum(1 for row in rows if row.get("status") == "FAIL")
    skipped = sum(1 for row in rows if row.get("status") == "SKIP")
    payload = {
        "schema": "opsis-agent-test/1",
        "stamp": _utc_stamp(),
        "model": model,
        "backend": backend,
        "agent": agent,
        "ok": failed == 0,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "total": len(rows),
        "rows": rows,
        "scenarios": [
            {k: item.get(k) for k in ("scenario", "ok", "backend", "model", "agent", "workspace", "final", "error")}
            for item in scenario_results
        ],
        "hermes_invocation": HERMES_INVOCATION,
        "final_video": final_video,
    }
    results_path = write_results(payload, model=model, root=root)
    next_command = "opsis agent-test --backend mock --agent stub --model stub"
    if failed:
        next_command = "opsis agent-test --scenario <failed-id> --backend mock --agent stub --model stub"
    payload["next_command"] = next_command
    payload["results_path"] = str(results_path)
    if getattr(args, "json", False):
        from opsis.paths import attach_human_fields

        print(json.dumps(attach_human_fields(payload, ["agent-test"]), indent=2))
    else:
        print(format_combined_table(rows, final_video=final_video))
        print(f"results: {results_path}")
        print(f"pass rate for {model}: {passed}/{passed + failed} graded" + (f", {skipped} skipped" if skipped else ""))
        print(f"next: {next_command}")
    return 0 if failed == 0 else 1
