"""Chained multi-window scenes: merge consecutive storyboard slots and plan segments."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from opsis.schema import SchemaError, validate_storyboard

WARN_SCENE_S = 16.0
I2V_OVERLAP_FRAMES = 1
WAN22_FPS = 16


class SceneError(ValueError):
    """Raised when a scene merge or listing request is invalid."""


def _shot_index(board: dict[str, Any]) -> dict[str, int]:
    return {str(shot["id"]): i for i, shot in enumerate(board["shots"])}


def continue_from_id(shot: dict[str, Any]) -> str | None:
    value = shot.get("continue_from")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def is_continuation_shot(shot: dict[str, Any]) -> bool:
    return continue_from_id(shot) is not None


def group_scenes(board: dict[str, Any]) -> list[dict[str, Any]]:
    """Return contiguous scene groups. Unchained shots are singleton scenes."""
    shots = list(board.get("shots") or [])
    groups: list[dict[str, Any]] = []
    i = 0
    while i < len(shots):
        members = [shots[i]]
        j = i + 1
        while j < len(shots) and continue_from_id(shots[j]) == str(members[-1]["id"]):
            members.append(shots[j])
            j += 1
        start = float(members[0]["start_s"])
        end = float(members[-1]["end_s"])
        groups.append({
            "id": str(members[0]["id"]),
            "shot_ids": [str(s["id"]) for s in members],
            "shots": members,
            "start_s": start,
            "end_s": end,
            "duration_s": round(end - start, 3),
            "chained": len(members) > 1,
        })
        i = j
    return groups


def scene_for_shot(board: dict[str, Any], shot_id: str) -> dict[str, Any] | None:
    for scene in group_scenes(board):
        if shot_id in scene["shot_ids"]:
            return scene
    return None


def expand_shot_ids(board: dict[str, Any], shot_ids: list[str]) -> list[str]:
    """If any member of a chained scene is selected, include the whole scene."""
    wanted = set(shot_ids)
    expanded: list[str] = []
    seen: set[str] = set()
    for scene in group_scenes(board):
        if wanted.intersection(scene["shot_ids"]):
            for sid in scene["shot_ids"]:
                if sid not in seen:
                    expanded.append(sid)
                    seen.add(sid)
        elif not scene["chained"]:
            continue
    # Preserve storyboard order.
    order = [str(s["id"]) for s in board["shots"]]
    return [sid for sid in order if sid in seen] if seen else list(shot_ids)


def collapse_scene_heads(shot_ids: list[str], board: dict[str, Any]) -> list[str]:
    """Keep only the first shot of each chained scene; drop continuation ids."""
    heads = {scene["id"] for scene in group_scenes(board) if scene["chained"]}
    continuations = {
        sid
        for scene in group_scenes(board)
        if scene["chained"]
        for sid in scene["shot_ids"][1:]
    }
    out: list[str] = []
    selected = set(shot_ids)
    for sid in shot_ids:
        if sid in continuations:
            scene = scene_for_shot(board, sid)
            if scene and scene["id"] in selected and scene["id"] not in out:
                out.append(scene["id"])
            elif scene and scene["id"] not in out:
                # Continuation selected without its head: still render the scene head.
                out.append(scene["id"])
            continue
        if sid not in out:
            out.append(sid)
    # If a head is listed, keep it even when it was not originally in shot_ids.
    for head in heads:
        if head in selected and head not in out:
            out.append(head)
    order = [str(s["id"]) for s in board["shots"]]
    return [sid for sid in order if sid in set(out)]


def list_scenes(board: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for scene in group_scenes(board):
        if not scene["chained"]:
            continue
        rows.append({
            "id": scene["id"],
            "shot_ids": list(scene["shot_ids"]),
            "start_s": scene["start_s"],
            "end_s": scene["end_s"],
            "duration_s": scene["duration_s"],
            "segment_prompts": [
                {
                    "id": str(shot["id"]),
                    "motion_prompt": shot.get("motion_prompt"),
                    "duration_s": shot.get("duration_s"),
                }
                for shot in scene["shots"]
            ],
        })
    return rows


def _resolve_ids(board: dict[str, Any], tokens: list[str]) -> list[str]:
    from opsis.qa_loop import resolve_shot_id

    shots = list(board["shots"])
    resolved: list[str] = []
    unknown: list[str] = []
    for token in tokens:
        match = resolve_shot_id(token, shots)
        if match is None:
            unknown.append(token)
        elif match not in resolved:
            resolved.append(match)
    if unknown:
        raise SceneError("unknown shot id: " + ", ".join(unknown))
    return resolved


def merge_shots(
    board: dict[str, Any],
    shot_tokens: list[str],
) -> tuple[dict[str, Any], list[str]]:
    """Mark consecutive shots as one chained scene. Returns (board, warnings)."""
    import copy

    out = copy.deepcopy(board)
    ids = _resolve_ids(out, shot_tokens)
    if len(ids) < 2:
        raise SceneError("scene merge needs at least two consecutive shot ids")
    index = _shot_index(out)
    positions = [index[sid] for sid in ids]
    if positions != list(range(positions[0], positions[0] + len(positions))):
        raise SceneError("scene merge requires consecutive shots in storyboard order")
    shots = out["shots"]
    warnings: list[str] = []
    for prev, nxt in zip(shots[positions[0]:positions[-1]], shots[positions[0] + 1:positions[-1] + 1]):
        if abs(float(nxt["start_s"]) - float(prev["end_s"])) > 0.05:
            raise SceneError(
                f"{nxt['id']} does not continue {prev['id']}: gap between "
                f"{prev['end_s']} and {nxt['start_s']}"
            )
        prev_s2v = bool(prev.get("lip_sync") or prev.get("mode") == "s2v")
        next_s2v = bool(nxt.get("lip_sync") or nxt.get("mode") == "s2v")
        if prev_s2v != next_s2v:
            raise SceneError("cannot chain a lip-sync shot with a non-lip-sync shot")
    duration = float(shots[positions[-1]]["end_s"]) - float(shots[positions[0]]["start_s"])
    if duration > WARN_SCENE_S:
        warnings.append(
            f"chained scene {shots[positions[0]]['id']} is {duration:.2f}s; "
            f"duration above {WARN_SCENE_S:.0f}s may drift"
        )
    head = str(shots[positions[0]]["id"])
    for i in range(positions[0] + 1, positions[-1] + 1):
        shots[i]["continue_from"] = str(shots[i - 1]["id"])
        shots[i]["scene_id"] = head
    shots[positions[0]]["scene_id"] = head
    scenes = [row for row in (out.get("scenes") or []) if isinstance(row, dict)]
    member_ids = [str(shots[i]["id"]) for i in range(positions[0], positions[-1] + 1)]
    scenes = [row for row in scenes if not set(row.get("shot_ids") or []).intersection(member_ids)]
    scenes.append({
        "id": head,
        "shot_ids": member_ids,
        "start_s": float(shots[positions[0]]["start_s"]),
        "end_s": float(shots[positions[-1]]["end_s"]),
        "duration_s": round(duration, 3),
    })
    out["scenes"] = scenes
    validate_storyboard(out)
    return out, warnings


def atomic_write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_replace(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, dest)


def _align_4n1(frames: int) -> int:
    frames = max(1, int(frames))
    if frames % 4 != 1:
        frames = frames + (1 - frames % 4) % 4
    return frames


def quality_window_frames(quality: str | None) -> int:
    from opsis.backends import QUALITY_PRESETS, WAN22_WINDOW_FRAMES, normalize_quality

    preset = QUALITY_PRESETS[normalize_quality(quality)]
    return min(WAN22_WINDOW_FRAMES, int(preset["max_frames"]))


def plan_scene_segments(
    scene: dict[str, Any],
    *,
    quality: str | None = None,
    backend: str = "mock",
    board: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Plan generation segments for one scene.

    Mock uses one segment per original shot so tests stay short.
    WanGP chains quality-sized windows (81 draft / 129 fast|final) so a
    ~15 s scene can exceed one window, including at draft.
    """
    shots = list(scene["shots"])
    if backend != "wangp-cli" or not scene.get("chained"):
        segments = []
        for i, shot in enumerate(shots, start=1):
            segments.append({
                "index": i,
                "shot_id": str(shot["id"]),
                "start_s": float(shot["start_s"]),
                "end_s": float(shot["end_s"]),
                "duration_s": float(shot["duration_s"]),
                "frames": None,
                "fps": None,
                "motion_prompt": shot.get("motion_prompt"),
                "seed": int(shot.get("seed") or 0),
                "continue": i > 1,
            })
        return segments

    window = quality_window_frames(quality)
    overlap = I2V_OVERLAP_FRAMES
    total_frames = _align_4n1(int(round(float(scene["duration_s"]) * WAN22_FPS)))
    segments = []
    produced = 0
    index = 0
    while produced < total_frames:
        index += 1
        if index == 1:
            frames = min(window, total_frames)
            frames = _align_4n1(frames)
            new_frames = frames
        else:
            remaining = total_frames - produced
            new_frames = min(window - overlap, remaining)
            frames = _align_4n1(new_frames + overlap)
            new_frames = frames - overlap
        start_frame = produced
        produced = min(total_frames, produced + new_frames)
        start_s = float(scene["start_s"]) + start_frame / float(WAN22_FPS)
        end_s = float(scene["start_s"]) + produced / float(WAN22_FPS)
        owner = shots[0]
        for shot in shots:
            if float(shot["start_s"]) - 1e-6 <= start_s < float(shot["end_s"]) - 1e-9:
                owner = shot
                break
        segments.append({
            "index": index,
            "shot_id": str(owner["id"]),
            "start_s": round(start_s, 3),
            "end_s": round(end_s, 3),
            "duration_s": round(frames / float(WAN22_FPS), 3),
            "frames": frames,
            "new_frames": new_frames if index > 1 else frames,
            "fps": WAN22_FPS,
            "motion_prompt": owner.get("motion_prompt"),
            "seed": int(owner.get("seed") or 0) + (index - 1) * 17,
            "continue": index > 1,
        })
        if produced >= total_frames:
            break
        if index > 32:
            raise SceneError("scene window plan did not converge")
    return segments


def _run_ffmpeg(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ffmpeg failed")


def extract_last_frame(video: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp.png")
    _run_ffmpeg([
        "ffmpeg", "-y", "-v", "error",
        "-sseof", "-0.05",
        "-i", str(video),
        "-frames:v", "1",
        str(tmp),
    ])
    atomic_replace(tmp, dest)
    return dest


def probe_duration_s(path: Path) -> float | None:
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            check=False, capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return None


def trim_continuation_prefix(merged: Path, source: Path, dest: Path) -> Path:
    """If WanGP returned source+continuation, keep only the new tail."""
    src_dur = probe_duration_s(source) or 0.0
    out_dur = probe_duration_s(merged) or 0.0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.stem + ".trim.tmp.mp4")
    if out_dur > src_dur + 0.25:
        _run_ffmpeg([
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{src_dur:.3f}",
            "-i", str(merged),
            "-an",
            "-c:v", "libx264", "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            "-map_metadata", "-1",
            str(tmp),
        ])
        atomic_replace(tmp, dest)
        return dest
    if merged.resolve() != dest.resolve():
        if dest.exists():
            dest.unlink()
        atomic_replace(merged, dest)
    return dest


def join_segments(paths: list[Path], dest: Path, *, overlap_frames: int = 0, fps: float = 16.0) -> Path:
    """Concatenate segment clips, dropping duplicated overlap frames at seams."""
    if not paths:
        raise SceneError("no segments to join")
    dest.parent.mkdir(parents=True, exist_ok=True)
    work = dest.parent / f".{dest.stem}.join"
    work.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    for i, src in enumerate(paths):
        part = work / f"part-{i:02d}.mp4"
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
        if i > 0 and overlap_frames > 0:
            cmd.extend(["-vf", f"trim=start_frame={int(overlap_frames)},setpts=PTS-STARTPTS"])
        cmd.extend([
            "-an", "-c:v", "libx264", "-preset", "ultrafast",
            "-pix_fmt", "yuv420p", "-map_metadata", "-1",
            str(part),
        ])
        _run_ffmpeg(cmd)
        parts.append(part)
    concat_list = work / "concat.txt"
    concat_list.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
    tmp = dest.with_name(dest.stem + ".join.tmp.mp4")
    _run_ffmpeg([
        "ffmpeg", "-y", "-v", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy",
        str(tmp),
    ])
    atomic_replace(tmp, dest)
    return dest


def apply_continuation_settings(
    settings: dict[str, Any],
    shot: dict[str, Any],
    quality: str | None = None,
) -> dict[str, Any]:
    """Rewrite WanGP settings for a chained-scene window."""
    cont = shot.get("_continuation") if isinstance(shot.get("_continuation"), dict) else None
    chained = bool(shot.get("_chained_scene"))
    if not chained and not cont:
        return settings
    window = quality_window_frames(quality)
    settings["sliding_window_size"] = int(shot.get("_window_frames") or window)
    settings["sliding_window_overlap"] = I2V_OVERLAP_FRAMES
    settings["sliding_window_discard_last_frames"] = 0
    if shot.get("_window_frames"):
        settings["video_length"] = int(shot["_window_frames"])
    if not cont:
        return settings
    mode = str(cont.get("mode") or "video")
    if mode == "video" and cont.get("video_source"):
        settings.pop("image_start", None)
        settings["video_source"] = str(cont["video_source"])
        prompt_type = "V"
        if cont.get("image_end"):
            settings["image_end"] = str(cont["image_end"])
            prompt_type = "VE"
        settings["image_prompt_type"] = prompt_type
        settings["model_type"] = "i2v_2_2"
    elif mode == "last_frame" and cont.get("image_start"):
        settings["image_start"] = str(cont["image_start"])
        settings["image_prompt_type"] = "S"
        settings.pop("video_source", None)
        settings["model_type"] = "i2v_2_2"
    return settings


def combined_slot_shot(scene: dict[str, Any]) -> dict[str, Any]:
    """Virtual storyboard shot covering the whole chained scene slot."""
    head = dict(scene["shots"][0])
    head["start_s"] = float(scene["start_s"])
    head["end_s"] = float(scene["end_s"])
    head["duration_s"] = float(scene["duration_s"])
    return head


def assembly_units(board: dict[str, Any]) -> list[dict[str, Any]]:
    """Shots assemble should emit: chained scenes collapse to one combined slot."""
    units: list[dict[str, Any]] = []
    for scene in group_scenes(board):
        if scene["chained"]:
            units.append(combined_slot_shot(scene))
        else:
            units.append(scene["shots"][0])
    return units


def fill_scene_clips(board: dict[str, Any], clips: dict[str, Path]) -> dict[str, Path]:
    """Point every shot in a chained scene at the joined head clip."""
    filled = dict(clips)
    for scene in group_scenes(board):
        if not scene["chained"]:
            continue
        head = scene["id"]
        clip = filled.get(head)
        if clip is None:
            continue
        for sid in scene["shot_ids"]:
            filled.setdefault(sid, clip)
    return filled
