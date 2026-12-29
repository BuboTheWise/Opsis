"""Labeled dark-theme contact sheets for visual review."""

from __future__ import annotations

import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opsis.provenance import redact_text, safe_relpath

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
BG = (18, 20, 24)
BAR = (30, 33, 40)
WHITE = (240, 242, 245)
RED = (190, 40, 48)
AMBER = (168, 124, 32)

# Built-in bitmap font: labels remain readable without Pillow or system fonts.
_FONT = {
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 10000 11110 00001 00001 11110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01111 10000 10000 10000 10000 10000 01111",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01111 10000 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 10010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 11001 10101 10011 10001 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 10001 01110",
    "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "-": "00000 00000 00000 11111 00000 00000 00000",
    "_": "00000 00000 00000 00000 00000 00000 11111",
    ":": "00000 00100 00100 00000 00100 00100 00000",
    ".": "00000 00000 00000 00000 00000 00100 00100",
    "/": "00001 00010 00010 00100 01000 01000 10000",
    " ": "00000 00000 00000 00000 00000 00000 00000",
    "s": "00000 00000 01111 10000 01110 00001 11110",
    "h": "10000 10000 10110 11001 10001 10001 10001",
    "o": "00000 00000 01110 10001 10001 10001 01110",
    "t": "01000 01000 11100 01000 01000 01001 00110",
}


@dataclass
class Tile:
    label: str
    path: Path | None
    kind: str = "video"
    time_s: float = 0.0
    failed: bool = False
    warn: bool = False


def read_manifest(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def natural_key(value: str) -> list[Any]:
    return [(0, int(part)) if part.isdigit() else (1, part.lower()) for part in re.split(r"(\d+)", value)]


def relative_location(path: str | Path, base: str | Path) -> str:
    """Relative path between local files, including parent directories."""
    try:
        return redact_text(Path(os.path.relpath(Path(path).resolve(), Path(base).resolve())).as_posix())
    except (OSError, ValueError):
        return redact_text(Path(path).name)


def resolve_location(value: Any, base: Path) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = base / p
    return p if p.is_file() else None


def clip_files(shots_dir: Path, sid: str) -> list[tuple[int, Path]]:
    """Clips belonging to exactly one shot, ordered by attempt number."""
    found: list[tuple[int, Path]] = []
    if not shots_dir.is_dir():
        return found
    pattern = re.compile(re.escape(sid) + r"(?:-a(\d+))?\.mp4$")
    for p in shots_dir.iterdir():
        if not p.is_file():
            continue
        m = pattern.fullmatch(p.name)
        if m:
            found.append((int(m.group(1)) if m.group(1) else 0, p))
    return sorted(found, key=lambda item: (item[0], item[1].name))


def _usable(p: Path | None) -> bool:
    try:
        return p is not None and p.is_file() and p.stat().st_size > 0
    except OSError:
        return False


def _manifest_clip(value: Any, root: Path, clips_dir: Path) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    raw = Path(value)
    options = [raw] if raw.is_absolute() else [root / raw, clips_dir / raw, clips_dir / raw.name]
    for option in options:
        if _usable(option):
            return option
    return None


def recorded_clip(
    manifest: dict[str, Any],
    sid: str,
    root: Path,
    clips_dir: Path,
) -> tuple[Path | None, str]:
    """Return (clip, status). Status is passed, failed, missing, or unrecorded."""
    selected = manifest.get("selected_clips")
    if isinstance(selected, dict) and sid in selected:
        entry = selected[sid] or {}
        clip = _manifest_clip(entry.get("output"), root, clips_dir)
        status = str(entry.get("status") or "failed")
        if clip is not None:
            return clip, status
        return None, "missing"

    attempts = [a for a in manifest.get("attempts") or [] if isinstance(a, dict) and a.get("shot_id") == sid]
    if attempts:
        for a in reversed(attempts):
            if a.get("status") == "passed":
                clip = _manifest_clip(a.get("output"), root, clips_dir)
                if clip is not None:
                    return clip, "passed"
        for a in reversed(attempts):
            clip = _manifest_clip(a.get("output"), root, clips_dir)
            if clip is not None:
                return clip, "failed"
        return None, "missing"

    files = [(n, p) for n, p in clip_files(clips_dir, sid) if _usable(p)]
    if files:
        return files[-1][1], "unrecorded"
    return None, "missing"


def _layout(target: Path) -> tuple[Path, Path, Path | None]:
    """Return (root output dir, clips dir, manifest path)."""
    if target.name == "shots" and (
        (target.parent / "manifest.json").is_file()
        or not (target / "manifest.json").is_file()
    ):
        root = target.parent
        clips = target
    elif (target / "shots").is_dir():
        root = target
        clips = target / "shots"
    else:
        root = target
        clips = target
    manifest = root / "manifest.json"
    if not manifest.is_file() and (target / "manifest.json").is_file():
        manifest = target / "manifest.json"
    return root, clips, manifest if manifest.is_file() else None


def _discover_board(root: Path, manifest: dict[str, Any], storyboard: str | Path | None = None) -> dict[str, Any]:
    if storyboard is not None:
        data = json.loads(Path(storyboard).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    recorded = resolve_location(manifest.get("storyboard"), root)
    candidates = [recorded] if recorded else []
    candidates.extend([root.parent / "shots.json", root / "shots.json"])
    for c in candidates:
        if c is not None and c.is_file():
            data = read_manifest(c)
            if isinstance(data.get("shots"), list):
                return data
    return {}


def _duration(path: Path) -> float:
    from opsis.qa import probe_video

    info = probe_video(path)
    if not info.get("ok"):
        raise ValueError(f"cannot read media: {path.name}")
    return float(info.get("duration_s") or 0.0)


def _timestamp(seconds: float) -> str:
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    return f"{minutes:02d}:{rest:04.1f}"


def collect_tiles(
    target: str | Path,
    *,
    storyboard: str | Path | None = None,
    manifest: dict[str, Any] | None = None,
    board: dict[str, Any] | None = None,
) -> tuple[list[Tile], Path]:
    target = Path(target)
    if not target.exists():
        raise FileNotFoundError(f"contact sheet target not found: {target.name}")
    if target.is_file():
        if target.suffix.lower() not in VIDEO_EXTS:
            raise ValueError("contact sheet target must be a renders directory, a keyframes directory, or a video")
        duration = _duration(target)
        count = 12
        tiles = []
        for i in range(count):
            t = duration * (i + 0.5) / count if duration > 0 else 0.0
            tiles.append(Tile(_timestamp(t), target, "video", t))
        return tiles, target.parent

    root, clips_dir, manifest_path = _layout(target)
    man = manifest if manifest is not None else read_manifest(manifest_path)
    if board is None:
        board = _discover_board(root, man, storyboard)

    videos = [p for p in clips_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4" and p.name != "final.mp4"] if clips_dir.is_dir() else []
    images = [
        p for p in target.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.stem != "contact-sheet"
        and not p.name.startswith("contact-sheet")
    ]
    is_keyframes = target.name == "keyframes" or man.get("kind") == "keyframes" or (not videos and bool(images))
    if not is_keyframes and not videos and (target / "keyframes").is_dir():
        return collect_tiles(target / "keyframes", storyboard=storyboard)

    board_ids = [str(s["id"]) for s in board.get("shots") or [] if isinstance(s, dict) and s.get("id")]
    order_hint = man.get("shot_order")
    if isinstance(order_hint, list) and order_hint and storyboard is None:
        board_ids = [str(s) for s in order_hint]

    if is_keyframes:
        by_id = {p.stem: p for p in images if p.suffix.lower() != ".jpg" or p.stem.startswith("shot-")}
        failed = {str(s) for s in man.get("failed_shots") or []}
        ids: list[str]
        if board_ids:
            ids = [sid for sid in board_ids if sid in by_id or sid in failed]
            ids += sorted((sid for sid in by_id if sid not in set(board_ids)), key=natural_key)
        else:
            ids = sorted(set(by_id) | failed, key=natural_key)
        tiles = [Tile(sid, by_id.get(sid), "image", failed=sid in failed) for sid in ids]
        return tiles, target

    discovered: set[str] = set()
    for p in videos:
        m = re.fullmatch(r"(.+)-a\d+", p.stem)
        discovered.add(m.group(1) if m else p.stem)
    for a in man.get("attempts") or []:
        if isinstance(a, dict) and a.get("shot_id"):
            discovered.add(str(a["shot_id"]))
    selected = man.get("selected_clips")
    if isinstance(selected, dict):
        discovered.update(str(k) for k in selected)
    discovered.update(str(s) for s in man.get("failed_shots") or [])

    if board_ids:
        known = set(board_ids)
        ids = [sid for sid in board_ids if sid in discovered]
        ids += sorted((sid for sid in discovered if sid not in known), key=natural_key)
    else:
        ids = sorted(discovered, key=natural_key)

    preview = man.get("preview")
    if isinstance(preview, dict) and isinstance(preview.get("shot_ids"), list):
        included = {str(x) for x in preview["shot_ids"]}
        ids = [sid for sid in ids if sid in included]

    if not ids:
        final = target / "final.mp4"
        if final.is_file():
            tiles, _ = collect_tiles(final)
            return tiles, root

    tiles = []
    for sid in ids:
        clip, status = recorded_clip(man, sid, root, clips_dir)
        failed = status in {"failed", "missing"}
        warn = False
        latest = None
        for attempt in man.get("attempts") or []:
            if isinstance(attempt, dict) and str(attempt.get("shot_id")) == sid:
                if latest is None or int(attempt.get("attempt") or 0) >= int(latest.get("attempt") or 0):
                    latest = attempt
        if latest and not failed:
            warn_codes = list(latest.get("warnings") or ((latest.get("qa_stats") or {}).get("warnings") or []))
            warn = "LOW_MOTION" in warn_codes
        duration = 0.0
        if clip is not None:
            try:
                duration = _duration(clip)
            except ValueError:
                clip = None
                failed = True
        tiles.append(Tile(sid, clip, "video", duration / 2.0, failed, warn))
    return tiles, root


def _decode(tile: Tile, width: int, height: int) -> bytes:
    if tile.path is None:
        return bytes(BG) * (width * height)
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x121418,format=rgb24"
    )
    offsets = [tile.time_s] if tile.kind == "video" else [0.0]
    if tile.kind == "video" and tile.time_s > 0:
        offsets.append(0.0)
    for offset in offsets:
        cmd = ["ffmpeg", "-v", "error", "-nostdin"]
        if offset > 0:
            cmd += ["-ss", f"{offset:.3f}"]
        cmd += ["-i", str(tile.path), "-frames:v", "1", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        proc = subprocess.run(cmd, check=False, capture_output=True, timeout=120)
        if proc.returncode == 0 and len(proc.stdout) >= width * height * 3:
            return proc.stdout[: width * height * 3]
    tile.failed = True
    return bytes(BG) * (width * height)


def _rect(buf: bytearray, width: int, height: int, x: int, y: int, w: int, h: int, color: tuple[int, int, int]) -> None:
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    row = bytes(color) * (x1 - x0)
    for yy in range(y0, y1):
        start = (yy * width + x0) * 3
        buf[start:start + len(row)] = row


def _bitmap_text(buf: bytearray, width: int, height: int, x: int, y: int, text: str, scale: int) -> None:
    for ch in text:
        glyph = _FONT.get(ch) or _FONT.get(ch.upper()) or _FONT[" "]
        for gy, line in enumerate(glyph.split()):
            for gx, bit in enumerate(line):
                if bit == "1":
                    _rect(buf, width, height, x + gx * scale, y + gy * scale, scale, scale, WHITE)
        x += 6 * scale


def _label_tile(frame: bytes, tile: Tile, width: int, height: int, bar: int) -> bytes:
    total_h = height + bar
    buf = bytearray(frame)
    buf.extend(bytes(BAR) * (width * bar))
    badge = "FAIL" if tile.failed else ("WARN" if tile.warn else "")
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        Image = None  # type: ignore[assignment]
    if Image is not None:
        try:
            size = max(10, int(bar * 0.62))
            font = None
            for candidate in (
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            ):
                if Path(candidate).is_file():
                    try:
                        font = ImageFont.truetype(candidate, size)
                        break
                    except OSError:
                        pass
            if font is None:
                try:
                    font = ImageFont.load_default(size=size)
                except TypeError:
                    font = ImageFont.load_default()
            im = Image.frombytes("RGB", (width, total_h), bytes(buf))
            draw = ImageDraw.Draw(im)
            pad = max(4, width // 60)
            badge_w = 0
            if badge:
                badge_w = int(draw.textlength(badge, font=font)) + pad * 2
                draw.rectangle((width - badge_w, height, width - 1, total_h - 1), fill=RED if tile.failed else AMBER)
                draw.text((width - badge_w + pad, height + bar / 2), badge, font=font, fill=WHITE, anchor="lm")
            draw.text((pad, height + bar / 2), tile.label, font=font, fill=WHITE, anchor="lm")
            out = io.BytesIO()
            out.write(im.tobytes())
            return out.getvalue()
        except Exception:  # noqa: BLE001 - fall back to the built-in bitmap font
            pass

    scale = max(1, min(bar // 10, width // 110))
    pad = max(3, 3 * scale)
    y = height + max(0, (bar - 7 * scale) // 2)
    if badge:
        badge_w = len(badge) * 6 * scale + pad * 2
        _rect(buf, width, total_h, width - badge_w, height, badge_w, bar, RED if tile.failed else AMBER)
        _bitmap_text(buf, width, total_h, width - badge_w + pad, y, badge, scale)
    _bitmap_text(buf, width, total_h, pad, y, tile.label, scale)
    return bytes(buf)


def render_tiles(tiles: list[Tile], out: str | Path, *, cols: int = 4, tile_width: int = 416, aspect: float = 16 / 9) -> Path:
    if not tiles:
        raise ValueError("no shots or keyframes found for the contact sheet")
    if cols < 1 or cols > 20:
        raise ValueError("--cols must be between 1 and 20")
    if tile_width < 64 or tile_width > 2048:
        raise ValueError("--tile-width must be between 64 and 2048")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    width = tile_width - (tile_width % 2)
    height = max(2, int(round(width / (aspect or 16 / 9))))
    height -= height % 2
    bar = max(20, int(round(width * 0.085)))
    gap = 6
    columns = min(cols, len(tiles))
    rows = math.ceil(len(tiles) / columns)
    canvas_w = gap + columns * (width + gap)
    canvas_h = gap + rows * (height + bar + gap)
    canvas = bytearray(bytes(BG) * (canvas_w * canvas_h))
    for i, tile in enumerate(tiles):
        frame = _decode(tile, width, height)
        labeled = _label_tile(frame, tile, width, height, bar)
        x = gap + (i % columns) * (width + gap)
        y = gap + (i // columns) * (height + bar + gap)
        for row in range(height + bar):
            src = row * width * 3
            dst = ((y + row) * canvas_w + x) * 3
            canvas[dst:dst + width * 3] = labeled[src:src + width * 3]
    with tempfile.TemporaryDirectory(prefix=".contact-", dir=str(out.parent)) as tmp:
        temp = Path(tmp) / "contact-sheet.jpg"
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-nostdin",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{canvas_w}x{canvas_h}", "-i", "-",
                "-frames:v", "1", "-q:v", "3",
                "-map_metadata", "-1", "-f", "image2", str(temp),
            ],
            input=bytes(canvas), check=False, capture_output=True, timeout=120,
        )
        if proc.returncode != 0 or not temp.is_file() or temp.stat().st_size == 0:
            raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip() or "ffmpeg failed to write contact sheet")
        os.replace(temp, out)
    return out


def _badge_for(result: dict[str, Any] | None) -> tuple[str, tuple[int, int, int]]:
    if not result:
        return "SKIPPED", (120, 120, 120)
    warnings = result.get("warnings") or []
    reason = str(result.get("reason") or "")
    status = str(result.get("status") or "")
    if "PROP_SCALE_DRIFT" in warnings and status != "failed":
        return "PROP_SCALE_DRIFT", (210, 170, 40)
    if reason == "PROP_MISSING" or (status == "failed" and reason != "PROP_OFF_MODEL"):
        return "PROP_MISSING", (180, 40, 40)
    if reason == "PROP_OFF_MODEL":
        return "PROP_OFF_MODEL", (180, 40, 40)
    if status == "skipped" or reason == "PROP_QA_UNAVAILABLE":
        return "SKIPPED", (120, 120, 120)
    if status == "passed" or reason == "OK":
        return "OK", (40, 150, 70)
    return "SKIPPED", (120, 120, 120)


def _paste(canvas: bytearray, canvas_w: int, frame: bytes, x: int, y: int, width: int, height: int) -> None:
    for row in range(height):
        src = row * width * 3
        dst = ((y + row) * canvas_w + x) * 3
        canvas[dst:dst + width * 3] = frame[src:src + width * 3]


def _draw_box(buf: bytearray, width: int, height: int, bbox: list[Any], color: tuple[int, int, int]) -> None:
    if len(bbox) < 4:
        return
    x0, y0, x1, y1 = (int(float(v)) for v in bbox[:4])
    _rect(buf, width, height, x0, y0, max(1, x1 - x0), 2, color)
    _rect(buf, width, height, x0, y1 - 2, max(1, x1 - x0), 2, color)
    _rect(buf, width, height, x0, y0, 2, max(1, y1 - y0), color)
    _rect(buf, width, height, x1 - 2, y0, 2, max(1, y1 - y0), color)


def make_prop_review(out_dir: str | Path, board: dict[str, Any], manifest: dict[str, Any]) -> Path | None:
    """Write prop-review.png: reference, boxed keyframe, crop, and status."""
    out = Path(out_dir)
    records = manifest.get("keyframes") if isinstance(manifest.get("keyframes"), dict) else {}
    rows: list[tuple[str, str, Path | None, Path | None, dict[str, Any] | None]] = []
    storyboard_dir = out.parent
    bible_file = None
    declared = board.get("props_bible")
    if isinstance(declared, str) and declared.strip():
        candidate = Path(declared)
        bible_file = candidate if candidate.is_absolute() else storyboard_dir / candidate
    if bible_file is None or not bible_file.is_file():
        for candidate in (storyboard_dir / "props.json", storyboard_dir / "props" / "props.json"):
            if candidate.is_file():
                bible_file = candidate
                break
    bible_props: dict[str, Any] = {}
    if bible_file is not None and bible_file.is_file():
        try:
            from opsis.schema import load_props_bible_doc

            bible, _warnings = load_props_bible_doc(json.loads(bible_file.read_text(encoding="utf-8")))
            bible_props = bible.get("props") if isinstance(bible.get("props"), dict) else {}
        except Exception:  # noqa: BLE001
            bible_props = {}
    for shot in board.get("shots") or []:
        if not isinstance(shot, dict):
            continue
        sid = str(shot.get("id") or "")
        props = shot.get("props") if isinstance(shot.get("props"), list) else []
        gate = (records.get(sid) or {}).get("prop_qa") if isinstance(records.get(sid), dict) else None
        results = list((gate or {}).get("results") or []) if isinstance(gate, dict) else []
        if not props and not results:
            continue
        by_id = {str(item.get("prop_id")): item for item in results if isinstance(item, dict)}
        declared_ids = [str(item.get("id")) for item in props if isinstance(item, dict) and item.get("id")]
        if not declared_ids:
            declared_ids = list(by_id)
        for prop_id in declared_ids:
            prop = bible_props.get(prop_id) if isinstance(bible_props.get(prop_id), dict) else {}
            ref = None
            refs = prop.get("canonical_refs") if isinstance(prop.get("canonical_refs"), list) else []
            if refs and bible_file is not None:
                first = refs[0]
                rel = first.get("path") if isinstance(first, dict) else first
                if rel:
                    path = Path(str(rel))
                    ref = path if path.is_absolute() else bible_file.parent / path
            keyframe = out / f"{sid}.png"
            rows.append((sid, prop_id, ref if ref and ref.is_file() else None, keyframe if keyframe.is_file() else None, by_id.get(prop_id)))
    if not rows:
        return None
    cell_w, cell_h, bar, gap = 160, 90, 22, 6
    columns = 4
    canvas_w = gap + columns * (cell_w + gap)
    canvas_h = gap + len(rows) * (cell_h + bar + gap)
    canvas = bytearray(bytes(BG) * (canvas_w * canvas_h))
    for index, (sid, prop_id, ref, keyframe, result) in enumerate(rows):
        y = gap + index * (cell_h + bar + gap)
        ref_frame = _decode(Tile(prop_id, ref, "image"), cell_w, cell_h)
        key_frame = bytearray(_decode(Tile(sid, keyframe, "image"), cell_w, cell_h))
        bbox = (result or {}).get("bbox") if isinstance(result, dict) else None
        if isinstance(bbox, list):
            _draw_box(key_frame, cell_w, cell_h, bbox, (240, 210, 40))
        crop_frame = bytes(key_frame)
        badge, color = _badge_for(result if isinstance(result, dict) else None)
        badge_frame = bytearray(bytes(color) * (cell_w * cell_h))
        badge_scale = 1 if len(badge) > 12 else 2
        _bitmap_text(badge_frame, cell_w, cell_h, 6, 36, badge, badge_scale)
        frames = [ref_frame, bytes(key_frame), crop_frame, bytes(badge_frame)]
        for col, frame in enumerate(frames):
            x = gap + col * (cell_w + gap)
            _paste(canvas, canvas_w, frame, x, y, cell_w, cell_h)
        _bitmap_text(canvas, canvas_w, canvas_h, gap, y + cell_h + 4, f"{sid} {prop_id}"[:40], 1)
    dest = out / "prop-review.png"
    tmp = dest.with_name("prop-review.tmp.png")
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{canvas_w}x{canvas_h}", "-i", "-",
            "-frames:v", "1", "-f", "image2", str(tmp),
        ],
        input=bytes(canvas), check=False, capture_output=True, timeout=120,
    )
    if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip() or "ffmpeg failed to write prop review")
    os.replace(tmp, dest)
    return dest


def make_contact_sheet(
    target: str | Path,
    *,
    out: str | Path | None = None,
    cols: int = 4,
    tile_width: int = 416,
    storyboard: str | Path | None = None,
    manifest: dict[str, Any] | None = None,
    board: dict[str, Any] | None = None,
) -> Path:
    tiles, root = collect_tiles(target, storyboard=storyboard, manifest=manifest, board=board)
    aspect = 16 / 9
    if board is None and Path(target).is_dir():
        r, _, mp = _layout(Path(target))
        board = _discover_board(r, manifest if manifest is not None else read_manifest(mp), storyboard)
    if board and board.get("width") and board.get("height"):
        aspect = float(board["width"]) / float(board["height"])
    dest = Path(out) if out is not None else root / "contact-sheet.jpg"
    return render_tiles(tiles, dest, cols=cols, tile_width=tile_width, aspect=aspect)


def auto_contact_sheet(
    manifest: dict[str, Any],
    target: str | Path,
    out_dir: str | Path,
    *,
    board: dict[str, Any] | None = None,
    clips: dict[str, Path] | None = None,
) -> None:
    """Add a contact sheet to a manifest; never fail the render that produced it."""
    try:
        dest = Path(out_dir) / "contact-sheet.jpg"
        if clips is not None and board is not None:
            tiles: list[Tile] = []
            failed = {str(s) for s in manifest.get("failed_shots") or []}
            latest_by_shot: dict[str, dict] = {}
            for attempt in manifest.get("attempts") or []:
                if not isinstance(attempt, dict) or not attempt.get("shot_id"):
                    continue
                sid_a = str(attempt["shot_id"])
                prev = latest_by_shot.get(sid_a)
                if prev is None or int(attempt.get("attempt") or 0) >= int(prev.get("attempt") or 0):
                    latest_by_shot[sid_a] = attempt
            for shot in board["shots"]:
                sid = str(shot["id"])
                clip = clips.get(sid)
                duration = 0.0
                bad = sid in failed or clip is None
                latest = latest_by_shot.get(sid) or {}
                warn_codes = list(latest.get("warnings") or ((latest.get("qa_stats") or {}).get("warnings") or []))
                warn = (not bad) and "LOW_MOTION" in warn_codes
                if clip is not None:
                    try:
                        duration = _duration(Path(clip))
                    except ValueError:
                        clip = None
                        bad = True
                        warn = False
                tiles.append(Tile(sid, Path(clip) if clip is not None else None, "video", duration / 2.0, bad, warn))
            aspect = float(board.get("width") or 16) / float(board.get("height") or 9)
            render_tiles(tiles, dest, aspect=aspect)
        else:
            make_contact_sheet(target, out=dest, manifest=manifest, board=board)
        outputs = manifest.setdefault("outputs", {})
        outputs["contact_sheet"] = safe_relpath(dest, Path(out_dir))
        manifest.pop("contact_sheet_warning", None)
    except Exception as exc:  # noqa: BLE001 - review artifact must never fail a render
        outputs = manifest.setdefault("outputs", {})
        outputs.pop("contact_sheet", None)
        message = redact_text(str(exc))[:300]
        manifest["contact_sheet_warning"] = message
        print(f"[opsis] warning: contact sheet not generated: {message}", file=sys.stderr, flush=True)
