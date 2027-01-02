"""Discover Opsis, Melos, WanGP, and project roots without assuming install paths.

Resolution order for each root:
  1. Environment variables OPSIS_HOME, MELOS_HOME, PITHOS_MUSIC_HOME
  2. Shared config ~/.config/bubo/paths.toml (created on first run)
  3. Installed package / editable checkout location
  4. Bounded search of ~/Desktop and ~ for a marker file
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

CONFIG_REL = Path(".config") / "bubo" / "paths.toml"
SEARCH_MAX_DEPTH = 3
SEARCH_MAX_DIRS = 400
SKIP_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".cache",
    ".local",
    "engines",
    "models",
}

MARKERS = {
    "opsis_home": ("bootstrap.sh", "skills/opsis/SKILL.md"),
    "melos_home": ("skills/melos/SKILL.md",),
    "pithos_music_home": ("skills/pithos/SKILL.md", "src/pithos/__init__.py"),
}


def config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg).expanduser() / "bubo" / "paths.toml"
    return Path.home() / CONFIG_REL


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8")
    try:
        import tomllib
    except ImportError:  # pragma: no cover - py3.10
        return _parse_simple_toml(text)
    try:
        data = tomllib.loads(text)
    except Exception:  # noqa: BLE001 - a broken config should not crash discovery
        return {}
    return data if isinstance(data, dict) else {}


def _parse_simple_toml(text: str) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("[") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            items = []
            inner = value[1:-1].strip()
            if inner:
                for part in inner.split(","):
                    items.append(part.strip().strip("\"'"))
            data[key] = items
        else:
            data[key] = value.strip("\"'")
    return data


def _write_toml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Shared local path map for Opsis, Melos, and related tools.",
        "# Created by opsis where. Edit values if discovery picked the wrong checkout.",
        "# Schema:",
        "#   opsis_home, melos_home, pithos_music_home, wangp_dir: absolute directories",
        "#   project_roots: list of directories that may contain shots.json",
        "",
    ]
    for key in ("opsis_home", "melos_home", "pithos_music_home", "wangp_dir"):
        value = data.get(key)
        if value:
            lines.append(f'{key} = "{value}"')
    roots = data.get("project_roots") or []
    if roots:
        rendered = ", ".join(f'"{item}"' for item in roots)
        lines.append(f"project_roots = [{rendered}]")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _is_opsis_home(path: Path) -> bool:
    return (path / "bootstrap.sh").is_file() and (path / "skills" / "opsis" / "SKILL.md").is_file()


def _is_melos_home(path: Path) -> bool:
    return (path / "skills" / "melos" / "SKILL.md").is_file()


def _is_pithos_home(path: Path) -> bool:
    return (path / "skills" / "pithos" / "SKILL.md").is_file() or (path / "src" / "pithos" / "__init__.py").is_file()


def _package_opsis_home() -> Path | None:
    here = Path(__file__).resolve()
    for parent in [Path.cwd(), *here.parents]:
        if _is_opsis_home(parent):
            return parent
    return None


def _package_melos_home() -> Path | None:
    try:
        import melos as _melos
    except Exception:  # noqa: BLE001 - Melos is optional
        return None
    pkg = Path(_melos.__file__).resolve()
    for parent in pkg.parents:
        if _is_melos_home(parent):
            return parent
    return None


def _bounded_search(marker_check, roots: list[Path]) -> Path | None:
    seen = 0
    for root in roots:
        if not root.is_dir():
            continue
        stack: list[tuple[Path, int]] = [(root, 0)]
        while stack:
            current, depth = stack.pop()
            seen += 1
            if seen > SEARCH_MAX_DIRS:
                return None
            try:
                if marker_check(current):
                    return current.resolve()
            except OSError:
                continue
            if depth >= SEARCH_MAX_DEPTH:
                continue
            try:
                children = list(current.iterdir())
            except OSError:
                continue
            for child in children:
                if not child.is_dir():
                    continue
                if child.name in SKIP_DIR_NAMES or child.name.startswith("."):
                    continue
                stack.append((child, depth + 1))
    return None


def _search_roots() -> list[Path]:
    home = Path.home()
    roots = []
    desktop = home / "Desktop"
    if desktop.is_dir():
        roots.append(desktop)
    roots.append(home)
    return roots


def _existing_dir(value: str | Path | None) -> Path | None:
    if not value:
        return None
    path = Path(str(value)).expanduser()
    try:
        resolved = path.resolve()
    except OSError:
        return None
    return resolved if resolved.is_dir() else None


def _pick(env_name: str, config: dict[str, Any], config_key: str, package_fn, marker_fn) -> tuple[Path | None, str | None]:
    env_val = _existing_dir(os.environ.get(env_name))
    if env_val is not None:
        return env_val, f"env:{env_name}"
    cfg_val = _existing_dir(config.get(config_key) if isinstance(config.get(config_key), str) else None)
    if cfg_val is not None:
        return cfg_val, "config"
    packaged = package_fn()
    if packaged is not None:
        return packaged.resolve(), "package"
    found = _bounded_search(marker_fn, _search_roots())
    if found is not None:
        return found, "search"
    return None, None


def _read_version_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("__version__"):
            return line.split("=", 1)[1].strip().strip("\"'")
        if line.startswith("version") and "=" in line and "min_cli" not in line:
            return line.split("=", 1)[1].strip().strip("\"'")
    return None


def skill_min_cli_version(opsis_home: Path | None) -> str | None:
    candidates = []
    if opsis_home is not None:
        candidates.append(opsis_home / "skills" / "opsis" / "SKILL.md")
    here = Path(__file__).resolve()
    candidates.append(here.parents[2] / "skills" / "opsis" / "SKILL.md")
    for path in candidates:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            continue
        end = text.find("\n---", 3)
        front = text[3:end] if end > 0 else text[3:400]
        for line in front.splitlines():
            if line.strip().startswith("min_cli_version:"):
                return line.split(":", 1)[1].strip().strip("\"'")
    return None


def _version_tuple(value: str | None) -> tuple[int, ...]:
    if not value:
        return tuple()
    parts = []
    for piece in str(value).split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts)


def check_cli_version(opsis_home: Path | None) -> dict[str, Any]:
    from opsis import __version__ as cli_version

    min_version = skill_min_cli_version(opsis_home)
    checkout_version = None
    editable = False
    if opsis_home is not None:
        checkout_version = _read_version_file(opsis_home / "src" / "opsis" / "__init__.py") or _read_version_file(
            opsis_home / "pyproject.toml"
        )
        pkg = Path(__file__).resolve()
        editable = (opsis_home / "src" / "opsis") in pkg.parents or pkg.parent == (opsis_home / "src" / "opsis")
    stale = bool(
        opsis_home is not None
        and not editable
        and checkout_version
        and checkout_version != cli_version
    )
    too_old = bool(min_version and _version_tuple(cli_version) < _version_tuple(min_version))
    update = None
    if opsis_home is not None:
        update = (
            f"cd {fish_quote(str(opsis_home))}; and git pull; and python -m pip install -e ."
        )
    ok = not too_old and not stale
    error = None
    if too_old:
        error = (
            f"Installed opsis {cli_version} is older than skill min_cli_version {min_version}. "
            f"Update with: {update}"
        )
    elif stale:
        error = (
            f"Stale non-editable install {cli_version} differs from checkout {checkout_version}. "
            f"Update with: {update}"
        )
    return {
        "ok": ok,
        "cli_version": cli_version,
        "skill_min_cli_version": min_version,
        "checkout_version": checkout_version,
        "editable_install": editable,
        "stale_install": stale,
        "update_command": update,
        "error": error,
    }


def discover_paths(*, create_config: bool = True) -> dict[str, Any]:
    cfg_file = config_path()
    config = _read_toml(cfg_file)
    sources: dict[str, str] = {}

    opsis_home, src = _pick("OPSIS_HOME", config, "opsis_home", _package_opsis_home, _is_opsis_home)
    if src:
        sources["opsis_home"] = src
    melos_home, src = _pick("MELOS_HOME", config, "melos_home", _package_melos_home, _is_melos_home)
    if src:
        sources["melos_home"] = src
    pithos_home, src = _pick("PITHOS_MUSIC_HOME", config, "pithos_music_home", lambda: None, _is_pithos_home)
    if src:
        sources["pithos_music_home"] = src

    wangp_dir = None
    wangp_src = None
    env_wangp = _existing_dir(os.environ.get("OPSIS_WANGP_DIR"))
    if env_wangp is not None:
        wangp_dir, wangp_src = env_wangp, "env:OPSIS_WANGP_DIR"
    elif isinstance(config.get("wangp_dir"), str):
        cfg_wangp = _existing_dir(config.get("wangp_dir"))
        if cfg_wangp is not None:
            wangp_dir, wangp_src = cfg_wangp, "config"
    if wangp_dir is None:
        from opsis.backends import find_wangp

        found = find_wangp(opsis_home)
        if found is not None:
            wangp_dir = found.parent if found.name == "wgp.py" else found
            wangp_src = "package"
    if wangp_src:
        sources["wangp_dir"] = wangp_src

    project_roots: list[str] = []
    cfg_roots = config.get("project_roots")
    if isinstance(cfg_roots, list):
        for item in cfg_roots:
            path = _existing_dir(item)
            if path is not None:
                project_roots.append(str(path))
    for candidate in (Path.cwd(), opsis_home, melos_home, pithos_home):
        if candidate is None:
            continue
        resolved = str(Path(candidate).resolve())
        if resolved not in project_roots:
            project_roots.append(resolved)

    skills_dir = None
    if opsis_home is not None:
        skills_dir = str((opsis_home / "skills").resolve())
    venv_bin = str(Path(sys.executable).resolve())

    from opsis.hardware import load_config

    hw = load_config() or {}
    render_backend = hw.get("render_backend") if isinstance(hw.get("render_backend"), str) and hw.get("render_backend") else "wangp-cli"
    if render_backend in {"wangp-cli", "wangp-mcp"}:
        engine_key = "wangp_dir"
        engine_dir = hw.get("wangp_dir") or (str(wangp_dir) if wangp_dir else None)
    elif render_backend == "comfyui":
        engine_key = "comfy_dir"
        engine_dir = hw.get("comfy_dir") if isinstance(hw.get("comfy_dir"), str) else None
    elif render_backend == "sdcpp":
        engine_key = "sdcpp_dir"
        engine_dir = hw.get("sdcpp_dir") if isinstance(hw.get("sdcpp_dir"), str) else None
    else:
        engine_key = "wangp_dir"
        engine_dir = hw.get("wangp_dir") or (str(wangp_dir) if wangp_dir else None)
    engine_path = Path(str(engine_dir)).expanduser() if engine_dir else None
    engine_missing = engine_path is None or not engine_path.is_dir()

    missing: list[str] = []
    next_actions: list[str] = []
    if opsis_home is None:
        missing.append("opsis_home")
        next_actions.append("Set OPSIS_HOME to the Opsis checkout, or install Opsis so opsis where can find bootstrap.sh.")
    if engine_missing:
        missing.append(engine_key)
        if engine_key == "wangp_dir":
            next_actions.append("WanGP was not found. Run ./bootstrap.sh from the Opsis checkout, or set OPSIS_WANGP_DIR.")
        else:
            next_actions.append(f"The {render_backend} engine directory is missing. Run ./bootstrap.sh from the Opsis checkout.")
    if melos_home is None:
        next_actions.append("Melos was not found. Set MELOS_HOME or install Melos if a song-to-video job needs it.")

    version_report = check_cli_version(opsis_home)
    if not version_report.get("ok"):
        missing.append("cli_version")
        next_actions.append(version_report.get("error") or "Update the Opsis install.")
        if version_report.get("update_command"):
            next_actions.append(version_report["update_command"])

    next_command = "opsis projects" if opsis_home is not None and version_report.get("ok") else (
        version_report.get("update_command") or "opsis doctor"
    )
    payload = {
        "ok": opsis_home is not None and bool(version_report.get("ok")),
        "opsis_home": str(opsis_home) if opsis_home else None,
        "venv_bin": venv_bin,
        "skills_dir": skills_dir,
        "wangp_dir": str(wangp_dir) if wangp_dir else None,
        "render_backend": render_backend,
        "engine_dir": str(engine_path.resolve()) if engine_path is not None and engine_path.is_dir() else (str(engine_dir) if engine_dir else None),
        "melos_home": str(melos_home) if melos_home else None,
        "pithos_music_home": str(pithos_home) if pithos_home else None,
        "project_roots": project_roots,
        "config_file": str(cfg_file),
        "sources": sources,
        "missing": missing,
        "next_actions": next_actions,
        "next_command": next_command,
        "cli_version": version_report.get("cli_version"),
        "skill_min_cli_version": version_report.get("skill_min_cli_version"),
        "checkout_version": version_report.get("checkout_version"),
        "editable_install": version_report.get("editable_install"),
        "stale_install": version_report.get("stale_install"),
        "update_command": version_report.get("update_command"),
        "version_ok": version_report.get("ok"),
    }

    if create_config and not cfg_file.is_file():
        to_write = {
            "opsis_home": payload["opsis_home"],
            "melos_home": payload["melos_home"],
            "pithos_music_home": payload["pithos_music_home"],
            "wangp_dir": payload["wangp_dir"],
            "project_roots": project_roots,
        }
        _write_toml(cfg_file, to_write)
        payload["config_created"] = True
    else:
        payload["config_created"] = False
    return payload


def list_projects(paths: dict[str, Any] | None = None) -> dict[str, Any]:
    report = paths or discover_paths(create_config=False)
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for root in report.get("project_roots") or []:
        base = Path(root)
        if not base.is_dir():
            continue
        candidates = [base / "shots.json"]
        try:
            candidates.extend(sorted(base.glob("*/shots.json")))
            candidates.extend(sorted(base.glob("*/*/shots.json")))
        except OSError:
            pass
        for shots in candidates:
            if not shots.is_file():
                continue
            key = str(shots.resolve())
            if key in seen:
                continue
            seen.add(key)
            found.append({
                "shots": key,
                "project": str(shots.parent.resolve()),
            })
    missing = []
    next_actions = []
    next_command = "opsis storyboard --audio track.mp3 --out shots.json"
    if not found:
        missing.append("shots.json")
        next_actions.append("No shots.json found under project roots. Run opsis where, then opsis storyboard.")
    else:
        next_command = f"opsis produce {found[0]['shots']} --quality draft"
    return {
        "ok": True,
        "project_roots": report.get("project_roots") or [],
        "projects": found,
        "missing": missing,
        "next_actions": next_actions,
        "next_command": next_command,
    }


_PATH_FLAGS = {
    "--out",
    "--out-dir",
    "--audio",
    "--storyboard",
    "--clips-dir",
    "--manifest",
    "--install-dir",
    "--melos-manifest",
    "--lyrics",
    "--beats",
    "--log",
    "--progress-jsonl",
    "--melos-repo",
}


def fish_quote(value: str) -> str:
    if value == "":
        return "''"
    if all(ch.isalnum() or ch in "-_./:=+" for ch in value):
        return value
    return "'" + value.replace("'", "'\\''") + "'"


def resolve_cli_token(token: str, *, prev: str | None = None) -> str:
    if token.startswith("-"):
        return token
    looks_path = (
        prev in _PATH_FLAGS
        or "/" in token
        or token.endswith((".json", ".mp4", ".wav", ".mp3", ".jpg", ".txt"))
        or Path(token).exists()
    )
    if not looks_path:
        return token
    try:
        return str(Path(token).expanduser().resolve())
    except OSError:
        return token


def human_command(argv: list[str] | None = None) -> str:
    tokens = list(argv or [])
    resolved: list[str] = ["opsis"]
    prev = None
    skip_next = False
    for token in tokens:
        if skip_next:
            skip_next = False
            prev = token
            continue
        if token == "--json":
            prev = token
            continue
        resolved.append(fish_quote(resolve_cli_token(token, prev=prev)))
        prev = token
    return " ".join(resolved)


def attach_human_fields(payload: Any, argv: list[str] | None = None) -> Any:
    if not isinstance(payload, dict):
        return payload
    out = dict(payload)
    cmd = human_command(argv)
    out.setdefault("human_command", cmd)
    verb = (argv or [None])[0] if argv else None
    if "next_command" not in out:
        actions = out.get("next_actions") or out.get("hints") or []
        if actions and isinstance(actions[0], str) and str(actions[0]).startswith("opsis "):
            out["next_command"] = actions[0]
        elif verb in {"produce", "keyframes"}:
            out["next_command"] = "opsis contact-sheet renders"
        elif verb == "where":
            out["next_command"] = "opsis projects"
        elif verb == "projects":
            out["next_command"] = "opsis produce shots.json --quality draft"
        elif verb == "agent-test":
            out["next_command"] = "opsis agent-test --backend mock --agent stub --model stub"
    if verb in {"produce", "keyframes"}:
        out.setdefault("detach_command", cmd + " &")
        out_dir = "renders"
        if argv:
            for i, token in enumerate(argv):
                if token == "--out-dir" and i + 1 < len(argv):
                    out_dir = resolve_cli_token(argv[i + 1], prev="--out-dir")
        storyboard = "shots.json"
        if argv and len(argv) > 1 and not str(argv[1]).startswith("-"):
            storyboard = resolve_cli_token(argv[1])
        out.setdefault(
            "reattach_command",
            f"opsis tui {fish_quote(storyboard)} --out-dir {fish_quote(out_dir)}",
        )
    return out


def format_where(payload: dict[str, Any]) -> str:
    rows = [
        ("opsis_home", payload.get("opsis_home")),
        ("venv_bin", payload.get("venv_bin")),
        ("skills_dir", payload.get("skills_dir")),
        ("wangp_dir", payload.get("wangp_dir")),
        ("render_backend", payload.get("render_backend")),
        ("engine_dir", payload.get("engine_dir")),
        ("melos_home", payload.get("melos_home")),
        ("pithos_music_home", payload.get("pithos_music_home")),
        ("config_file", payload.get("config_file")),
    ]
    lines = [
        "Step 1/3  resolve install roots",
        "Step 2/3  check required paths",
        f"{'path':<20} {'status':<6} value",
    ]
    required = {"opsis_home"}
    for name, value in rows:
        if value:
            status = "PASS"
        elif name in required:
            status = "FAIL"
        else:
            status = "SKIP"
        lines.append(f"{name:<20} {status:<6} {value or '-'}")
    lines.append("Step 3/3  next command to run")
    lines.append(f"next: {payload.get('next_command') or 'opsis doctor'}")
    for action in payload.get("next_actions") or []:
        lines.append(f"hint: {action}")
    return "\n".join(lines)


def format_projects(payload: dict[str, Any]) -> str:
    lines = [
        "Step 1/2  scan project roots",
        "Step 2/2  list storyboards",
        f"{'project':<40} {'status':<6} shots",
    ]
    projects = payload.get("projects") or []
    if not projects:
        lines.append(f"{'-':<40} {'FAIL':<6} no shots.json found")
    for item in projects:
        lines.append(f"{str(item.get('project') or '-'):<40} {'PASS':<6} {item.get('shots')}")
    lines.append(f"next: {payload.get('next_command') or 'opsis storyboard --audio track.mp3 --out shots.json'}")
    for action in payload.get("next_actions") or []:
        lines.append(f"hint: {action}")
    return "\n".join(lines)
