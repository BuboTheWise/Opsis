"""Repo-wide OPSEC hygiene.

Forbidden tokens are stored as SHA-256 digests so this public test does not
itself spell private hostnames, personal names, or disallowed model families.
The public account mailbox local-part is allowed.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_HASHES = {
    "52518386cc33022de894fa0af047bd62666a63c2a6a6e86650e26955058c5acf",
    "4417a30dc8c6b53f5e2e2b9051159348036017f9061e8ace1f966a1ab58fbedd",
    "7f163d157820be32f03612bf4296e03f8da563833c3bc076dda70cbca365a1f0",
    "d2c39ab9a8c5a2dfe6708f1a74112183b7d27eeb6084ee3e858c36b0335cf2b8",
    "550e1acf0ff35eed6e7aeb36036e8ad8a3b45a3a3b9715a49d00890c733f57bc",
    "31a85cdd2fb97ee7734de3e52e1a395e5bff92142e7d4e42076676cab647a440",
    "084328c53a9de563b83b23b6f500521ff442af7cfe60f104574c2c8cce22cf2a",
    "146bcf4317de847915ebbf90bf94e864b55df6ef9add0f779d107587f511d315",
    "11ea7fdb4a573453cebb5922f553ecc86ab9d204563388926336da36a7562490",
    "bbdefa2950f49882f295b1285d4fa9dec45fc4144bfb07ee6acc68762d12c2e3",
    "3d59f7548e1af2151b64135003ce63c0a484c26b9b8b166a7b1c1805ec34b00a",
    "ea3bd73e2b506e00527232b3ed743c066da83a8e3066f62a71e75eb9b4aa1db6",
}

HOME_RE = re.compile(r"/home/(?!<user>)\w+", re.IGNORECASE)
IP_RE = re.compile(r"\b(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+)\b")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
SKIP_DIRS = {".git", ".venv", ".pytest_cache", "__pycache__", "engines", "models"}
SKIP_SUFFIXES = {".png", ".jpg", ".mp4", ".wav", ".pyc"}


def _digest(token: str) -> str:
    return hashlib.sha256(token.lower().encode("utf-8")).hexdigest()


def test_repo_wide_opsec_clean() -> None:
    violations: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if HOME_RE.search(text):
            violations.append(f"{path.relative_to(REPO_ROOT)}: real home path")
        if IP_RE.search(text):
            violations.append(f"{path.relative_to(REPO_ROOT)}: private IP")
        for match in TOKEN_RE.finditer(text):
            token = match.group(0)
            digest = _digest(token)
            tail = text[match.end():match.end() + 12].lower()
            prefix = text[max(0, match.start() - 9):match.start()].lower()
            if digest == "146bcf4317de847915ebbf90bf94e864b55df6ef9add0f779d107587f511d315" and tail.startswith(".the.wise"):
                continue
            if digest == "ea3bd73e2b506e00527232b3ed743c066da83a8e3066f62a71e75eb9b4aa1db6" and prefix.endswith("build_"):
                continue
            # Owner-approved shared config directory under .config
            window = text[max(0, match.start() - 80):match.end() + 80].lower()
            if "config" in window and ("paths.toml" in window or "notify.toml" in window):
                continue
            if digest in FORBIDDEN_HASHES:
                violations.append(f"{path.relative_to(REPO_ROOT)}: forbidden token")
    assert violations == [], "OPSEC violations found:\n" + "\n".join(violations)
