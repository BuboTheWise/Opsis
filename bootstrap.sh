#!/usr/bin/env bash
# Opsis one-command setup.
#   ./bootstrap.sh [--profile 24gb-3090|16gb|plan-only] [--dry-run] [--skip-models] [--install-dir DIR] [--no-sys-deps] [--help]
set -euo pipefail

PROFILE="24gb-3090"
DRY_RUN=0
SKIP_MODELS=0
NO_SYS_DEPS=0
INSTALL_DIR=""

usage() {
  sed -n '2,3p' "$0"
  cat <<'EOF'
Profiles:
  24gb-3090   Primary target. WanGP plus Wan 2.2 TI2V-5B and A14B FP8 / 4-step LoRA.
  16gb        TI2V-5B with CPU offload. Planning and draft renders.
  plan-only   Print the plan and exit without changing the machine.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="${2:-}"
      shift 2
      ;;
    --profile=*)
      PROFILE="${1#*=}"
      shift
      ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-models) SKIP_MODELS=1; shift ;;
    --no-sys-deps) NO_SYS_DEPS=1; shift ;;
    --install-dir)
      INSTALL_DIR="${2:-}"
      shift 2
      ;;
    --install-dir=*)
      INSTALL_DIR="${1#*=}"
      shift
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

case "$PROFILE" in
  24gb-3090|16gb|plan-only) ;;
  *) echo "unknown profile: $PROFILE" >&2; exit 2 ;;
esac

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ -z "$INSTALL_DIR" ]]; then
  INSTALL_DIR="$REPO_DIR"
fi

say() { printf '%s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

run_root() {
  if [[ $(id -u) -eq 0 ]]; then
    "$@"
  elif have sudo; then
    sudo "$@"
  else
    say "[!!] root privileges (sudo) required to run: $*"
    return 1
  fi
}

detect_distro() {
  if have pacman; then
    echo "arch"
  elif have apt-get; then
    echo "debian"
  elif have dnf; then
    echo "fedora"
  elif have zypper; then
    echo "suse"
  else
    echo "unknown"
  fi
}

install_sys_deps() {
  local missing=()
  have git || missing+=(git)
  have python3 || missing+=(python3)
  have ffmpeg || missing+=(ffmpeg)
  have ffprobe || missing+=(ffmpeg)
  if [[ ${#missing[@]} -eq 0 ]]; then
    say "[ok] system dependencies present (git, python3, ffmpeg)"
    return 0
  fi
  if [[ $DRY_RUN -eq 1 || "$PROFILE" == "plan-only" ]]; then
    say "[..] would install missing system dependencies: ${missing[*]}"
    return 0
  fi
  say "[..] installing missing system dependencies: ${missing[*]}"
  local distro
  distro="$(detect_distro)"
  case "$distro" in
    arch) run_root pacman -Sy --noconfirm --needed git python ffmpeg ;;
    debian)
      run_root apt-get update -qq
      run_root apt-get install -y git python3 python3-venv ffmpeg
      ;;
    fedora) run_root dnf install -y git python3 ffmpeg ;;
    suse) run_root zypper --non-interactive install git python3 ffmpeg ;;
    *)
      say "[!!] unsupported package manager; install git, python3, and ffmpeg manually"
      return 1
      ;;
  esac
}

check_nvidia() {
  if have nvidia-smi; then
    local line
    line="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)"
    if [[ -n "$line" ]]; then
      say "[ok] NVIDIA GPU: $line"
      return 0
    fi
  fi
  say "[!!] nvidia-smi not available or no NVIDIA GPU detected; continuing (mock backend and dry-run still work)"
}

DISTRO="$(detect_distro)"
say "Opsis bootstrap (profile: $PROFILE, distro: $DISTRO, dry-run: $DRY_RUN, skip-models: $SKIP_MODELS)"
say "[..] install dir: $INSTALL_DIR"

if [[ "$PROFILE" == "plan-only" ]]; then
  say "[..] plan-only: no packages, clones, or model downloads will run"
  say "  1. detect OS and check NVIDIA driver / CUDA via nvidia-smi"
  say "  2. verify git, python3, ffmpeg"
  say "  3. create $INSTALL_DIR/.venv and install opsis"
  say "  4. clone WanGP into $INSTALL_DIR/engines/Wan2GP at the commit in pins.json"
  say "  5. optionally prefetch Apache 2.0 Wan 2.2 weights"
  say "  6. run opsis doctor --json"
  check_nvidia
  exit 0
fi

check_nvidia

if [[ $NO_SYS_DEPS -eq 0 ]]; then
  install_sys_deps || say "[!!] continuing despite system-dependency install issue"
fi

PIN_COMMIT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["engine"]["commit"])' "$REPO_DIR/pins.json")"
WANGP_URL="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["engine"]["url"])' "$REPO_DIR/pins.json")"

if [[ $DRY_RUN -eq 1 ]]; then
  say "[..] would create venv at $INSTALL_DIR/.venv"
  say "[..] would install opsis editable from $REPO_DIR"
  say "[..] would clone $WANGP_URL into $INSTALL_DIR/engines/Wan2GP and checkout $PIN_COMMIT"
  if [[ $SKIP_MODELS -eq 1 ]]; then
    say "[..] would skip model prefetch (--skip-models)"
  else
    say "[..] would prefetch Apache 2.0 Wan 2.2 weights for profile $PROFILE via huggingface-cli"
  fi
  say "[..] would run opsis doctor --json"
  say "[ok] dry-run complete; no changes made"
  exit 0
fi

mkdir -p "$INSTALL_DIR"
if [[ ! -d "$INSTALL_DIR/.venv" ]]; then
  if have uv; then
    uv venv "$INSTALL_DIR/.venv"
  else
    python3 -m venv "$INSTALL_DIR/.venv"
  fi
fi
PY="$INSTALL_DIR/.venv/bin/python"
if have uv; then
  uv pip install --python "$PY" -e "$REPO_DIR"
else
  "$PY" -m pip install -e "$REPO_DIR"
fi

mkdir -p "$INSTALL_DIR/engines"
if [[ ! -d "$INSTALL_DIR/engines/Wan2GP/.git" ]]; then
  say "[..] cloning WanGP ..."
  git clone "$WANGP_URL" "$INSTALL_DIR/engines/Wan2GP"
fi
git -C "$INSTALL_DIR/engines/Wan2GP" fetch --depth 1 origin "$PIN_COMMIT" || true
git -C "$INSTALL_DIR/engines/Wan2GP" checkout --detach "$PIN_COMMIT"
say "[ok] WanGP pinned at $PIN_COMMIT"

if [[ -f "$INSTALL_DIR/engines/Wan2GP/requirements.txt" ]]; then
  say "[..] installing WanGP requirements into the Opsis venv ..."
  if have uv; then
    uv pip install --python "$PY" -r "$INSTALL_DIR/engines/Wan2GP/requirements.txt" || say "[!!] WanGP requirements install failed; retry after checking CUDA wheels"
  else
    "$PY" -m pip install -r "$INSTALL_DIR/engines/Wan2GP/requirements.txt" || say "[!!] WanGP requirements install failed; retry after checking CUDA wheels"
  fi
fi

if [[ $SKIP_MODELS -eq 0 ]]; then
  if ! have huggingface-cli && [[ ! -x "$INSTALL_DIR/.venv/bin/huggingface-cli" ]]; then
    if have uv; then
      uv pip install --python "$PY" "huggingface_hub[cli]" || true
    else
      "$PY" -m pip install "huggingface_hub[cli]" || true
    fi
  fi
  HF="$INSTALL_DIR/.venv/bin/huggingface-cli"
  if [[ ! -x "$HF" ]]; then
    HF="$(command -v huggingface-cli || true)"
  fi
  if [[ -z "${HF}" ]]; then
    say "[!!] huggingface-cli not available; skip model prefetch or install huggingface_hub"
  else
    mkdir -p "$INSTALL_DIR/models"
    mapfile -t MODEL_REPOS < <(python3 -c '
import json, sys
pins = json.load(open(sys.argv[1]))
profile = sys.argv[2]
for name, spec in pins["models"].items():
    if profile in spec.get("profiles", []) and not spec.get("optional"):
        print(spec["repo"])
' "$REPO_DIR/pins.json" "$PROFILE")
    for repo in "${MODEL_REPOS[@]}"; do
      dest="$INSTALL_DIR/models/${repo//\//--}"
      say "[..] prefetch $repo"
      "$HF" download "$repo" --local-dir "$dest" || say "[!!] prefetch failed for $repo"
    done
  fi
else
  say "[ok] skipped model prefetch"
fi

mkdir -p "${HOME}/.local/bin"
ln -sf "$INSTALL_DIR/.venv/bin/opsis" "${HOME}/.local/bin/opsis"
say "[ok] linked opsis into the user local bin directory"

say ""
say "Environment check:"
"$INSTALL_DIR/.venv/bin/opsis" doctor --json || true
say "Ready. Run: opsis doctor && opsis storyboard --help"
