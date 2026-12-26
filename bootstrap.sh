#!/usr/bin/env bash
# Opsis one-command setup.
#   ./bootstrap.sh [--profile NAME] [--gpu INDEX] [--list-profiles] [--dry-run] [--skip-models] [--install-dir DIR] [--no-sys-deps] [--help]
set -euo pipefail

PROFILE=""
GPU=""
PROFILE_SET=0
GPU_SET=0
LIST_PROFILES=0
DRY_RUN=0
SKIP_MODELS=0
NO_SYS_DEPS=0
INSTALL_DIR=""
PLAN_ONLY=0

usage() {
  cat <<'EOF'
Opsis one-command setup.
  ./bootstrap.sh [--profile NAME] [--gpu INDEX] [--list-profiles] [--dry-run] [--skip-models] [--install-dir DIR] [--no-sys-deps] [--help]

By default the installer detects GPUs and selects the highest-VRAM supported GPU.
Override with --profile and/or --gpu, or with OPSIS_PROFILE and OPSIS_GPU.

Profiles:
  auto              Detect GPUs and choose a profile (default).
  nvidia-24g        NVIDIA >= 22 GB VRAM. CUDA PyTorch. Wan 2.2 14B FP8 / I2V / S2V. MMGP 3/4.
  nvidia-16g        NVIDIA 14-21 GB VRAM. CUDA PyTorch. Quantized 14B or 5B, heavier offload.
  nvidia-12g        NVIDIA 8-13 GB VRAM. CUDA PyTorch. Wan 2.2 TI2V-5B, aggressive offload.
  amd-rocm-24g      Discrete AMD ROCm >= 20 GB VRAM. ROCm PyTorch. Wan 2.2 14B / 5B.
  amd-rocm-16g      Discrete AMD ROCm 12-19 GB VRAM. ROCm PyTorch. TI2V-5B or offloaded 14B.
  bc250-16g         AMD BC-250 / Cyan Skillfish gfx1013, 16 GB unified memory. ROCm PyTorch. TI2V-5B.
  cpu-orchestrator  No CUDA/ROCm GPU. Lightweight storyboard, QA, assemble, and remote handoff.
  24gb-3090         Alias of nvidia-24g.
  16gb              Alias of nvidia-16g.
  plan-only         Print the plan and exit without changing the machine.

  --list-profiles   Print profiles, detected GPUs, and the selected profile, then exit.
  --gpu INDEX       Select a detected GPU by the index printed in the GPU list.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="${2:-}"
      PROFILE_SET=1
      shift 2
      ;;
    --profile=*)
      PROFILE="${1#*=}"
      PROFILE_SET=1
      shift
      ;;
    --gpu)
      GPU="${2:-}"
      GPU_SET=1
      shift 2
      ;;
    --gpu=*)
      GPU="${1#*=}"
      GPU_SET=1
      shift
      ;;
    --list-profiles) LIST_PROFILES=1; shift ;;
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

opsis_python() {
  if [[ -x "$INSTALL_DIR/.venv/bin/python" ]]; then
    echo "$INSTALL_DIR/.venv/bin/python"
  else
    echo "python3"
  fi
}

run_hardware() {
  local py
  py="$(opsis_python)"
  PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$py" -m opsis.hardware "$@"
}

resolve_hardware() {
  local args=(resolve --shell)
  if [[ $PROFILE_SET -eq 1 && -n "$PROFILE" && "$PROFILE" != "auto" && "$PROFILE" != "plan-only" ]]; then
    args+=(--profile "$PROFILE")
  fi
  if [[ $GPU_SET -eq 1 && -n "$GPU" ]]; then
    args+=(--gpu "$GPU")
  fi
  if [[ $DRY_RUN -eq 0 && $LIST_PROFILES -eq 0 && $PLAN_ONLY -eq 0 ]]; then
    args+=(--write-config)
  fi
  run_hardware "${args[@]}"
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
  if [[ $DRY_RUN -eq 1 || $PLAN_ONLY -eq 1 ]]; then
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

print_detection() {
  say "[..] detected GPUs:"
  if [[ -z "${OPSIS_RESOLVED_GPU_LINES:-}" ]]; then
    say "  (none)"
  else
    while IFS= read -r line; do
      [[ -n "$line" ]] && say "  $line"
    done <<< "$OPSIS_RESOLVED_GPU_LINES"
  fi
  say "[ok] selected profile: $OPSIS_RESOLVED_PROFILE (gpu_index: ${OPSIS_RESOLVED_GPU:-none}, backend: $OPSIS_RESOLVED_BACKEND, source: $OPSIS_RESOLVED_SOURCE)"
  if [[ -n "${OPSIS_RESOLVED_ENV:-}" ]]; then
    say "[..] device env: $OPSIS_RESOLVED_ENV"
  fi
  if [[ "${OPSIS_RESOLVED_MULTI:-0}" == "1" ]]; then
    say "[..] multiple GPUs detected. Override with --profile <name> and/or --gpu <index>, or OPSIS_PROFILE / OPSIS_GPU."
  else
    say "[..] override with --profile <name> and/or --gpu <index>, or OPSIS_PROFILE / OPSIS_GPU."
  fi
}

if [[ "$PROFILE" == "plan-only" ]]; then
  PLAN_ONLY=1
fi

if [[ $LIST_PROFILES -eq 1 ]]; then
  list_args=(list-profiles)
  if [[ $PROFILE_SET -eq 1 && -n "$PROFILE" && "$PROFILE" != "plan-only" && "$PROFILE" != "auto" ]]; then
    list_args+=(--profile "$PROFILE")
  fi
  if [[ $GPU_SET -eq 1 && -n "$GPU" ]]; then
    list_args+=(--gpu "$GPU")
  fi
  run_hardware "${list_args[@]}"
  exit $?
fi

DISTRO="$(detect_distro)"

RESOLVED=""
if ! RESOLVED="$(resolve_hardware)"; then
  echo "hardware detection failed" >&2
  exit 2
fi
eval "$RESOLVED"
PROFILE="$OPSIS_RESOLVED_PROFILE"

say "Opsis bootstrap (profile: $PROFILE, distro: $DISTRO, dry-run: $DRY_RUN, skip-models: $SKIP_MODELS)"
say "[..] install dir: $INSTALL_DIR"
print_detection

if [[ $PLAN_ONLY -eq 1 ]]; then
  say "[..] plan-only: no packages, clones, or model downloads will run"
  say "  1. detect GPUs and select a hardware profile"
  say "  2. verify git, python3, ffmpeg"
  say "  3. create $INSTALL_DIR/.venv and install opsis"
  say "  4. install the matching PyTorch wheel index, unless the profile is cpu-orchestrator"
  say "  5. clone WanGP into $INSTALL_DIR/engines/Wan2GP at the commit in pins.json, unless the profile is cpu-orchestrator"
  say "  6. optionally prefetch Apache 2.0 Wan 2.2 weights"
  say "  7. write the resolved selection to the Opsis config"
  say "  8. run opsis doctor --json"
  exit 0
fi

if [[ $NO_SYS_DEPS -eq 0 ]]; then
  install_sys_deps || say "[!!] continuing despite system-dependency install issue"
fi

PIN_COMMIT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["engine"]["commit"])' "$REPO_DIR/pins.json")"
WANGP_URL="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["engine"]["url"])' "$REPO_DIR/pins.json")"

if [[ $DRY_RUN -eq 1 ]]; then
  say "[..] would create venv at $INSTALL_DIR/.venv"
  say "[..] would install opsis editable from $REPO_DIR"
  if [[ "${OPSIS_RESOLVED_INSTALL_TORCH}" == "1" ]]; then
    say "[..] would install PyTorch ($OPSIS_RESOLVED_TORCH) from $OPSIS_RESOLVED_TORCH_INDEX"
  else
    say "[..] would skip CUDA/ROCm PyTorch wheels for profile $PROFILE"
  fi
  if [[ "${OPSIS_RESOLVED_INSTALL_WANGP}" == "1" ]]; then
    say "[..] would clone $WANGP_URL into $INSTALL_DIR/engines/Wan2GP and checkout $PIN_COMMIT"
  else
    say "[..] would skip WanGP clone for profile $PROFILE"
  fi
  if [[ $SKIP_MODELS -eq 1 || "${OPSIS_RESOLVED_PREFETCH}" != "1" ]]; then
    say "[..] would skip model prefetch"
  else
    say "[..] would prefetch Apache 2.0 Wan 2.2 weights for profile $PROFILE via huggingface-cli"
  fi
  say "[..] would write resolved profile, gpu_index, backend, and device_env to the Opsis config"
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

if [[ "${OPSIS_RESOLVED_INSTALL_TORCH}" == "1" && -n "${OPSIS_RESOLVED_TORCH_INDEX}" ]]; then
  say "[..] installing PyTorch ($OPSIS_RESOLVED_TORCH) from $OPSIS_RESOLVED_TORCH_INDEX"
  if have uv; then
    uv pip install --python "$PY" torch torchvision torchaudio --index-url "$OPSIS_RESOLVED_TORCH_INDEX" || say "[!!] PyTorch install failed; retry with the $OPSIS_RESOLVED_TORCH wheel index"
  else
    "$PY" -m pip install torch torchvision torchaudio --index-url "$OPSIS_RESOLVED_TORCH_INDEX" || say "[!!] PyTorch install failed; retry with the $OPSIS_RESOLVED_TORCH wheel index"
  fi
else
  say "[ok] skipped CUDA/ROCm PyTorch wheels for profile $PROFILE"
fi

if [[ "${OPSIS_RESOLVED_INSTALL_WANGP}" == "1" ]]; then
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
      uv pip install --python "$PY" -r "$INSTALL_DIR/engines/Wan2GP/requirements.txt" || say "[!!] WanGP requirements install failed; retry after checking the PyTorch wheel index"
    else
      "$PY" -m pip install -r "$INSTALL_DIR/engines/Wan2GP/requirements.txt" || say "[!!] WanGP requirements install failed; retry after checking the PyTorch wheel index"
    fi
  fi
else
  say "[ok] skipped WanGP for profile $PROFILE"
fi

if [[ $SKIP_MODELS -eq 0 && "${OPSIS_RESOLVED_PREFETCH}" == "1" ]]; then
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
small = {"nvidia-12g", "nvidia-16g", "amd-rocm-16g", "bc250-16g", "16gb"}
aliases = {
    "nvidia-24g": "24gb-3090",
    "nvidia-16g": "16gb",
    "nvidia-12g": "16gb",
    "amd-rocm-24g": "24gb-3090",
    "amd-rocm-16g": "16gb",
    "bc250-16g": "16gb",
}
wanted = {profile, aliases.get(profile, profile)}
for name, spec in pins["models"].items():
    profiles = set(spec.get("profiles", []))
    if profiles & wanted and not spec.get("optional"):
        if profile in small and name != "wan2.2-ti2v-5b":
            continue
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

say "[ok] wrote resolved hardware selection to the Opsis config"

mkdir -p "${HOME}/.local/bin"
ln -sf "$INSTALL_DIR/.venv/bin/opsis" "${HOME}/.local/bin/opsis"
say "[ok] linked opsis into the user local bin directory"

say ""
say "Environment check:"
"$INSTALL_DIR/.venv/bin/opsis" doctor --json || true
say "Ready. Run: opsis doctor && opsis storyboard --help"
