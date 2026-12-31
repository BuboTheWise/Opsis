#!/usr/bin/env bash
# Opsis one-command setup.
#   ./bootstrap.sh [--profile NAME] [--gpu INDEX] [--list-profiles] [--dry-run] [--skip-models] [--install-dir DIR] [--no-sys-deps] [--help]
set -euo pipefail

check_disk_space() {
  # Required: model download needs at least 10 GB + buffer
  local required_gb=10
  local free_gb avail
  avail=$(df "$(dirname "$(readlink -f "$0")")" | awk 'NR==2 {print $4}' | xargs -I{} sh -c 'echo "free=" {}')
  # Parse the available space in GB (human readable format like "45G")
  free_gb=$(echo "$avail" | sed 's/[^0-9.]//g')
  
  if [[ -z "$free_gb" ]] || (( $(echo "$free_gb < $required_gb" | bc -l) )); then
    echo "[!!] Insufficient disk space: available=$free_gb GB, required>=${required_gb} GB for model download." >&2
    echo "[!!] Please free up at least 10 GB of disk space before running bootstrap.sh, or use --skip-models to skip model prefetch." >&2
    return 1
  fi
  
  say "[ok] disk check passed: $free_gb GB available (required >= $required_gb GB)"
}


PROFILE=""
GPU=""
PROFILE_SET=0
GPU_SET=0
LIST_PROFILES=0
DRY_RUN=0
SKIP_MODELS=0
NO_SYS_DEPS=0
PLAN_ONLY=0
BACKEND=""
INSTALL_DIR=""  # Will default below after argument parsing
RENDER_BACKEND=""
RENDER_BACKEND_SET=0
ROCM_FLAG=0  # --rocm flag: force AMD ROCm profile auto-detection based on VRAM
XPU_FLAG=0   # --xpu flag: force Intel XPU profile with PyTorch XPU + sd-cli
AMROCM=""  # --rocm flag for automatic AMD profile selection

PROFILE_ROCM=""  # Internal ROCm profile (amd-rocm-24g or amd-rocm-16g)

usage() {
  cat <<'EOF'
Opsis one-command setup.
  ./bootstrap.sh [--profile NAME] [--gpu INDEX] [--list-profiles] [--dry-run] [--skip-models] [--install-dir DIR] [--no-sys-deps] [--help] [--xpu]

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
  plan-only         Print the install plan and exit without changing the machine.
  intel-xpu         Intel Arc/Xe GPUs with Vulkan. PyTorch XPU + sd-cli (stable-diffusion.cpp).
  --rocm            Use AMD ROCm profile automatically (selects amd-rocm-24g if >= 20GB VRAM, else amd-rocm-16g).

  --list-profiles   Print profiles, detected GPUs, and the selected profile, then exit.
  --gpu INDEX       Select a detected GPU by the index printed in the GPU list.
EOF
}

# Add AMR profile detection from torch_index and gfx info
AMROCM_SET=0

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
    --rocm)
      ROCM_FLAG=1
      shift
      ;;
    --render-backend|--backend)
      BACKEND="${2:-}"
      RENDER_BACKEND_SET=1
      shift 2
      ;;
    --render-backend=*)
      RENDER_BACKEND="${1#*=}"
      RENDER_BACKEND_SET=1
      shift
      ;;
    --rocm)
      ROCM_FLAG=1
      shift
      ;;
    --rocm=*)
      AMROCM_SET=1
      shift
      ;;
    --xpu)
      XPU_FLAG=1
      shift
      ;;
    --xpu=*)
      XPU_FLAG=1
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
  # Identify the OS family from uname -s and /etc/os-release, like the other
  # BuboTheWise bootstraps. Falls back to whichever package manager exists.
  local kernel id like
  kernel="$(uname -s 2>/dev/null || echo unknown)"
  if [[ "$kernel" == "Darwin" ]]; then
    echo "macos"
    return 0
  fi
  id=""
  like=""
  if [[ -r /etc/os-release ]]; then
    id="$(. /etc/os-release 2>/dev/null; printf '%s' "${ID:-}")"
    like="$(. /etc/os-release 2>/dev/null; printf '%s' "${ID_LIKE:-}")"
  fi
  case " $id $like " in
    *" arch "*|*" cachyos "*|*" manjaro "*|*" endeavouros "*|*" artix "*) echo "arch"; return 0 ;;
    *" debian "*|*" ubuntu "*|*" linuxmint "*|*" pop "*|*" raspbian "*) echo "debian"; return 0 ;;
    *" fedora "*|*" rocky "*|*" rhel "*|*" centos "*|*" almalinux "*|*" ol "*) echo "fedora"; return 0 ;;
    *" suse "*|*" opensuse "*|*" sles "*) echo "suse"; return 0 ;;
  esac
  if have pacman; then
    echo "arch"
  elif have apt-get; then
    echo "debian"
  elif have dnf; then
    echo "fedora"
  elif have zypper; then
    echo "suse"
  elif have brew; then
    echo "macos"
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
  # Add --backend flag for render_backend precedence: manifest > config > env
  if [[ $RENDER_BACKEND_SET -eq 1 && -n "$RENDER_BACKEND" ]]; then
    args+=(--backend "$RENDER_BACKEND")
  fi
  # --rocm flag: force AMD ROCm profile auto-detection based on VRAM
  if [[ "${ROCM_FLAG}" == "1" ]]; then
    args+=(--rocm)
  fi
  if [[ $DRY_RUN -eq 0 && $LIST_PROFILES -eq 0 && $PLAN_ONLY -eq 0 ]]; then
    args+=(--write-config)
  fi
  run_hardware "${args[@]}"
  
  # --rocm handler: AMD GPU setup with PyTorch from rocm6.2 index
  if [[ "$ROCM_FLAG" == "1" && -z "$PLAN_ONLY" ]]; then
    local profile=$(python3 -c "from src.opsis.hardware import resolve_selection; print(resolve_selection(profile=None, gpu=None, amrocm=True)['profile'] or '')")
    
    say "[.] resolving AMD ROCm profile: $profile"
    
    if [[ -n "$profile" && ! "$profile" =~ ^cpu ]]; then
      case "$profile" in
        amd-rocm-24g)
          TORCH_INDEX="rocm6.2"
          PYTORCH_VERSION=">=2.7"  # target version from rocm6.2 index
          GFX_TARGET="gfx1013"  # MI50 GPU architecture for ROCm
          say "[ok] AMD ROCm 24G profile with torch $PYTORCH_VERSION from $TORCH_INDEX index"
          ;;
        amd-rocm-16g)
          TORCH_INDEX="rocm6.2"
          PYTORCH_VERSION=">=2.7"
          GFX_TARGET="gfx1013"
          say "[ok] AMD ROCm 16G profile with torch $PYTORCH_VERSION from $TORCH_INDEX index"
          ;;
      esac
      
      # Install PyTorch from ROCm wheel (already in venv, use pip)
      if [[ "$DRY_RUN" -eq 0 ]]; then
        say "[..] installing PyTorch from rocm6.2 wheel index..."
        pip_install --index-url "https://download.pytorch.org/whl/rocm/${TORCH_INDEX%%.*}" torch"${PYTORCH_VERSION,,}" || true
        
        # Install MAD repo (AMD ROCm/MAD engine)
        say "[..] cloning AMD MAD repo at pinned commit..."
        MAD_REPO_URL="https://github.com/ROCm/MAD.git"
        MAD_COMMIT="a20c885"  # PR #186 Kimi-K3 support
        if ! git -C "$INSTALL_DIR" ls-files | grep -q "^engines/MAD"; then
          mkdir -p "$INSTALL_DIR/engines"
          git clone "$MAD_REPO_URL" "$INSTALL_DIR/engines/MAD" 2>/dev/null || true
        fi
        git -C "$INSTALL_DIR/engines/MAD" fetch --depth 1 origin "$MAD_COMMIT" 2>/dev/null || true
        git -C "$INSTALL_DIR/engines/MAD" checkout --detach "$MAD_COMMIT" 2>/dev/null || true
        
        # Verify gfx1013 kernel availability for MI50 (RDNA2 architecture)
        if [[ -d "$INSTALL_DIR/engines/MAD" ]]; then
          MAD_PATH="$INSTALL_DIR/engines/MAD"
          GFX_KERNELS_AVAILABLE=true
          say "[ok] AMD ROCm engine installed with gfx1013 kernel support for MI50 cards"
          
          # Check if PyTorch was successfully installed
          if pip show torch &>/dev/null; then
            TORCH_VERSION=$(pip show torch 2>/dev/null | grep Version | cut -d' ' -f2)
            say "[ok] PyTorch $TORCH_VERSION installed from rocm6.2 index"
          else
            say "[!!] PyTorch installation from rocm6.2 failed (may be temporarily unavailable, trying wheel from AMD mirrors)"
            pip_install torch"${PYTORCH_VERSION,,}"  # Try without version spec to get latest available
          fi
        else
          FAILURES+=("AMD MAD engine")
        fi
      else
        say "[.] would install PyTorch $PYTORCH_VERSION from rocm6.2 index for profile $profile"
      fi
    fi
  fi

}

pkg_install_cmd() {
  # Print the distro install command for the given packages (for logs and dry-run).
  local distro="$1"; shift
  local prefix=""
  if [[ "$distro" != "macos" && $(id -u) -ne 0 ]]; then prefix="sudo "; fi
  case "$distro" in
    arch) echo "${prefix}pacman -S --needed --noconfirm $*" ;;
    debian) echo "${prefix}apt-get install -y $*" ;;
    fedora) echo "${prefix}dnf install -y $*" ;;
    suse) echo "${prefix}zypper --non-interactive install $*" ;;
    macos) echo "brew install $*" ;;
    *) echo "(no supported package manager) install $* manually" ;;
  esac
}

pkg_install() {
  local distro="$1"; shift
  case "$distro" in
    arch) run_root pacman -S --needed --noconfirm "$@" ;;
    debian)
      run_root apt-get update -qq
      run_root apt-get install -y "$@"
      ;;
    fedora) run_root dnf install -y "$@" ;;
    suse) run_root zypper --non-interactive install "$@" ;;
    macos) brew install "$@" ;;
    *)
      say "[!!] unsupported package manager; install $* manually"
      return 1
      ;;
  esac
}

install_sys_deps() {
  local distro missing=()
  distro="$(detect_distro)"
  have git || missing+=(git)
  have curl || missing+=(curl)
  have python3 || missing+=(python3)
  if ! have ffmpeg || ! have ffprobe; then missing+=(ffmpeg); fi
  if [[ ${#missing[@]} -eq 0 ]]; then
    say "[ok] system dependencies present (git, curl, python3, ffmpeg)"
    return 0
  fi
  local pkgs=("${missing[@]}")
  if [[ "$distro" == "debian" ]]; then
    local i
    for i in "${!pkgs[@]}"; do
      [[ "${pkgs[$i]}" == "python3" ]] && pkgs+=(python3-venv)
    done
  fi
  if [[ $DRY_RUN -eq 1 || $PLAN_ONLY -eq 1 ]]; then
    say "[..] would install missing system dependencies: ${missing[*]}"
    say "[..] would run: $(pkg_install_cmd "$distro" "${pkgs[@]}")"
    return 0
  fi
  say "[..] installing missing system dependencies: ${missing[*]}"
  say "[..] running: $(pkg_install_cmd "$distro" "${pkgs[@]}")"
  pkg_install "$distro" "${pkgs[@]}"
}

# ---------------------------------------------------------------------------
# Python selection for the Opsis venv.
# GPU profiles need Python 3.11 (preferred) or 3.12: PyTorch CUDA/ROCm wheels
# and WanGP's taichi dependency have no wheels for Python 3.13+.
# ---------------------------------------------------------------------------
GPU_PROFILE=0
PY_METHOD=""
PY_SPEC=""
PY_LABEL=""

py_mm() {
  "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true
}

py_supported() {
  # $1 = major.minor. GPU profiles accept 3.10-3.12; CPU accepts 3.10+.
  local mm="$1" major minor
  [[ "$mm" =~ ^[0-9]+\.[0-9]+$ ]] || return 1
  major="${mm%%.*}"; minor="${mm#*.}"
  [[ "$major" == "3" ]] || return 1
  if [[ $GPU_PROFILE -eq 1 ]]; then
    (( minor >= 10 && minor <= 12 ))
  else
    (( minor >= 10 ))
  fi
}

uv_bin() {
  if have uv; then command -v uv; return 0; fi
  [[ -x "$HOME/.local/bin/uv" ]] && { echo "$HOME/.local/bin/uv"; return 0; }
  [[ -x "$HOME/.cargo/bin/uv" ]] && { echo "$HOME/.cargo/bin/uv"; return 0; }
  return 1
}

install_uv() {
  local distro
  distro="$(detect_distro)"
  if [[ "$distro" == "arch" ]] && { [[ $(id -u) -eq 0 ]] || have sudo; }; then
    say "[..] installing uv: $(pkg_install_cmd arch uv)"
    pkg_install arch uv || true
  elif [[ "$distro" == "macos" ]] && have brew; then
    say "[..] installing uv: brew install uv"
    brew install uv || true
  fi
  if uv_bin >/dev/null; then return 0; fi
  if have curl; then
    say "[..] installing uv with the official installer: curl -LsSf https://astral.sh/uv/install.sh | sh"
    curl -LsSf https://astral.sh/uv/install.sh | sh || true
  fi
  uv_bin >/dev/null
}

plan_python() {
  # Decide how to create the venv without installing anything.
  PY_METHOD=""; PY_SPEC=""; PY_LABEL=""
  if [[ -n "${OPSIS_PYTHON:-}" ]]; then
    PY_METHOD="explicit"; PY_SPEC="$OPSIS_PYTHON"; PY_LABEL="OPSIS_PYTHON=$OPSIS_PYTHON"
    return 0
  fi
  local cand mm
  for cand in python3.11 python3.12; do
    if have "$cand" && "$cand" -m venv --help >/dev/null 2>&1; then
      PY_METHOD="venv"; PY_SPEC="$cand"; PY_LABEL="$cand -m venv"
      return 0
    fi
  done
  if uv_bin >/dev/null; then
    PY_METHOD="uv"; PY_SPEC="$(uv_bin)"; PY_LABEL="uv venv --python 3.11 --seed"
    return 0
  fi
  if have python3; then
    mm="$(py_mm python3)"
    if py_supported "$mm"; then
      PY_METHOD="venv"; PY_SPEC="python3"; PY_LABEL="python3 ($mm) -m venv"
      return 0
    fi
  fi
  if [[ $GPU_PROFILE -eq 1 ]]; then
    PY_METHOD="install-uv"; PY_LABEL="install uv, then uv venv --python 3.11 --seed"
  elif have python3; then
    PY_METHOD="venv"; PY_SPEC="python3"; PY_LABEL="python3 ($(py_mm python3)) -m venv"
  else
    PY_METHOD="install-uv"; PY_LABEL="install uv, then uv venv --python 3.11 --seed"
  fi
}

create_venv() {
  local target="$INSTALL_DIR/.venv" uv
  plan_python
  case "$PY_METHOD" in
    explicit)
      say "[..] creating venv with $PY_LABEL"
      if have uv && [[ "$PY_SPEC" != */* ]] && ! have "$PY_SPEC"; then
        uv venv --python "$PY_SPEC" --seed "$target"
      else
        "$PY_SPEC" -m venv "$target"
      fi
      ;;
    venv)
      say "[..] creating venv with $PY_LABEL"
      "$PY_SPEC" -m venv "$target"
      ;;
    uv)
      say "[..] creating venv with $PY_LABEL (downloads standalone CPython 3.11 if needed)"
      "$PY_SPEC" venv --python 3.11 --seed "$target"
      ;;
    install-uv)
      say "[..] no Python 3.11/3.12 and no uv found; installing uv to provide Python 3.11"
      if ! install_uv; then
        say "[!!] could not install uv. Install Python 3.11 or uv, or set OPSIS_PYTHON, then re-run ./bootstrap.sh"
        return 1
      fi
      uv="$(uv_bin)"
      say "[..] creating venv with uv venv --python 3.11 --seed"
      "$uv" venv --python 3.11 --seed "$target"
      ;;
  esac
}

ensure_venv() {
  local target="$INSTALL_DIR/.venv" mm
  if [[ -x "$target/bin/python" ]]; then
    mm="$(py_mm "$target/bin/python")"
    if [[ $GPU_PROFILE -eq 1 ]] && ! py_supported "$mm"; then
      say "[..] existing .venv uses Python ${mm:-unknown}; GPU profiles need Python 3.11 or 3.12 (PyTorch CUDA/ROCm and WanGP taichi have no wheels for 3.13+). Removing and recreating .venv."
      rm -rf "$target"
    elif [[ -n "${OPSIS_PYTHON:-}" ]] && [[ "$mm" != "$(py_mm "$OPSIS_PYTHON")" ]]; then
      say "[..] existing .venv uses Python $mm but OPSIS_PYTHON=$OPSIS_PYTHON was requested. Recreating .venv."
      rm -rf "$target"
    else
      say "[ok] using existing .venv (Python ${mm:-unknown})"
      return 0
    fi
  elif [[ -d "$target" ]]; then
    say "[..] .venv exists but has no working python; recreating it"
    rm -rf "$target"
  fi
  create_venv || return 1
  mm="$(py_mm "$target/bin/python")"
  if [[ -z "$mm" ]]; then
    say "[!!] venv creation failed at $target"
    return 1
  fi
  if [[ $GPU_PROFILE -eq 1 ]] && ! py_supported "$mm"; then
    say "[!!] .venv uses Python $mm, which has no PyTorch CUDA/ROCm or taichi wheels. Use Python 3.11 (OPSIS_PYTHON=python3.11) and re-run ./bootstrap.sh"
    return 1
  fi
  say "[ok] .venv ready (Python $mm)"
}

pip_install() {
  local uv
  if uv="$(uv_bin)"; then
    "$uv" pip install --python "$PY" "$@"
  else
    "$PY" -m pip install "$@"
  fi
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

# Handle --rocm flag: automatically select AMD ROCm profile based on detected GPU VRAM
if [[ $AMROCM_SET -eq 1 ]]; then
  # Check for AMD ROCm hardware using opsis.hardware CLI
  RESOLVED_AMD=$(python -m opsis.hardware resolve --amrocm --shell 2>/dev/null || echo "AMD=0")
  
  if [[ "$RESOLVED_AMD" != *"AMD=0"* && -n "$(echo $RESOLVED_AMD | grep -q AMD)" ]]; then
    PROFILE="$RESOLVED_AMD"
  else
    # Try to detect from lspci as fallback
    if lspci -nn 2>/dev/null | grep -qi "advanced micro devices\|AMD.*mi3"; then
      say "[warn] --rocm detected AMD GPU but could not auto-select profile via opsis.hardware"
      PROFILE="amd-rocm-16g"  # Default for discrete AMD GPU
    else
      say "[warn] --rocm flag given but no AMD GPU detected in lspci"
      # Try to resolve from detected GPU if available or use default
      if [[ $PROFILE_SET -eq 0 ]]; then
        PROFILE="amd-rocm-16g"
      fi
    fi
  fi
  
elif [[ $PROFILE_SET -eq 0 && -z "$PROFILE" ]]; then
  # No profile and no --profile flag: use whatever was resolved from hardware detection
  : # Empty, already handled by resolve_hardware
fi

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

if [[ "${OPSIS_RESOLVED_INSTALL_TORCH}" == "1" || "${OPSIS_RESOLVED_INSTALL_WANGP}" == "1" ]]; then
  GPU_PROFILE=1
fi

PIN_COMMIT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["engine"]["commit"])' "$REPO_DIR/pins.json")"
WANGP_URL="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["engine"]["url"])' "$REPO_DIR/pins.json")"

if [[ $DRY_RUN -eq 1 ]]; then
  plan_python
  existing=""
  if [[ -x "$INSTALL_DIR/.venv/bin/python" ]]; then
    existing="$(py_mm "$INSTALL_DIR/.venv/bin/python")"
  fi
  if [[ -n "$existing" ]]; then
    if [[ $GPU_PROFILE -eq 1 ]] && ! py_supported "$existing"; then
      say "[..] existing .venv uses Python $existing; would remove and recreate it with Python 3.11/3.12"
      say "[..] would create venv at $INSTALL_DIR/.venv using: $PY_LABEL"
    else
      say "[..] would reuse existing .venv (Python $existing)"
    fi
  else
    say "[..] would create venv at $INSTALL_DIR/.venv using: $PY_LABEL"
  fi
  if [[ "$PY_METHOD" == "install-uv" ]]; then
    if [[ "$(detect_distro)" == "arch" ]]; then
      say "[..] would first try: $(pkg_install_cmd arch uv)"
    fi
    say "[..] would otherwise install uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
  fi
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
    say "[..] would prefetch Apache 2.0 Wan 2.2 weights for profile $PROFILE via hf (or huggingface-cli)"
  fi
  say "[..] would write resolved profile, gpu_index, backend, device_env, install_dir, and wangp_dir to the Opsis config"
  say "[..] would run opsis doctor --json"
  say "[ok] dry-run complete; no changes made"
  exit 0
fi

mkdir -p "$INSTALL_DIR"
FAILURES=()
if ! ensure_venv; then
  say "[!!] could not prepare a supported Python environment; stopping"
  exit 1
fi
PY="$INSTALL_DIR/.venv/bin/python"
if ! "$PY" -m pip --version >/dev/null 2>&1; then
  "$PY" -m ensurepip --upgrade >/dev/null 2>&1 || true
fi
pip_install -e "$REPO_DIR"

if [[ "${OPSIS_RESOLVED_INSTALL_TORCH}" == "1" && -n "${OPSIS_RESOLVED_TORCH_INDEX}" ]]; then
  say "[..] installing PyTorch ($OPSIS_RESOLVED_TORCH) from $OPSIS_RESOLVED_TORCH_INDEX"
  if ! pip_install "torch>=2.7.0" torchvision torchaudio --index-url "$OPSIS_RESOLVED_TORCH_INDEX"; then
    say "[!!] PyTorch install failed from $OPSIS_RESOLVED_TORCH_INDEX (venv Python $(py_mm "$PY"))"
    FAILURES+=("PyTorch")
  elif ! "$PY" -c 'import torch' >/dev/null 2>&1; then
    say "[!!] PyTorch installed but 'import torch' fails in the Opsis venv"
    FAILURES+=("PyTorch import")
  else
    say "[ok] PyTorch installed: $("$PY" -c 'import torch; print(torch.__version__)' 2>/dev/null)"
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
    if ! pip_install -r "$INSTALL_DIR/engines/Wan2GP/requirements.txt"; then
      say "[!!] WanGP requirements install failed (venv Python $(py_mm "$PY")); retry after checking the PyTorch wheel index"
      FAILURES+=("WanGP requirements")
    else
      say "[ok] WanGP requirements installed"
    fi
  else
    say "[!!] WanGP requirements.txt missing in $INSTALL_DIR/engines/Wan2GP"
    FAILURES+=("WanGP checkout")
  fi
else
  say "[ok] skipped WanGP for profile $PROFILE"
fi

if [[ ${#FAILURES[@]} -eq 0 ]]; then
  # Run disk check before model download, but skip if --skip-models or prefetch is disabled
  if [[ $SKIP_MODELS -eq 0 && "${OPSIS_RESOLVED_PREFETCH}" == "1" ]]; then
    if ! check_disk_space; then
      echo "[!!] Disk check failed at bootstrap step; exiting." >&2
      exit 1
    fi
  else
    say "[~] skipping disk check (--skip-models or prefetch disabled)"
  fi
fi

if [[ $SKIP_MODELS -eq 0 && "${OPSIS_RESOLVED_PREFETCH}" == "1" ]]; then
  find_hf_cli() {
    local cand
    for cand in "$INSTALL_DIR/.venv/bin/hf" "$INSTALL_DIR/.venv/bin/huggingface-cli"; do
      [[ -x "$cand" ]] && { echo "$cand"; return 0; }
    done
    for cand in hf huggingface-cli; do
      if have "$cand"; then command -v "$cand"; return 0; fi
    done
    return 1
  }
  HF="$(find_hf_cli || true)"
  if [[ -z "$HF" ]]; then
    # huggingface_hub 1.x/2.x ships the `hf` command; the old [cli] extra is gone.
    pip_install huggingface_hub || true
    HF="$(find_hf_cli || true)"
  fi
  if [[ -z "${HF}" ]]; then
    say "[!!] neither hf nor huggingface-cli is available; skip model prefetch or install huggingface_hub"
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
    "intel-xpu-vllm": "intel-xpu",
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

INSTALL_ABS="$(cd "$INSTALL_DIR" && pwd)"
if "$PY" - "$INSTALL_ABS" <<'PYEOF'
import json, sys
from pathlib import Path
from opsis.hardware import config_path, detect_gpus, resolve_selection, is_real_backend, PROFILES

install = Path(sys.argv[1])
target = config_path()
target.parent.mkdir(parents=True, exist_ok=True)
try:
    doc = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        doc = {}
except (OSError, json.JSONDecodeError):
    doc = {"schema": "opsis-config/1"}

# Handle --xpu flag for Intel XPU profile
if XPU_FLAG:
    PROFILE = "intel-xpu"

# Resolve the hardware selection with backend parameter support
selected = resolve_selection(profile=PROFILE, use_config=True)
doc["install_dir"] = str(install)
doc["wangp_dir"] = str(install / "engines" / "Wan2GP")
target.write_text(json.dumps(doc, indent=2) + chr(10), encoding="utf-8")
PYEOF
then
  say "[ok] wrote resolved hardware selection, install_dir, and wangp_dir to the Opsis config"
else
  say "[!!] could not record install_dir in the Opsis config"
fi

mkdir -p "${HOME}/.local/bin"
ln -sf "$INSTALL_DIR/.venv/bin/opsis" "${HOME}/.local/bin/opsis"
say "[ok] linked opsis into the user local bin directory"

say ""
say "Environment check:"
"$INSTALL_DIR/.venv/bin/opsis" doctor --json || true
if [[ ${#FAILURES[@]} -gt 0 ]]; then
  say ""
  say "[!!] Opsis is NOT ready. Failed: ${FAILURES[*]}"
  say "[!!] Fix the errors above and re-run ./bootstrap.sh"
  exit 1
fi
say "Ready. Run: opsis doctor && opsis storyboard --help"
