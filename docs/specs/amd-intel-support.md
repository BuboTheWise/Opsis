# AMD, Intel and BC-250 Vulkan support

Status: specified 2026-12-30, not implemented. Every path below is **[UNVERIFIED]** until a hardware run is recorded in the [Verification log](#verification-log).

## Why

At commit `0af01ff` only the NVIDIA install works:

- AMD profiles ask for `torch>=2.7` from the `rocm6.2` index, which stops at 2.5.1. The install fails on every AMD machine.
- Stock ROCm PyTorch wheels have no `gfx1013` (BC-250) kernels. The Pithos hardware reference records ROCm as unusable out of the box and Vulkan as the practical path.
- Intel GPUs are detected and deliberately treated as `cpu-orchestrator`.
- `ComfyUIApiBackend` is a placeholder.
- `bootstrap.sh` checks that PyTorch imports, not that it computes on the GPU.

## Target matrix

| Hardware | Profile | Compute | Render backend | Engine | Status |
|---|---|---|---|---|---|
| NVIDIA | `nvidia-*` | CUDA | `wangp-cli` | WanGP | Unchanged |
| Discrete AMD | `amd-rocm-24g`, `amd-rocm-16g` | ROCm 10 | `wangp-cli` | WanGP | [UNVERIFIED] |
| Intel Arc / Xe | `intel-xpu` | PyTorch XPU | `comfyui` | ComfyUI | [UNVERIFIED] |
| BC-250 | `bc250-16g` | Vulkan | `sdcpp` | stable-diffusion.cpp | [UNVERIFIED], gated on the trial |
| BC-250, custom build | `bc250-16g` | ROCm | `wangp-cli` | WanGP | Opt-in only |
| Anything else | `cpu-orchestrator` | none | none | none | Plan, QA, assemble |

## General requirements

- **HW-1** Every install that renders ends with a GPU check. For PyTorch paths, `python -m opsis.gpu_smoke cuda|rocm|xpu` runs a 256x256 matmul and returns `{ok, device, torch, error}`. For the Vulkan path, `sd-cli --list-devices` must list a Vulkan device that is not a software renderer (`llvmpipe`).
- **HW-2** The NVIDIA path does not change, apart from HW-1.
- **HW-3** Engines and weights are pinned in `pins.json`. Bundled weights are Apache-2.0 or MIT.
- **HW-4** `bootstrap.sh` records `render_backend` in the Opsis config. `save_config` preserves it. When `--backend` is omitted and the config has `render_backend`, a backend recorded in a manifest wins, else `render_backend`. When `--backend` is omitted and there is no `render_backend`, omitted-flag behavior is unchanged: `produce` stays `mock`, and `keyframes`, `tui` and workers stay `wangp-cli`. An explicit `--backend <name>` other than `auto` always wins.
- **HW-5** Non-WanGP backends go through the same QA, retry, atomic per-shot checkpoint, resume and detached-job paths as WanGP. `is_real_backend(name_or_engine)` replaces `wangp-cli` checks for QA expectations, quality and frame planning. WanGP-only setup stays gated on WanGP.
- **HW-6** Ollama handoff applies to every real backend, for keyframes and video.
- **HW-7** Every new profile and backend is added to `ALLOWED_PROFILES` and `ALLOWED_BACKENDS` in `src/opsis/schema.py`, `VALID_BACKENDS` in `src/opsis/ui_manifest.py`, the CLI choices, and the resume check in `src/opsis/cli.py`.
- **HW-8** `opsis doctor` reports a `gpu_compute` check and checks the files of the installed engine only.
- **HW-9** No path requires a patched kernel, a BIOS flash or an overclock.
- **HW-10** `produce`, `keyframes`, `tui`, `queue init` and `worker` accept `--backend auto`. An explicit `--backend auto` resolves to config `render_backend`, else `wangp-cli`, and never `mock` (even if a prior manifest recorded `mock`). Docs, the Hermes skill and generated hints use `--backend auto`.
- **HW-11** `opsis where --json` reports `render_backend` and `engine_dir`. It lists a missing engine only for the installed backend, so a ComfyUI or Vulkan install is not told WanGP is missing.
- **HW-12** `opsis agent-test --backend real` uses the installed backend and treats every real backend as real. Expectations recorded for `wangp-cli` apply to the others.
- **HW-13** Before downloading models, bootstrap compares free disk with the bytes still to fetch plus 10 GB, and stops with both numbers if short.
- **HW-14** On `comfyui` and `sdcpp`, workers and `--shard` runs treat every non-lip-sync shot as renderable with the 5B model, without `--allow-5b-fallback`. Lip-sync shots still need that flag, so a hybrid swarm leaves them for a 24 GB node.
- **HW-15** `opsis lint` accepts `--backend`. For `comfyui` and `sdcpp` it warns once per lip-sync shot that lip-sync will not render, and skips the lip-sync share warning from #74. `opsis storyboard --lip-sync-vocals` refuses with a one-line reason only when config `render_backend` is `comfyui` or `sdcpp`. The storyboard `--profile` never decides this, so `--profile bc250-16g` on the opt-in ROCm path stays allowed.
- **HW-16** TUI behaviour shared with other tools lives in [Mitos](https://github.com/BuboTheWise/Mitos/blob/main/docs/DESIGN.md#hardware-status). Opsis only supplies `engine_status()`, picks the log parser and maps engine errors with `classify_engine_error`. Limits shown: `comfyui` is `5B only, no lip-sync`; `sdcpp` is `480p, no lip-sync`.
- **HW-17** Each hardware run gets one row in the verification log. The RUN issue that performs the run adds its own row; that one doc edit is allowed in a RUN issue.

## Discrete AMD

- **AMD-1** Keep WanGP. Install per-gfx ROCm 10 wheels from `https://stable.repo.amd.com/rocm/whl-next/`: torch 2.13.0, torchvision 0.28.0, torchaudio 2.11.0.2, all `+rocm10.0.0`, on Python 3.12. This matches `docs/AMD-INSTALLATION.md` in the pinned WanGP. Pins live in `pins.json` under `torch_stacks.rocm`.
- **AMD-2** Read the gfx target from `rocminfo`, falling back to `gfx_target_version` in `/sys/class/kfd/kfd/topology/nodes/*/properties`. `OPSIS_GFX` overrides it. An unknown target stops the install and names `OPSIS_GFX`.
- **AMD-3** Install `torch[device-<gfx>]` and `torchvision[device-<gfx>]`. WanGP requirements install under a constraints file holding the pins. Both AMD profiles set `MIOPEN_FIND_MODE=FAST`.
- **AMD-4** For `amd-rocm-*`, bootstrap creates the venv with Python 3.12 only, through `uv` when 3.12 is absent, and recreates an existing venv on another version.

## Intel

- **INTEL-1** WanGP documents no Intel support. Intel uses PyTorch XPU (`https://download.pytorch.org/whl/xpu`) and a pinned headless ComfyUI v0.50.0 at `908b255d84823bcd8449ce149bdd1ef3706a6490`.
- **INTEL-2** Profile `intel-xpu`. Cards on the `xe` driver, or with PCI id `0x56*` or `0xe2*`, are supported. Integrated cards count system RAM and auto-select only with 30 GB or more. Intel ranks after NVIDIA and AMD.
- **INTEL-3** ComfyUI v1 renders every shot with Wan 2.2 TI2V-5B at 16 fps using the existing quality presets. Lip-sync shots render as plain image-to-video with a warning.
- **INTEL-4** Keyframes use Qwen-Image 2512, or Qwen-Image-Edit 2511 with at most 3 references. These weights are about 20 GB each, so stills will be slow on integrated GPUs.
- **INTEL-5** The managed ComfyUI server is a private child of one Opsis run. It listens on `127.0.0.1:8188`, lives for the whole run, and stops afterward. A server already answering at `OPSIS_COMFYUI_URL` is reused and left running.
- **INTEL-6** Model pins live in `pins.json` under `comfyui`. `intel-xpu` has the `16gb` tier in `opsis capabilities`.
- **INTEL-7** Before installing, bootstrap checks for the Level Zero loader (`libze_loader.so.1`) and the Intel GPU compute runtime (`libze_intel_gpu.so.1`). If either is missing it stops and prints the install command: `sudo pacman -S intel-compute-runtime level-zero-loader` on Arch, or the link `https://dgpu-docs.intel.com/` elsewhere.
- **INTEL-8** The pinned ComfyUI weights total 73.4 GB. Each pin records `bytes` for HW-13.
- **INTEL-9** `opsis storyboard --profile intel-xpu` is accepted.

## BC-250

### Decision order

- **BC-1** The Vulkan trial runs first. The ROCm trial runs only after it, and only if the Vulkan verdict is `no-go`. Community reports say ROCm workarounds can freeze the whole board.
- **BC-2** `OPSIS_BC250_TORCH_INDEX` (URL or local wheel directory) always selects the opt-in ROCm and WanGP path.
- **BC-3** Otherwise, once the Vulkan backend has shipped, `bc250-16g` installs the Vulkan path with no PyTorch and no WanGP.
- **BC-4** Until then, or if the verdict is `no-go`, a BC-250 without `OPSIS_BC250_TORCH_INDEX` installs as `cpu-orchestrator` and says why.
- **BC-5** Remove `HSA_OVERRIDE_GFX_VERSION=10.1.3` and `PYTORCH_ROCM_ARCH=gfx1013` from the profile.

### Vulkan engine and weights

Engine: [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (MIT), release `master-1352-400a530`, commit `400a53052b71177602590abfb33f8a39829d7d0a`, asset `sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip` (41 MB), SHA-256 `62a5d3f3913ec80cda499c2d2bd52e6d2e49eff6aa021dfbb2a5aa2bb8193d61`. Keep every `.so` beside `sd-cli`.

All weights are Apache-2.0 and ungated. Download from `https://huggingface.co/<repo>/resolve/<revision>/<path>`.

| Role | Repo | Revision | Path | GB | SHA-256 |
|---|---|---|---|---|---|
| `video` | `PatiPix/FastWan2.2-TI2V-5B-GGUF` | `8dd948e84ba5342cf3bf1cc0fcb3ce654100a611` | `FastWan2.2-TI2V-5B-Q6_K.gguf` | 4.14 | `219b7707993aab360e4b187e2a652a67831bab396f4c6e053a0dfaf40cce172f` |
| `video_te` | `city96/umt5-xxl-encoder-gguf` | `b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7` | `umt5-xxl-encoder-Q4_K_M.gguf` | 3.66 | `17cf97a5bbbc60a646d6105b832b6f657ce904a8a1ad970e4b59df0c67584a40` |
| `video_vae` | `Comfy-Org/Wan-2.2` | `5df3a4a3ed0628002308022198249dbbbd045d09` | `split_files/vae/wan2.2_vae.safetensors` | 1.41 | `e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156` |
| `image` | `leejet/FLUX.2-klein-4B-GGUF` | `3b1f5a9dc3abb32238b053aeb3d823c30afdacbd` | `flux-2-klein-4b-Q4_0.gguf` | 2.46 | `d1023499ef3f2f82ff7c50e6778495195c1b6cc34835741778868428111f9ff4` |
| `image_te` | `unsloth/Qwen3-4B-GGUF` | `22c9fc8a8c7700b76a1789366280a6a5a1ad1120` | `Qwen3-4B-Q4_K_M.gguf` | 2.50 | `f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a` |
| `image_vae` | `Comfy-Org/Flux-2-Klein-4B` | `5b3abca5c0dc1ecd4eaf3340868d09063fc1c965` | `split_files/vae/flux2-vae.safetensors` | 0.34 | `868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3` |

Total is about 14.5 GB on disk. The video set is 9.2 GB and the image set is 5.3 GB. The video weights are a community Q6_K conversion of `FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers`, made with `sd-cli`. A pre-converted file avoids converting the 10 GB original on a 16 GB board.

### Vulkan backend requirements

- **VK-1** Backend name `sdcpp`, class `SdCppBackend`. It runs one `sd-cli` process per still or clip, so memory is freed when each one ends. No server, no PyTorch.
- **VK-2** Layout: `<install_dir>/engines/sdcpp/sd-cli` and `<install_dir>/models/sdcpp/<basename>`. Config keys `sdcpp_dir`, `sdcpp_models` and `render_backend: sdcpp`.
- **VK-3** Downloads go to `<file>.part`, resume with `curl -C -`, are checked against SHA-256, then renamed. A file with a matching hash is not fetched again. `OPSIS_SDCPP_SOURCE=<dir>` holding the zip and the weight basenames installs with no network.
- **VK-4** Always pass `--backend <device>` with the first Vulkan device from `sd-cli --list-devices` whose description lacks `llvmpipe`. Never fall back to CPU silently.
- **VK-5** Memory: `--max-vram 8` with auto-fit left on. Do not pass `--offload-to-cpu`, because CPU and GPU share the same 16 GB. Pithos budgets 8.7 GiB for the chat model, so the 9.2 GB video set depends on auto-fit and `strict_ollama_handoff`.
- **VK-6** Video flags: `-M vid_gen --diffusion-model <video> --t5xxl <video_te> --vae <video_vae> --sampling-method lcm --steps 3 --cfg-scale 1 --sigmas 1,0.757,0.522,0 --fps 16 --vae-tiling --vae-tile-size 256x256`. This is the upstream FastWan preset. Quality presets do not change the steps. No negative prompt.
- **VK-7** Video size is 832x480 for landscape and 480x832 for portrait at every quality. One generation is at most 81 frames. Longer shots are split by VK-14. QA expects exactly that size, 16 fps and the full shot duration. Assembly scales to the storyboard size.
- **VK-8** Start image is `_continuation.image_start`, else `_attachments.image_start`, passed with `-i`. Without one, render text-to-video. Lip-sync shots render as image-to-video and set `_attachment_notes.sdcpp_lipsync_unsupported`. Prop end-frame conditioning is not used.
- **VK-9** `sd-cli` writes `.avi`. `ffmpeg` converts it to H.264 `yuv420p` MP4 in a temp file, then renames it to the output path.
- **VK-10** Image flags: `--diffusion-model <image> --llm <image_te> --vae <image_vae> --cfg-scale 1.0 --sampling-method euler --steps 4`. Size comes from `keyframe_resolution`. Pass the first 3 `image_refs`, each as `-r <path>`. Negative prompts and reference background removal are ignored.
- **VK-11** A non-zero exit, a timeout (`shot_timeout_s`) or a missing output is a failed attempt carrying the last 20 log lines. Logs go to `<out>/.sdcpp/<shot>.log`.
- **VK-12** `--profile bc250-16g` on non-BC-250 hardware with a Vulkan device also selects this path, so other machines can run the same baseline.
- **VK-13** Out of scope for v1: 14B models, lip-sync, `sd-server`, and the prop pilot.
- **VK-14** Storyboards target 6.5 s shots, so a shot needing more than 81 frames is split inside `SdCppBackend`. `total = ceil(duration_s * 16)`. The number of parts is `n = ceil((total - 1) / 80)`. Each part but the first starts from the last frame of the one before, and that repeated frame is dropped. Every part has `ceil((total + n - 1) / n)` frames, rounded up to 4n+1 and kept within 17..81. Part `k` uses seed `seed + k`. Each finished part is checkpointed in `<out>/.sdcpp/<shot>-<seed>/` and reused after a crash. The joined clip is trimmed to `total` frames.
- **VK-15** A shot with `continue_from` starts from the last frame of that shot's finished clip when it exists. Otherwise it uses its own start image.
- **VK-16** Prop QA needs PyTorch, which this path does not install. `opsis doctor` shows an informational `prop_qa` line, and `opsis keyframes` prints one warning per run when hero-prop shots skip QA. `./bootstrap.sh --with-prop-qa` installs CPU PyTorch and the `prop-qa` extra.

### Vulkan trial

Run this on a real BC-250 before any integration work. Drive it from another machine or a shell, not from an agent whose model runs on the same board, because Ollama models are unloaded. It needs about 16 GB of free disk, `curl`, `unzip` and `ffmpeg`.

Save the block below as `trial.sh` and run `bash trial.sh` inside `tmux`, or detached with `nohup bash trial.sh > trial.log 2>&1 &`. Finished steps are skipped on rerun.

```bash
#!/usr/bin/env bash
set -u
W=${W:-$HOME/opsis-vulkan-trial}; mkdir -p "$W/out" "$W/m" "$W/bin"; cd "$W"
get() { # url file sha
  echo "$3  $2" | sha256sum -c --status 2>/dev/null && return 0
  curl -fL --retry 3 -C - -o "$2.part" "$1" || { [ -s "$2.part" ] || exit 2; }
  echo "$3  $2.part" | sha256sum -c --status || { echo "bad hash: $2"; rm -f "$2.part"; exit 2; }
  mv "$2.part" "$2"
}
hf() { get "https://huggingface.co/$1/resolve/$2/$3" "m/${3##*/}" "$4"; }
get https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1352-400a530/sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip sd.zip 62a5d3f3913ec80cda499c2d2bd52e6d2e49eff6aa021dfbb2a5aa2bb8193d61
unzip -oq sd.zip -d bin; chmod +x bin/sd-cli
hf PatiPix/FastWan2.2-TI2V-5B-GGUF 8dd948e84ba5342cf3bf1cc0fcb3ce654100a611 FastWan2.2-TI2V-5B-Q6_K.gguf 219b7707993aab360e4b187e2a652a67831bab396f4c6e053a0dfaf40cce172f
hf city96/umt5-xxl-encoder-gguf b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7 umt5-xxl-encoder-Q4_K_M.gguf 17cf97a5bbbc60a646d6105b832b6f657ce904a8a1ad970e4b59df0c67584a40
hf Comfy-Org/Wan-2.2 5df3a4a3ed0628002308022198249dbbbd045d09 split_files/vae/wan2.2_vae.safetensors e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156
hf leejet/FLUX.2-klein-4B-GGUF 3b1f5a9dc3abb32238b053aeb3d823c30afdacbd flux-2-klein-4b-Q4_0.gguf d1023499ef3f2f82ff7c50e6778495195c1b6cc34835741778868428111f9ff4
hf unsloth/Qwen3-4B-GGUF 22c9fc8a8c7700b76a1789366280a6a5a1ad1120 Qwen3-4B-Q4_K_M.gguf f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a
hf Comfy-Org/Flux-2-Klein-4B 5b3abca5c0dc1ecd4eaf3340868d09063fc1c965 split_files/vae/flux2-vae.safetensors 868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3
bin/sd-cli --list-devices | tee out/devices.txt
DEV=$(awk -F'\t' 'tolower($1) ~ /^vulkan/ && tolower($2) !~ /llvmpipe/ {print $1; exit}' out/devices.txt)
[ -n "$DEV" ] || { echo "verdict: no-go (no Vulkan device)" | tee out/verdict.txt; exit 1; }
for m in $(curl -s localhost:11434/api/ps | grep -o '"model":"[^"]*"' | cut -d'"' -f4); do
  curl -s localhost:11434/api/generate -d "{\"model\":\"$m\",\"keep_alive\":0}" >/dev/null
done
avail() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
run() { # name limit_s output args...
  local n=$1 lim=$2 o=$3; shift 3
  [ -s "$o" ] && return 0
  local base low now t0 rc; base=$(avail); low=$base; t0=$(date +%s)
  timeout -k 30 "$lim" bin/sd-cli --backend "$DEV" --max-vram 8 -W 832 -H 480 -s 42 -o "$o.tmp.${o##*.}" "$@" > "out/$n.log" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do now=$(avail); [ "$now" -lt "$low" ] && low=$now; sleep 2; done
  wait $pid; rc=$?
  if [ $rc -eq 0 ]; then mv "$o.tmp.${o##*.}" "$o" 2>/dev/null || rc=1; fi
  echo "$n exit=$rc seconds=$(( $(date +%s) - t0 )) used_mib=$(( base - low )) min_avail_mib=$low" | tee -a out/results.txt
  [ $rc -eq 0 ] || { echo "verdict: no-go ($n failed)" | tee out/verdict.txt; exit 1; }
}
IMG=(--diffusion-model m/flux-2-klein-4b-Q4_0.gguf --llm m/Qwen3-4B-Q4_K_M.gguf --vae m/flux2-vae.safetensors --cfg-scale 1.0 --sampling-method euler --steps 4)
VID=(-M vid_gen --diffusion-model m/FastWan2.2-TI2V-5B-Q6_K.gguf --t5xxl m/umt5-xxl-encoder-Q4_K_M.gguf --vae m/wan2.2_vae.safetensors --sampling-method lcm --steps 3 --cfg-scale 1 --sigmas 1,0.757,0.522,0 --fps 16 --vae-tiling --vae-tile-size 256x256)
P="A red fox walks through a snowy pine forest at dawn, cinematic"
run still 900 out/still.png "${IMG[@]}" -p "$P"
run still_ref 900 out/still_ref.png "${IMG[@]}" -r out/still.png -p "The same fox sitting beside a river at noon"
run clip_short 1800 out/clip_short.avi "${VID[@]}" -i out/still.png -p "$P" --video-frames 33
run clip_full 3600 out/clip_full.avi "${VID[@]}" -i out/still.png -p "$P" --video-frames 81
for c in clip_short clip_full; do
  ffmpeg -y -loglevel error -i "out/$c.avi" -c:v libx264 -pix_fmt yuv420p "out/$c.mp4"
  ffmpeg -y -loglevel error -i "out/$c.mp4" -vf "select='not(mod(n\,16))',scale=416:-1,tile=3x2" -frames:v 1 "out/$c-sheet.png"
done
S=$(awk '$1=="clip_full"{split($3,a,"=");print a[2]}' out/results.txt | tail -1)
if [ "$S" -le 1800 ]; then V=go; else V=no-go; fi
echo "verdict: $V (clip_full ${S}s)" | tee out/verdict.txt
```

### Trial verdict

The verdict is `go` only when all of these hold. Anything else is `no-go`.

1. `out/verdict.txt` says `go`: every step finished and the 81-frame clip took at most 1800 s. At that limit, 60 shots take 30 hours on one board.
2. `opsis qa out/clip_full.mp4 --width 832 --height 480 --fps 16 --duration 5 --json` passes. If `opsis` is not installed, run it from an Opsis checkout with `PYTHONPATH=src python -m opsis qa ...`.
3. The kernel log shows no `amdgpu` ring timeout or GPU reset during the run.
4. A person looks at `still.png`, `still_ref.png` and `clip_full.mp4` and answers yes to all four: the still shows one fox in snow; the second still shows the same-looking fox by a river; the clip has no melting, smearing or extra limbs for most of its length; the fox or camera visibly moves. An agent cannot answer these. Until a person does, the verdict is `needs-review`.

The integration issues wait for a final `go`. On `no-go`, the integration issues that depend on the trial are closed as not planned. Possible later experiments, not part of this trial: the `taew2_2` tiny VAE, a smaller canvas, or a stills-only backend.

## Smoke test

Every post-install smoke test copies `agent-tests/fixtures/two-shot.json` to a temp `shots.json`, sets `width` 832, `height` 480 and `fps` 16, and runs:

```sh
opsis doctor --json
opsis keyframes shots.json --backend auto --test 1 --json
opsis produce shots.json --backend auto --quality draft --test 1 --max-attempts 1 --no-audio --json
```

## Verification log

| Date | Path | Hardware | Result | Issue |
|---|---|---|---|---|
| | | | No hardware runs recorded | |
