---
name: opsis
description: Drive the Opsis local video CLI (doctor, profiles, storyboard, qa, produce, assemble). Bootstrap autodetects NVIDIA, discrete AMD ROCm, and BC-250 GPUs, with --profile and --gpu overrides.
---

# Opsis Skill

Use the high-level `opsis` verbs with `--json`. Do not invent ffmpeg filter graphs when a verb exists. Opsis does not replace WanGP; WanGP renders, Opsis plans, checks, retries, and assembles.

## Default workflow

1. `opsis doctor --json` and, if needed, `opsis profiles --json`
2. `opsis storyboard --melos-manifest manifest.json --out shots.json --json`
3. `opsis produce shots.json --out-dir runs/job --backend wangp-cli --json`
4. If produce exits 3, read `next_actions` and `attempts`, fix only the failed shots, and rerun `opsis produce`. Never ship a failed manifest.
5. If you assembled separately: `opsis assemble --storyboard shots.json --clips-dir runs/job --audio track.mp3 --out final.mp4 --json`

## Hardware profiles

`./bootstrap.sh` autodetects GPUs and selects the highest-VRAM supported profile. Use `./bootstrap.sh --list-profiles` to see the choice without installing.

| Profile | Use |
|---|---|
| `nvidia-24g` | NVIDIA 22 GB or more |
| `nvidia-16g` | NVIDIA 14-21 GB |
| `nvidia-12g` | NVIDIA 8-13 GB |
| `amd-rocm-24g` | Discrete AMD ROCm 20 GB or more |
| `amd-rocm-16g` | Discrete AMD ROCm 12-19 GB |
| `bc250-16g` | AMD BC-250 / Cyan Skillfish gfx1013, 16 GB unified memory |
| `cpu-orchestrator` | No CUDA/ROCm GPU; plan, QA, assemble, or dispatch remotely |

Override with `--profile <name>` and `--gpu <index>`, or `OPSIS_PROFILE` and `OPSIS_GPU`. The same flags work on `opsis doctor`, `opsis profiles`, and `opsis produce`.

On `bc250-16g`, prefer Wan 2.2 TI2V-5B at 480p-704p. `opsis produce` unloads Ollama with `keep_alive: 0` before every render on that profile.

## 16 GB orchestrator to remote 24 GB GPU

On a `cpu-orchestrator` host, build and check the storyboard locally. Send `shots.json` to the 24 GB GPU node and run `opsis produce` there with `--backend wangp-cli`. Pass `--ollama-url` for the Ollama server on that GPU node so VRAM is freed before WanGP loads. Copy back `final.mp4` and `manifest.json` only after `status` is `passed`.

## Shot preview

Before a full-song render, check a few shots:

- `opsis produce shots.json --out-dir runs/preview --backend wangp-cli --test --json` renders the first 3 shots.
- `opsis produce shots.json --out-dir runs/preview --backend wangp-cli --test 1 --json` renders the first shot.
- `opsis produce shots.json --out-dir runs/preview --backend wangp-cli --shots 001,010,032 --json` renders those shot IDs.

`--test` and `--shots` are mutually exclusive. An unknown shot ID is an error. If audio is assembled, it is trimmed to the selected shots: one span for contiguous shots, and concatenated per-shot slices when `--shots` skips shots. The preview MP4 should be playable and in sync.

## VRAM

`opsis produce` unloads loaded Ollama models before rendering and restores them afterward. Do not start a heavy render while a large language model is still resident on the same GPU.

## QA codes

| Code | What to do |
|---|---|
| `BLACK_FRAMES` | Re-seed and add visible lighting to the keyframe prompt |
| `FROZEN_CLIP` | Re-seed and add subject or camera motion |
| `FLICKER_SPIKE` | Re-seed and lower guidance slightly |
| `INVALID_VIDEO` | Render the shot again |
| `DURATION_MISMATCH` / `RESOLUTION_MISMATCH` / `FPS_MISMATCH` | Render again at the storyboard duration, size, and fps |

## Rules

- Prefer `opsis produce` over one-shot renders.
- Keep clips original. Do not use copyrighted footage, voices, or audio as generation inputs.
- Use only the Apache 2.0 models in `pins.json`.
- Do not write personal names, usernames, home paths, or private hostnames into storyboards or manifests.
