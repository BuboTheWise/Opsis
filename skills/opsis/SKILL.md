---
name: opsis
description: Drive the Opsis local video CLI (doctor, storyboard, qa, produce, assemble) on a 24 GB GPU, or plan on a 16 GB orchestrator and dispatch renders to a remote 24 GB GPU node.
---

# Opsis Skill

Use the high-level `opsis` verbs with `--json`. Do not invent ffmpeg filter graphs when a verb exists. Opsis does not replace WanGP; WanGP renders, Opsis plans, checks, retries, and assembles.

## Default workflow

1. `opsis doctor --json`
2. `opsis storyboard --melos-manifest manifest.json --out shots.json --json`
3. `opsis produce shots.json --out-dir runs/job --backend wangp-cli --json`
4. If produce exits 3, read `next_actions` and `attempts`, fix only the failed shots, and rerun `opsis produce`. Never ship a failed manifest.
5. If you assembled separately: `opsis assemble --storyboard shots.json --clips-dir runs/job --audio track.mp3 --out final.mp4 --json`

## 16 GB orchestrator to remote 24 GB GPU

On a 16 GB box, build and check the storyboard locally. Send `shots.json` to the 24 GB GPU node and run `opsis produce` there with `--backend wangp-cli`. Pass `--ollama-url` for the Ollama server on that GPU node so VRAM is freed before WanGP loads. Copy back `final.mp4` and `manifest.json` only after `status` is `passed`.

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
