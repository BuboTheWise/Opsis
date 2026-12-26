# Opsis

> τῶν δὲ λοιπῶν ἡ μελοποιία μέγιστον τῶν ἡδυσμάτων, ἡ δὲ ὄψις ψυχαγωγικὸν μέν, ἀτεχνότατον δὲ καὶ ἥκιστα οἰκεῖον τῆς ποιητικῆς.
>
> "Of the remaining parts, song-making is the greatest of the ornaments; and spectacle, though it stirs the soul, is the least artistic and least proper to the poet's art."
>
> Aristotle, *Poetics* 6, 1450b16–20

*Opsis* (Greek ὄψις) means "sight" or "spectacle". In Chapter 6 of the *Poetics*, Aristotle lists the six parts of tragedy and names song-making (μελοποιία, the art of *melos*) together with spectacle (*opsis*). This repository is the visual sister of [Melos](https://github.com/BuboTheWise/Melos): Melos makes the song, and Opsis plans, checks, and assembles the pictures that go with it.

Opsis is a thin, local-first orchestrator. It does **not** reimplement a video engine. Rendering stays in [WanGP](https://github.com/deepbeepmeep/Wan2GP), which loads Apache 2.0 **Wan 2.2** weights. Opsis adds the deterministic pieces a small model can drive: a beat-locked storyboard, automatic Ollama VRAM handoff, a shot QA retry loop, and an ffmpeg assembler that strips metadata.

It is meant to sit beside [Pithos](https://github.com/BuboTheWise/Pithos), [Kryptos](https://github.com/BuboTheWise/Kryptos), [Pinax](https://github.com/BuboTheWise/Pinax), [Polygraph](https://github.com/BuboTheWise/Polygraph), and [Aedifico](https://github.com/BuboTheWise/Aedifico). A small orchestrator can plan the shots; a 24 GB GPU host renders them.

## Quickstart

```bash
./bootstrap.sh --profile 24gb-3090
opsis doctor --json
opsis storyboard --melos-manifest manifest.json --lyrics lyrics.txt --out shots.json --json
opsis produce shots.json --out-dir runs/demo --backend wangp-cli --json
opsis assemble --storyboard shots.json --clips-dir runs/demo --audio track.mp3 --out final.mp4 --json
```

Offline check, with no downloads:

```bash
./bootstrap.sh --dry-run --skip-models --profile 24gb-3090
opsis produce shots.json --out-dir runs/demo --backend mock --json
```

`opsis produce` is the closed-loop default. It unloads Ollama, renders each shot, runs shot QA, re-seeds only the failed shots, records every attempt in `manifest.json`, and refuses to ship if any shot fails every attempt (exit code 3).

## Hardware tiers

| Tier | Role | Models |
|---|---|---|
| 24 GB RTX 3090 / 4090 | Primary render host | Wan 2.2 TI2V-5B for drafts; A14B FP8 plus the LightX2V 4-step LoRA for image-to-video; S2V-14B for vocal close-ups |
| 16 GB GPU | Drafts with offload | Wan 2.2 TI2V-5B, CPU offload enabled in WanGP |
| 16 GB orchestrator | Plan only | Runs `opsis storyboard`, `opsis qa`, and `opsis assemble`, and dispatches `opsis produce` to the 24 GB host |

Keyframe stills, when you want them, come from Apache 2.0 Qwen-Image or FLUX.1-schnell. Animate those stills with image-to-video rather than asking text-to-video for a whole song.

Clips are short on purpose: about 5–8 seconds at 24 fps, typically 832x480, then stitched on the beat grid.

## CLI

| Verb | What it does |
|---|---|
| `opsis doctor` | Checks nvidia-smi, ffmpeg/ffprobe, WanGP, Ollama, and free disk |
| `opsis bootstrap` | Calls `bootstrap.sh` |
| `opsis storyboard` | Builds `opsis-storyboard/1` `shots.json` from a Melos manifest and/or audio |
| `opsis qa` | Checks one clip for black frames, frozen motion, flicker, duration, size, and fps |
| `opsis produce` | Closed-loop render, QA, retry, and assemble |
| `opsis assemble` | Trims to the shot windows, concatenates, muxes audio, strips metadata |

Every verb accepts `--json`.

Shot QA failure codes: `BLACK_FRAMES`, `FROZEN_CLIP`, `INVALID_VIDEO`, `FLICKER_SPIKE`, `DURATION_MISMATCH`, `RESOLUTION_MISMATCH`, `FPS_MISMATCH`. Each failure includes a short remediation hint.

## Privacy and provenance

- Exports are original generations. Do not sample or clone copyrighted footage, voices, or audio.
- Finished videos are unwatermarked. Assembly passes `-map_metadata -1`, `-map_chapters -1`, and `-fflags +bitexact` so container and encoder tags are stripped.
- The sidecar `manifest.json` (`opsis-manifest/1`) stores SHA-256 hashes, the attempt log, and relative or redacted paths. It does not store hostnames, usernames, or home directories.
- Use only the Apache 2.0 models listed in [`pins.json`](pins.json).

## Hermes

See [`skills/opsis/SKILL.md`](skills/opsis/SKILL.md) for the small-model playbook, including the path where a 16 GB orchestrator dispatches renders to a remote 24 GB GPU node.

## License

MIT. See [LICENSE](LICENSE). WanGP and the Wan 2.2 weights keep their own licenses; the pinned Wan 2.2 checkpoints used here are Apache 2.0.
