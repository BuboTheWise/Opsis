# How Opsis Works

![Opsis pipeline: from song to finished music video](diagrams/pipeline.svg)

Diagram source: [diagrams/pipeline.d2](diagrams/pipeline.d2). Regenerate with `d2 --theme=200 --pad=32 docs/diagrams/pipeline.d2 docs/diagrams/pipeline.svg`.

This is the plain-English tour of Opsis. You do not need to know how video models work to follow it. For commands and flags, see the [README](../README.md).

## Four-step workflow

Run these steps in order. Every render, assembly, and keyframe run automatically writes a labeled `contact-sheet.jpg`, so you can review all shots in one image.

### Step 1 — Plan

```fish
opsis storyboard --audio track.mp3 --lyrics lyrics.txt --out shots.json
opsis persona pull claudia
```

This creates `shots.json`. The persona download is only needed for a recurring character.

### Step 2 — Draft + contact sheet

```fish
opsis produce shots.json --backend wangp-cli --audio track.mp3 --quality draft --out-dir runs/draft --allow-best-effort
```

Open `runs/draft/contact-sheet.jpg`. Each tile is labeled with its shot number; `FAIL` marks a shot that did not pass QA. Edit the prompts in `shots.json` for any shot that needs changing.

### Step 3 — Keyframes + contact sheet

```fish
opsis keyframes shots.json --backend wangp-cli
```

This creates one scene still per shot in `keyframes/`, next to `shots.json`, plus `keyframes/contact-sheet.jpg`. Shots with a persona use that persona's reference image to keep the character consistent. Existing keyframes are skipped, so rerunning the command continues where it stopped. To regenerate specific stills:

```fish
opsis keyframes shots.json --shots 017,041 --overwrite
```

Use `opsis keyframes shots.json --test 3` to try the first three shots first.

### Step 4 — Surgical rerender or full production cut

To fix only some shots in an existing cut:

```fish
opsis produce shots.json --out-dir runs/draft --rerender 017,041
```

To render the full production cut into a new directory:

```fish
opsis produce shots.json --backend wangp-cli --audio track.mp3 --quality final --out-dir runs/final
```

`opsis produce` automatically uses the keyframes from Step 3: image-to-video for regular shots and InfiniteTalk for lip-sync shots.

If a run stops or some shots fail, resume it:

```fish
opsis produce shots.json --out-dir runs/final --resume
```

`--resume` reuses passing clips and renders only missing or failed shots. `--rerender` renders only the listed shots and keeps all other clips. Both rebuild `final.mp4` on the storyboard timeline and refresh `contact-sheet.jpg`. Both remember the previous run's backend, quality, and audio unless you pass new values. If the previous run was a preview (`--test` or `--shots`), they keep that preview's set of shots.

To rebuild a contact sheet at any time (CPU only):

```fish
opsis contact-sheet runs/draft
```

The target can be a renders directory, its `shots/` directory, a keyframes directory, or a single `.mp4` file. Options: `--out`, `--cols 4`, and `--tile-width 416`.

## Distributed rendering

Any machine with Opsis installed can share rendering work: a few 16 GB BC-250 Pithos boxes, a standalone GPU desktop, or a CPU machine that only coordinates and assembles. No server, broker, or daemon is needed. Check a machine first with `opsis capabilities` (or `opsis capabilities --profile bc250-16g --json`).

### Three 16 GB Pithos boxes: shared folder

Use a mounted shared folder (NFS, SMB, or SSHFS) that all machines can write to.

1. On any machine, create the queue. It copies the storyboard, audio, keyframes, and personas into the folder:
   ```fish
   opsis queue init shots.json --dir /mnt/shared/job --audio track.mp3 --quality final
   ```
2. On each of the three Pithos boxes, start a worker. `--allow-5b-fallback` renders every shot with Wan 2.2 TI2V-5B, so no 24 GB GPU is required. Lip-sync shots rendered this way are ordinary animated shots without audio-driven lip-sync.
   ```fish
   opsis worker /mnt/shared/job --backend wangp-cli --profile bc250-16g --capable-only --allow-5b-fallback
   ```
3. Check progress, then assemble on any machine:
   ```fish
   opsis queue status /mnt/shared/job
   opsis queue finish /mnt/shared/job
   ```
   The result is `/mnt/shared/job/renders/final.mp4` and `/mnt/shared/job/renders/contact-sheet.jpg`.

For still images, create a separate queue with `--stage keyframes`; finishing it writes `/mnt/shared/job/keyframes/contact-sheet.jpg`.

Workers claim shots with exclusive lock files and refresh their claims while rendering. If a machine stops, another worker reclaims its shot after 45 minutes without a heartbeat (`--stale-minutes` changes this). Use `--once` or `--max-shots N` to limit a worker. Run a worker again to retry failed shots. `opsis queue finish` also accepts `--audio`, `--allow-best-effort`, and `--burn-lyrics`. File-sync tools such as Syncthing do not provide immediate atomic locking; prefer a mounted share, or use fixed shards when moving files by USB.

### Three 16 GB Pithos boxes: fixed shards

Copy the same storyboard and its media to each box, and run one command per box:

```fish
# Box 1
opsis produce shots.json --out-dir runs/shard1 --backend wangp-cli --profile bc250-16g --allow-5b-fallback --shard 1/3
```

```fish
# Box 2
opsis produce shots.json --out-dir runs/shard2 --backend wangp-cli --profile bc250-16g --allow-5b-fallback --shard 2/3
```

```fish
# Box 3
opsis produce shots.json --out-dir runs/shard3 --backend wangp-cli --profile bc250-16g --allow-5b-fallback --shard 3/3
```

`opsis keyframes` accepts the same `--shard K/N` flag. Shards do not assemble the full song. Bring the results together and assemble:

```fish
mkdir -p runs/combined/shots
cp runs/shard1/shots/*.mp4 runs/shard2/shots/*.mp4 runs/shard3/shots/*.mp4 runs/combined/shots/
cp runs/shard1/shard-1-of-3.json runs/shard2/shard-2-of-3.json runs/shard3/shard-3-of-3.json runs/combined/
opsis assemble --storyboard shots.json --clips-dir runs/combined/shots --audio track.mp3 --out runs/combined/final.mp4
```

### Hybrid swarm: Pithos boxes and a 24 GB desktop

Create the queue as above. Leave out `--allow-5b-fallback` on the smaller boxes so that 14B and lip-sync shots wait for the larger GPU. The 24 GB worker takes those shots first and then helps with the rest.

```fish
# Each 16 GB Pithos box
opsis worker /mnt/shared/job --backend wangp-cli --profile bc250-16g --capable-only
```

```fish
# Standalone 24 GB desktop, or any other machine with Opsis
opsis capabilities --json
opsis worker /mnt/shared/job --backend wangp-cli --capable-only
```

Omit `--profile` to autodetect the hardware. A CPU-only machine can create, monitor, and finish the queue but does not claim render jobs.

### Two GPUs in one machine

```fish
opsis keyframes shots.json --backend wangp-cli --gpus 0,1
opsis produce shots.json --out-dir runs/final --backend wangp-cli --audio track.mp3 --gpus 0,1
```

This starts one worker per GPU on the same kind of queue, assembles the result automatically, and stops all workers on Ctrl-C.

Queue records use anonymous worker IDs and relative paths; they do not store hostnames, usernames, or IP addresses.

### How the shared queue coordinates workers

`opsis queue init` snapshots the storyboard and copies its media into the queue, writing `queue.json` last. Each worker creates `claims/<shot>.lock` with an exclusive file create, renders into a local temporary directory, and publishes the result before writing `done/<shot>.json` or `failed/<shot>.json`. A heartbeat keeps long renders from being reclaimed. If a worker loses its claim, it discards its result instead of overwriting the replacement. `opsis queue finish` verifies the published files and assembles them on the original timeline.

## The mental model: making a film

Think of Opsis as a small film crew that works for you, all on your own computer:

| Film crew | Opsis stage | In one sentence |
|---|---|---|
| Director's storyboard | 1. Storyboard & Audio | Plan every shot of the song before anything is filmed. |
| Stage prep | 2. Media & Persona Prep | Gather the pictures and sound each shot needs. |
| Clear the stage | 3. Hardware & VRAM Handoff | Free the graphics card so the video model has all the room. |
| Camera roll | 4. Shot Rendering | Film each shot, one at a time. |
| Dailies review | 5. Automated QA & Self-Healing | Watch each take, and reshoot the bad ones. |
| Final cut | 6. Clean Assembly & Export | Join the good takes, add the song, and export a clean file. |
| Production notes | 7. Hardware Scorecard | Write down how fast each machine was, without saying whose machine it is. |

Opsis does not draw the pictures itself. The actual video engine is [WanGP](https://github.com/deepbeepmeep/Wan2GP), which runs the open Wan 2.2 models. Opsis is the organizer around it: it plans, prepares, checks, retries, and assembles.

## The seven stages

### 1. Storyboard & Audio

You start with two things: the **song** (your audio track) and a **storyboard** file called `shots.json`.

The storyboard is a shot-by-shot script. For each shot it says when the shot starts and ends in the song, how the camera moves, the lighting and mood, what a character wears, and whether a character (a **persona**) appears or sings in that shot. `opsis storyboard` can build a first draft from a song's timing and lyrics, and you or an agent can edit it afterwards.

### 2. Media & Persona Prep

Before the graphics card does any work, Opsis checks what each shot needs and gathers it:

- **Character reference.** If a shot features a persona, Opsis writes that character's description and wardrobe into the shot's prompt. The persona face sheet is a multi-panel reference grid, so it is never handed to a video model as a starting picture; only a real per-shot keyframe (`shot-NNN.png`) is. Personas are stored in a local cache, and Claudia is bundled inside Opsis, so this works offline even before any download.
- **Generated keyframes.** `opsis keyframes` uses WanGP's built-in Qwen image models to turn the character reference and each shot's description into a single scene picture. The next `opsis produce` finds these pictures automatically.
- **Audio slicing.** If a shot is a singing close-up, Opsis cuts out just that shot's slice of the vocal track (or of the full song if no separate vocal track exists), so the lip-sync model hears only the part it has to match.
- **Automatic fallback.** Some shots ask to animate a starting picture (image-to-video or lip-sync). If no per-shot keyframe exists, Opsis switches the shot to text-to-video with the full character and scene prompt instead of animating an empty black frame or a reference grid.

What was attached, and why, is written down next to each shot, so you can always see what the engine was given.

### 3. Hardware & VRAM Handoff

Graphics cards have a limited amount of fast memory (VRAM), and video models are hungry. On the same machine, a chat model (for example one loaded by Ollama) may already be using that memory.

So Opsis:

1. **Detects your GPU** and picks a matching memory profile, from a 16 GB BC-250 up to a 24 GB card such as an RTX 3090.
2. **Asks Ollama to let go of its models** (`keep_alive: 0`), so the video model gets the memory to itself. On a 16 GB BC-250 this happens before every render attempt, because there is no spare room.
3. Afterwards, it can load the chat models back again.

### 4. Shot Rendering via Wan2GP

Opsis hands Wan2GP one small job file per shot, with the right model for that moment, and renders shots one at a time. See the table below for the four rendering modes.

You can render a quick preview first: `--test 1` renders only the first shot, `--shots 001,032` renders chosen shots, and `--quality draft` renders smaller and faster while you check the look.

### 5. Automated QA & Self-Healing Loop

Every finished clip is checked automatically, the way a film crew reviews the day's footage ("dailies"). Opsis looks for:

- broken or missing video files,
- all-black frames,
- frozen clips where nothing moves,
- low-motion clips, which pass with a `LOW_MOTION` warning,
- harsh flicker,
- the wrong length, size, or frame rate.

If a shot fails, Opsis changes the random seed and adjusts the motion prompt or guidance for that shot only, then tries again, up to **3 attempts** in total. Only the failed shot is redone.

If the problem is a **configuration error**, such as a model name the engine does not know, retrying cannot help. Opsis stops that shot after the first attempt instead of wasting graphics-card time.

If a shot still fails after all attempts, Opsis does not assemble or ship the video. It writes down what failed and what to do next in `manifest.json`.

### 6. Clean Assembly & Export

Once every shot passes, Opsis:

1. trims each clip to its planned length and puts the clips in storyboard order,
2. adds your original song as the soundtrack,
3. optionally burns in timed lyrics (`--burn-lyrics`),
4. strips identifying metadata from the file,
5. writes `final.mp4` and a `manifest.json` receipt that records every attempt, file fingerprints, and the settings used.

Finished videos carry **no watermark**.

### 7. OPSEC-Clean Hardware Scorecard

Every `opsis produce` run also writes `metrics.json` in the renders folder: how long each shot took, the speed per step, and peak memory use when it can be read.

`opsis score record` copies scrubbed versions of those numbers into `results/*.json`, and `opsis score leaderboard --write` rebuilds [`SCORECARD.md`](../SCORECARD.md), which compares machines such as a BC-250 and an RTX 3090 side by side. The records keep only the GPU product name, memory sizes, software versions, render settings, and timings.

## The four rendering modes

| Mode | WanGP model | What it does | When it is used |
|---|---|---|---|
| **Text-to-Video** (`t2v`) | `t2v_2_2` (Wan 2.2 14B) | Builds a moving scene from the written prompt alone. | Atmosphere, landscapes, and establishing shots with no starting picture. Also the fallback when an image-to-video shot has no picture. |
| **Image-to-Video** (`i2v`) | `i2v_2_2` (Wan 2.2 14B) | Animates a starting picture, keeping its framing and look. | Shots that start from a keyframe or a character portrait, where identity and composition should stay locked. |
| **Lip-sync** (`infinitetalk`) | `infinitetalk` (InfiniteTalk on the Wan 2.1 14B base) | Animates a portrait to a slice of vocal audio, so mouth and head motion follow the singing. | Singing close-ups. Storyboards that ask for the Wan 2.2 speech-to-video model are routed here, because the pinned WanGP does not include that model. |
| **Hybrid 5B** (`ti2v`) | `ti2v_2_2` (Wan 2.2 TI2V-5B) | One compact model that handles both text-guided and image-guided shots. | The default on a 16 GB BC-250 and other smaller GPUs, where the 14B models are too heavy. |

The 14B modes give the richest results on 24 GB cards. The 5B hybrid keeps the same workflow working on 16 GB hardware.

## Built for the smallest machine first

Opsis is designed so the **lowest common denominator** can run the whole job: a standalone **16 GB BC-250** Pithos box, driven by a small local language model.

- **Simple, predictable commands.** Each job is one high-level verb (`opsis storyboard`, `opsis produce`, `opsis qa`, `opsis assemble`, `opsis score`), and every verb can answer in `--json`, so a small model does not have to invent ffmpeg commands.
- **Clear failure messages.** Each failed check comes with a short hint and a list of next actions, so a small model knows what to fix.
- **Automatic memory handoff.** Ollama is unloaded before rendering, which matters most when 16 GB is shared by everything on the box.
- **A compact model.** The 5B hybrid fits 16 GB, and the offline install can carry its weights so an air-gapped box never needs the network.

The same commands scale up without changes. On a 24 GB card, Opsis picks the larger 14B models and a memory profile that keeps more of the model on the card. A machine with no suitable GPU can still plan, check, and assemble, and hand the rendering to a GPU machine.

## Privacy and OPSEC by design

- **No watermarks** on finished videos.
- **Metadata stripped.** Assembly removes container and encoder tags, including chapter data.
- **Scrubbed receipts.** `manifest.json` stores relative or redacted paths, not home folders, usernames, or hostnames.
- **Scrubbed scorecards.** Shared `results/*.json` records and `SCORECARD.md` leave out hostnames, usernames, home paths, email addresses, IP addresses, prompts, shot ids, and project names. `opsis score validate` rejects records that contain them.
- **Local-first.** Rendering happens on your own hardware. After the models and personas are downloaded, the workflow can run offline.
