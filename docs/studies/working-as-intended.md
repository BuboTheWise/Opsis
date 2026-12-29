# Craft study: Working as Intended

Source: a behavioral and craft analysis of *Working as Intended* by Telosapien ([Claudia by anabology](https://claudia.gallery)). Watch: [https://www.youtube.com/watch?v=Z6_ENp_fO_Y](https://www.youtube.com/watch?v=Z6_ENp_fO_Y).

This note keeps abstract, structural takeaways only. It does not reproduce lyrics, frames, or audio, and the video was not downloaded. Measured shot data below comes from an ffmpeg scene-detect pass supplied with the study request: 37 shots, median 7.2 s, mean 7.3 s, min 1.8 s, max 18.6 s. Buckets: `<2 s`: 1, `2-4 s`: 6, `4-6 s`: 6, `6-8 s`: 18, `8 s or more`: 6. Hard cuts only, landing on downbeats or phrase starts.

Demeanor is out of scope here. Opsis already has the `claudia/composed-play` persona-direction preset and a `closer` beat. This study only cross-references that work.

Comparison storyboard: v18a3 `shots.json` (45 shots, 330.072 s). Numbers come from `opsis craft-stats shots.json --anchor-set "hardware lab"`. Framing and camera labels are inferred from prompt text because v18a3 declares neither `framing` nor `camera_motion`. Nine v18a3 shots have no framing token in the keyframe line; even if every one of those were a close-up, CU+MCU+ECU would still sit near 51%, far from the 85-90% target.

## Reference cut versus v18a3

| Measure | Working as Intended | Opsis builder today | v18a3 |
|---|---|---|---|
| Shot count | 37 | duration / ~6.5 s | 45 |
| Median shot length | 7.2 s | target 6.5 s, range 5-8 s | 7.388 s |
| Mean / min / max | 7.3 / 1.8 / 18.6 s | 5-8 s when the song allows | 7.335 / 5.372 / 11.101 s |
| CU+MCU share | about 85-90% | no framing target | 31.1% (ECU 2, CU 7, MCU 5, MS 12, MWS 6, WS 4, unknown 9) |
| Dominant camera | one slow move; push-in most, pull-back second; static avoided | default text: "Gentle continuous camera motion" | push-in 16, track 7, pull-back 4, orbit 4, crane 3, unspecified 7, static 2, mixed 2 |
| Hands as main subject | hidden; not the subject | runbook still allows hands-only prop inserts | 4.4% (`shot-009`, `shot-019`) |
| Lip-sync / sing-to-camera | about 70-80% of shots | only `[close-up]` lyric tags or `--lip-sync-vocals` | 15.6% (7/45) |
| Cuts off beat grid | hard cuts on downbeats or phrase starts | snaps when `beats_s` is present | 10/44 internal cuts miss by more than one frame |
| Anchor-set returns | open, verse 2 start, one bridge flash, close | no `anchor_set` field | 10 returns to the lab; the closer leaves for a rooftop |
| Ending | rule-breaking closer back at the anchor set | no closer convention | closing CU after the lab, on a rooftop, lantern held to camera |

v18a3 keeps a similar median length and uses hard concat cuts. It diverges on framing, lip-sync share, hands-heavy inserts, beat alignment, camera mix, and the ending.

## Findings

### Framing

The reference cut stays in CU or MCU for about 85-90% of shots. MS appears only when a gesture or prop matters to the line. Wides are almost absent until the end. The singer is dead centre in nearly every shot, and backgrounds are often symmetrical.

**How Opsis does this today:** `src/opsis/storyboard.py` uses close-up / wide regexes only to choose full versus short identity text. `opsis storyboard` writes no `framing` field. `opsis craft-stats` can now count framing mix from declared fields or prompt text.

**Gap:** nothing plans or enforces a CU/MCU majority, centre framing, or late wides. v18a3 is medium-shot heavy, and `shot-009` is a hands CU rather than a face CU.

### Camera

Each reference clip uses one dominant smooth motion. A slow push-in is the most common, a slow pull-back is second, and a slow track or orbit is occasional. Static shots are avoided.

**How Opsis does this today:** motion lives only in free-text `motion_prompt`. The builder default is `Gentle continuous camera motion, stable subject.` QA treats near-still clips as `LOW_MOTION` warnings, and `FROZEN_CLIP` fails truly static clips. There is no `camera_motion` field.

**Gap:** the builder does not name one move. v18a3 often asks for one slow move, but 7 shots are unspecified, 2 are mixed (`shot-022`, `shot-029`), and 2 read as static (`shot-017`, `shot-034`).

### Subject

Each reference clip has one primary action (a head move, a gesture, or singing) inside a fixed posture that starts from the keyframe pose.

**How Opsis does this today:** optional `acting_beats` are appended to the composed prompt. Lint does not count actions. Continuity only blocks singing language on non-lip-sync shots.

**Gap:** nothing requires one action from the keyframe pose. Several v18a3 shots stack walking, handing, soldering, or tool use on top of camera motion.

### Lighting

Palettes change per setting, but portrait lighting on the face stays constant: a strong flattering key plus a bright hair rim. That constant face lighting is the glue across worlds.

**How Opsis does this today:** the builder style prompt says `coherent lighting`. Keyframe settings append `Photographic 35mm film still...`. Persona identity text does not carry a portrait-lighting constant. v18a3 repeats setting palettes and `cinematic lighting` / `sharp focus`, not a locked key-plus-rim.

**Gap:** no shared face-lighting clause is injected across persona shots.

### Depth of field

The reference cut is heavily shallow, which hides background artifacts.

**How Opsis does this today:** neither the builder nor keyframe composition adds a DOF clause. v18a3 asks for `sharp focus` on most shots; only a few lines mention shallow depth of field.

**Gap:** shallow DOF is not a default, and v18a3 often asks for the opposite.

### Escalation

Act 1 (0:00-1:01) uses intimate spaces. Act 2 (1:01-2:29) moves to mid-scale societal settings. Act 3 (2:29-3:58) goes global: giant halls and a stadium. Setting scale tracks the song arc, so the climax comes from environment scale, not complex action.

**How Opsis does this today:** storyboards may carry `sections[]` with names and times. The builder does not map sections onto setting scale.

**Gap:** no planner raises environment scale by act. v18a3 does widen in the final chorus (plaza, city, rooftop), then returns to lab coverage; that is a partial match, driven by hand-written prompts.

### Anchor set

One home-base setting opens the video, returns at the start of verse 2, flashes once in the bridge, and closes the video.

**How Opsis does this today:** shots have no `setting` field and the board has no `anchor_set`. `opsis craft-stats --anchor-set "..."` can count prompt matches.

**Gap:** recurring-set support is missing. v18a3 uses the lab as a frequent base (10 returns) but does not follow the four-beat open / verse-2 / bridge flash / close pattern, and the last shot is a rooftop CU.

### Lip sync

The singer sings to camera in about 70-80% of reference shots.

**How Opsis does this today:** a lyric line marked `[close-up]` sets `lip_sync` and `s2v`. `--lip-sync-vocals` marks every shot that overlaps a lyric. Lint requires `lip_sync` shots to use mode `s2v`. Small profiles cannot run 14B lip-sync.

**Gap:** nothing targets a 70-80% sing-to-camera share. v18a3 marks 7/45 shots (15.6%), clustered in the bridge plus two chorus shots.

### Artifacts

Hands and drift are hidden with tight framing, quick cutaways after gestures, constant slow camera motion, and shallow DOF.

**How Opsis does this today:** negatives include deformed hands. `docs/PROP-LIMITS.md` and the runbook still recommend a tight hands-only close-up for a complex prop. Hero-prop lint warns on unreliable actions, including two-handed manipulation.

**Gap:** the craft rule is to keep hands off the main subject. v18a3 `shot-009` is a 7.62 s hands-only hero-prop cut: two hands, a held blade, and a push-cut through a cable, with `persona: null`. That is the failure mode this study flags. `shot-019` is a second hands-assembly CU. `docs/RUNBOOK.md` currently steers authors toward that insert.

### Ending device

The reference closer returns to the anchor set, holds a closed-mouth smile, then breaks the established rules. It lands because it breaks those rules.

**How Opsis does this today:** a shot may set `"beat": "closer"` under `persona_direction` to use the preset closing sequence. There is still no rule-break flag and no requirement that the last shot return to the anchor set. v18a3 does not set `persona_direction`.

**Gap:** v18a3 ends on a rooftop close-up with a held lantern and a fade, after lab shots `shot-044` and `shot-045`. The last shot does not return to the home-base set, and it does not break a previously locked visual rule.

### Hard cuts and duration

Reference shots cluster around 7 s, with hard cuts on downbeats or phrase starts. A few shots run under 2 s or over 8 s.

**How Opsis does this today:** `MIN_SHOT_S = 5`, `MAX_SHOT_S = 8`, `TARGET_SHOT_S = 6.5`. Boundaries snap to a beat list when `beat_grid.beats_s` or `beats_s` is present. `src/opsis/storyboard.py` `_dig_beats` does not read `first_half` / `second_half` bpm grids. Assembly concatenates trimmed clips with hard cuts.

**Gap:** v18a3 stores a two-half bpm grid and still has 10 cuts more than one frame off the reconstructed beats, including phrase-aligned cuts at section starts. Two break shots run about 11 s. Lint does not report off-grid cuts or out-of-range durations.

## Lessons for Wan 2.2 i2v on a 3090 and BC-250

Lowest common denominator first. A board that must run on both hosts should satisfy the BC-250 limits, then use 3090 headroom only where it does not change the cut.

1. **Plan for 16 GB unified memory and TI2V-5B.** The `bc250-16g` profile renders Wan 2.2 TI2V-5B at 480p-704p, unloads Ollama before every attempt, and cannot run 14B lip-sync. `--allow-5b-fallback` turns lip-sync shots into ordinary animated shots.
2. **Keep one window.** Wan 2.2 is counted at 16 fps, `4n+1` frames, clamped to 17-129. Draft caps at 81 frames (~5 s). Fast/final cap at 129 frames (~8 s). Stay inside 5-8 s so a shot is one window on both hosts.
3. **One action, one camera move, locked pose from the keyframe.** TI2V-5B and 14B i2v both drift when a clip asks for walking, handing, cutting, and a compound camera path together.
4. **CU/MCU, centre frame, shallow DOF.** Tight face framing plus shallow DOF hides hand errors and background melt on both 5B and 14B. Do not make hands the subject.
5. **Constant face lighting, changing set palette.** Write the key and hair rim once per persona shot so identity holds when the world changes.
6. **Hard cuts on the beat grid.** Generate at 16 fps, assemble at the storyboard fps. Do not depend on in-model transitions.
7. **3090 headroom is optional, not the plan.** `nvidia-24g` can run 14B FP8 i2v and InfiniteTalk lip-sync. Use that for vocal close-ups after the LCD board already works on 5B. Lip-sync share near 70-80% is a 3090-class target; a BC-250 cut needs a 5B-safe fallback that still sings to camera in the prompt without claiming audio-driven sync.
8. **Avoid 11 s shots and chained hero-prop action on the small host.** v18a3 `shot-020` and `shot-022` exceed 8 s. `shot-009` asks 5B/14B for a two-handed cut that `docs/PROP-LIMITS.md` already marks not yet reliable.

## What landed with this study

- `opsis craft-stats` in `src/opsis/craft_stats.py` reports framing mix, camera-motion mix, hands-as-subject share, median shot length, cuts off the beat grid, and anchor-set returns.
- Remaining product gaps are filed as atomic issues, listed below.

## Issues

Each issue body names its card type (`spec:` or `FIX`) and carries acceptance criteria plus test commands.

- [#61](https://github.com/BuboTheWise/Opsis/issues/61) spec: Add optional framing, camera_motion, setting, and anchor_set storyboard fields
- [#62](https://github.com/BuboTheWise/Opsis/issues/62) spec: Document constant portrait lighting and shallow DOF prompt clauses
- [#63](https://github.com/BuboTheWise/Opsis/issues/63) spec: Document the hands-as-subject policy for craft storyboards
- [#64](https://github.com/BuboTheWise/Opsis/issues/64) spec: Document anchor-set returns and a rule-breaking closer
- [#65](https://github.com/BuboTheWise/Opsis/issues/65) FIX: Reconstruct beat times from beat_grid bpm halves
- [#66](https://github.com/BuboTheWise/Opsis/issues/66) FIX: Make opsis lint warn when a cut misses the beat grid
- [#67](https://github.com/BuboTheWise/Opsis/issues/67) FIX: Make opsis lint warn when shot duration is outside 5-8 seconds
- [#68](https://github.com/BuboTheWise/Opsis/issues/68) FIX: Default storyboard motion_prompt to one slow push-in
- [#69](https://github.com/BuboTheWise/Opsis/issues/69) FIX: Default builder keyframe prompts to medium close-up
- [#70](https://github.com/BuboTheWise/Opsis/issues/70) FIX: Validate optional framing and camera_motion values in schema (depends on #61)
- [#71](https://github.com/BuboTheWise/Opsis/issues/71) FIX: Inject the portrait lighting clause into persona keyframe prompts (depends on #62)
- [#72](https://github.com/BuboTheWise/Opsis/issues/72) FIX: Inject the shallow DOF clause into keyframe prompts (depends on #62)
- [#73](https://github.com/BuboTheWise/Opsis/issues/73) FIX: Make opsis lint warn when hands are the main subject (depends on #63)
- [#74](https://github.com/BuboTheWise/Opsis/issues/74) FIX: Make opsis lint warn when lip-sync share is below 70 percent
- [#75](https://github.com/BuboTheWise/Opsis/issues/75) FIX: Make opsis lint warn on static or mixed camera motion
- [#76](https://github.com/BuboTheWise/Opsis/issues/76) FIX: Make opsis lint warn when the last shot misses the anchor set (depends on #64)
- [#78](https://github.com/BuboTheWise/Opsis/issues/78) FIX: Make opsis lint warn when a shot stacks more than one acting beat

Demeanor stays on the existing `claudia/composed-play` preset and `closer` beat.
