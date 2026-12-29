# Agent-in-the-loop tests

`opsis agent-test` asks a Hermes agent to drive Opsis (and, with `--with-melos`, Melos) and grades the files against an expected sample. Mock mode needs no GPU. Real mode uses `wangp-cli` at `--quality draft`.

The runner never touches a live `~/.hermes` profile. It creates a temp workspace, copies `skills/opsis/SKILL.md` into an isolated `HERMES_HOME/skills/opsis/`, and starts Hermes non-interactively. Prompts contain no absolute paths. The agent must run `opsis where --json` (and `melos where --json` for the song-to-video scenario).

Path discovery order: `OPSIS_HOME` / `MELOS_HOME` / `PITHOS_MUSIC_HOME`, then `/home/<user>/.config/bubo/paths.toml` (created on first `opsis where`), then the installed package, then a bounded search of `/home/<user>/Desktop` and `/home/<user>`.

`paths.toml` schema:

```toml
opsis_home = "/home/<user>/Opsis"
melos_home = "/home/<user>/Melos"
pithos_music_home = "/home/<user>/Pithos"
wangp_dir = "/home/<user>/Opsis/engines/Wan2GP"
project_roots = ["/home/<user>/Opsis"]

[notify]
enabled = false
webhook_url = ""
command = ""
```

Notifications stay off unless `enabled = true` and a webhook URL or shell command is set. A sibling `/home/<user>/.config/bubo/notify.toml` can hold the same keys. Do not commit webhook secrets.

Verified Hermes invocation (NousResearch/hermes-agent):

- `hermes chat --query-file` answers and exits on non-TTY stdio; `--oneshot` forces that (`apps/docs/content/en/reference/cli-commands.md`, `hermes_cli/_parser.py`).
- `-s` / `--skills` preloads a skill (`hermes_cli/_parser.py`, `cli.py` `_parse_skills_argument`, `agent/skill_commands.py` `build_preloaded_skills_prompt`).
- Skills are read from `$HERMES_HOME/skills` (`tools/skills_tool.py` `_skills_dir`).
- Launch flags, including `skills`, are forwarded by `hermes_cli/gateway_chat.py`.

## Run it yourself

```fish
python -m pip install -e .
opsis where
opsis doctor
opsis projects
opsis status
opsis clean --dry-run
opsis agent-test --all --with-melos --backend mock --agent stub --model stub
```

For a real Hermes agent and `wangp-cli` draft, use `--backend real --agent hermes --model <ollama-model>` and pick the local Ollama model. `opsis produce` unloads Ollama before WanGP loads.

`--with-melos` runs `melos agent-test --json` and reads each row's `scenario`, `status`, `song_path`, and `song_sha256`. If that verb is missing, the Melos battery row is **SKIP**, not FAIL.

## Ask a Hermes agent

```text
Load the opsis and melos skills. Run opsis where and melos where. If a repo is missing, clone it from github.com/BuboTheWise and pip install -e it. Run doctor on this machine. Run the mock battery: opsis agent-test --all --with-melos --backend mock. If doctor reports no usable GPU here, run the real battery on a GPU host the user names over SSH; otherwise run it locally with --backend real --model <your ollama model>. Report the combined PASS/FAIL table, the path to the final muxed video, and the human_command for each step.
```

## Read the results

`opsis where`, `opsis projects`, and `opsis agent-test` print numbered Step lines, a PASS/FAIL table, and a `next:` command. `--json` prints the same result for agents and uses the same exit code.

Each scenario prints `Step 1/3`, `Step 2/3`, `Step 3/3`, then a `PASS` or `FAIL` line per check. A failed check names the problem and a hint, for example re-roll with `opsis produce --rerender` or resume with `--resume`.

The combined table lists Melos rows, Opsis rows, and the e2e song-to-video row. The last lines print the muxed `final.mp4` path when that scenario ran, the results JSON path, and the pass rate for the model.

Results land in `agent-tests/results/<timestamp>-<model>.json` (gitignored) plus `agent-tests/results/pass-rate-<model>.json`.

| Scenario | What it proves |
|---|---|
| `draft-assemble` | Two-shot draft, ~10 s final, audio muxed |
| `reroll-failed` | `qa-stats` / `requalify` / `--rerender` fix the failed shot and leave the passed clip unchanged |
| `resume-interrupted` | After a kill at the first checkpoint, `--resume` finishes without redoing shot 1 |
| `e2e-song-to-video` | One agent with both skills writes a 10-15 s song, a two-shot draft, and one muxed mp4 |

Unit tests for the grader and stub runner: `python -m pytest -q tests/test_agent_test.py tests/test_paths.py`.
