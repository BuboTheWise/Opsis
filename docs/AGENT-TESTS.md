# Agent-in-the-loop tests

`opsis agent-test` asks a Hermes agent to drive Opsis (and, with `--with-melos`, Melos) and grades the files against an expected sample. Mock mode needs no GPU. Real mode uses `wangp-cli` at `--quality draft`.

The runner never touches a live `~/.hermes` profile. It creates a temp workspace, copies `skills/opsis/SKILL.md` into an isolated `HERMES_HOME/skills/opsis/`, and starts Hermes non-interactively.

Verified Hermes invocation (NousResearch/hermes-agent):

- `hermes chat --query-file` answers and exits on non-TTY stdio; `--oneshot` forces that (`apps/docs/content/en/reference/cli-commands.md`, `hermes_cli/_parser.py`).
- `-s` / `--skills` preloads a skill (`hermes_cli/_parser.py`, `cli.py` `_parse_skills_argument`, `agent/skill_commands.py` `build_preloaded_skills_prompt`).
- Skills are read from `$HERMES_HOME/skills` (`tools/skills_tool.py` `_skills_dir`).
- Launch flags, including `skills`, are forwarded by `hermes_cli/gateway_chat.py`.

```text
hermes chat --oneshot --quiet --yolo --accept-hooks --model <model> --toolsets terminal,file,skills -s opsis --query-file prompt.txt
```

`--with-melos` also passes `-s melos`.

## Run it

Mock battery, including the stub agent (CI, no GPU):

```fish
cd /path/to/Opsis
python -m pip install -e .
opsis agent-test --backend mock --agent stub --model stub
```

Full chain with Melos, mock backends:

```fish
cd /path/to/Opsis
python -m pip install -e .
opsis agent-test --all --with-melos --melos-repo /path/to/Melos --backend mock --agent stub --model stub
```

Real Hermes agent and `wangp-cli` draft on a 24 GB NVIDIA box. Use a ~9B Ollama model. `opsis produce` unloads Ollama before WanGP loads.

```fish
cd /path/to/Opsis
python -m pip install -e .
opsis agent-test --all --with-melos --melos-repo /path/to/Melos --backend real --model qwen2.5:9b --agent hermes
```

If `melos agent-test` is not on Melos main yet, that row is **SKIP**, not FAIL.

## Read the results

Each scenario prints `Step 1/3`, `Step 2/3`, `Step 3/3`, then a `PASS` or `FAIL` line per check. A failed check names the problem and a hint, for example re-roll with `opsis produce --rerender` or resume with `--resume`.

The combined table lists Melos rows, Opsis rows, and the e2e song-to-video row. The last lines print the muxed `final.mp4` path when that scenario ran, the results JSON path, and the pass rate for the model.

Results land in `agent-tests/results/<timestamp>-<model>.json` (gitignored) plus `agent-tests/results/pass-rate-<model>.json`.

| Scenario | What it proves |
|---|---|
| `draft-assemble` | Two-shot draft, ~10 s final, audio muxed |
| `reroll-failed` | `qa-stats` / `requalify` / `--rerender` fix the failed shot and leave the passed clip unchanged |
| `resume-interrupted` | After a kill at the first checkpoint, `--resume` finishes without redoing shot 1 |
| `e2e-song-to-video` | One agent with both skills writes a 10-15 s song, a two-shot draft, and one muxed mp4 |

Unit tests for the grader and stub runner: `python -m pytest -q tests/test_agent_test.py`.
