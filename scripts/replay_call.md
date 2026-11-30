# `scripts/replay_call.py` — replay a recorded call, measure its suggestions (#2057 / #2058)

A general tool for checking a change against one of YOUR OWN recorded calls before trusting it live.
Three subcommands, every path an argument, no call data in the script.

## QUICKSTART

```bash
S=~/.cache/<private-scratch>      # OUTSIDE the repo — derived files AND logs land here; delete after
                                  # (prefer a dir that survives a reboot over /tmp for long runs)
# 1. STT through the real recorder loop (two mono WAVs -> live_transcript_<stamp>.txt), ~45 s for 13 min
python scripts/replay_call.py stt --remote <them.wav> --mic <you.wav> --out-dir $S/stt
# 2. the ambient loop on that transcript, real cadence (one run ≈ call length at --speed 1)
python scripts/replay_call.py suggest --transcript $S/stt/live_transcript_<stamp>.txt \
  --session <path/to/bundle_dir> --out $S/runs/arm-1.jsonl --label arm-1 --model interview-copilot:14b
# 3. numbers (CPU, deterministic; prints metrics only — never suggestion text)
python scripts/replay_call.py measure --runs $S/runs/*.jsonl --window 5 --threshold 0.5
```

A nondeterministic model needs **≥ 3 `suggest` runs per arm** (#399/D25) before a before/after claim.
To compare code versions, run each arm from a frozen copy of `scripts/` + `config/` (the script resolves
`config` from its own parent), not from a tree you are still editing.

## What each step reuses (nothing re-implemented)

| Step | Real path it drives | Notes |
|---|---|---|
| `stt` | `live_transcribe.main` with `--from-wav REMOTE --from-wav-mic MIC --no-record --no-partials` | `OUTPUT_DIR` pointed at `--out-dir`; `logs/runs.csv` not appended (a replay is not a run of record). Unpaced: segmentation runs on the AUDIO clock, so boundaries do not depend on speed |
| `suggest` | `replay_transcript.parse_replay_lines` + `replay` (D25 arrival model) writing a growing file, `reasoning.run_ambient` tailing it (D19) with a `SalienceGate` (D23) and a recording sink | The gate is warmed and the bundle prefix cached BEFORE the clock starts. `--speed` divides line gaps only — model latency is not compressed, so `--speed` ≠ 1 changes supersede counts |
| `measure` | `reasoning.suggestion_similarity` (the #2058 guard's own measure), `reasoning.text_language_votes` (the #2057 vote) | Output language is re-voted from the stored text by the CURRENT build, so arms recorded by different builds are read the same way |

## The JSONL a `suggest` run writes

One `meta` row (label, speed, model, repeat settings, wall seconds), then every `line` (stamp, speaker,
language tag, text), every `gate`/`skip` decision, and one `suggestion` row per started suggestion
(id, stamp of the triggering line, status, text, question language tag, output-language vote). It holds
call TEXT — scratch only.

## Metrics (`measure`)

- **Shown suggestions** — status `complete` or `repeat`; a `replaced` draft (regenerated away) and a
  `superseded` one are not shown. If several attempts answer one line, the last counts.
- **Near-duplicate rate** — share of shown suggestions (after the first) whose content-token Jaccard
  against any of the previous `--window` shown suggestions is ≥ `--threshold`; also printed for POINT
  lines alone and as the mean best similarity.
- **EVIDENCE concentration** — EVIDENCE lines (≠ "none") grouped at Jaccard ≥ 0.5; the largest group's
  share is "how often one CV item is cited" (#1292 measure only).
- **Most widespread content bigram** — in how many shown suggestions the single commonest content
  bigram appears (and how many of those carry it in EVIDENCE). Catches a fixation on one CV item (a role,
  a project) that recurs across different questions while no two suggestions are near-duplicates as a
  whole — which is what a recorded-call replay showed. The phrase is never printed.
- **Cited resume item (#1292, `measure --session <bundle_dir>`)** — per shown suggestion, the INDEX of the
  resume item its EVIDENCE cites (`reasoning.cited_item`; `-` = none, `-1` = unattributed), the top item's
  share of shown suggestions, distinct items, how many were blanked live, and what each post-check mode
  (`topic` / `reuse` / `question`) WOULD blank when replayed over the raw model text — so a baseline run
  recorded before the check existed is read the same way. A run recorded with the check keeps the model's
  text as `raw_text` and the shown text as `text`.
- **Repeat guard** — the lines (stamps) whose suggestion was `replaced` and/or ended `repeat` (one
  fire per line), and the lines whose suggestion carried a `re-ask:` note (the re-ask exemption let it
  through). A pre-exemption build never writes the note, so its count is 0 by construction.
- **Per English question** — every `them (en)` line (or `--questions STAMP…`): the D20/D23/cooldown
  decision on it, the next suggestion started at or after it, and the next one shown, with its vote.

## Gotchas

- **Logs.** Project loggers write to `logs/` by default and the loop's INFO lines quote transcript text.
  `private_logs(dir)` moves every file handler to the scratch dir, including loggers created by a LATER
  import (it wraps `scripts.logger.get_logger`) — `live_transcribe` imports `stt` inside its run loop and
  `stt` logs each decoded segment. The project-level log files are still CREATED (empty) at import.
- **`config/.env`** is read by `llm_client`; a frozen code copy without it runs the plain defaults (the
  local 14b), which is what a fresh install sees. Pass `--model` explicitly anyway.
- Set `COPILOT_USER_SETTINGS=/nonexistent` so saved UI settings (D36) do not leak into a replay.
- **A baseline build** (e.g. `git archive <sha>` of a commit before #2057) runs this harness as-is: copy
  ONLY `scripts/replay_call.py` into it. Without `reasoning.text_language_votes` the `suggest` step
  records the output language as `?`; `measure` (run from the current build) re-votes every row.
- `generate_context.py` writes under ITS OWN copy's `scripts/inputs/sessions/` — run it from a scratch
  copy and move the bundle dir out, so both arms read the same file.
