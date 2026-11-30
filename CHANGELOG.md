# Changelog

A capability-level history of the project. This replaces the internal per-session development log
for public readers; the *why* behind each design choice lives in
[`design/DECISIONS.md`](design/DECISIONS.md) (`D#`).

The project is a personal / portfolio build, not a versioned release product, so this is grouped by
capability milestone rather than by semantic version.

## 2026-11-30 — Honesty drafts, language follows the question, repeat guard, evidence check

- **Generate drafts honesty-boundary rows; you confirm each one (D22 amended)** — from your own CV +
  the JD, Generate drafts `{claim, truth}` rows wherever the JD asks for more than the CV backs, each
  citing the CV span it rests on. A code guard drops any draft whose citation is not verbatim in the
  CV and caps the count (`HONESTY_DRAFT_MAX_ROWS`). Drafts wait in a `honesty_drafts.json` sidecar;
  only rows you **accept or edit** — in the Generate view's panel (`/api/honesty/<session>`) or with
  `generate_context.py --review-honesty`, one row at a time, no accept-all — are written into the
  bundle. `load_bundle` never reads the sidecar. See [`docs/SESSION_BUNDLE.md`](docs/SESSION_BUNDLE.md).
- **Deterministic duration-clash drafts** — `scripts/honesty_rules.py` (no model) flags a CV whose
  own "N years" outruns the years its dated entries span, and drafts that row (`source: "rule"`)
  into the same sidecar and the same confirm-only review. Generated bundles now carry `generated_at`,
  the date the check reads against.
- **Honesty rows + the generic rule together** — a bundle with rows now also gets the generic
  don't-overclaim rule, scoped to every topic the rows do not list, plus two lines: prefer the more
  conservative dated fact when your own documents disagree, and never accept a question's false
  premise. A bundle with no rows renders byte-identical to before.
- **The answer language follows the question text** — the STT language tag is a whole-segment vote,
  so an English question after a short Polish lead-in could get a Polish answer. A deterministic
  function-word vote on the question text now overrides the tag when it is decisive
  (`SUGGESTION_LANGUAGE_TEXT_*`); a pinned `en`/`pl` never moves.
- **Repeat guard** — each new suggestion is compared with the last few shown in the call
  (content-token Jaccard of the whole text and of the POINT line); a near-duplicate is regenerated
  once, then flagged (`SUGGESTION_REPEAT_*`). An interviewer re-asking the same question is exempt.
  The optional "already said" hint stays off by default — measured, it made answers more alike.
- **Evidence check** — each finished suggestion's EVIDENCE line is mapped to the CV /
  answer-bank item it cites; when that item shares no topic word with the question it is shown as
  `EVIDENCE: none` with a note (`SUGGESTION_EVIDENCE_CHECK`, default `question`). The model's text
  and the prompt are unchanged. Known limit: matching is lexical and does not cross languages.
- **Replay tooling** — `scripts/replay_call.py` replays one of your own two-sided recordings through
  the real recorder and suggestion loop and prints metrics only (language per question, near-duplicate
  rate, evidence concentration); `live_transcribe.py --from-wav REMOTE --from-wav-mic MIC` feeds two
  mono files as a live two-channel call. See [`scripts/replay_call.md`](scripts/replay_call.md).

## 2026-11-23 — Windows field-test fixes

- **Recorder stop no longer crashes or orphans capture on Windows** — stopping a call or a practice
  run used to raise (`SIGINT` is unsupported there), crash the hub, and leave the recorder capturing
  mic and speaker audio. The recorder now starts in its own process group and is stopped with
  Ctrl-Break (POSIX keeps `SIGINT`), so it shuts down gracefully and still flushes `RUN COMPLETE`;
  any signal failure or timeout falls back to a kill. The stop path never raises, and a recorder
  that is still alive blocks a new one instead of being orphaned.
- **Ollama default is now `http://127.0.0.1:11434/v1`** (was `localhost`). On Windows `localhost`
  tries IPv6 first while Ollama listens on IPv4 only, which cost ~2 s on every model call.
  **Existing users: update `OLLAMA_BASE_URL` in your `config/.env`** if it still says `localhost`.
- **`.gitattributes` line-ending guard** — text is stored and checked out as LF on every OS, so a
  CRLF-saving editor cannot turn a file into a whole-file diff (Windows scripts stay CRLF, CSVs and
  binaries are left untouched).
- **Optional candidate grammatical gender in the bundle (D30 amended)** —
  `"candidate": {"grammatical_gender": "feminine"|"masculine"}` keeps first-person forms consistent
  across suggestions (Polish `-łam` / `-łem`). Set it by hand, with
  `generate_context.py --candidate-gender`, or from the Generate view; unset leaves the prompt
  byte-identical. See [`docs/SESSION_BUNDLE.md`](docs/SESSION_BUNDLE.md).
- **Windows Desktop shortcut** — `scripts\install_desktop_shortcut.ps1` creates it;
  `scripts\launch_copilot.bat` starts the hub in a console window (needed for the Ctrl-Break stop)
  with the venv's Python, and `scripts/ollama_keepalive.py` keeps the model loaded during the call
  and exits with the hub. See SETUP → Desktop launcher.

## 2026-09-30 — hub, practice track, review

- **One hub process (D35)** — `scripts/app_hub.py`: an opening menu (Start a call · Train · Review ·
  Generate context · Settings) and a view per mode; `launch_copilot.sh` now starts it.
- **UI-saved settings (D36)** — `scripts/user_config.py` whitelist registry; precedence
  CLI > env > saved > default; saved to the gitignored `config/user_settings.json`.
- **Offline practice track (D29–D31)** — `generate_context.py` turns a JD (+ CV, now PDF too via
  PyMuPDF, D37) into an interview-side bundle with a question + rubric bank; `training.py` runs a
  mock interview with graded answers.
- **Live Q&A capture + post-interview review (D32–D34)** — `review.py` grades captured
  question/answer pairs against the JD/CV (rubric or holistic).
- **Generic default bundle (D37)** — every mode runs with no bundle selected.
- **Strategic tactics** in the bundle, empty-honesty-boundary fallback rule (D22 amended), mic-only
  practice capture, `STT_HOTWORDS` knob (default off).
- **Install fix** — `webrtcvad` → the maintained `webrtcvad-wheels` fork (fresh venvs lack
  `pkg_resources`; prebuilt Windows wheels).

## Corrections

- **2026-09-23 — local-model VRAM figure corrected (`config/settings.py`).** The comment block
  above `LOCAL_MODEL` claimed a live end-to-end peak of *11.7 GB of 15.9* with Whisper resident.
  That contradicted its own table two lines above (`interview-copilot:14b … 11.5 GB → 13.8 / 15.9`)
  and the `~2.1 GB headroom` note below it. Re-measured independently on the reference machine
  (RTX 5060 Ti, 15.9 GB usable) with a VRAM probe — cold, card cleared first — running the real
  live shape with Whisper `large-v3-turbo` held resident while the 14B generates: **peak 13.3 GB
  of 15.9**. Two further probes decompose it as **11.2 GB** for the 14B alone (44.7 tok/s, 3.5 s
  cold start) and **2.2 GB** for Whisper alone, which sum to 13.4 and corroborate the end-to-end
  figure rather than merely asserting it.
  **Practical effect:** running the 14B leaves about **2.6 GB** spare on a 16 GB card, not ~4.2 GB.
  The advice is unchanged — if something else claims VRAM mid-call, fall back with
  `--model interview-copilot:8b`. Comment only: no code, configuration value or behaviour changed.

## Milestones

### Capture & transcription
- **Live transcript loop** (`live_transcribe.py`): monitor + mic captured as two channels,
  segmented with `webrtcvad` + an adaptive per-channel noise floor (`ChannelGate`), decoded on local
  `faster-whisper`. Proven end-to-end on real call audio (Linux).
- **Cross-platform capture** (`audio_backend.py`): a pluggable backend auto-selected per OS — `parec`
  on Linux, `sounddevice`/PortAudio **WASAPI loopback** on Windows, `sounddevice` + a virtual
  loopback device (e.g. BlackHole) on macOS. Everything above the backend consumes the same fixed
  int16 mono 16 kHz frames, so segmentation/STT are unchanged. The Windows/macOS paths are
  unit-tested (mixdown/resample/framing/selection) but not yet hardware-verified.
- **VAD-pause segmentation, not a fixed clock** (D21): segments end on a natural pause, which
  measured markedly better than fixed windows (fixed cuts bisect phrases and starve short windows).
- **Per-segment language detection biased to Polish** (D16): English questions stay English and get
  English answers; Polish stays Polish.
- **Per-language span decode on a detected code-switch** (D26): a segment that straddles a
  Polish↔English switch is cut at the boundary and each side decoded in its own language, instead of
  forcing one language across the whole segment.
- **Speaker attribution** (D-series / #326): each line is tagged `them:` / `you:` by dominant
  channel, so the copilot answers only the interviewer by default.
- **Provisional lines** (D25): the still-open segment is re-decoded periodically to a separate
  `.partial` file so the screen is not blank mid-answer; the final transcript line always supersedes
  it, and the primary transcript contract is untouched.

### Reasoning & suggestions
- **Session context bundle** (D13): JD, company brief, résumé, STAR/answer bank and a structured
  interview plan are loaded at session start so the copilot never starts cold.
- **Honesty boundary** (D22): a `{claim, truth}` list the suggestion prompt enforces as its hardest
  rule — it must never help the user overclaim. A gap stated plainly is recoverable; a claim that
  collapses under a follow-up is not.
- **Deterministic question trigger** (D20): a rule-based pl/en detector fires the model, costing no
  tokens and unable to hallucinate.
- **Salience gate** (D23): a question that clears the trigger fires a suggestion only if the
  already-resident model returns a one-word YES to "did the interviewer just ask the candidate to
  say something?" — cutting wasted calls with zero extra VRAM. An embedding-cosine alternative was
  built, measured, and rejected (kept behind a flag so the rejection stays reproducible).
- **Local-first LLM** (D14 / SI1): local Ollama is the shipped default; a BYOK cloud backend is
  opt-in, announced on every call, and refuses to run without explicit configuration.

### UI
- **Local web dashboard** (D18): a loopback-only FastAPI + websocket UI showing a two-sided
  transcript, salience-gated suggestions, a read-only plan panel, and a bounded-wait meter (P5/D27)
  that tells the user how long since the last line and when the next is due.
- **Suggestion history**: return to a previous suggestion mid-call; completed suggestions are
  persisted locally as JSON lines.
- **Single-app mode** (`--app`): one process manages the recorder as a child and exposes three
  on-screen switches — transcription (a true capture stop that releases the mic and its VRAM),
  suggestions on/off, and answers local vs. local+cloud (with an egress banner).

### Method & measurement
- Built with an in-house lightweight **design + decision OS** (decision register + propagation/audit
  tooling; the CLI itself is internal and not shipped here).
- Accuracy claims are held to a **human-referenced standard** (D24): where no human reference exists
  for spontaneous speech, the project reports *divergence*, never a word-error rate it cannot back.
- A dedicated study of the segmentation cap (`design/MEASUREMENT_segment_cap_400.md`) is an example
  of the measure-before-changing discipline.

## Known limitations
- Capture runs on Linux/Windows/macOS, but only Linux is hardware-verified; macOS needs a virtual
  loopback device for the interviewer's side and runs STT on CPU. A single shared GPU on Linux/Windows.
- Accuracy on spontaneous speech is characterised by divergence, not a validated WER.
- The plan panel tracks literal `done_signals` mentions only — it does not infer "covered".
- Usability mid-answer (does a live suggestion actually help a human under pressure?) is the open
  question the design docs flag as unresolved.
