"""Replay a recorded two-sided call through today's live path and measure its suggestions (#2057/#2058).

Three steps, each a subcommand, every path an argument (no call data is baked in here):

    stt      the two WAVs -> a `live_transcript_<stamp>.txt`, through the REAL recorder loop
             (`live_transcribe.py --from-wav REMOTE --from-wav-mic MIC`): the same per-channel
             gates, VAD segmenter, speaker vote and per-segment language detection a live call
             gets. Fed unpaced — segmentation runs on the AUDIO clock, so it is unchanged.
    suggest  that transcript -> a suggestion log (JSONL), through the REAL ambient loop
             (`reasoning.run_ambient`: D20 trigger, D23 gate, cooldown, supersede). The lines are
             written into a growing file at the cadence they really arrived (`replay_transcript`'s
             arrival model) while the loop tails it (D19), so the cooldown and supersede behave as
             they did live. `--speed` compresses the gaps; the model's own latency is not compressed,
             so anything but 1.0 changes how often a suggestion is superseded — say which you used.
    measure  suggestion logs -> deterministic numbers (fw:D2): per English question, the language of
             the suggestion that followed it; the near-duplicate rate (content-token Jaccard against
             the previous N shown suggestions, `reasoning.suggestion_similarity`); how concentrated
             the EVIDENCE lines are. Prints metrics only — no suggestion text.

Real-call rule: point `--out-dir` at a private scratch directory OUTSIDE the repo. Every derived
file lands there, and so do this process's log files (the project `logs/` would otherwise receive
transcript snippets from the loop's INFO lines). Delete the directory when done.

    python scripts/replay_call.py stt --remote them.wav --mic you.wav --out-dir /tmp/x
    python scripts/replay_call.py suggest --transcript /tmp/x/live_transcript_<stamp>.txt \\
        --session /tmp/x/bundle_dir --out /tmp/x/run1.jsonl --label base-1
    python scripts/replay_call.py measure --runs /tmp/x/run*.jsonl --window 5 --threshold 0.5
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import settings  # noqa: E402
from scripts.logger import get_logger  # noqa: E402

logger = get_logger("replay_call")

def text_language(text: str) -> tuple[str, int, int]:
    """("en"|"pl"|"?", english_votes, polish_votes) for a suggestion's text — the same
    deterministic function-word vote the #2057 language decision reads a question with.

    A pre-#2057 build has no vote: there the `suggest` step records "?" and `measure` (run on the
    current build) re-votes every row anyway, so a baseline arm can run this harness unchanged."""
    try:
        from scripts.reasoning import text_language_votes
    except ImportError:
        return "?", 0, 0

    en, pl = text_language_votes(text)
    if en == pl:
        return "?", en, pl
    return ("en" if en > pl else "pl"), en, pl


def section(text: str, label: str) -> str:
    """The body of one `LABEL:` line (first line only), or ""."""
    match = re.search(rf"^\s*{label}\s*:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    return match.group(1).strip() if match else ""


def stamp_seconds(stamp: str) -> int:
    """`mm:ss-mm:ss` -> the start in seconds."""
    mm, ss = stamp.split("-")[0].split(":")
    return int(mm) * 60 + int(ss)


# ---------------------------------------------------------------------------
# Logs stay private
# ---------------------------------------------------------------------------
def private_logs(out_dir: Path) -> None:
    """Point every file handler at `out_dir` (same file names): the ones configured so far, and —
    by wrapping `scripts.logger.get_logger` — the ones a LATER import configures (`live_transcribe`
    imports `scripts.stt` inside its run loop, and `stt` logs each decoded segment's text)."""
    from scripts import logger as logger_module

    original = getattr(logger_module.get_logger, "__wrapped__", logger_module.get_logger)

    def get_logger_private(name: str) -> logging.Logger:
        configured = original(name)
        _redirect(configured, out_dir)
        return configured

    get_logger_private.__wrapped__ = original  # type: ignore[attr-defined]
    logger_module.get_logger = get_logger_private
    for candidate in list(logging.Logger.manager.loggerDict.values()):
        if isinstance(candidate, logging.Logger):
            _redirect(candidate, out_dir)


def _redirect(candidate: logging.Logger, out_dir: Path) -> None:
    for handler in list(candidate.handlers):
        if not isinstance(handler, logging.FileHandler):
            continue
        target = out_dir / Path(handler.baseFilename).name
        if Path(handler.baseFilename) == target:
            continue
        candidate.removeHandler(handler)
        handler.close()
        replacement = logging.FileHandler(target, encoding="utf-8")
        replacement.setFormatter(handler.formatter)
        candidate.addHandler(replacement)


# ---------------------------------------------------------------------------
# stt
# ---------------------------------------------------------------------------
def cmd_stt(args: argparse.Namespace) -> int:
    from scripts import live_transcribe as lt

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    private_logs(out_dir)
    lt.OUTPUT_DIR = out_dir
    lt.append_run_row = lambda *a, **k: None  # a replay is not a run of record (logs/runs.csv)
    argv = ["live_transcribe.py", "--from-wav", args.remote, "--from-wav-mic", args.mic,
            "--no-record", "--no-partials"]
    if args.seconds:
        argv += ["--seconds", str(args.seconds)]
    old_argv, sys.argv = sys.argv, argv
    try:
        lt.main()
    except SystemExit as stop:
        return int(stop.code or 0)
    finally:
        sys.argv = old_argv
    return 0


# ---------------------------------------------------------------------------
# suggest
# ---------------------------------------------------------------------------
class Recorder:
    """A `run_ambient` sink that keeps what the loop decided, keyed for the measure step."""

    def __init__(self, t0: float) -> None:
        self.t0 = t0
        self.lines: list[dict] = []
        self.events: list[dict] = []
        self.suggestions: dict[int, dict] = {}
        self._lock = threading.Lock()

    def __call__(self, event: dict) -> None:
        now = round(time.monotonic() - self.t0, 2)
        with self._lock:
            kind = event.get("kind")
            if kind == "line":
                self.lines.append({"kind": "line", "t": now, **{k: event.get(k) for k in
                                   ("stamp", "speaker", "language", "text")}})
            elif kind in ("gate", "skip"):
                self.events.append({"kind": kind, "t": now, **{k: event.get(k) for k in
                                    ("stamp", "fire", "reason", "detail", "language")}})
            elif kind == "suggestion":
                sid = int(event.get("id", 0))
                phase = event.get("phase")
                if phase == "start":
                    self.suggestions[sid] = {
                        "kind": "suggestion", "id": sid, "t_start": now,
                        "stamp": event.get("stamp"), "segment": event.get("segment", ""),
                        "language": event.get("language", ""), "text": "", "status": "streaming",
                        "note": "",
                    }
                elif phase == "token" and sid in self.suggestions:
                    self.suggestions[sid]["text"] += str(event.get("text", ""))
                elif phase == "end" and sid in self.suggestions:
                    self.suggestions[sid].update(status=event.get("status", "complete"),
                                                 note=event.get("note", ""), t_end=now)
                    if event.get("text") is not None:   # #1292: shown text differs from the stream
                        row = self.suggestions[sid]
                        row["raw_text"], row["text"] = row["text"], str(event["text"])

    def records(self) -> list[dict]:
        by_stamp = {line["stamp"]: line for line in self.lines}
        rows = []
        for sid in sorted(self.suggestions):
            row = dict(self.suggestions[sid])
            row["question_language"] = (by_stamp.get(row.get("stamp")) or {}).get("language")
            row["output_language"], row["en_votes"], row["pl_votes"] = text_language(row["text"])
            rows.append(row)
        return self.lines + self.events + rows


def cmd_suggest(args: argparse.Namespace) -> int:
    from scripts import reasoning
    from scripts.replay_transcript import parse_replay_lines, replay
    from scripts.salience import SalienceGate

    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    private_logs(out.parent)

    bundle = reasoning.load_bundle(str(Path(args.session).expanduser().resolve()))
    lines = parse_replay_lines(Path(args.transcript).expanduser().read_text(encoding="utf-8"))
    if not lines:
        raise SystemExit("no transcript lines to replay")
    model = args.model or ""
    backend = args.backend

    gate = SalienceGate(bundle, is_question=reasoning.looks_like_question,
                        enabled=not args.no_salience)
    # Warm before the clock starts, so the first lines are not read in a burst after a model load.
    if gate.active:
        gate.warm()
    reasoning.prefill_bundle(bundle, backend, model)

    growing = out.with_name(f"replay_transcript_{args.label}.txt")
    growing.write_text("", encoding="utf-8")
    t0 = time.monotonic()
    recorder = Recorder(t0)
    stop = threading.Event()

    def writer() -> None:
        replay(lines, growing, speed=args.speed, header=["# replay_call (not a live call)"])
        time.sleep(max(2.0, settings.TRANSCRIPT_POLL_SECONDS * 4))
        stop.set()

    feeder = threading.Thread(target=writer, daemon=True)
    feeder.start()
    fired = reasoning.run_ambient(
        bundle=bundle, path=growing, backend=backend, model=model,
        suggestion_language=args.suggestion_language, gate=gate, sink=recorder,
        stop_event=stop,
    )
    feeder.join()
    meta = {
        "kind": "meta", "label": args.label, "speed": args.speed, "lines": len(lines),
        "fired": fired, "model": model or settings.LOCAL_MODEL, "backend": backend,
        "suggestion_language": args.suggestion_language or bundle.suggestion_language,
        "salience": gate.active, "wall_seconds": round(time.monotonic() - t0, 1),
        "repeat_window": getattr(settings, "SUGGESTION_REPEAT_WINDOW", None),
        "repeat_threshold": getattr(settings, "SUGGESTION_REPEAT_THRESHOLD", None),
        "repeat_action": getattr(settings, "SUGGESTION_REPEAT_ACTION", None),
    }
    with out.open("w", encoding="utf-8") as handle:
        for row in [meta, *recorder.records()]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    growing.unlink(missing_ok=True)
    print(f"{args.label}: {fired} fired, {len(recorder.suggestions)} started -> {out}")
    return 0


# ---------------------------------------------------------------------------
# measure (deterministic, prints metrics only)
# ---------------------------------------------------------------------------
def load_run(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta = next((r for r in rows if r.get("kind") == "meta"), {})
    for row in rows:  # re-vote with THIS build's function, so every arm is read the same way
        if row.get("kind") == "suggestion":
            row["output_language"], row["en_votes"], row["pl_votes"] = text_language(row.get("text", ""))
    return {
        "meta": meta,
        "lines": [r for r in rows if r.get("kind") == "line"],
        "events": [r for r in rows if r.get("kind") in ("gate", "skip")],
        "suggestions": [r for r in rows if r.get("kind") == "suggestion"],
    }


def shown(suggestions: list[dict]) -> list[dict]:
    """The suggestions a user was left with: completed (or flagged-repeat and not replaced).

    A `repeat` attempt that was followed by a regeneration for the SAME line was replaced on
    screen, so only the last attempt per triggering line counts."""
    finished = [s for s in suggestions if s.get("status") in ("complete", "repeat")]
    last_per_stamp: dict[str, dict] = {}
    for s in finished:
        last_per_stamp[str(s.get("stamp"))] = s
    keep = {id(s) for s in last_per_stamp.values()}
    return [s for s in finished if id(s) in keep]


def near_duplicates(texts: list[str], window: int, threshold: float) -> tuple[int, list[float]]:
    from scripts.reasoning import suggestion_similarity

    hits, best = 0, []
    for i, text in enumerate(texts):
        previous = texts[max(0, i - window):i]
        score = max((suggestion_similarity(text, p) for p in previous), default=0.0)
        best.append(score)
        if previous and score >= threshold:
            hits += 1
    return hits, best


def evidence_concentration(texts: list[str]) -> tuple[int, int, int]:
    """(suggestions with an EVIDENCE line, size of the largest group of near-identical EVIDENCE lines,
    distinct groups). Two EVIDENCE lines are one group at content-token Jaccard >= 0.5."""
    from scripts.reasoning import suggestion_similarity

    evidence = [e for e in (section(t, "EVIDENCE") for t in texts) if e and e.lower() != "none"]
    groups: list[list[str]] = []
    for item in evidence:
        for group in groups:
            if suggestion_similarity(item, group[0]) >= 0.5:
                group.append(item)
                break
        else:
            groups.append([item])
    largest = max((len(g) for g in groups), default=0)
    return len(evidence), largest, len(groups)


def top_recurring_phrase(texts: list[str]) -> tuple[int, int]:
    """(how many shown suggestions contain the most widespread content bigram, how many contain one
    that is also in the EVIDENCE line). A fixation on one CV item shows up as one phrase — a role, a
    project name — recurring across answers to different questions even when no two suggestions are
    near-duplicates as a whole. The phrase itself is never returned (metrics only)."""
    from scripts.reasoning import _content_tokens, _tokens

    def bigrams(text: str) -> set[tuple[str, str]]:
        kept = [w for w in _tokens(text) if w in _content_tokens(w)]
        return set(zip(kept, kept[1:]))

    frequency: Counter = Counter()
    per_text = [bigrams(t) for t in texts]
    for grams in per_text:
        frequency.update(grams)
    if not frequency:
        return 0, 0
    top, count = frequency.most_common(1)[0]
    in_evidence = sum(1 for t in texts if top in bigrams(section(t, "EVIDENCE")))
    return count, in_evidence


def evidence_items(visible: list[dict], bundle) -> dict:  # noqa: ANN001 — reasoning.ContextBundle
    """#1292 — which resume item each shown suggestion's EVIDENCE cites, and what the post-check
    would do to the RAW (model-written) text in each mode. Item indexes and counts only.

    `cited` is read from the SHOWN text (after any live post-check); `would_blank` replays
    `reasoning.check_evidence` over the raw text in order, so a baseline run recorded before the
    check existed can be read the same way as one recorded with it."""
    from scripts import reasoning

    items = reasoning.resume_items(bundle)
    cited: list[int | None] = []
    for s in visible:
        evidence = section(s.get("text", ""), "EVIDENCE")
        if not evidence or evidence.strip(" \"'.*`").lower() in reasoning._EVIDENCE_NONE:
            cited.append(None)
            continue
        item = reasoning.cited_item(evidence, items)
        cited.append(item.index if item is not None else -1)
    groups = Counter(i for i in cited if i is not None)
    top_item, top_n = groups.most_common(1)[0] if groups else (None, 0)
    would_blank: dict[str, list[int]] = {}
    for mode in ("topic", "reuse", "question"):
        seen: set[str] = set()
        blanked = []
        for position, s in enumerate(visible):
            raw = s.get("raw_text") or s.get("text", "")
            check = reasoning.check_evidence(raw, s.get("segment", ""), bundle, mode=mode,
                                             cited_groups=seen, items=items)
            if check.verdict == "supported" and check.item is not None:
                seen.add(check.item.group)
            if check.blanked:
                blanked.append(position)
        would_blank[mode] = blanked
    return {"cited": cited, "top_item": top_item, "top_n": top_n, "distinct": len(groups),
            "with_evidence": sum(1 for i in cited if i is not None), "would_blank": would_blank,
            "blanked_live": sum(1 for s in visible if s.get("raw_text") is not None)}


def english_questions(lines: list[dict]) -> list[dict]:
    return [ln for ln in lines if ln.get("speaker") == "them" and ln.get("language") == "en"]


def cmd_measure(args: argparse.Namespace) -> int:
    window, threshold = args.window, args.threshold
    targets = set(args.questions or [])
    bundle = None
    if getattr(args, "session", None):
        from scripts import reasoning

        private_logs(Path(args.runs[0]).expanduser().resolve().parent)  # the bundle-load line names it
        bundle = reasoning.load_bundle(str(Path(args.session).expanduser().resolve()))
    print(f"near-duplicate metric: content-token Jaccard vs the previous {window} shown suggestions, "
          f"threshold {threshold}")
    for path in args.runs:
        run = load_run(Path(path))
        meta, lines, sugg = run["meta"], run["lines"], run["suggestions"]
        statuses = Counter(s.get("status") for s in sugg)
        visible = shown(sugg)
        texts = [s["text"] for s in visible]
        hits, best = near_duplicates(texts, window, threshold)
        compared = max(0, len(texts) - 1)
        rate = hits / compared if compared else 0.0
        point_hits, _ = near_duplicates([section(t, "POINT") for t in texts], window, threshold)
        ev_n, ev_top, ev_groups = evidence_concentration(texts)
        langs = Counter(s.get("output_language") for s in visible)
        print(f"\n== {meta.get('label', Path(path).stem)} (speed {meta.get('speed')}, model "
              f"{meta.get('model')}, repeat {meta.get('repeat_action')}/{meta.get('repeat_window')}/"
              f"{meta.get('repeat_threshold')})")
        # A guard fire = a triggering line whose suggestion was replaced and/or ended flagged.
        fired_on = sorted({str(s.get("stamp")) for s in sugg if s.get("status") in ("replaced", "repeat")})
        reasks = sorted({str(s.get("stamp")) for s in sugg if str(s.get("note", "")).startswith("re-ask:")})
        print(f"  suggestions started {len(sugg)} | statuses {dict(statuses)} | shown {len(visible)}")
        print(f"  repeat guard fired on {len(fired_on)} line(s) {fired_on} | re-ask exemptions "
              f"{len(reasks)} {reasks}")
        print(f"  shown output languages {dict(langs)}")
        print(f"  near-duplicates (whole text) {hits}/{compared} = {rate:.1%} | mean best-sim "
              f"{(sum(best[1:]) / compared if compared else 0):.3f} | POINT-line near-dups {point_hits}/{compared}")
        phrase_n, phrase_ev = top_recurring_phrase(texts)
        print(f"  EVIDENCE lines {ev_n} | largest near-identical group {ev_top} "
              f"({(ev_top / ev_n if ev_n else 0):.0%}) | distinct groups {ev_groups}")
        print(f"  most widespread content bigram: in {phrase_n}/{len(texts)} shown suggestions "
              f"({phrase_ev} of them in EVIDENCE)")
        if bundle is not None:
            report = evidence_items(visible, bundle)
            per = " ".join(f"{s.get('stamp')}:{'-' if i is None else i}" for s, i in zip(visible, report["cited"]))
            print(f"  #1292 cited resume item per shown suggestion (index; - = none, -1 = unattributed): {per}")
            print(f"  #1292 EVIDENCE citing an item {report['with_evidence']}/{len(visible)} | top item "
                  f"{report['top_item']} in {report['top_n']}/{len(visible)} shown | distinct items "
                  f"{report['distinct']} | blanked live {report['blanked_live']}")
            for mode, blanked in report["would_blank"].items():
                stamps = [visible[p].get("stamp") for p in blanked]
                print(f"  #1292 post-check '{mode}' on the raw text would blank {len(blanked)}: {stamps}")
        questions = english_questions(lines)
        if targets:
            questions = [q for q in lines if q.get("stamp") in targets] or questions
        events_by_stamp: dict[str, list[dict]] = {}
        for ev in run["events"]:
            events_by_stamp.setdefault(str(ev.get("stamp")), []).append(ev)
        for q in questions:
            start = stamp_seconds(q["stamp"])
            words = len(str(q.get("text", "")).split())
            decided = events_by_stamp.get(q["stamp"], [])
            decision = ",".join(
                "fire" if e.get("fire") else (e.get("reason") or "dropped") for e in decided
            ) or "not-triggered"
            following = [s for s in sugg if s.get("stamp") and stamp_seconds(s["stamp"]) >= start]
            nxt = following[0] if following else None
            nxt_done = next((s for s in following if s.get("status") in ("complete", "repeat")), None)
            desc = (f"next started: {nxt['stamp']} [{nxt.get('question_language')}] -> "
                    f"{nxt.get('output_language')} ({nxt.get('status')})" if nxt else "next started: none")
            desc_done = (f"next shown: {nxt_done['stamp']} -> {nxt_done.get('output_language')} "
                         f"(en {nxt_done.get('en_votes')}/pl {nxt_done.get('pl_votes')})"
                         if nxt_done else "next shown: none")
            print(f"  Q {q['stamp']} them({q.get('language')}) {words} words | {decision} | {desc} | {desc_done}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stt = sub.add_parser("stt", help="two WAVs -> transcript through the real recorder loop")
    p_stt.add_argument("--remote", required=True, help="the other party's WAV (fed as the monitor)")
    p_stt.add_argument("--mic", required=True, help="your WAV (fed as the mic)")
    p_stt.add_argument("--out-dir", required=True, help="private scratch dir (transcript + logs)")
    p_stt.add_argument("--seconds", type=float, default=0.0, help="stop after N audio seconds")

    p_sug = sub.add_parser("suggest", help="transcript -> suggestion log through the real ambient loop")
    p_sug.add_argument("--transcript", required=True)
    p_sug.add_argument("--session", required=True, help="bundle directory (holds bundle.json)")
    p_sug.add_argument("--out", required=True, help="JSONL to write (its directory also gets the logs)")
    p_sug.add_argument("--label", default="run")
    p_sug.add_argument("--speed", type=float, default=1.0, help="divide the line gaps by this")
    p_sug.add_argument("--backend", default="local", choices=("local", "cloud"))
    p_sug.add_argument("--model", default="")
    p_sug.add_argument("--suggestion-language", choices=("match", "en", "pl"), default=None)
    p_sug.add_argument("--no-salience", action="store_true")

    p_mea = sub.add_parser("measure", help="suggestion logs -> metrics (no text printed)")
    p_mea.add_argument("--runs", nargs="+", required=True)
    p_mea.add_argument("--window", type=int, default=5, help="N previous shown suggestions")
    p_mea.add_argument("--threshold", type=float, default=0.5)
    p_mea.add_argument("--questions", nargs="*", help="stamps (mm:ss-mm:ss) to report; default: every them(en) line")
    p_mea.add_argument("--session", default="",
                       help="bundle directory: also report which resume item each EVIDENCE cites (#1292)")

    args = parser.parse_args()
    try:
        code = {"stt": cmd_stt, "suggest": cmd_suggest, "measure": cmd_measure}[args.cmd](args)
    except Exception:  # noqa: BLE001 — top-level runner (guides/coding_pipeline.md)
        logger.exception("replay_call %s failed", args.cmd)
        sys.exit(1)
    sys.exit(code)


if __name__ == "__main__":
    main()
