"""#2057 (answer language follows the question) and #2058 (repeat guard) — synthetic fixtures only.

Both came out of a recorded test call. Nothing here makes a model call: the runner tests swap
`reasoning.suggest` for a scripted stand-in, and every bundle is built in `tmp_path`.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import wave
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import settings  # noqa: E402
from scripts import dashboard, reasoning, replay_call  # noqa: E402
from scripts import live_transcribe as lt  # noqa: E402
from scripts.llm_client import LlmReply  # noqa: E402

# Synthetic lines shaped like the two recorded-call failures (structure only: no call content, and a
# different topic, so no fixture paraphrases a real line).
LEAD_IN_THEN_ENGLISH = ("Dobrze, ostatnie pytanie, teraz po angielsku: can you walk me through how you would "
                        "migrate a reporting database to the cloud?")
MERGED_TURNS = ("Widzę, że ta odpowiedź jest po polsku, więc może zmienimy to teraz. Still, it would be "
                "good for this part to be in English, if that is fine with you.")
POLISH_WITH_TERMS = "Jak wdrażał Pan pipeline RAG z embeddingami i LangChain w produkcji?"


@pytest.fixture
def bundle(tmp_path) -> reasoning.ContextBundle:
    session = tmp_path / "synthetic"
    session.mkdir()
    payload = {"schema_version": 2, "language": {"spoken": "pl", "suggestions": "match"},
               "resume": {"text": "Synthetic CV: built a demo search tool.", "status": "real"}}
    (session / "bundle.json").write_text(json.dumps(payload), encoding="utf-8")
    return reasoning.load_bundle("synthetic", sessions_dir=tmp_path)


# ── #2057: the language decision ─────────────────────────────────────────
def test_text_votes_count_only_one_language_words():
    assert reasoning.text_language_votes("Can you describe how you would test it?") == (6, 0)
    en, pl = reasoning.text_language_votes("Czy mógłby Pan opowiedzieć, jak to było?")
    assert en == 0 and pl >= 3


def test_text_votes_ignore_the_section_labels():
    assert reasoning.text_language_votes("POINT: q\nEVIDENCE: r\nDETAIL: s") == (0, 0)


def test_a_polish_tagged_english_question_after_a_polish_lead_in_is_english():
    """Failure 1: the whole-segment STT vote fell back to pl, the text is an English question."""
    assert reasoning.question_language(LEAD_IN_THEN_ENGLISH, "pl") == "en"


def test_a_speaker_merged_segment_follows_its_last_sentence():
    """Failure 2: the whole text is split between the languages, so the last sentence decides."""
    en, pl = reasoning.text_language_votes(MERGED_TURNS)
    assert en < 2 * pl and pl < 2 * en   # the whole segment is NOT decisive either way
    assert reasoning.question_language(MERGED_TURNS, "pl") == "en"


def test_english_tech_terms_do_not_flip_a_polish_question():
    assert reasoning.question_language(POLISH_WITH_TERMS, "pl") == "pl"


def test_a_short_english_tail_does_not_flip_a_polish_line():
    assert reasoning.question_language("Jak Pan to mierzył w projekcie? In production?", "pl") == "pl"


def test_the_vote_is_symmetric():
    assert reasoning.question_language("Czy mógłby Pan opowiedzieć, jak to było w tym projekcie?", "en") == "pl"
    assert reasoning.question_language("How would you test this in your project?", "en") == "en"


def test_no_tag_keeps_the_clean_text_detector():
    assert reasoning.question_language("Czy używał Pan LoRA?", None) == "pl"
    assert reasoning.question_language("Tell me about your pipeline", None) == "en"


def test_the_text_vote_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(settings, "SUGGESTION_LANGUAGE_TEXT_VOTE", False)
    assert reasoning.question_language(LEAD_IN_THEN_ENGLISH, "pl") == "pl"


def test_match_mode_prompt_follows_the_text_not_the_fallback_tag(bundle):
    system, user = reasoning.build_messages(bundle, LEAD_IN_THEN_ENGLISH, spoken_language="pl")
    assert "you write in English too" in system
    assert "Write the English scaffold now." in user


def test_a_pinned_language_is_never_moved(bundle):
    """Only the rule template follows the text; the pinned target stays."""
    spoken, target = reasoning.resolve_languages(bundle, LEAD_IN_THEN_ENGLISH, "pl", "pl")
    assert (spoken, target) == ("en", "pl")
    system, _ = reasoning.build_messages(bundle, LEAD_IN_THEN_ENGLISH, suggestion_language="pl",
                                         spoken_language="pl")
    assert "You MUST write your entire answer in Polish, never in English" in system


# ── #2058: similarity + prompt ───────────────────────────────────────────
def test_similarity_bounds():
    a = "POINT: I built a retrieval evaluation harness with golden questions."
    assert reasoning.suggestion_similarity(a, a) == 1.0
    assert reasoning.suggestion_similarity(a, "POINT: Kubernetes autoscaling budgets matter.") == 0.0
    assert reasoning.suggestion_similarity("", a) == 0.0
    assert reasoning.suggestion_similarity("POINT: the and with", "EVIDENCE: for that none") == 0.0


def test_similarity_ignores_diacritics_and_case():
    assert reasoning.suggestion_similarity("Wdrożyłem MODEL", "wdrozylem model") == 1.0


def test_no_already_said_keeps_the_user_turn_byte_identical(bundle):
    plain = reasoning.build_messages(bundle, "How do you test models?", spoken_language="en")
    empty = reasoning.build_messages(bundle, "How do you test models?", spoken_language="en", already_said=[])
    assert plain == empty
    assert "already suggested" not in plain[1]


def test_already_said_goes_in_the_user_turn_only(bundle):
    system, user = reasoning.build_messages(bundle, "How do you test models?", spoken_language="en",
                                            already_said=["I built a golden-set harness."])
    base_system, _ = reasoning.build_messages(bundle, "How do you test models?", spoken_language="en")
    assert system == base_system                      # cached prefix untouched
    assert "- I built a golden-set harness." in user
    assert user.index("already suggested") < user.index("The interviewer just said")
    _, retry_user = reasoning.build_messages(bundle, "How do you test models?", spoken_language="en",
                                             already_said=["x"], retry=True)
    assert "repeated one of those" in retry_user


def test_point_line_extracts_the_point():
    assert reasoning.point_line("POINT: say this\n- a\nEVIDENCE: none") == "say this"
    assert reasoning.point_line("no labels here\nsecond") == "no labels here"


# ── #2058: the runner's guard ────────────────────────────────────────────
class _ScriptedSuggest:
    """Stands in for reasoning.suggest: returns the scripted texts in order, records each call."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)
        self.calls: list[dict] = []

    def __call__(self, **kwargs: object) -> reasoning.Suggestion:
        self.calls.append(kwargs)
        text = self.texts.pop(0)
        on_token = kwargs.get("on_token")
        if callable(on_token):
            on_token(text)
        reply = LlmReply(text=text, backend="local", model="fake", latency_seconds=0.0)
        return reasoning.Suggestion(segment=str(kwargs.get("segment", "")), text=text, language="en",
                                    reply=reply, fired_because="question")


A = "POINT: I evaluated answers with a golden question set and rubric scoring.\nEVIDENCE: demo search tool"
B = "POINT: Kubernetes rollout with canary checks keeps latency budgets honest.\nEVIDENCE: none"


# Interviewer questions with no content word in common (so no pair is a re-ask), and a re-ask of
# the first one shaped like the recorded case: a Polish lead-in on the original, the re-ask in English
# with different wording around the same topic words.
DIFFERENT_QUESTIONS = (
    "How did you plan the data warehouse budget?",
    "Tell me about deploying services on Kubernetes.",
    "Describe a conflict inside your team.",
    "Which database migrations went badly?",
)
ORIGINAL = "Dobrze, teraz po angielsku: how would you design onboarding for new support engineers?"
REASK = "Let me ask again in English: how do you design the onboarding of new support engineers?"


def _drive(monkeypatch, texts: list[str], questions: int, segments: tuple[str, ...] | None = None,
           **over) -> tuple[_ScriptedSuggest, list[dict]]:
    for key, value in over.items():
        monkeypatch.setattr(settings, key, value)
    fake = _ScriptedSuggest(texts)
    monkeypatch.setattr(reasoning, "suggest", fake)
    events: list[dict] = []
    lock = threading.Lock()

    def sink(event: dict) -> None:
        with lock:
            events.append(event)

    runner = reasoning.SuggestionRunner(on_event=sink)
    for i, segment in enumerate((segments or DIFFERENT_QUESTIONS)[:questions]):
        runner.start(stamp=f"00:0{i}-00:0{i + 1}", segment=segment, fired_because="question")
        runner.drain(timeout=5)
    return fake, events


def _ends(events: list[dict]) -> list[str]:
    return [e["status"] for e in events if e.get("phase") == "end"]


def test_a_near_duplicate_is_regenerated_once(monkeypatch):
    fake, events = _drive(monkeypatch, [A, A, B], questions=2)
    assert _ends(events) == ["complete", "replaced", "complete"]
    assert len(fake.calls) == 3
    retry = fake.calls[2]
    assert retry["retry"] is True
    assert retry["already_said"] == [reasoning.point_line(A)]
    starts = [e["id"] for e in events if e.get("phase") == "start"]
    assert len(set(starts)) == 3                      # the retry streams under a fresh id


def test_a_retry_that_still_repeats_is_flagged(monkeypatch):
    _, events = _drive(monkeypatch, [A, A, A], questions=2)
    assert _ends(events) == ["complete", "replaced", "repeat"]
    assert "similarity 1.00" in [e for e in events if e.get("phase") == "end"][-1]["note"]


def test_flag_mode_never_retries(monkeypatch):
    fake, events = _drive(monkeypatch, [A, A], questions=2, SUGGESTION_REPEAT_ACTION="flag")
    assert _ends(events) == ["complete", "repeat"]
    assert len(fake.calls) == 2


def test_a_different_suggestion_passes_and_sees_the_hint_when_on(monkeypatch):
    fake, events = _drive(monkeypatch, [A, B], questions=2, SUGGESTION_REPEAT_HINT=True)
    assert _ends(events) == ["complete", "complete"]
    assert fake.calls[0]["already_said"] is None      # nothing said yet
    assert fake.calls[1]["already_said"] == [reasoning.point_line(A)]


def test_the_hint_is_off_by_default(monkeypatch):
    """Measured on a recorded-call replay: the hint made suggestions more alike (priming)."""
    assert settings.SUGGESTION_REPEAT_HINT is False
    fake, _ = _drive(monkeypatch, [A, B], questions=2)
    assert fake.calls[1]["already_said"] is None


def test_a_verbatim_point_with_a_different_body_is_a_repeat(monkeypatch):
    same_point = (f"{A.splitlines()[0]}\n- quite different bullets about deployment budgets\n"
                  "DETAIL: canary releases, rollback drills, latency service levels, on-call rotations.")
    assert reasoning.suggestion_similarity(A, same_point) < 0.5      # whole text alone misses it
    _, events = _drive(monkeypatch, [A, same_point, B], questions=2)
    assert _ends(events) == ["complete", "replaced", "complete"]


def test_window_zero_turns_the_guard_off(monkeypatch):
    fake, events = _drive(monkeypatch, [A, A], questions=2, SUGGESTION_REPEAT_WINDOW=0)
    assert _ends(events) == ["complete", "complete"]
    assert fake.calls[1]["already_said"] is None


def test_the_window_forgets_older_suggestions(monkeypatch):
    _, events = _drive(monkeypatch, [A, B, A], questions=3, SUGGESTION_REPEAT_WINDOW=1)
    assert _ends(events) == ["complete", "complete", "complete"]


def test_the_synthetic_questions_sit_either_side_of_the_reask_floor():
    floor = settings.SUGGESTION_REPEAT_REASK_SIMILARITY
    assert floor == 0.15
    assert reasoning.suggestion_similarity(ORIGINAL, REASK) >= floor
    for i, left in enumerate(DIFFERENT_QUESTIONS):
        for right in (*DIFFERENT_QUESTIONS[i + 1:], ORIGINAL, REASK):
            assert reasoning.suggestion_similarity(left, right) < floor


def test_a_reask_with_the_same_answer_is_not_a_repeat(monkeypatch):
    """The recorded-call false positive: the re-ask's answer legitimately repeats the original's."""
    fake, events = _drive(monkeypatch, [A, A], questions=2, segments=(ORIGINAL, REASK))
    assert _ends(events) == ["complete", "complete"]
    assert len(fake.calls) == 2                       # no retry
    assert "re-ask" in [e for e in events if e.get("phase") == "end"][-1]["note"]


def test_a_true_repeat_is_still_caught_next_to_a_reask(monkeypatch):
    """Exempting the re-ask's pair must not shield the same answer to a DIFFERENT question."""
    segments = (ORIGINAL, REASK, DIFFERENT_QUESTIONS[1])
    _, events = _drive(monkeypatch, [A, A, A, A], questions=3, segments=segments)
    assert _ends(events) == ["complete", "complete", "replaced", "repeat"]


def test_a_reask_with_a_different_earlier_repeat_is_still_caught(monkeypatch):
    """Only the re-asked question's answer is exempt; a repeat of another one in the window counts."""
    segments = (DIFFERENT_QUESTIONS[1], ORIGINAL, REASK)
    _, events = _drive(monkeypatch, [A, B, A, B], questions=3, segments=segments)
    assert _ends(events) == ["complete", "complete", "replaced", "complete"]


def test_reask_floor_zero_turns_the_exemption_off(monkeypatch):
    _, events = _drive(monkeypatch, [A, A, B], questions=2, segments=(ORIGINAL, REASK),
                       SUGGESTION_REPEAT_REASK_SIMILARITY=0.0)
    assert _ends(events) == ["complete", "replaced", "complete"]


def test_the_hint_skips_the_reasked_questions_answer(monkeypatch):
    fake, _ = _drive(monkeypatch, [B, A, A], questions=3, segments=(DIFFERENT_QUESTIONS[1], ORIGINAL, REASK),
                     SUGGESTION_REPEAT_HINT=True)
    assert fake.calls[2]["already_said"] == [reasoning.point_line(B)]


def test_repeat_knobs_are_ui_settings_with_the_settings_defaults():
    from scripts import user_config

    knobs = {k.env: k for k in user_config.KNOBS}
    for env in ("SUGGESTION_REPEAT_ACTION", "SUGGESTION_REPEAT_WINDOW", "SUGGESTION_REPEAT_THRESHOLD"):
        assert knobs[env].groups == ("call",)
        assert knobs[env].default == str(getattr(settings, knobs[env].attr))


def test_the_start_event_carries_the_resolved_language(monkeypatch, bundle):
    fake = _ScriptedSuggest([B])
    monkeypatch.setattr(reasoning, "suggest", fake)
    events: list[dict] = []
    runner = reasoning.SuggestionRunner(on_event=events.append)
    runner.start(stamp="00:01-00:05", bundle=bundle, segment=LEAD_IN_THEN_ENGLISH,
                 suggestion_language="match", spoken_language="pl", fired_because="question")
    runner.drain(timeout=5)
    assert [e["language"] for e in events if e.get("phase") == "start"] == ["en"]


def test_the_dashboard_logs_a_flagged_repeat_but_not_a_replaced_draft(tmp_path):
    state = dashboard.DashboardState()
    log = dashboard.SuggestionLog(tmp_path / "s.jsonl")
    sink = dashboard.make_sink(state, dashboard.EventBus(), suggestion_log=log)
    for sid, status in ((1, "replaced"), (2, "repeat"), (3, "complete")):
        sink({"kind": "suggestion", "phase": "start", "id": sid, "stamp": "00:01-00:02",
              "segment": "q", "language": "en", "fired_because": "question"})
        sink({"kind": "suggestion", "phase": "end", "id": sid, "status": status, "note": ""})
    logged = [json.loads(x)["status"] for x in (tmp_path / "s.jsonl").read_text().splitlines()]
    assert logged == ["repeat", "complete"]


# ── replay_call helpers (deterministic) ──────────────────────────────────
def test_measure_counts_near_duplicates_against_the_window():
    hits, best = replay_call.near_duplicates([A, B, A, A], window=1, threshold=0.5)
    assert hits == 1 and best[0] == 0.0 and best[3] == 1.0
    hits_wide, _ = replay_call.near_duplicates([A, B, A], window=2, threshold=0.5)
    assert hits_wide == 1


def test_shown_keeps_the_last_attempt_per_line():
    rows = [{"stamp": "a", "status": "replaced", "text": "1"}, {"stamp": "a", "status": "complete", "text": "2"},
            {"stamp": "b", "status": "superseded", "text": "3"}, {"stamp": "c", "status": "repeat", "text": "4"}]
    assert [r["text"] for r in replay_call.shown(rows)] == ["2", "4"]


def test_top_recurring_phrase_counts_a_fixation_without_near_duplicates():
    texts = ["POINT: As platform lead I tuned retrieval.\nEVIDENCE: platform lead at a demo firm",
             "POINT: Testing matters; as platform lead I wrote suites.\nEVIDENCE: none",
             "POINT: Kubernetes canaries keep latency honest.\nEVIDENCE: none"]
    assert replay_call.near_duplicates(texts, window=5, threshold=0.5)[0] == 0
    assert replay_call.top_recurring_phrase(texts) == (2, 1)


def test_output_language_vote_reads_a_suggestion():
    assert replay_call.text_language(B)[0] == "en"
    assert replay_call.text_language("POINT: Wdrożyłem system, który jest bardzo szybki.")[0] == "pl"


def test_redirect_moves_a_file_handler(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    log = logging.getLogger("test_redirect_probe")
    log.addHandler(logging.FileHandler(first / "probe.log", encoding="utf-8"))
    try:
        replay_call._redirect(log, second)
        log.warning("moved")
        paths = [Path(h.baseFilename) for h in log.handlers if isinstance(h, logging.FileHandler)]
        assert paths == [second / "probe.log"]
        assert (second / "probe.log").read_text(encoding="utf-8").strip().endswith("moved")
    finally:
        for handler in list(log.handlers):
            log.removeHandler(handler)
            handler.close()


def test_private_logs_also_catches_loggers_configured_later(tmp_path, monkeypatch):
    """`live_transcribe` imports `stt` inside its run loop; that logger must land private too."""
    from scripts import logger as logger_module

    monkeypatch.setattr(logging.Logger.manager, "loggerDict", {})   # touch no real logger
    monkeypatch.setattr(logger_module, "get_logger", logger_module.get_logger)
    replay_call.private_logs(tmp_path)
    late = logger_module.get_logger("test_private_logs_late_probe")
    try:
        paths = [Path(h.baseFilename).parent for h in late.handlers if isinstance(h, logging.FileHandler)]
        assert paths == [tmp_path]
    finally:
        for handler in list(late.handlers):
            late.removeHandler(handler)
            handler.close()


# ── live_transcribe --from-wav-mic (two-stream replay) ───────────────────
def _write_tone(path: Path, seconds: float, amplitude: float) -> None:
    t = np.arange(int(settings.SAMPLE_RATE * seconds)) / settings.SAMPLE_RATE
    data = (amplitude * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(settings.SAMPLE_RATE)
        w.writeframes(data.tobytes())


def test_from_wav_mic_feeds_a_second_stream_padded_to_the_longer_file(tmp_path, monkeypatch):
    import argparse

    import scripts.stt as stt

    class _Null:
        def __init__(self, hotwords=None, **_kw):  # noqa: ANN001
            self.hotwords = hotwords or ""

        def transcribe_array(self, audio, sample_rate):  # noqa: ANN001, ARG002
            raise AssertionError("no segment should close on 1 s of tone")

    remote, mic = tmp_path / "remote.wav", tmp_path / "mic.wav"
    _write_tone(remote, 1.0, 0.3)
    _write_tone(mic, 0.5, 0.3)
    monkeypatch.setattr(lt, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(lt, "RUNS_CSV", tmp_path / "runs.csv")
    monkeypatch.setattr(stt, "Transcriber", _Null)
    args = argparse.Namespace(
        list=False, source="auto", mic="auto", no_mic=True, mic_only=False, seconds=0.0,
        latency_trace="", segmentation="vad", fixed_seconds=8.0, overlap_seconds=0.0, dedupe=True,
        partials=False, partial_seconds=0.0, from_wav=str(remote), from_wav_mic=str(mic), pace=0.0,
        no_record=False, selftest_sink=None, selftest_wav="x.wav", hotwords=None,
    )
    assert lt.run_loop(args) == 0
    with wave.open(str(next(tmp_path.glob("live_audio_*.wav")))) as w:
        assert w.getnchannels() == 2
        frames = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2)
    half = settings.SAMPLE_RATE // 2
    assert np.abs(frames[: half - 400, 1]).max() > 1000      # the mic file is in the right channel
    assert np.abs(frames[half + 400:, 1]).max() == 0          # … and padded with silence after it ends
    assert np.abs(frames[:, 0]).max() > 1000                  # the remote file stays on the left
    header = next(tmp_path.glob("live_transcript_2*.txt")).read_text(encoding="utf-8")
    assert "mic src    : file:mic.wav" in header
