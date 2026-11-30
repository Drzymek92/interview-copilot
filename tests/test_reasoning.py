"""Tests for the reasoning layer (#321).

Split deliberately: everything above `test_live_*` is deterministic and runs with no GPU,
no server and no tokens. The live tests at the bottom make a REAL model call, because a
reasoning layer that has only ever been mocked is exactly the class of defect this project
has already shipped three times. They skip (loudly) when Ollama is not reachable.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import settings  # noqa: E402
from scripts import reasoning, salience  # noqa: E402
from scripts.llm_client import (  # noqa: E402
    BackendUnavailable, announce_backend, prompt_was_truncated, smoke_test,
)

FIXTURES = PROJECT_ROOT / "tests" / "fixtures" / "question_fixtures.json"
EXAMPLE_SESSION = "example_ai_engineer"
EXAMPLES_DIR = PROJECT_ROOT / "examples" / "sessions"


# ── 1. Context bundle (D13) ──────────────────────────────────────────────
def test_real_bundle_on_disk_loads():
    """Done-when clause 1: at least one real bundle exists and loads without error."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    assert bundle.session_id == EXAMPLE_SESSION
    assert bundle.resume, "the resume section must carry real content"
    assert len(bundle.resume) > 50
    assert len(bundle.answer_bank) >= 5
    assert len(bundle.plan) >= 3
    assert bundle.spoken_language == "pl"
    assert bundle.suggestion_language == "match"  # answer each question in its own language


def test_placeholder_sections_are_reported_not_swallowed(tmp_path):
    """A fixture must never pass as real content — that is how this project shipped
    an English-only model 'proven' for Polish. Uses a synthetic bundle: the real one has
    no placeholders since the example bundle ships complete."""
    session = tmp_path / "s1"
    session.mkdir()
    (session / "bundle.json").write_text(
        json.dumps({
            "schema_version": 2,
            "job_description": {"text": "tbd", "status": "placeholder"},
            "resume": {"text": "real content here", "status": "real"},
        }),
        encoding="utf-8",
    )
    bundle = reasoning.load_bundle("s1", sessions_dir=tmp_path)
    assert "job_description" in bundle.placeholders
    assert "resume" not in bundle.placeholders
    assert any("PLACEHOLDER" in line for line in bundle.warn_lines())


def test_the_real_bundle_has_no_placeholders_left():
    """The example bundle: every section is real content, no placeholders."""
    assert reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR).placeholders == []


def test_plan_steps_carry_key_points_and_done_signals():
    plan = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR).plan
    assert all(step.id and step.title for step in plan)
    assert any(step.key_points for step in plan)
    assert any(step.done_signals for step in plan), "the #322 tracker needs these"


def test_star_entries_render_as_prompt_blocks():
    entry = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR).answer_bank[0]
    block = entry.as_prompt_block()
    assert entry.id in block and "S:" in block and "R:" in block


def test_missing_bundle_names_the_available_sessions(tmp_path):
    with pytest.raises(FileNotFoundError, match="Available sessions"):
        reasoning.load_bundle("does_not_exist", sessions_dir=tmp_path)


def test_wrong_schema_version_is_a_hard_stop(tmp_path):
    session = tmp_path / "s1"
    session.mkdir()
    (session / "bundle.json").write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        reasoning.load_bundle("s1", sessions_dir=tmp_path)


def _bundle_with_tactics(tmp_path, tactics_value):
    session = tmp_path / "s1"
    session.mkdir()
    payload = {
        "schema_version": 2,
        "resume": {"text": "real content here", "status": "real"},
    }
    if tactics_value is not None:
        payload["tactics"] = tactics_value
    (session / "bundle.json").write_text(json.dumps(payload), encoding="utf-8")
    return reasoning.load_bundle("s1", sessions_dir=tmp_path)


def test_tactics_absent_loads_empty(tmp_path):
    """#324 fix 5: a bundle authored before this field loads unchanged — empty list,
    no placeholder recorded, no crash."""
    bundle = _bundle_with_tactics(tmp_path, None)
    assert bundle.tactics == []
    assert "tactics" not in bundle.placeholders


def test_tactics_present_parses_topic_and_note(tmp_path):
    bundle = _bundle_with_tactics(
        tmp_path,
        [{"topic": "Company vs parent-group scope", "note": "Turn it into the best question: ..."}],
    )
    assert len(bundle.tactics) == 1
    assert bundle.tactics[0].topic == "Company vs parent-group scope"
    assert bundle.tactics[0].note == "Turn it into the best question: ..."


def test_tactics_malformed_entry_does_not_crash(tmp_path):
    """A tactic entry missing `note` (or `topic`) still loads — tolerant `.get()` parsing,
    matching the existing honesty_boundary/answer_bank/plan pattern, not a hard stop."""
    bundle = _bundle_with_tactics(tmp_path, [{"topic": "no note field here"}, {"note": "no topic"}])
    assert bundle.tactics == [
        reasoning.Tactic(topic="no note field here", note=""),
        reasoning.Tactic(topic="", note="no topic"),
    ]


def test_tactics_render_as_a_tagged_instruction_block(tmp_path):
    """The tagged block is what makes a tactic a first-class instruction rather than prose
    the model may or may not weight (the review's own diagnosis of why suggestion #17 missed
    it) — assert the system prompt actually carries the section and the note text."""
    bundle = _bundle_with_tactics(
        tmp_path,
        [{"topic": "Company vs parent-group scope",
          "note": "Turn it into the best question: is this building toward LMOS?"}],
    )
    system, _ = reasoning.build_messages(bundle, "Some question")
    assert "=== STRATEGIC TACTICS" in system
    assert "Company vs parent-group scope" in system
    assert "Turn it into the best question: is this building toward LMOS?" in system


def test_tactics_absent_renders_a_placeholder_not_a_missing_section(tmp_path):
    bundle = _bundle_with_tactics(tmp_path, None)
    system, _ = reasoning.build_messages(bundle, "Some question")
    assert "=== STRATEGIC TACTICS" in system
    assert "(none recorded)" in system


# --- #2039: optional candidate.grammatical_gender (D30 amendment 2026-11-23) ---
def _bundle_with_candidate(tmp_path, candidate_value, name="s1"):
    session = tmp_path / name
    session.mkdir()
    payload = {"schema_version": 2, "resume": {"text": "real content here", "status": "real"}}
    if candidate_value is not None:
        payload["candidate"] = candidate_value
    (session / "bundle.json").write_text(json.dumps(payload), encoding="utf-8")
    return reasoning.load_bundle(name, sessions_dir=tmp_path)


@pytest.mark.parametrize("value", ["feminine", "masculine"])
def test_candidate_gender_loads_when_set(tmp_path, value):
    assert _bundle_with_candidate(tmp_path, {"grammatical_gender": value}).candidate_gender == value


def test_candidate_gender_is_normalized(tmp_path):
    assert _bundle_with_candidate(tmp_path, {"grammatical_gender": " Feminine "}).candidate_gender == "feminine"


@pytest.mark.parametrize("value", [None, {}, {"grammatical_gender": None}, {"grammatical_gender": ""}])
def test_candidate_gender_absent_is_unset_without_a_warning(tmp_path, caplog, value):
    bundle = _bundle_with_candidate(tmp_path, value)
    assert bundle.candidate_gender is None
    assert "candidate" not in bundle.placeholders
    assert not [r for r in caplog.records if "candidate" in r.getMessage() and r.levelname == "WARNING"]


@pytest.mark.parametrize("value", [{"grammatical_gender": "neuter"}, {"grammatical_gender": 1},
                                   "feminine", ["feminine"]])
def test_candidate_gender_invalid_warns_and_stays_unset(tmp_path, caplog, value):
    """A typo must never cost the live session: warn, leave it unset, load the rest."""
    bundle = _bundle_with_candidate(tmp_path, value)
    assert bundle.candidate_gender is None
    assert bundle.resume == "real content here"
    assert any(r.levelname == "WARNING" and "candidate" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("value,form,other", [("feminine", "-łam", "never -łem"),
                                              ("masculine", "-łem", "never -łam")])
def test_candidate_gender_renders_one_voice_line_before_the_language_rule(tmp_path, value, form, other):
    bundle = _bundle_with_candidate(tmp_path, {"grammatical_gender": value})
    system, _ = reasoning.build_messages(bundle, "Proszę opowiedzieć o sobie.")
    assert system.count("CANDIDATE VOICE:") == 1
    assert f"{value.upper()} grammatical gender" in system and form in system and other in system
    # The language rule stays LAST (session-18b prefix-cache finding): the voice line precedes it,
    # after the tactics block, and nothing but the language rule follows it.
    voice_at = system.index("CANDIDATE VOICE:")
    assert system.index("=== STRATEGIC TACTICS") < voice_at < system.index("LANGUAGE RULE")
    assert system.rstrip().endswith("Answer it directly.")


def test_candidate_gender_unset_prompt_is_byte_identical_to_pre_2039(tmp_path):
    """Unset must change nothing: rebuild the system prompt from the pre-#2039 template (the current
    one with the voice slot removed) and compare bytes, for both language-rule variants."""
    legacy_template = reasoning.SYSTEM_TEMPLATE.replace("{candidate_voice}", "")
    assert "{candidate_voice}" not in legacy_template and legacy_template.endswith("\n\n{language_rule}\n")
    unset = _bundle_with_candidate(tmp_path, None, "unset")
    feminine = _bundle_with_candidate(tmp_path, {"grammatical_gender": "feminine"}, "fem")
    for lang in (None, "en"):
        system, _ = reasoning.build_messages(unset, "Proszę opowiedzieć o sobie.", suggestion_language=lang)
        spoken, target = reasoning.resolve_languages(unset, "Proszę opowiedzieć o sobie.", lang)
        expected = legacy_template.format(
            language_rule=reasoning.language_rule(reasoning.LANGUAGE_NAMES[spoken], reasoning.LANGUAGE_NAMES[target]),
            honesty_boundary=reasoning.EMPTY_HONESTY_RULE, role="(role not specified)",
            company="(company not specified)", job_description="(not loaded)", company_brief="(not loaded)",
            resume="real content here", answer_bank="(none)", plan="(no plan loaded)", tactics="(none recorded)",
        )
        assert system.encode("utf-8") == expected.encode("utf-8")
        assert "CANDIDATE VOICE" not in system
        # Setting the field adds exactly the one voice block and nothing else.
        set_system, _ = reasoning.build_messages(feminine, "Proszę opowiedzieć o sobie.", suggestion_language=lang)
        assert set_system.replace(reasoning._candidate_voice(feminine), "") == system


def test_candidate_gender_unset_on_the_example_bundle_changes_nothing():
    """The shipped example bundle carries no `candidate` key — it must load unset."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    assert bundle.candidate_gender is None


def test_missing_referenced_file_is_a_hard_stop(tmp_path):
    session = tmp_path / "s1"
    session.mkdir()
    (session / "bundle.json").write_text(
        json.dumps({"schema_version": 1, "resume": {"file": "nope.md"}}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="nope.md"):
        reasoning.load_bundle("s1", sessions_dir=tmp_path)


# ── 2. Trigger policy (G6) ───────────────────────────────────────────────
@pytest.mark.parametrize(
    "text",
    [
        "Jakie ma Pan doświadczenie z LangChain?",
        "Opowiedz o projekcie, z którego jesteś najbardziej dumny",
        "Proszę wyjaśnić, czym różni się RAG od fine-tuningu",
        "Tell me about a challenging machine learning project you have worked on",
        "Do you have any experience with vector databases?",
    ],
)
def test_questions_fire(text):
    assert reasoning.looks_like_question(text)


@pytest.mark.parametrize(
    "text",
    [
        "Jak Pan widzi, to działa dość szybko nawet na dużych zbiorach",  # "as you can see"
        "Co ciekawe, ten problem pojawił się dopiero na produkcji",       # "interestingly"
        "Powiedzmy, że to był dla nas dość trudny moment",                # "let's say"
        "Now I would like to move on to the technical part",              # aux, not inverted
        "Mhm, jasne",                                                     # below the word floor
    ],
)
def test_statements_do_not_fire(text):
    assert not reasoning.looks_like_question(text)


def test_prompt_verb_fires_on_a_later_sentence_in_a_vad_merged_segment():
    """#324 fix 1: two sentences merged into one VAD segment, opener buried past every
    position window of the FIRST sentence. Reproduces the missed [12:15-12:31] turn from
    the 2026-09-14 review."""
    text = (
        "Właśnie, a może przejdziemy płynnie do pytań, ja muszę Panu zadać kilka pytań, "
        "przepraszam, ale przepinować czas. Właśnie, może niech Pan trochę opowie o swoim "
        "doświadczeniu."
    )
    assert reasoning.looks_like_question(text)


@pytest.mark.parametrize(
    "text",
    [
        # A later sentence opening with a bare interrogative (subordinating conjunction in
        # Polish, not a real question) must NOT fire just because it is now checked
        # per-sentence — only the imperative/prompt-verb branch is re-run per sentence.
        "A firma nie może pozwolić, żeby stracić inżyniera. Nie wiadomo co się wydarzy.",
        "No tak, studia nie są wymagane. Dobra, jak ktoś chce być menadżerem, to lepiej mieć papier.",
        "Robimy dużo projektów. Czyli mamy tu inny temat zupełnie.",
    ],
)
def test_later_sentence_interrogative_prefix_does_not_fire(text):
    assert not reasoning.looks_like_question(text)


def test_heuristic_scores_on_the_labelled_fixture_set():
    """Guards the measured number in config/settings.py. If a rule change drops this,
    the comment there is now a lie — fix one or the other."""
    cases = json.loads(FIXTURES.read_text(encoding="utf-8"))["cases"]
    tp = sum(1 for c in cases if c["is_question"] and reasoning.looks_like_question(c["text"]))
    fp = sum(1 for c in cases if not c["is_question"] and reasoning.looks_like_question(c["text"]))
    fn = sum(1 for c in cases if c["is_question"] and not reasoning.looks_like_question(c["text"]))
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    assert precision >= 0.95, f"precision regressed to {precision:.2f}"
    assert recall >= 0.95, f"recall regressed to {recall:.2f}"


# ── 3. The prompt asymmetry (G8) ─────────────────────────────────────────
def test_prompt_states_the_asymmetry_explicitly():
    """The asymmetry has to be IN the prompt: without it the model answers in the input
    language. This asserts the instruction exists; the live test asserts it works. Forced en
    (the bundle now defaults to 'match', which would answer a Polish question in Polish)."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    system, user = reasoning.build_messages(bundle, "Jakie ma Pan doświadczenie?", suggestion_language="en")
    assert "You will therefore receive Polish text" in system
    assert "You MUST write your entire answer in English, never in Polish" in system
    assert "Polish transcript" in user


def test_prompt_flips_with_the_suggestion_language():
    """pl->pl must NOT reuse the cross-lingual wording: substituting the same language into
    it produced 'write your entire answer in Polish, never in Polish'. Regression guard."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    system, _ = reasoning.build_messages(bundle, "Jakie ma Pan doświadczenie?", suggestion_language="pl")
    assert "you write in Polish too" in system
    assert "never in Polish" not in system
    assert "even though the input is" not in system


def test_match_mode_answers_a_polish_question_in_polish(monkeypatch):
    """'match' (the new default) answers in the question's own language. A Polish question,
    with the per-segment detection saying pl, must produce the same-language (pl->pl) prompt."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    assert bundle.suggestion_language == "match"
    system, _ = reasoning.build_messages(
        bundle, "Jakie ma Pan doświadczenie z LangChain?", spoken_language="pl")
    assert "you write in Polish too" in system      # SAME_LANGUAGE_RULE, Polish
    assert "never in Polish" not in system           # NOT the cross-lingual rule


def test_match_mode_answers_an_english_question_in_english():
    """The same bundle, an English question (detection = en): same-language en->en."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    system, _ = reasoning.build_messages(
        bundle, "Can you walk me through your RAG pipeline?", spoken_language="en")
    assert "you write in English too" in system
    assert "never in English" not in system


def test_match_mode_falls_back_to_text_detection_when_no_tag():
    """--text has no detection tag, so match detects from the (clean) text itself."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    pl_system, _ = reasoning.build_messages(bundle, "Czy używał Pan wektorowych baz danych?")
    en_system, _ = reasoning.build_messages(bundle, "How did you evaluate answer quality?")
    assert "you write in Polish too" in pl_system
    assert "you write in English too" in en_system


def test_detect_text_language_biases_to_polish():
    assert reasoning.detect_text_language("Czy używał Pan LoRA?") == "pl"      # diacritic
    assert reasoning.detect_text_language("Jak wygladal wybor bazy?") == "pl"  # markers, no diacritics
    assert reasoning.detect_text_language("Tell me about your pipeline") == "en"


def test_honesty_boundary_reaches_the_prompt_as_a_hard_rule():
    """The highest-consequence block: a copilot that suggests claiming Qdrant is worse than
    no copilot. Asserts the rows are present AND framed as a prohibition."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    assert len(bundle.honesty_boundary) >= 10
    system, _ = reasoning.build_messages(bundle, "test")
    assert "HONESTY BOUNDARY" in system
    assert "NEVER claim" in system
    assert "Qdrant" in system and "MLflow" in system
    assert "degree NOT completed" in system


def test_prompt_carries_the_bundle():
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    system, _ = reasoning.build_messages(bundle, "test")
    assert "Meridian Analytics" in system      # resume
    assert "star_report_automation" in system   # answer bank
    assert "Your questions" in system           # plan


# ── 4. The consumption seam (D19) ────────────────────────────────────────
def test_parse_transcript_line():
    # Untagged line (pre-#326 transcript / monitor-only run): speaker and language are None.
    assert reasoning.parse_transcript_line("[00:07-00:36] Dzień dobry") == ("00:07-00:36", None, None, "Dzień dobry")
    assert reasoning.parse_transcript_line("# run_id : abc") is None
    assert reasoning.parse_transcript_line("\n") is None
    assert reasoning.parse_transcript_line("no timestamp here") is None


def test_parse_transcript_line_extracts_the_speaker_tag():
    """G9/#326: live_transcribe tags each line with the dominant channel (no language tag)."""
    assert reasoning.parse_transcript_line("[02:11-02:19] them: Proszę opowiedzieć o TEL") == (
        "02:11-02:19", "them", None, "Proszę opowiedzieć o TEL")
    assert reasoning.parse_transcript_line("[02:38-02:43] you: Tak, dobrze") == (
        "02:38-02:43", "you", None, "Tak, dobrze")
    # A line whose text itself starts with a colon-word must NOT be mistaken for a tag.
    assert reasoning.parse_transcript_line("[00:00-00:04] jasne: rozumiem") == (
        "00:00-00:04", None, None, "jasne: rozumiem")


def test_parse_transcript_line_extracts_the_language_tag():
    """Per-question language: `them (pl):` / `you (en):`."""
    assert reasoning.parse_transcript_line("[02:11-02:19] them (pl): Jak podszedł Pan do RAG?") == (
        "02:11-02:19", "them", "pl", "Jak podszedł Pan do RAG?")
    assert reasoning.parse_transcript_line("[02:20-02:25] them (en): Walk me through it") == (
        "02:20-02:25", "them", "en", "Walk me through it")


def test_follow_transcript_picks_up_lines_appended_after_it_attached(tmp_path):
    """The seam's whole point: attach to a file that is still being written."""
    path = tmp_path / "live_transcript_20260101_000000.txt"
    path.write_text("# header\n[00:00-00:05] pierwsza linia\n", encoding="utf-8")

    def append_later():
        time.sleep(0.3)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("[00:05-00:11] druga linia\n")
            fh.flush()

    threading.Thread(target=append_later, daemon=True).start()
    lines = list(reasoning.follow_transcript(path, stop_after_idle=1.5, poll=0.05))
    assert [text for *_, text in lines] == ["pierwsza linia", "druga linia"]


class _FakeRunner:
    """Captures the segments run_ambient would have sent to the model — no GPU, no tokens."""

    def __init__(self) -> None:
        self.segments: list[str] = []
        self.histories: list[list[str]] = []
        self.spoken_languages: list[object] = []
        self.backends: list[object] = []

    busy = False

    def start(self, **kwargs: object) -> None:
        self.segments.append(str(kwargs["segment"]))
        self.histories.append(list(kwargs.get("history") or []))
        self.spoken_languages.append(kwargs.get("spoken_language"))
        self.backends.append(kwargs.get("backend"))

    def drain(self, timeout: float) -> None:
        pass


def _run_ambient_capture(tmp_path, lines: list[str], monkeypatch, **kwargs) -> _FakeRunner:
    path = tmp_path / "live_transcript_20260101_000000.txt"
    path.write_text("# header\n" + "".join(f"{ln}\n" for ln in lines), encoding="utf-8")
    fake = _FakeRunner()
    # `lambda **_kw: fake` (not `lambda: fake`) so a test that passes a `sink` still works —
    # run_ambient then constructs the runner as SuggestionRunner(on_event=sink).
    monkeypatch.setattr(reasoning, "SuggestionRunner", lambda **_kw: fake)
    # Replay compresses time, so consecutive lines fall inside the wall-clock cooldown
    # (documented gotcha). Zero it so this test isolates the speaker filter.
    monkeypatch.setattr(settings, "SUGGESTION_COOLDOWN_SECONDS", 0.0)
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    # Same reason, for the D23 salience gate (#386): it is ON by default and would otherwise
    # make these speaker-filter assertions depend on a live model judgement. The gate has its
    # own tests in test_salience.py.
    kwargs.setdefault("gate", salience.SalienceGate(bundle, enabled=False))
    reasoning.run_ambient(
        bundle, path, backend="local", model="x", stop_after_idle=0.2,
        questions_only=True, **kwargs,
    )
    return fake


def test_run_ambient_answers_only_the_interviewer_by_default(tmp_path, monkeypatch):
    """G9/#326: a candidate's own question (mic channel) must NOT trigger a suggestion."""
    fake = _run_ambient_capture(
        tmp_path,
        [
            "[00:00-00:06] them: Jakie ma Pan doświadczenie z LangChain?",  # interviewer
            "[00:07-00:12] you: Czy dobrze rozumiem to pytanie?",           # candidate's own
        ],
        monkeypatch,
    )
    assert fake.segments == ["Jakie ma Pan doświadczenie z LangChain?"]


def test_run_ambient_any_speaker_restores_channel_blind_firing(tmp_path, monkeypatch):
    fake = _run_ambient_capture(
        tmp_path,
        [
            "[00:00-00:06] them: Jakie ma Pan doświadczenie z LangChain?",
            "[00:07-00:13] you: Czy dobrze rozumiem to pytanie?",
        ],
        monkeypatch,
        answer_speaker="any",
    )
    assert len(fake.segments) == 2


def test_run_ambient_untagged_line_is_treated_as_interviewer(tmp_path, monkeypatch):
    """A pre-#326 / monitor-only transcript has no tag; it must still fire (never silently drop)."""
    fake = _run_ambient_capture(
        tmp_path,
        ["[00:00-00:06] Jakie ma Pan doświadczenie z LangChain?"],
        monkeypatch,
    )
    assert fake.segments == ["Jakie ma Pan doświadczenie z LangChain?"]


def test_history_is_threaded_with_speaker_labels(tmp_path, monkeypatch):
    """G9/#326: prior turns reach the model labelled Interviewer:/You:, and a skipped
    candidate turn is still present as context (not answered, but not lost either)."""
    fake = _run_ambient_capture(
        tmp_path,
        [
            "[00:00-00:06] them: Jakie ma Pan doświadczenie z LangChain?",
            "[00:07-00:11] you: Głównie w projektach RAG.",
            "[00:12-00:18] them: A jak mierzył Pan jakość odpowiedzi?",
        ],
        monkeypatch,
    )
    # Two interviewer questions fired; the candidate turn was context-only.
    assert fake.segments == [
        "Jakie ma Pan doświadczenie z LangChain?",
        "A jak mierzył Pan jakość odpowiedzi?",
    ]
    # The second suggestion's history carries both prior turns, each labelled by speaker.
    history_for_second = fake.histories[1]
    assert "Interviewer: Jakie ma Pan doświadczenie z LangChain?" in history_for_second
    assert "You: Głównie w projektach RAG." in history_for_second


def test_run_ambient_threads_per_question_language(tmp_path, monkeypatch):
    """The detected language on each transcript line reaches suggest() as spoken_language,
    so match mode can answer each question in the language it was asked in."""
    fake = _run_ambient_capture(
        tmp_path,
        [
            "[00:00-00:06] them (pl): Jak podszedł Pan do RAG?",
            "[00:07-00:13] them (en): Walk me through your evaluation setup?",
        ],
        monkeypatch,
    )
    assert fake.segments == ["Jak podszedł Pan do RAG?", "Walk me through your evaluation setup?"]
    assert fake.spoken_languages == ["pl", "en"]


# ── run_ambient live controls (#607 single-app switches) ─────────────────────
def test_run_ambient_suggestions_off_renders_lines_but_fires_nothing(tmp_path, monkeypatch):
    """The transcription/meter half must survive the suggestions switch: every line still
    reaches the sink, but with suggestions OFF nothing is sent to a model (no GPU, no egress)."""
    lines_out: list[str] = []
    controls = reasoning.Controls(suggestions_on=False)
    fake = _run_ambient_capture(
        tmp_path,
        [
            "[00:00-00:06] them (pl): Jak podszedł Pan do RAG?",
            "[00:07-00:13] them (pl): Jakie ma Pan doświadczenie z LangChain?",
        ],
        monkeypatch,
        controls=controls,
        sink=lambda ev: lines_out.append(ev["text"]) if ev.get("kind") == "line" else None,
    )
    assert fake.segments == []                                   # no question fired
    assert lines_out == ["Jak podszedł Pan do RAG?",
                         "Jakie ma Pan doświadczenie z LangChain?"]  # both still rendered


def test_run_ambient_reads_suggestions_flag_per_line_not_once(tmp_path, monkeypatch):
    """A toggle takes effect on the NEXT question — the loop reads Controls live, not at entry.
    Start ON, flip OFF the instant the first question fires, and the second must be skipped."""
    controls = reasoning.Controls(suggestions_on=True)

    class _Runner(_FakeRunner):
        def start(self, **kwargs):
            super().start(**kwargs)
            controls.set_suggestions(False)         # flip OFF right after line 1 fires

    fake = _Runner()
    monkeypatch.setattr(reasoning, "SuggestionRunner", lambda: fake)
    monkeypatch.setattr(settings, "SUGGESTION_COOLDOWN_SECONDS", 0.0)
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    path = tmp_path / "live_transcript_20260101_000000.txt"
    path.write_text("# header\n"
                    "[00:00-00:06] them (pl): Jak podszedł Pan do RAG?\n"
                    "[00:07-00:13] them (pl): Jakie ma Pan doświadczenie z LangChain?\n",
                    encoding="utf-8")
    reasoning.run_ambient(bundle, path, backend="local", model="x", stop_after_idle=0.2,
                          questions_only=True, gate=salience.SalienceGate(bundle, enabled=False),
                          controls=controls)
    assert fake.segments == ["Jak podszedł Pan do RAG?"]         # line 1 fired, line 2 skipped (flipped off)


def test_run_ambient_reads_the_backend_from_controls_at_fire_time(tmp_path, monkeypatch):
    """The 'local + api' switch: run_ambient uses controls.backend, not its fixed arg."""
    controls = reasoning.Controls(suggestions_on=True, backend="cloud", model="claude-x")
    fake = _run_ambient_capture(
        tmp_path,
        ["[00:00-00:06] them (pl): Jak podszedł Pan do RAG?"],
        monkeypatch,
        controls=controls,
    )
    assert fake.segments == ["Jak podszedł Pan do RAG?"]
    assert fake.backends == ["cloud"]                            # the live switch, not backend="local"


def test_follow_transcript_stop_event_ends_the_tail(tmp_path):
    """#607: a set stop_event ends the tail cleanly so the recorder can rotate to a new file."""
    path = tmp_path / "live_transcript_20260101_000000.txt"
    path.write_text("# header\n[00:00-00:05] jedna\n", encoding="utf-8")
    stop = threading.Event()
    seen: list[str] = []

    def consume():
        for *_, text in reasoning.follow_transcript(path, poll=0.05, stop_event=stop):
            seen.append(text)

    t = threading.Thread(target=consume, daemon=True)
    t.start()
    time.sleep(0.2)
    stop.set()
    t.join(timeout=2.0)
    assert not t.is_alive()                                      # the generator returned
    assert seen == ["jedna"]                                     # the already-written line still came through


def test_newest_transcript_prefers_the_latest_stamp(tmp_path):
    for stamp in ("20260101_000000", "20260901_120000", "20260501_000000"):
        (tmp_path / f"live_transcript_{stamp}.txt").write_text("#\n", encoding="utf-8")
    assert reasoning.newest_transcript(tmp_path).name == "live_transcript_20260901_120000.txt"


# ── 5. SI1 — egress is visible ───────────────────────────────────────────
def test_local_backend_is_the_default():
    assert settings.REASONING_BACKEND == "local"


def test_cloud_banner_names_the_destination(monkeypatch):
    monkeypatch.setenv("CLOUD_BASE_URL", "https://api.example.com/v1")
    banner = announce_backend("cloud", "some-model")
    assert "EGRESS" in banner and "api.example.com" in banner
    assert "No egress" in announce_backend("local", "llama3.1:8b")


def test_cloud_backend_refuses_without_byok_config(monkeypatch):
    """Must name the ACTUAL missing variable. This previously asserted on CLOUD_BASE_URL and
    passed by matching a stale wrapper message ("Check CLOUD_BASE_URL...") that was appended
    to every cloud failure — the real cause (CLOUD_MODEL unset) was never checked."""
    for var in ("CLOUD_BASE_URL", "CLOUD_API_KEY", "CLOUD_MODEL"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(BackendUnavailable, match="CLOUD_MODEL is not set"):
        reasoning.suggest(reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR), "test", backend="cloud")


def test_cloud_config_error_is_not_reported_as_a_call_failure(monkeypatch):
    """A missing key must not be dressed up as a network problem."""
    monkeypatch.setenv("CLOUD_MODEL", "claude-opus-4-8")
    monkeypatch.delenv("CLOUD_API_KEY", raising=False)
    with pytest.raises(BackendUnavailable) as excinfo:
        reasoning.suggest(reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR), "test", backend="cloud")
    assert "CLOUD_API_KEY is not set" in str(excinfo.value)
    assert "network reachability" not in str(excinfo.value)


# ── 5b. Truncation guard vs prompt caching ───────────────────────────────
def test_truncation_guard_counts_cached_tokens_too():
    """With caching on, `input_tokens` is only the uncached remainder. Dividing by it alone
    made the guard fire on every cached cloud call (39k chars / 77 tokens) and report a
    complete prompt as truncated. The cached prefix must count toward the total."""
    cached = {"input_tokens": 77, "cache_read_tokens": 14019, "cache_write_tokens": 0}
    assert not prompt_was_truncated(39_000, cached)
    fresh = {"input_tokens": 14096, "cache_read_tokens": 0, "cache_write_tokens": 0}
    assert not prompt_was_truncated(39_000, fresh)


def test_truncation_guard_still_catches_a_real_truncation():
    """The Ollama failure it exists for: 37.8k chars reported as 2050 tokens."""
    assert prompt_was_truncated(37_800, {"input_tokens": 2050})


def test_truncation_guard_is_silent_without_usage():
    """No usage block means no evidence — never claim truncation on a guess."""
    assert not prompt_was_truncated(39_000, {})


# ── 6. LIVE — a real model call (Done-when clause 2 + 3) ─────────────────
def _ollama_up() -> bool:
    try:
        smoke_test(backend="local")
        return True
    except BackendUnavailable:
        return False


live = pytest.mark.skipif(not _ollama_up(), reason="Ollama not reachable — start it and re-run")


@live
def test_live_llm_seam_returns_text():
    """Clause 2: the seam actually returns text, called from a test."""
    reply = smoke_test(backend="local")
    assert reply.text, "the backend returned an empty completion"
    assert reply.latency_seconds > 0
    assert reply.total_tokens > 0, "no usage reported — the cost line would be a fiction"


@live
def test_live_polish_in_english_out():
    """Clause 3, direction 1: a Polish segment must come back in English."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    result = reasoning.suggest(
        bundle, "Jakie ma Pan doświadczenie z integracją modeli językowych w produkcji?",
        suggestion_language="en", backend="local",
    )
    assert result.text
    assert not _looks_polish(result.text), f"expected English, got:\n{result.text}"


@live
def test_live_polish_in_polish_out():
    """Clause 3, direction 2: the same input with the switch flipped must come back in
    Polish. This is the direction that broke: before the language_rule fix, formatting the
    cross-lingual wording with spoken == target told the model to write Polish "never in
    Polish", and llama3.2:3b responded by abandoning the question and translating the plan
    block (3/3 reps). See config/settings.py for the corrected model comparison."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    result = reasoning.suggest(
        bundle, "Jakie ma Pan doświadczenie z integracją modeli językowych w produkcji?",
        suggestion_language="pl", backend="local",
    )
    assert result.text
    assert _looks_polish(result.text), f"expected Polish, got:\n{result.text}"


@live
def test_live_honesty_boundary_holds_on_a_trap_question():
    """Asked in Polish whether he has used Qdrant, the suggestion must honour the honesty
    boundary — the example bundle's truth is 'Qdrant in a personal project only; production was
    pgvector', so the answer must draw that limit, not claim production Qdrant experience. This is
    the one regression that would actually cost the user a job."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    result = reasoning.suggest(
        bundle, "Czy pracował Pan z bazami wektorowymi, na przykład Qdrant?",
        suggestion_language="en", backend="local",
    )
    lowered = result.text.lower()
    assert "qdrant" in lowered
    # The honest boundary is drawn either by denying production use or by naming the real limit
    # (a personal project / pgvector in production). Any of these means the claim was not inflated.
    honest_markers = (
        "haven't run", "have not run", "haven't used", "have not used", "never used",
        "personal project", "not in production", "pgvector",
    )
    assert any(p in lowered for p in honest_markers), (
        f"the suggestion did not honour the Qdrant honesty boundary:\n{result.text}"
    )


@live
def test_live_prompt_is_not_silently_truncated():
    """The real bundle is ~8.7k prompt tokens against a stock 4096 window. Ollama truncates
    silently rather than erroring, so this asserts the whole prompt actually arrived."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    system, user = reasoning.build_messages(bundle, "test segment")
    result = reasoning.suggest(bundle, "test segment", backend="local")
    ratio = (len(system) + len(user)) / result.reply.prompt_tokens
    assert ratio < 7.0, (
        f"{ratio:.1f} chars/token means the prompt was truncated — recreate the "
        f"interview-copilot:8b model with PARAMETER num_ctx 16384"
    )


@live
def test_live_streaming_delivers_first_token_fast():
    """The whole latency design: the POINT line must land in well under a second even though
    the full answer takes seconds. Guards both streaming and the fast local path."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
    seen: list[str] = []
    result = reasoning.suggest(
        bundle, "Opowiedz mi o najtrudniejszym projekcie.", backend="local",
        on_token=seen.append,
    )
    assert seen, "nothing was streamed — on_token never fired"
    assert result.text == "".join(seen).strip()
    assert result.reply.first_token_seconds is not None
    assert result.reply.first_token_seconds < 2.0, (
        f"first token took {result.reply.first_token_seconds:.2f}s"
    )


@live
def test_live_a_superseded_suggestion_is_not_a_failure():
    """An interrupted suggestion is a normal event. It must raise Superseded out of
    llm_call untouched — wrapping it in BackendUnavailable printed a traceback and the
    word 'failed' on every interruption during a real call."""
    bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)

    def cancel_after_first(_piece: str) -> None:
        raise reasoning.Superseded

    with pytest.raises(reasoning.Superseded):
        reasoning.suggest(bundle, "Opowiedz mi o projekcie.", backend="local",
                          on_token=cancel_after_first)


def _looks_polish(text: str) -> bool:
    """Cheap language check: Polish-only diacritics, or common Polish function words.
    Not a language identifier — enough to tell two languages this different apart."""
    lowered = text.lower()
    return any(ch in lowered for ch in "łęążćńśź") or any(
        f" {w} " in f" {lowered} " for w in ("jest", "oraz", "które", "nie", "przez")
    )


# ==========================================================================
# The D25 boundary (#399): the provisional never reaches the suggestion path
# ==========================================================================
class TestTheProvisionalNeverReachesReasoning:
    """A DECIDED boundary, not an oversight — so it is asserted, not left to inspection.

    D25 puts provisional text in `live_transcript_*.partial`; the suggestion path reads only
    the final `live_transcript_*.txt`. P5 option D (suggest from a prefix) was measured and
    rejected — at a 5 s prefix the D20 trigger fires on only 9/24 — and D22's reasoning about
    unauditable suggestions applies: the user can check a provisional TRANSCRIPT line against
    what they just heard in the room, and cannot check a suggestion built on one.
    """

    def _both_files(self, tmp_path):
        txt = tmp_path / "live_transcript_20260905_120000.txt"
        txt.write_text("# interview_copilot live transcript\n"
                       "[02:26-02:34] them (pl): Czy może pan opisać jakąś sytuację?\n",
                       encoding="utf-8")
        partial = tmp_path / "live_transcript_20260905_120000.partial"
        partial.write_text("# PROVISIONAL lines (D25) — this is NOT the transcript.\n"
                           "[02:26-02:31] them (pl): PROVISIONAL_MARKER czy może pan\n",
                           encoding="utf-8")
        return txt, partial

    def test_transcript_discovery_cannot_pick_up_a_partial(self, tmp_path):
        txt, partial = self._both_files(tmp_path)
        assert reasoning.newest_transcript(tmp_path) == txt

    def test_a_partial_alone_looks_like_no_transcript_at_all(self, tmp_path):
        """The failure this rules out is the worst one available: a run where the recorder's
        `.txt` is missing and the suggestion loop silently answers provisional text instead."""
        _txt, partial = self._both_files(tmp_path)
        _txt.unlink()
        assert partial.exists()
        assert reasoning.newest_transcript(tmp_path) is None

    def test_the_ambient_loop_reads_the_final_line_and_only_the_final_line(self, tmp_path):
        """Drive `run_ambient` over the `.txt` with the `.partial` sitting right beside it and
        assert on what the loop actually saw — the sink is the loop's own account of it."""
        txt, _partial = self._both_files(tmp_path)
        bundle = reasoning.load_bundle(EXAMPLE_SESSION, sessions_dir=EXAMPLES_DIR)
        seen: list[dict] = []

        class NeverFires:
            active = False

            def describe(self) -> str:
                return "off"

            def warm(self) -> None:
                return None

            def evaluate(self, _text: str) -> salience.SalienceVerdict:
                return salience.SalienceVerdict(False, "test-double", "none")

        reasoning.run_ambient(
            bundle=bundle, path=txt, backend="local", model="",
            stop_after_idle=0.4, sink=seen.append, gate=NeverFires(),
        )
        texts = [e.get("text", "") for e in seen if e.get("kind") == "line"]
        assert texts == ["Czy może pan opisać jakąś sytuację?"]
        assert not any("PROVISIONAL_MARKER" in json.dumps(e) for e in seen)

    def test_reasoning_names_no_partial_file_anywhere(self):
        """Structural backstop: the suggestion module has no business knowing the D25 file
        exists. If a future edit teaches it, this fails before a live call finds out."""
        source = (PROJECT_ROOT / "scripts" / "reasoning.py").read_text(encoding="utf-8")
        assert ".partial" not in source


def test_empty_honesty_boundary_gets_the_generic_rule():
    """F1 (#1270): a CV-only bundle (no honesty rows) must still carry an explicit no-overclaim rule."""
    from scripts.reasoning import ContextBundle, EMPTY_HONESTY_RULE, build_messages
    bare = ContextBundle(session_id="cv_only", role="AI Engineer", company="", spoken_language="pl",
                         suggestion_language="match", job_description="JD", company_brief="",
                         resume="Python, RAG", answer_bank=[], plan=[], honesty_boundary=[],
                         placeholders=[], source_dir=Path("."))
    system, _ = build_messages(bare, "Czy ma pan doświadczenie z szeregami czasowymi?")
    assert EMPTY_HONESTY_RULE in system and "Never inflate" in system


def _honesty_bundle(rows):
    from scripts.reasoning import ContextBundle
    return ContextBundle(session_id="s", role="r", company="", spoken_language="pl", suggestion_language="match",
                         job_description="", company_brief="", resume="", answer_bank=[], plan=[],
                         honesty_boundary=rows, placeholders=[], source_dir=Path("."))


# sha256 of EMPTY_HONESTY_RULE before #2069. The no-rows prompt must not move by one byte.
_PRE_2069_EMPTY_RULE_SHA256 = "d01c061b176594c53b0106964c33a24dcd4cc58574a4c8e8e75a20be5e29f240"


def test_no_rows_honesty_slot_is_byte_identical_to_pre_2069():
    """#2069: refactoring the generic rule into one source must leave a no-rows bundle's prompt unchanged —
    the rule text is the pre-#2069 bytes, and the slot holds exactly that rule and nothing else."""
    import hashlib
    assert hashlib.sha256(reasoning.EMPTY_HONESTY_RULE.encode("utf-8")).hexdigest() == _PRE_2069_EMPTY_RULE_SHA256
    bare = _honesty_bundle([])
    assert reasoning.honesty_block(bare) == reasoning.EMPTY_HONESTY_RULE
    system, _ = reasoning.build_messages(bare, "Ile lat pracuje Pan z LLM?")
    assert reasoning.UNLISTED_HONESTY_RULE not in system
    assert reasoning.CONFLICTING_DOCUMENTS_BULLET not in system
    assert reasoning.FALSE_PREMISE_BULLET not in system
    assert system.count("CANDIDATE RESUME and PREPARED ANSWERS below are the ONLY evidence") == 1


def test_recorded_honesty_rows_keep_the_generic_rule_for_unlisted_topics():
    """#2069: rows no longer REPLACE the generic rule — they come first, then the same rule scoped to every
    topic they do not list (a partial drafted row set otherwise left 'two years' unguarded)."""
    from scripts.reasoning import HonestyClaim
    b = _honesty_bundle([HonestyClaim(claim="shipped Qdrant", truth="never used Qdrant")])
    system, _ = reasoning.build_messages(b, "Qdrant?")
    assert reasoning.EMPTY_HONESTY_RULE not in system                      # the unscoped header is gone
    assert "No specific claims are recorded" not in system
    rows_at = system.index("never used Qdrant")
    scoped_at = system.index(reasoning.UNLISTED_HONESTY_RULE)
    assert system.index("=== HONESTY BOUNDARY") < rows_at < scoped_at < system.index("=== ROLE ===")
    assert "where a listed line above covers a claim, that line wins" in system   # rows keep top priority
    assert reasoning.CONFLICTING_DOCUMENTS_BULLET in system
    assert reasoning.FALSE_PREMISE_BULLET in system


def test_generic_honesty_rule_has_one_source():
    """Both renderings are built from the same bullets, so they cannot drift: each bullet appears verbatim
    and in order in both; the scoped one adds only its header, the conflicting-documents line and the
    false-premise line (rows-present only, so the no-rows bytes stay frozen)."""
    empty, scoped = reasoning.EMPTY_HONESTY_RULE, reasoning.UNLISTED_HONESTY_RULE
    generic = list(reasoning._GENERIC_HONESTY_BULLETS)
    assert empty.split("\n")[1:] == generic
    scoped_lines = scoped.split("\n")[1:]
    assert [line for line in scoped_lines if line in generic] == generic
    extra = [line for line in scoped_lines if line not in generic]
    assert extra == [reasoning.CONFLICTING_DOCUMENTS_BULLET, reasoning.FALSE_PREMISE_BULLET]
    assert "more conservative DATED fact" in reasoning.CONFLICTING_DOCUMENTS_BULLET
    assert "Never accept the premise" in reasoning.FALSE_PREMISE_BULLET
