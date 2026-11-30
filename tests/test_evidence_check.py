"""#1292 (F8) — the EVIDENCE post-check: a citation whose CV item is off-topic is SHOWN as "none".

Synthetic fixtures only: an invented resume in a different field (logistics/search), invented
questions. Nothing here makes a model call — the runner test swaps `reasoning.suggest` for a
scripted stand-in.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import settings  # noqa: E402
from scripts import dashboard, reasoning, replay_call  # noqa: E402
from scripts.llm_client import LlmReply  # noqa: E402

RESUME = """Jan Example
Summary
Backend engineer building search and scheduling services for small warehouses.
Skills
• Search: inverted index · tf-idf · fuzzy matching · faceting
• Data: pandas · SQL · dashboards
Experience
### Developer — Example Logistics
• Built a route-planning service in Go that cut average delivery time by a fifth.
• Wrote nightly ETL jobs in SQL feeding a warehouse stock dashboard.
Projects
• shelf-finder — a self-built inverted index with tf-idf ranking and fuzzy matching over a parts
catalogue, with a faceted filter.
• kiosk-ui — a touch-screen ordering front end in TypeScript.
"""

SHELF = "shelf-finder — inverted index with tf-idf ranking and fuzzy matching"


def suggestion(point: str, evidence: str) -> str:
    return (f"POINT: {point}\n- first bullet\n- second bullet\n- third bullet\n"
            f"EVIDENCE: {evidence}\nDETAIL: Two sentences of detail. Still speakable.")


# A POINT bent toward the favourite item (the F8 shape): it names the item, the question does not.
BENT = suggestion("W shelf-finder zbudowałem indeks z tf-idf, więc migrację też bym zaplanował.", SHELF)
OFF_TOPIC_QUESTION = "Jak zaplanowałby Pan migrację bazy na nowy serwer bez przestoju?"
ON_TOPIC_QUESTION = "Jak zrobiłby Pan fuzzy matching nazw części w katalogu?"


@pytest.fixture
def bundle(tmp_path) -> reasoning.ContextBundle:
    session = tmp_path / "synthetic"
    session.mkdir()
    payload = {"schema_version": 2, "language": {"spoken": "pl", "suggestions": "match"},
               "resume": {"text": RESUME, "status": "real"}}
    (session / "bundle.json").write_text(json.dumps(payload), encoding="utf-8")
    return reasoning.load_bundle("synthetic", sessions_dir=tmp_path)


def item_named(bundle: reasoning.ContextBundle, word: str) -> reasoning.ResumeItem:
    return next(i for i in reasoning.resume_items(bundle) if word in i.text)


# ── the four contract cases ──────────────────────────────────────────────
def test_a_supporting_evidence_is_kept(bundle):
    text = suggestion("Porównałbym nazwy fuzzy matchingiem na indeksie odwróconym.", SHELF)
    check = reasoning.check_evidence(text, ON_TOPIC_QUESTION, bundle, mode="question")
    assert check.verdict == "supported" and check.text == text
    assert check.item == item_named(bundle, "shelf-finder")


def test_a_stretch_evidence_is_blanked_and_nothing_else_moves(bundle):
    check = reasoning.check_evidence(BENT, OFF_TOPIC_QUESTION, bundle, mode="question")
    assert check.verdict == "stretch" and check.blanked
    assert check.text == BENT.replace(f"EVIDENCE: {SHELF}", "EVIDENCE: none")
    assert reasoning.point_line(check.text) == reasoning.point_line(BENT)   # the POINT is untouched


@pytest.mark.parametrize("value", ["none", "None", '"none"', "brak", "none."])
def test_none_is_left_alone(bundle, value):
    text = suggestion("Nie robiłem tego zawodowo — zacząłbym od kopii zapasowej.", value)
    check = reasoning.check_evidence(text, OFF_TOPIC_QUESTION, bundle, mode="question")
    assert check.verdict == "none" and check.text == text


def test_a_suggestion_without_an_evidence_line_is_left_alone(bundle):
    check = reasoning.check_evidence("POINT: only a point", OFF_TOPIC_QUESTION, bundle, mode="question")
    assert check.verdict == "none" and check.text == "POINT: only a point"


def test_knob_off_leaves_the_stretch_unchanged(bundle, monkeypatch):
    assert reasoning.check_evidence(BENT, OFF_TOPIC_QUESTION, bundle, mode="off").text == BENT
    monkeypatch.setattr(settings, "SUGGESTION_EVIDENCE_CHECK", "off")
    assert reasoning.check_evidence(BENT, OFF_TOPIC_QUESTION, bundle).text == BENT


def test_the_default_mode_is_question():
    assert settings.SUGGESTION_EVIDENCE_CHECK == "question"
    assert settings.SUGGESTION_EVIDENCE_CHECK in reasoning.EVIDENCE_CHECK_MODES


# ── the modes: who may vouch for the cited item ──────────────────────────
def test_an_open_invitation_lets_the_point_vouch(bundle):
    question = "Proszę opowiedzieć o swoim ulubionym projekcie."
    assert reasoning.invites_any_item(question)
    text = suggestion("Mój ulubiony to shelf-finder: indeks odwrócony z tf-idf i fuzzy matching.", SHELF)
    assert reasoning.check_evidence(text, question, bundle, mode="question").verdict == "supported"


def test_a_project_word_alone_is_not_an_invitation():
    assert not reasoning.invites_any_item("Czy ilość danych wystarczy, żeby zrobić ten projekt?")


def test_topic_mode_lets_a_bent_point_vouch(bundle):
    """Why "topic" is not the default: a POINT that names the item always overlaps it."""
    assert reasoning.check_evidence(BENT, OFF_TOPIC_QUESTION, bundle, mode="topic").verdict == "supported"


def test_reuse_mode_trusts_the_point_once_per_item(bundle):
    first = reasoning.check_evidence(BENT, OFF_TOPIC_QUESTION, bundle, mode="reuse")
    assert first.verdict == "supported"
    again = reasoning.check_evidence(BENT, OFF_TOPIC_QUESTION, bundle, mode="reuse",
                                     cited_groups={first.item.group})
    assert again.verdict == "stretch"


def test_an_unattributable_evidence_is_kept(bundle):
    text = suggestion("Zrobiłbym to etapami.", "zupełnie inne doświadczenie bez wspólnych słów")
    check = reasoning.check_evidence(text, OFF_TOPIC_QUESTION, bundle, mode="question")
    assert check.verdict == "unmatched" and check.text == text


# ── the pieces ───────────────────────────────────────────────────────────
def test_resume_items_split_bullets_and_group_a_role(bundle):
    items = reasoning.resume_items(bundle)
    route = item_named(bundle, "route-planning")
    etl = item_named(bundle, "ETL jobs")
    assert route.group == etl.group == "Developer — Example Logistics"     # one role, one CV item
    shelf, kiosk = item_named(bundle, "shelf-finder"), item_named(bundle, "kiosk-ui")
    assert shelf.group != kiosk.group                                     # standalone projects
    assert "faceted filter" in shelf.text                                 # continuation line joined
    assert [i.index for i in items] == list(range(len(items)))


def test_a_skills_line_restating_an_item_lends_its_category_word(bundle):
    items = reasoning.resume_items(bundle)
    shelf = item_named(bundle, "shelf-finder")
    assert "search" not in reasoning._topic_tokens(shelf.text)
    assert "search" in reasoning.item_vocabulary(shelf, items)
    # ...so a Polish question that only uses the category word (inflected) still vouches for it
    text = suggestion("Indeks odwrócony z tf-idf.", SHELF)
    assert reasoning.check_evidence(text, "Jak podszedłby Pan do searchu w katalogu?", bundle,
                                    mode="question").verdict == "supported"


def test_inflection_matching_is_strict_for_short_words():
    assert reasoning._token_match("rag", "ragi")
    assert reasoning._token_match("matching", "matchingiem")
    assert not reasoning._token_match("mode", "model")
    assert not reasoning._token_match("mode", "modelu")
    assert not reasoning._token_match("cos", "cosine")


def test_cited_item_picks_the_most_shared_words(bundle):
    items = reasoning.resume_items(bundle)
    assert reasoning.cited_item("kiosk-ui (TypeScript)", items) == item_named(bundle, "kiosk-ui")
    assert reasoning.cited_item("nic wspólnego", items) is None


# ── the live path: runner → event → dashboard / replay recorder ──────────
class _Scripted:
    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)

    def __call__(self, **kwargs: object) -> reasoning.Suggestion:
        text = self.texts.pop(0)
        on_token = kwargs.get("on_token")
        if callable(on_token):
            on_token(text)
        reply = LlmReply(text=text, backend="local", model="fake", latency_seconds=0.0)
        return reasoning.Suggestion(segment=str(kwargs.get("segment", "")), text=text, language="pl",
                                    reply=reply, fired_because="question")


def _run(monkeypatch, bundle, texts: list[str], questions: list[str], **over) -> tuple[list[dict], reasoning.SuggestionRunner]:
    for key, value in over.items():
        monkeypatch.setattr(settings, key, value)
    monkeypatch.setattr(reasoning, "suggest", _Scripted(texts))
    events: list[dict] = []
    lock = threading.Lock()

    def sink(event: dict) -> None:
        with lock:
            events.append(event)

    runner = reasoning.SuggestionRunner(on_event=sink)
    for i, question in enumerate(questions):
        runner.start(stamp=f"00:0{i}-00:0{i + 1}", segment=question, fired_because="question", bundle=bundle)
        runner.drain(timeout=5)
    return events, runner


def test_the_runner_shows_a_stretch_as_none_and_says_so(monkeypatch, bundle):
    events, runner = _run(monkeypatch, bundle, [BENT], [OFF_TOPIC_QUESTION])
    end = [e for e in events if e.get("phase") == "end"][-1]
    assert end["status"] == "complete"
    assert "EVIDENCE: none" in end["text"] and SHELF not in end["text"]
    assert end["note"].startswith("EVIDENCE shown as none")
    assert runner.recent()[-1][0] == BENT          # the #2058 guard still remembers the model's text


def test_the_runner_sends_no_text_when_nothing_changed(monkeypatch, bundle):
    events, _ = _run(monkeypatch, bundle, [BENT], [OFF_TOPIC_QUESTION], SUGGESTION_EVIDENCE_CHECK="off")
    end = [e for e in events if e.get("phase") == "end"][-1]
    assert "text" not in end and not end["note"].startswith("EVIDENCE")


def test_the_dashboard_and_the_replay_recorder_show_the_checked_text(bundle):
    state, bus = dashboard.DashboardState(), dashboard.EventBus()
    sink = dashboard.make_sink(state, bus)
    sink({"kind": "suggestion", "phase": "start", "id": 1, "stamp": "00:01-00:02", "segment": "q",
          "language": "pl", "fired_because": "question"})
    sink({"kind": "suggestion", "phase": "token", "id": 1, "text": BENT})
    shown = BENT.replace(SHELF, "none")
    sink({"kind": "suggestion", "phase": "end", "id": 1, "status": "complete", "note": "n", "text": shown})
    assert state.suggestion.text == shown

    recorder = replay_call.Recorder(t0=0.0)
    recorder({"kind": "suggestion", "phase": "start", "id": 1, "stamp": "00:01-00:02", "segment": "q"})
    recorder({"kind": "suggestion", "phase": "token", "id": 1, "text": BENT})
    recorder({"kind": "suggestion", "phase": "end", "id": 1, "status": "complete", "text": shown})
    row = recorder.suggestions[1]
    assert row["text"] == shown and row["raw_text"] == BENT
