"""Deterministic duration-clash rule (#2069 Part B) — synthetic CVs only, no model, no GPU."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import generate_context as gc  # noqa: E402
from scripts import honesty_rules as hr  # noqa: E402

REF = date(2026, 11, 29)

# The synthetic test persona — the case prompt changes alone could not get the model to draft: a cover letter's "the last two years" vs a dated history that starts LLM work in 2025.
PERSONA_CV = (
    "# CV — Candidate A (synthetic test persona)\n\n"
    "**Company X — Software Engineer, 2022-01 → present (4 years)**\n"
    "Python backend services (FastAPI, PostgreSQL). In 2025 moved to the platform team; built the\n"
    "document search service.\n\n"
    "**Company Y — Junior Developer, 2020-06 → 2021-12**\n"
    "Django, internal tools.\n\n"
    "Skills: Python, SQL, Docker, AWS (ECS), English B2 (self-assessed).\n\n"
    "# Cover letter (sent with the application)\n\n"
    "I have spent the last two years building LLM-based applications in production, including a\n"
    "retrieval-augmented assistant used by 300 employees daily, and I led its evaluation programme.\n\n"
    "# My notes from the HR screen (2026-08-28)\n\n"
    "The RAG assistant was a team effort of three; I owned the retrieval component."
)

CV_EN = (
    "# CV — Test Persona (synthetic)\n\n"
    "**Acme — Backend Engineer, 2019-03 → present**\n"
    "Python services for billing.\n"
    "In 2025 started building LLM-based retrieval features for support.\n\n"
    "# Cover letter\n"
    "I have spent the last three years building LLM applications in production."
)

CV_PL = (
    "# CV — Persona testowa (syntetyczna)\n\n"
    "**Firma Q — Analityk danych, 03/2018 – obecnie**\n"
    "Raporty SQL dla działu finansów.\n"
    "Od 2024 buduję asystenta opartego na LLM (RAG) dla zespołu.\n\n"
    "# List motywacyjny\n"
    "Od ponad pięciu lat tworzę aplikacje oparte na LLM."
)


def _verbatim(row: dict, cv: str) -> bool:
    return gc.evidence_status(row["cv_evidence"], cv) == "verbatim"


# -- the clash rule ------------------------------------------------------------------------------
def test_persona_cv_yields_exactly_the_duration_row():
    rows = hr.duration_clash_drafts(PERSONA_CV, REF)
    assert len(rows) == 1
    row = rows[0]
    assert row["claim"] == ("the last two years building LLM-based applications in production "
                            "(2 years of LLM / GenAI work)")              # the CV's own wording leads
    assert "since 2025" in row["truth"] and "not 2 years" in row["truth"] and 'say "since 2025"' in row["truth"]
    assert row["cv_evidence"] == "In 2025 moved to the platform team; built the document search service."
    assert _verbatim(row, PERSONA_CV)                     # passes the same guard as an LLM draft
    assert row["detail"]["claimed_years"] == 2.0 and row["detail"]["dated_years"] < 1.5


def test_english_clash_gives_one_row_with_a_verbatim_dated_span():
    rows = hr.duration_clash_drafts(CV_EN, REF)
    assert len(rows) == 1
    assert rows[0]["claim"].endswith("(3 years of LLM / GenAI work)")
    assert rows[0]["cv_evidence"] == "In 2025 started building LLM-based retrieval features for support."
    assert _verbatim(rows[0], CV_EN)


def test_polish_clash_gives_one_row_with_a_verbatim_dated_span():
    rows = hr.duration_clash_drafts(CV_PL, REF)
    assert len(rows) == 1
    assert rows[0]["claim"] == "ponad pięciu lat tworzę aplikacje oparte na LLM (over 5 years of LLM / GenAI work)"
    assert "since 2024" in rows[0]["truth"]
    assert rows[0]["cv_evidence"] == "Od 2024 buduję asystenta opartego na LLM (RAG) dla zespołu."
    assert _verbatim(rows[0], CV_PL)


def test_claim_within_tolerance_gives_no_row():
    cv = "**Beta — ML Engineer**\nSince March 2024 I build LLM chatbots.\n\nI have three years of LLM work."
    assert hr.duration_clash_drafts(cv, REF) == []                   # 3 vs ≈2.75 dated: inside 0.5
    longer = cv.replace("three years", "four years")
    assert len(hr.duration_clash_drafts(longer, REF)) == 1            # 4 vs ≈2.75: a clash


def test_claim_without_a_linked_dated_entry_gives_no_row():
    cv = ("**Acme — Backend Engineer, 2019-03 → present**\nPython services for billing.\n\n"
          "I have five years of Kubernetes experience.")
    assert hr.duration_clash_drafts(cv, REF) == []                   # nothing dated mentions it — never guess
    assert hr.duration_clash_drafts("I have ten years of Python.", REF) == []   # no dated history at all


def test_two_clashing_claims_give_two_rows():
    cv = ("**Gamma — Engineer**\nSince 2025 I build LLM agents.\nFrom 06/2024 I run AWS deployments.\n\n"
          "# Cover letter\nI bring four years of LLM work. I also have six years of AWS cloud work.")
    rows = hr.duration_clash_drafts(cv, REF)
    assert [r["claim"] for r in rows] == ["four years of LLM work (4 years of LLM / GenAI work)",
                                          "six years of AWS cloud work (6 years of cloud)"]
    assert all(_verbatim(r, cv) for r in rows)


def test_number_words_and_claim_forms_are_parsed():
    cv = ("over 5 years of Python. 5+ years of SQL. the last two years. ponad pięć lat. ostatnie trzy lata. "
          "dwa lata. półtora roku. 10 lat. a year. ten years. 3 years 6 months. "
          "two years ago. *not* two years. 300 employees.")
    years = [c["years"] for c in hr.find_duration_claims(cv)]
    assert years == [5, 5, 2, 5, 3, 2, 1.5, 10, 1, 10, 3.5]
    assert [c["plus"] for c in hr.find_duration_claims("5+ years of SQL.")] == [True]


def test_dated_history_formats_are_parsed():
    cv = ("**Delta — Analyst, 03/2021 – 06/2023**\nReports.\n\n"
          "**Epsilon — Lead**\nOd 2024 prowadzę zespół.\n\n"
          "### Zeta — Engineer\nJul 2024 – Present · Remote\n\n"
          "**Eta — Dev, lipiec 2022 – obecnie**\n\n"
          "# Notes (2026-08-28)\nCall on 28.08.2026.")
    entries = {e["evidence"]: (e["start"], e["end"]) for e in hr.find_dated_entries(cv, REF)}
    assert entries["**Delta — Analyst, 03/2021 – 06/2023**"] == (date(2021, 3, 1), date(2023, 6, 30))
    assert entries["Od 2024 prowadzę zespół."] == (date(2024, 7, 1), REF)          # year only → mid-year
    assert entries["Jul 2024 – Present · Remote"] == (date(2024, 7, 1), REF)
    assert entries["**Eta — Dev, lipiec 2022 – obecnie**"] == (date(2022, 7, 1), REF)
    assert len(entries) == 4                                  # full note dates are not history entries


def test_heading_above_a_date_line_belongs_to_that_entry():
    cv = "### Senior Data Scientist — Theta\nJan 2020 – Dec 2021\n- churn models\n\nI have six years of data science."
    entry = hr.find_dated_entries(cv, REF)[0]
    assert "Senior Data Scientist" in entry["text"] and "churn models" in entry["text"]


def test_empty_cv_gives_nothing():
    assert hr.duration_clash_drafts("", REF) == [] and hr.find_duration_claims("") == []


# -- wiring into the sidecar (generate_context) ----------------------------------------------------
def _bundle(tmp_path: Path, session: str = "rule_test", cv: str = PERSONA_CV, created: str = "2026-11-29") -> Path:
    session_dir = tmp_path / session
    session_dir.mkdir(parents=True)
    target = session_dir / "bundle.json"
    target.write_text(json.dumps({
        "schema_version": 2, "session_id": session, "role": "AI Engineer", "company": "", "created": created,
        "language": {"spoken": "pl", "suggestions": "match"}, "job_description": "Build LLM apps (2+ years).",
        "company_brief": "", "plan": [], "question_bank": [],
        "resume": {"text": cv, "source": "synthetic"}, "answer_bank": {"status": "placeholder"},
        "honesty_boundary": {"status": "placeholder"},
    }, ensure_ascii=False), encoding="utf-8")
    return target


def _llm(monkeypatch, rows=None, error: Exception | None = None) -> list:
    calls: list = []

    def fake(prompt, **kwargs):
        calls.append(prompt)
        if error is not None:
            raise error
        from scripts.llm_client import LlmReply
        return LlmReply(text=json.dumps({"rows": rows or []}), backend="local", model="m",
                        latency_seconds=0.0, prompt_tokens=1, completion_tokens=1)

    monkeypatch.setattr(gc, "llm_call", fake)
    return calls


LLM_ROW = {"claim": "fluent English", "truth": "English B2, self-assessed.", "cv_evidence": "English B2 (self-assessed)"}


def test_rule_drafts_join_the_sidecar_pending_and_never_touch_bundle_json(tmp_path, monkeypatch):
    target = _bundle(tmp_path)
    before = target.read_bytes()
    _llm(monkeypatch, rows=[LLM_ROW])
    sidecar = gc.draft_honesty("rule_test", PERSONA_CV, backend="local", sessions_dir=tmp_path)
    assert [(d["id"], d["source"], d["status"]) for d in sidecar["drafts"]] == [
        ("h1", "llm", "pending"), ("h2", "rule", "pending")]
    assert sidecar["rule_drafts"] == 1 and sidecar["reference_date"] == "2026-11-29"
    assert target.read_bytes() == before                                    # drafting never writes the bundle
    # Accepting the rule row is the only way it reaches bundle.json — and then with its own text.
    gc.apply_honesty_review("rule_test", [{"id": "h2", "action": "accept"}], sessions_dir=tmp_path)
    rows = json.loads(target.read_text(encoding="utf-8"))["honesty_boundary"]
    assert rows == [{"claim": sidecar["drafts"][1]["claim"], "truth": sidecar["drafts"][1]["truth"]}]
    assert "(2 years of LLM / GenAI work)" in rows[0]["claim"]


def test_source_label_round_trips_through_the_review(tmp_path, monkeypatch):
    _bundle(tmp_path)
    _llm(monkeypatch, rows=[LLM_ROW])
    gc.draft_honesty("rule_test", PERSONA_CV, backend="local", sessions_dir=tmp_path)
    gc.apply_honesty_review("rule_test", [{"id": "h1", "action": "reject"},
                                          {"id": "h2", "action": "edit", "claim": "two years of LLM work",
                                           "truth": "Since 2025 — about a year and a half."}], sessions_dir=tmp_path)
    on_disk = gc.read_honesty_drafts("rule_test", tmp_path)["drafts"]
    assert [(d["source"], d["status"]) for d in on_disk] == [("llm", "rejected"), ("rule", "edited")]
    assert on_disk[1]["rule"] == "duration_clash" and on_disk[1]["rule_detail"]["claimed_years"] == 2.0


def test_rule_drafts_survive_a_failed_or_disabled_model_call(tmp_path, monkeypatch):
    _bundle(tmp_path)
    _llm(monkeypatch, error=ValueError("bad JSON after the repair"))
    sidecar = gc.draft_honesty("rule_test", PERSONA_CV, backend="local", sessions_dir=tmp_path)
    assert [d["source"] for d in sidecar["drafts"]] == ["rule"] and sidecar["llm_error"] == "bad JSON after the repair"
    calls = _llm(monkeypatch, rows=[LLM_ROW])
    sidecar = gc.draft_honesty("rule_test", PERSONA_CV, sessions_dir=tmp_path, use_llm=False)
    assert calls == [] and [d["source"] for d in sidecar["drafts"]] == ["rule"] and "llm_error" not in sidecar


def test_a_failed_model_call_with_no_rule_draft_still_fails(tmp_path, monkeypatch):
    cv = "**Acme — Engineer, 2019 → present**\nPython."
    _bundle(tmp_path, cv=cv)
    _llm(monkeypatch, error=ValueError("bad JSON"))
    with pytest.raises(ValueError, match="bad JSON"):
        gc.draft_honesty("rule_test", cv, backend="local", sessions_dir=tmp_path)
    assert not gc.honesty_drafts_path("rule_test", tmp_path).exists()


def test_rule_draft_is_dropped_when_an_llm_draft_already_covers_the_clash(tmp_path, monkeypatch):
    _bundle(tmp_path)
    same = {"claim": "about two years of LLM applications", "truth": "Since 2025 — not two years.",
            "cv_evidence": "In 2025 moved to the platform team; built the document search service."}
    _llm(monkeypatch, rows=[same])
    sidecar = gc.draft_honesty("rule_test", PERSONA_CV, backend="local", sessions_dir=tmp_path)
    assert [d["source"] for d in sidecar["drafts"]] == ["llm"] and sidecar["rule_drafts"] == 0


def test_reference_date_comes_from_the_bundle_else_today(tmp_path):
    _bundle(tmp_path, created="2027-03-01")
    assert gc.bundle_reference_date("rule_test", tmp_path) == date(2027, 3, 1)
    assert gc.bundle_reference_date("missing", tmp_path) == date.today()
    # Read against the later date the same persona's claim is within tolerance → no row.
    assert hr.duration_clash_drafts(PERSONA_CV, date(2027, 3, 1)) == []


def test_generated_bundles_carry_their_date(tmp_path, monkeypatch):
    bundle = gc.build_bundle({}, "s", "", "", "pl", "match", "inline text")
    assert date.fromisoformat(bundle["generated_at"]) <= date.today()
