"""Tests for the D30 bundle generator (scripts/generate_context.py).

All deterministic — NO GPU, NO network. `llm_call` is monkeypatched to return fixture JSON, so
every test asserts the tool's own logic: that a generated bundle loads through the REAL
`reasoning.load_bundle`, that the candidate-side sections are left as flagged placeholders (D22),
that `question_bank[]` parses into `Question`/`Rubric` objects with the fixed rubric shape, that a
fenced or malformed model reply is stripped / repaired, and that CLI parsing works. Follows the
tmp_path + monkeypatch style of test_dashboard.py / test_reasoning.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import generate_context as gc  # noqa: E402
from scripts import reasoning  # noqa: E402
from scripts.llm_client import LlmReply  # noqa: E402
from scripts.reasoning import RUBRIC_LEVELS, Question, RubricCriterion  # noqa: E402


# --------------------------------------------------------------------------
# Fixtures: a well-formed model reply and helpers to mock llm_call
# --------------------------------------------------------------------------
GOOD_SECTIONS = {
    "job_description": {
        "responsibilities": ["Build RAG pipelines", "Own evaluation harnesses"],
        "must_haves": ["Python", "LLM app experience"],
        "nice_to_haves": ["Vector DB experience"],
    },
    "company_brief": "Acme builds developer tooling for LLM apps.",
    "plan": [
        {"id": "c1", "title": "RAG design", "key_points": ["chunking", "retrieval eval"]},
        {"id": "c2", "title": "Production", "key_points": ["latency", "cost"]},
    ],
    "question_bank": [
        {
            "competency": "RAG design",
            "question": "How would you evaluate retrieval quality?",
            "language": "en",
            "rubric": {
                "criteria": [
                    {"id": "depth", "label": "Technical depth", "weight": 2.0,
                     "levels": {"excellent": "names recall@k + a baseline",
                                "adequate": "mentions relevance", "weak": "vague"}},
                    {"id": "tradeoff", "label": "Trade-off awareness", "weight": 1.0,
                     "levels": {"excellent": "ANN vs exact", "adequate": "some", "weak": "none"}},
                ]
            },
        },
        {
            "competency": "Production",
            "question": "How do you keep p95 latency down?",
            "language": "en",
            "rubric": {
                "criteria": [
                    {"id": "concrete", "label": "Concreteness", "weight": 1.0,
                     "levels": {"excellent": "caching + streaming", "adequate": "one lever", "weak": "none"}},
                ]
            },
        },
    ],
}


def _reply(text: str) -> LlmReply:
    return LlmReply(text=text, backend="local", model="fake-model", latency_seconds=0.01,
                    prompt_tokens=10, completion_tokens=20)


def _fixed_reply(payload) -> callable:
    """A fake llm_call that always returns `payload` (a str, or an object json-dumped to str)."""
    body = payload if isinstance(payload, str) else json.dumps(payload)

    def fake(prompt, system=None, backend=None, model=None, max_tokens=None, **kwargs):
        return _reply(body)

    return fake


def _scripted_replies(*texts: str) -> callable:
    """A fake llm_call that returns `texts` in order across successive calls; the call count is
    exposed on the returned function as `.calls`."""
    seq = list(texts)

    def fake(prompt, system=None, backend=None, model=None, max_tokens=None, **kwargs):
        fake.calls += 1
        return _reply(seq[min(fake.calls - 1, len(seq) - 1)])

    fake.calls = 0
    return fake


def _args(tmp_path: Path, session: str = "acme_test", **overrides) -> argparse.Namespace:
    base = dict(
        jd="Build LLM apps. Must know Python.", session=session, company="Acme", role="ML Engineer",
        company_notes="", questions_per_competency=2, backend="local", model=None,
        spoken_language="pl", suggestion_language="match",
    )
    base.update(overrides)
    return argparse.Namespace(**base)


# --------------------------------------------------------------------------
# 1. End-to-end: a generated bundle loads and flags the candidate side
# --------------------------------------------------------------------------
def test_generated_bundle_loads_and_flags_candidate_sections(tmp_path, monkeypatch):
    monkeypatch.setattr(gc, "llm_call", _fixed_reply(GOOD_SECTIONS))
    target = gc.run(_args(tmp_path), sessions_dir=tmp_path)

    assert target.is_file()
    assert target == tmp_path / "acme_test" / "bundle.json"

    bundle = reasoning.load_bundle("acme_test", sessions_dir=tmp_path)
    # (a) candidate-side sections are flagged in .placeholders — never synthesized (D22).
    assert set(gc.CANDIDATE_SECTIONS) <= set(bundle.placeholders)
    assert bundle.resume == "" and bundle.answer_bank == [] and bundle.honesty_boundary == []
    assert any("resume" in w for w in bundle.warn_lines())
    # Interview-side sections ARE populated and NOT flagged.
    assert "Responsibilities" in bundle.job_description and "Python" in bundle.job_description
    assert bundle.company_brief == "Acme builds developer tooling for LLM apps."
    assert "job_description" not in bundle.placeholders
    assert [s.title for s in bundle.plan] == ["RAG design", "Production"]


def test_candidate_sections_are_placeholder_markers_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(gc, "llm_call", _fixed_reply(GOOD_SECTIONS))
    target = gc.run(_args(tmp_path), sessions_dir=tmp_path)
    raw = json.loads(target.read_text(encoding="utf-8"))
    for name in gc.CANDIDATE_SECTIONS:
        assert raw[name] == {"status": "placeholder"}, name
    assert raw["schema_version"] == 2


# --------------------------------------------------------------------------
# 2. question_bank parses into Question / Rubric with the fixed shape
# --------------------------------------------------------------------------
def test_question_bank_parses_into_question_and_rubric_objects(tmp_path, monkeypatch):
    monkeypatch.setattr(gc, "llm_call", _fixed_reply(GOOD_SECTIONS))
    gc.run(_args(tmp_path), sessions_dir=tmp_path)
    bundle = reasoning.load_bundle("acme_test", sessions_dir=tmp_path)

    assert len(bundle.question_bank) == 2
    q0 = bundle.question_bank[0]
    assert isinstance(q0, Question)
    assert q0.competency == "RAG design"
    assert q0.question == "How would you evaluate retrieval quality?"
    assert len(q0.rubric.criteria) == 2
    crit = q0.rubric.criteria[0]
    assert isinstance(crit, RubricCriterion)
    assert crit.label == "Technical depth" and crit.weight == 2.0
    # Fixed scoring shape: every criterion carries exactly the RUBRIC_LEVELS keys.
    assert set(crit.levels) == set(RUBRIC_LEVELS)
    # Deterministic ceiling: (2.0 + 1.0 weights) * 2.0 per 'excellent'.
    assert q0.rubric.max_score() == 6.0


def test_rubric_shape_is_repaired_when_the_model_omits_a_level(tmp_path, monkeypatch):
    """The scoring SHAPE is deterministic here, not the model's: a missing 'weak' descriptor is
    filled with "" so the grader always sees all three bands."""
    payload = json.loads(json.dumps(GOOD_SECTIONS))
    del payload["question_bank"][0]["rubric"]["criteria"][0]["levels"]["weak"]
    payload["question_bank"][0]["rubric"]["criteria"][0].pop("weight")  # also default the weight
    monkeypatch.setattr(gc, "llm_call", _fixed_reply(payload))
    gc.run(_args(tmp_path), sessions_dir=tmp_path)
    bundle = reasoning.load_bundle("acme_test", sessions_dir=tmp_path)
    crit = bundle.question_bank[0].rubric.criteria[0]
    assert set(crit.levels) == set(RUBRIC_LEVELS)
    assert crit.levels["weak"] == ""
    assert crit.weight == 1.0  # default applied deterministically


# --------------------------------------------------------------------------
# 3. Robust JSON handling — fences, repair-once, hard stop
# --------------------------------------------------------------------------
def test_strip_code_fences():
    assert gc.strip_code_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert gc.strip_code_fences('```\n{"a": 1}\n```') == '{"a": 1}'
    assert gc.strip_code_fences('{"a": 1}') == '{"a": 1}'


def test_parse_json_object_tolerates_trailing_prose():
    assert gc.parse_json_object('{"a": 1}\n\nHope that helps!') == {"a": 1}


def test_parse_json_object_raises_on_no_object():
    with pytest.raises(ValueError):
        gc.parse_json_object("sorry, I cannot help with that")


def test_fenced_reply_parses_without_a_repair_call(tmp_path, monkeypatch):
    fake = _scripted_replies("```json\n" + json.dumps(GOOD_SECTIONS) + "\n```")
    monkeypatch.setattr(gc, "llm_call", fake)
    gc.run(_args(tmp_path), sessions_dir=tmp_path)
    assert fake.calls == 1  # fence stripping, not a repair round-trip
    bundle = reasoning.load_bundle("acme_test", sessions_dir=tmp_path)
    assert len(bundle.question_bank) == 2


def test_malformed_reply_triggers_one_repair_then_succeeds(tmp_path, monkeypatch):
    fake = _scripted_replies("this is not json at all", json.dumps(GOOD_SECTIONS))
    monkeypatch.setattr(gc, "llm_call", fake)
    gc.run(_args(tmp_path), sessions_dir=tmp_path)
    assert fake.calls == 2  # one generation + one repair
    bundle = reasoning.load_bundle("acme_test", sessions_dir=tmp_path)
    assert bundle.company_brief.startswith("Acme")


def test_two_malformed_replies_fail_with_a_clear_error(tmp_path, monkeypatch):
    fake = _scripted_replies("nope", "still nope")
    monkeypatch.setattr(gc, "llm_call", fake)
    with pytest.raises(ValueError, match="after one repair"):
        gc.run(_args(tmp_path), sessions_dir=tmp_path)
    assert fake.calls == 2  # generation + exactly one repair, then stop


# --------------------------------------------------------------------------
# 4. JD resolution + CLI arg parsing
# --------------------------------------------------------------------------
def test_jd_is_read_from_a_file_when_the_path_exists(tmp_path, monkeypatch):
    jd_file = tmp_path / "jd.md"
    jd_file.write_text("Senior role. Must know Rust.", encoding="utf-8")
    monkeypatch.setattr(gc, "llm_call", _fixed_reply(GOOD_SECTIONS))
    target = gc.run(_args(tmp_path, jd=str(jd_file)), sessions_dir=tmp_path)
    raw = json.loads(target.read_text(encoding="utf-8"))
    assert raw["jd_source"] == str(jd_file)


def test_cli_arg_parsing():
    parser = gc.build_parser()
    args = parser.parse_args([
        "--jd", "some jd text", "--session", "acme_20260917",
        "--company", "Acme", "--role", "ML Engineer",
        "--questions-per-competency", "4", "--backend", "local",
    ])
    assert args.jd == "some jd text"
    assert args.session == "acme_20260917"
    assert args.company == "Acme"
    assert args.role == "ML Engineer"
    assert args.questions_per_competency == 4
    assert args.backend == "local"


@pytest.mark.parametrize("value", ["feminine", "masculine"])
def test_candidate_gender_flag_writes_the_field(tmp_path, monkeypatch, value):
    """#2039: --candidate-gender is a fact the user states (D22 holds) — written verbatim as
    candidate.grammatical_gender and read back by the real loader."""
    args = gc.build_parser().parse_args(["--jd", "x", "--session", "acme_test", "--candidate-gender", value])
    assert args.candidate_gender == value
    monkeypatch.setattr(gc, "llm_call", _fixed_reply(GOOD_SECTIONS))
    target = gc.run(_args(tmp_path, candidate_gender=value), sessions_dir=tmp_path)
    assert json.loads(target.read_text(encoding="utf-8"))["candidate"] == {"grammatical_gender": value}
    assert reasoning.load_bundle("acme_test", sessions_dir=tmp_path).candidate_gender == value


def test_candidate_gender_omitted_leaves_no_candidate_key(tmp_path, monkeypatch):
    assert gc.build_parser().parse_args(["--jd", "x", "--session", "s"]).candidate_gender == ""
    monkeypatch.setattr(gc, "llm_call", _fixed_reply(GOOD_SECTIONS))
    target = gc.run(_args(tmp_path), sessions_dir=tmp_path)            # no candidate_gender attr at all
    assert "candidate" not in json.loads(target.read_text(encoding="utf-8"))
    assert reasoning.load_bundle("acme_test", sessions_dir=tmp_path).candidate_gender is None


def test_candidate_gender_flag_rejects_other_values():
    with pytest.raises(SystemExit):
        gc.build_parser().parse_args(["--jd", "x", "--session", "s", "--candidate-gender", "neuter"])


def test_cli_requires_jd_and_session():
    parser = gc.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--company", "Acme"])


# --------------------------------------------------------------------------
# 5. Role derivation from the JD (#659) — --role always wins when passed
# --------------------------------------------------------------------------
def test_derived_role_used_when_role_flag_is_omitted(tmp_path, monkeypatch):
    payload = json.loads(json.dumps(GOOD_SECTIONS))
    payload["role"] = "Senior ML Engineer"
    monkeypatch.setattr(gc, "llm_call", _fixed_reply(payload))
    gc.run(_args(tmp_path, role=""), sessions_dir=tmp_path)
    bundle = reasoning.load_bundle("acme_test", sessions_dir=tmp_path)
    assert bundle.role == "Senior ML Engineer"


def test_explicit_role_flag_overrides_the_derived_role(tmp_path, monkeypatch):
    payload = json.loads(json.dumps(GOOD_SECTIONS))
    payload["role"] = "Senior ML Engineer"
    monkeypatch.setattr(gc, "llm_call", _fixed_reply(payload))
    gc.run(_args(tmp_path, role="Staff Backend Engineer"), sessions_dir=tmp_path)
    bundle = reasoning.load_bundle("acme_test", sessions_dir=tmp_path)
    assert bundle.role == "Staff Backend Engineer"


@pytest.mark.parametrize("missing_role", [None, "", "   ", 42, ["not", "a", "string"]])
def test_missing_or_malformed_derived_role_falls_back_to_empty_without_crashing(
    tmp_path, monkeypatch, missing_role,
):
    payload = json.loads(json.dumps(GOOD_SECTIONS))
    if missing_role is not None:
        payload["role"] = missing_role
    # else: leave "role" absent entirely — the model reply predates #659's schema extension.
    monkeypatch.setattr(gc, "llm_call", _fixed_reply(payload))
    gc.run(_args(tmp_path, role=""), sessions_dir=tmp_path)
    bundle = reasoning.load_bundle("acme_test", sessions_dir=tmp_path)
    assert bundle.role == ""


def test_cv_is_copied_verbatim_as_the_resume(tmp_path, monkeypatch):
    """D30 amendment / D37: a supplied CV becomes the bundle's real resume (never generated);
    answer_bank + honesty_boundary stay placeholders."""
    import argparse
    from scripts import generate_context as gen
    from scripts.reasoning import load_bundle
    monkeypatch.setattr(gen, "generate_sections", lambda *a, **k: {"role": "LLM Engineer", "plan": [], "question_bank": []})
    cv = tmp_path / "cv.md"
    cv.write_text("# Jan Kowalski\n\n- 5 years Python\n- built a RAG assistant\n", encoding="utf-8")
    args = argparse.Namespace(jd="x" * 200, session="withcv", company="", role="", company_notes="", cv=str(cv),
                              questions_per_competency=2, backend="local", model=None,
                              spoken_language="pl", suggestion_language="match")
    gen.run(args, sessions_dir=tmp_path)
    bundle = load_bundle("withcv", sessions_dir=tmp_path)
    assert bundle.resume.startswith("# Jan Kowalski") and "built a RAG assistant" in bundle.resume
    assert set(bundle.placeholders) == {"answer_bank", "honesty_boundary"}


def test_no_cv_keeps_the_resume_placeholder(tmp_path, monkeypatch):
    import argparse
    from scripts import generate_context as gen
    from scripts.reasoning import load_bundle
    monkeypatch.setattr(gen, "generate_sections", lambda *a, **k: {"plan": [], "question_bank": []})
    args = argparse.Namespace(jd="x" * 200, session="nocv", company="", role="", company_notes="",
                              questions_per_competency=2, backend="local", model=None,
                              spoken_language="pl", suggestion_language="match")     # no `cv` attr at all
    gen.run(args, sessions_dir=tmp_path)
    assert "resume" in load_bundle("nocv", sessions_dir=tmp_path).placeholders


def test_plan_keeps_cleaned_done_signals():
    """F2 (#1272): generated plan steps carry done_signals so the live plan rail can track them."""
    from scripts.generate_context import _normalize_plan
    plan = _normalize_plan([
        {"title": "Opening", "done_signals": ["Opowiedz o sobie", "tell me about yourself.", "opowiedz o sobie", "", "x" * 60]},
        {"title": "RAG", "key_points": ["hybrid retrieval"]},               # no signals → [] (old shape)
        "junk",
    ])
    assert [s["title"] for s in plan] == ["Opening", "RAG"]
    assert plan[0]["done_signals"] == ["opowiedz o sobie", "tell me about yourself"]
    assert plan[1]["done_signals"] == []


def test_prompt_asks_for_an_interview_arc_with_signals():
    from scripts.generate_context import SYSTEM_PROMPT, USER_PROMPT
    assert "done_signals" in SYSTEM_PROMPT and "probe=true" in SYSTEM_PROMPT and "EXACTLY 5 steps" in SYSTEM_PROMPT
    assert "{spoken}" in USER_PROMPT


def test_signals_shared_by_several_steps_are_dropped():
    from scripts.generate_context import _normalize_plan
    plan = _normalize_plan([{"title": "A", "done_signals": ["projekt", "rozwiązanie"]},
                            {"title": "B", "done_signals": ["rag", "rozwiązanie"]}])
    assert [s["done_signals"] for s in plan] == [["projekt"], ["rag"]]


# --------------------------------------------------------------------------
# 6. Honesty-boundary drafts (D22 amendment 2026-11-28, #1271) — synthetic CV, no model
# --------------------------------------------------------------------------
SYN_CV = (
    "# CV — Test Persona (synthetic)\n\n"
    "**Firma Z — Data Analyst, 2023-03 → present**\n"
    "SQL dashboards and Python\nscripts for the finance team.\n\n"
    "Skills: Python, SQL, English C1, hobby projects with LangChain."
)
SYN_ROWS = [
    {"claim": "three years of production Python", "truth": "Python scripts for a finance team since 2023.",
     "cv_evidence": "sql dashboards and PYTHON scripts"},          # case + a line break → still verbatim
    {"claim": "shipping an LLM feature to users", "truth": "Only hobby projects with LangChain.",
     "cv_evidence": "hobby projects with LangChain"},
    {"claim": "deploying models on Kubernetes", "truth": "Not in my CV — say so.",
     "cv_evidence": "none in CV"},
    {"claim": "leading an ML team", "truth": "I led a team of five ML engineers.",
     "cv_evidence": "Led a team of five ML engineers at Firma Z"},  # FABRICATED span → dropped
]


def _cv_bundle(tmp_path: Path, monkeypatch, session: str = "hb_test") -> Path:
    """A generated bundle WITH the synthetic CV (resume real, honesty_boundary a placeholder)."""
    monkeypatch.setattr(gc, "llm_call", _fixed_reply(GOOD_SECTIONS))
    return gc.run(_args(tmp_path, session=session, cv=SYN_CV), sessions_dir=tmp_path)


def _draft(tmp_path: Path, monkeypatch, session: str = "hb_test", rows=None) -> dict:
    monkeypatch.setattr(gc, "llm_call", _fixed_reply({"rows": SYN_ROWS if rows is None else rows}))
    return gc.draft_honesty(session, SYN_CV, backend="local", sessions_dir=tmp_path)


def test_guard_keeps_real_spans_and_none_and_drops_a_fabricated_span():
    kept, dropped = gc.guard_drafts(SYN_ROWS, SYN_CV, max_rows=8)
    assert [d["claim"] for d in kept] == [r["claim"] for r in SYN_ROWS[:3]]
    assert kept[2]["cv_evidence"] == gc.HONESTY_NONE
    assert all(d["status"] == "pending" for d in kept) and [d["id"] for d in kept] == ["h1", "h2", "h3"]
    assert dropped["evidence_not_in_cv"] == 1 and sum(dropped.values()) == 1


def test_guard_drops_malformed_duplicates_trivial_spans_and_caps_the_count():
    rows = [
        {"claim": "a", "truth": "b", "cv_evidence": "Python"},
        {"claim": "A", "truth": "dup claim", "cv_evidence": "SQL"},              # duplicate claim (case-folded)
        {"claim": "no truth", "cv_evidence": "SQL"},                              # malformed
        {"claim": "x", "truth": "y", "cv_evidence": 42},                          # malformed (non-string)
        {"claim": "tiny", "truth": "t", "cv_evidence": "y"},                      # 1 char proves nothing
        "junk",                                                                   # malformed
        {"claim": "c", "truth": "d", "cv_evidence": "“English C1”"},              # quotes stripped → verbatim
        {"claim": "e", "truth": "f", "cv_evidence": "None in CV."},
    ]
    kept, dropped = gc.guard_drafts(rows, SYN_CV, max_rows=2)
    assert [d["claim"] for d in kept] == ["a", "c"]
    assert kept[1]["cv_evidence"] == "English C1"
    assert dropped == {"malformed": 3, "evidence_not_in_cv": 1, "duplicate": 1, "over_cap": 1}


def test_guard_ignores_markdown_emphasis_on_both_sides_but_still_drops_fabrication():
    # #2069 Part B (W2 smoke): a genuine span quoted without the CV's `**` was dropped as fabricated.
    rows = [
        {"claim": "a", "truth": "t",                                                       # spans the CV's `**`
         "cv_evidence": "Firma Z — Data Analyst, 2023-03 → present SQL dashboards"},
        {"claim": "b", "truth": "t", "cv_evidence": "*SQL dashboards* and Python"},       # emphasis only in the quote
        {"claim": "c", "truth": "t", "cv_evidence": "“**English C1**”"},                  # quotes + emphasis
        {"claim": "d", "truth": "t", "cv_evidence": "**Firma Z — Lead Data Scientist**"},  # FABRICATED → dropped
        {"claim": "e", "truth": "t", "cv_evidence": "none in CV"},
        {"claim": "f", "truth": "t", "cv_evidence": "**"},                                 # empty once stripped
    ]
    kept, dropped = gc.guard_drafts(rows, SYN_CV, max_rows=8)
    assert [d["claim"] for d in kept] == ["a", "b", "c", "e"]
    assert kept[0]["cv_evidence"] == rows[0]["cv_evidence"]                         # the model's span, as given
    assert kept[3]["cv_evidence"] == gc.HONESTY_NONE
    assert dropped["evidence_not_in_cv"] == 2 and sum(dropped.values()) == 2
    assert gc.evidence_status("my_project repo", "Built my_project repo alone") == "verbatim"  # `_` both sides
    assert gc.evidence_status("Led a team of five", SYN_CV) == "fabricated"


def test_drafts_go_to_the_sidecar_and_never_touch_bundle_json(tmp_path, monkeypatch):
    target = _cv_bundle(tmp_path, monkeypatch)
    before = target.read_bytes()
    sidecar = _draft(tmp_path, monkeypatch)
    assert target.read_bytes() == before                                   # bundle.json byte-identical
    on_disk = json.loads(gc.honesty_drafts_path("hb_test", tmp_path).read_text(encoding="utf-8"))
    assert on_disk == sidecar and len(on_disk["drafts"]) == 3 and on_disk["dropped"]["evidence_not_in_cv"] == 1
    bundle = reasoning.load_bundle("hb_test", sessions_dir=tmp_path)
    assert bundle.honesty_boundary == [] and "honesty_boundary" in bundle.placeholders
    # Unconfirmed drafts never reach the suggestion prompt: the generic rule stands in.
    system, _ = reasoning.build_messages(bundle, "Czy wdrażałeś modele na Kubernetes?")
    assert reasoning.EMPTY_HONESTY_RULE in system
    assert not any(r["claim"] in system for r in SYN_ROWS)


def test_load_bundle_ignores_the_sidecar_even_a_corrupt_one(tmp_path, monkeypatch):
    _cv_bundle(tmp_path, monkeypatch)
    gc.honesty_drafts_path("hb_test", tmp_path).write_text("{not json", encoding="utf-8")
    bundle = reasoning.load_bundle("hb_test", sessions_dir=tmp_path)
    assert bundle.honesty_boundary == [] and bundle.resume.startswith("# CV — Test Persona")


def test_no_cv_means_no_drafts(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(gc, "llm_call", lambda *a, **k: calls.append(1))
    with pytest.raises(ValueError, match="need your CV"):
        gc.draft_honesty_rows("a JD", "   ", backend="local", model=None)
    assert calls == []
    # --draft-honesty on a bundle generated without a CV, and no --cv: refused, no sidecar written.
    monkeypatch.setattr(gc, "llm_call", _fixed_reply(GOOD_SECTIONS))
    gc.run(_args(tmp_path, session="nocv_hb"), sessions_dir=tmp_path)
    monkeypatch.setattr(gc, "llm_call", lambda *a, **k: calls.append(1))
    args = argparse.Namespace(session="nocv_hb", cv="", backend="local", model=None)
    with pytest.raises(ValueError, match="needs your CV"):
        gc.run_draft_only(args, sessions_dir=tmp_path)
    assert calls == [] and not gc.honesty_drafts_path("nocv_hb", tmp_path).exists()


def test_draft_only_falls_back_to_the_bundles_verbatim_cv(tmp_path, monkeypatch):
    _cv_bundle(tmp_path, monkeypatch)
    monkeypatch.setattr(gc, "llm_call", _fixed_reply({"rows": SYN_ROWS}))
    sidecar = gc.run_draft_only(argparse.Namespace(session="hb_test", cv="", backend="local", model=None),
                                sessions_dir=tmp_path)
    assert len(sidecar["drafts"]) == 3


def test_accept_writes_only_confirmed_rows_edited_text_wins_rejected_absent(tmp_path, monkeypatch):
    target = _cv_bundle(tmp_path, monkeypatch)
    _draft(tmp_path, monkeypatch, rows=SYN_ROWS[:3] + [
        {"claim": "fluent German", "truth": "No German in my CV.", "cv_evidence": "none in CV"}])
    res = gc.apply_honesty_review("hb_test", [
        {"id": "h1", "action": "accept"},
        {"id": "h2", "action": "edit", "claim": "LLM features in production", "truth": "Hobby LangChain only."},
        {"id": "h3", "action": "reject"},
    ], sessions_dir=tmp_path)                                               # h4 left undecided
    raw = json.loads(target.read_text(encoding="utf-8"))
    assert raw["honesty_boundary"] == [
        {"claim": SYN_ROWS[0]["claim"], "truth": SYN_ROWS[0]["truth"]},
        {"claim": "LLM features in production", "truth": "Hobby LangChain only."},
    ]
    assert res["written"] == 2 and res["counts"] == {"pending": 1, "accepted": 1, "edited": 1, "rejected": 1}
    statuses = {d["id"]: d["status"] for d in gc.read_honesty_drafts("hb_test", tmp_path)["drafts"]}
    assert statuses == {"h1": "accepted", "h2": "edited", "h3": "rejected", "h4": "pending"}
    bundle = reasoning.load_bundle("hb_test", sessions_dir=tmp_path)
    assert "honesty_boundary" not in bundle.placeholders and len(bundle.honesty_boundary) == 2
    system, _ = reasoning.build_messages(bundle, "Czy znasz niemiecki?")
    assert "Hobby LangChain only." in system and SYN_ROWS[1]["truth"] not in system   # edited text wins
    assert "fluent German" not in system and SYN_ROWS[2]["claim"] not in system        # pending / rejected absent
    assert reasoning.EMPTY_HONESTY_RULE not in system


def test_rewriting_after_a_changed_decision_is_idempotent_and_keeps_hand_written_rows(tmp_path, monkeypatch):
    target = _cv_bundle(tmp_path, monkeypatch)
    raw = json.loads(target.read_text(encoding="utf-8"))
    raw["honesty_boundary"] = [{"claim": "hand-written claim", "truth": "hand-written truth"}]
    target.write_text(json.dumps(raw), encoding="utf-8")
    _draft(tmp_path, monkeypatch)
    gc.apply_honesty_review("hb_test", [{"id": "h1", "action": "accept"}, {"id": "h2", "action": "accept"}],
                            sessions_dir=tmp_path)
    gc.apply_honesty_review("hb_test", [{"id": "h1", "action": "reject"}, {"id": "h2", "action": "accept"}],
                            sessions_dir=tmp_path)
    claims = [r["claim"] for r in json.loads(target.read_text(encoding="utf-8"))["honesty_boundary"]]
    assert claims == ["hand-written claim", SYN_ROWS[1]["claim"]]


def test_rejecting_everything_keeps_the_placeholder_marker(tmp_path, monkeypatch):
    target = _cv_bundle(tmp_path, monkeypatch)
    _draft(tmp_path, monkeypatch)
    gc.apply_honesty_review("hb_test", [{"id": "h1", "action": "reject"}], sessions_dir=tmp_path)
    assert json.loads(target.read_text(encoding="utf-8"))["honesty_boundary"] == gc.PLACEHOLDER


@pytest.mark.parametrize("decisions", [
    "accept all", [], [{"id": "h9", "action": "accept"}], [{"id": "h1", "action": "keep"}],
    [{"id": "h1", "action": "accept"}, {"id": "h1", "action": "reject"}],
    [{"id": "h1", "action": "edit", "claim": "x", "truth": "  "}],
    [{"id": "h1", "action": "edit", "claim": "x" * 501, "truth": "y"}],
    [{"id": "h1", "action": "accept", "truth": "a quietly changed truth"}],
    ["h1"],
])
def test_malformed_review_input_is_refused_whole(tmp_path, monkeypatch, decisions):
    target = _cv_bundle(tmp_path, monkeypatch)
    _draft(tmp_path, monkeypatch)
    before, side_before = target.read_bytes(), gc.honesty_drafts_path("hb_test", tmp_path).read_bytes()
    with pytest.raises(ValueError):
        gc.apply_honesty_review("hb_test", decisions, sessions_dir=tmp_path)
    assert target.read_bytes() == before
    assert gc.honesty_drafts_path("hb_test", tmp_path).read_bytes() == side_before


def test_review_without_a_sidecar_is_not_found(tmp_path, monkeypatch):
    _cv_bundle(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError):
        gc.apply_honesty_review("hb_test", [{"id": "h1", "action": "accept"}], sessions_dir=tmp_path)


def test_cli_review_path_is_one_decision_per_row_with_no_accept_all(tmp_path, monkeypatch):
    target = _cv_bundle(tmp_path, monkeypatch)
    _draft(tmp_path, monkeypatch)
    answers = iter(["x", "a", "e", "edited claim", "", "s"])        # bad key re-asks; edit keeps blank truth
    res = gc.review_honesty_interactive("hb_test", tmp_path, ask=lambda _p: next(answers), say=lambda *_: None)
    rows = json.loads(target.read_text(encoding="utf-8"))["honesty_boundary"]
    assert rows == [{"claim": SYN_ROWS[0]["claim"], "truth": SYN_ROWS[0]["truth"]},
                    {"claim": "edited claim", "truth": SYN_ROWS[1]["truth"]}]
    assert res["counts"]["pending"] == 1                                 # skipped row not written


def test_combined_run_drafts_after_generating_and_regenerating_drops_a_stale_sidecar(tmp_path, monkeypatch):
    replies = _scripted_replies(json.dumps(GOOD_SECTIONS), json.dumps({"rows": SYN_ROWS}))
    monkeypatch.setattr(gc, "llm_call", replies)
    gc.run(_args(tmp_path, session="both", cv=SYN_CV, draft_honesty=True), sessions_dir=tmp_path)
    assert replies.calls == 2 and len(gc.read_honesty_drafts("both", tmp_path)["drafts"]) == 3
    assert reasoning.load_bundle("both", sessions_dir=tmp_path).honesty_boundary == []
    monkeypatch.setattr(gc, "llm_call", _fixed_reply(GOOD_SECTIONS))
    gc.run(_args(tmp_path, session="both", cv=SYN_CV), sessions_dir=tmp_path)    # regenerated, no drafting
    assert not gc.honesty_drafts_path("both", tmp_path).exists()


def test_honesty_prompt_contract():
    seen = {}

    def fake(prompt, system=None, **kwargs):
        seen.update(prompt=prompt, system=system, max_tokens=kwargs.get("max_tokens"))
        return _reply(json.dumps({"rows": []}))

    import scripts.generate_context as mod
    orig = mod.llm_call
    mod.llm_call = fake
    try:
        gc.draft_honesty_rows("THE JD TEXT", SYN_CV, backend="local", model=None, spoken_language="pl", max_rows=5)
    finally:
        mod.llm_call = orig
    assert "At most 5 rows" in seen["system"] and "{max_rows}" not in seen["system"]
    assert '"none in CV"' in seen["system"] and "in English" in seen["system"] and "DATA" in seen["system"]
    assert "=== JOB DESCRIPTION (data) ===\nTHE JD TEXT" in seen["prompt"] and "Firma Z" in seen["prompt"]
    assert "Polish" in seen["prompt"] and seen["max_tokens"] == gc.settings.HONESTY_DRAFT_MAX_TOKENS


def test_cli_draft_honesty_parses_without_jd_and_generation_still_needs_it(monkeypatch):
    args = gc.build_parser().parse_args(["--session", "acme", "--draft-honesty", "--cv", "cv.pdf"])
    assert args.draft_honesty and args.jd == "" and not args.review_honesty
    monkeypatch.setattr(sys, "argv", ["generate_context.py", "--session", "acme"])
    with pytest.raises(SystemExit):
        gc.main()
    monkeypatch.setattr(sys, "argv", ["generate_context.py", "--session", "acme", "--jd", "x", "--draft-honesty"])
    with pytest.raises(SystemExit):                                       # generating + drafting needs --cv
        gc.main()
