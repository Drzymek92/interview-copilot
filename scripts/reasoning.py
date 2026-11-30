"""The reasoning layer (D13 + D14): transcript segment in, answer scaffold out.

Subtask #321. Three pieces, each independently testable:

1. **Context bundle (D13)** — `load_bundle()` reads
   `scripts/inputs/sessions/<session_id>/bundle.json` plus the markdown files it names
   (JD, company brief, resume, STAR/answer bank, step-wise interview plan) into a
   `ContextBundle`. "Never start cold": this is what primes the system prompt.

2. **Trigger policy (G6)** — `looks_like_question()` is a *deterministic* pl/en detector
   (CLAUDE.md Determinism First). It costs no tokens and cannot hallucinate; an LLM
   classifier per segment is the expensive option and is not the default. Fixtures +
   measured precision/recall live in `tests/fixtures/question_fixtures.json`.

3. **The suggestion (D14)** — `suggest()` builds a cross-lingual prompt and calls
   `llm_client.llm_call`. **The language asymmetry is stated in the prompt, not assumed:**
   the transcript arrives in Polish (`STT_LANGUAGE=pl`) while the scaffold is written in
   `SUGGESTION_LANGUAGE` (default `en`, switchable at session start). Without saying so
   explicitly the model answers in the input language — measured, not feared.

4. **The salience gate (D23)** — `scripts/salience.py` sits between the trigger and the
   suggestion: D20 answers "is this a question", the gate answers "is it worth a call".
   On the real HR screen that is 24 fired questions down to 10. It is deliberately a
   separate module, and deliberately *after* D20, so the free rule still does the first cut.

**The consumption seam (D19)** — this module *tails the transcript file* that
`live_transcribe.py` already fsyncs line-by-line; it does not import that script's loop and
requires no edit to it. `follow_transcript()` is the one seam #322's dashboard consumes too.

Run it:
    python scripts/reasoning.py --session example_ai_engineer --text "<a Polish question>"
    python scripts/reasoning.py --session example_ai_engineer --watch        # follow the newest run
    python scripts/reasoning.py --session example_ai_engineer --replay FILE  # a finished transcript
    python scripts/reasoning.py --selftest-heuristic                 # no model, no GPU
    python scripts/reasoning.py --selftest-salience                  # score the D23 gate
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import settings  # noqa: E402
from scripts.llm_client import (  # noqa: E402
    BackendUnavailable, LlmReply, StreamCancelled, announce_backend, llm_call, model_for, resolve_backend,
)
from scripts.logger import get_logger  # noqa: E402
from scripts.salience import SalienceGate, split_sentences  # noqa: E402

logger = get_logger("reasoning")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "scripts" / "outputs"
SESSIONS_DIR = PROJECT_ROOT / "scripts" / "inputs" / settings.SESSIONS_DIRNAME
# v2 adds the optional `honesty_boundary` block (see HonestyClaim). v1 bundles still load —
# they simply carry no boundary, and the prompt then says so rather than staying silent.
BUNDLE_SCHEMA_VERSION = 2
SUPPORTED_SCHEMA_VERSIONS = (1, 2)

LANGUAGE_NAMES = {"en": "English", "pl": "Polish"}


# --------------------------------------------------------------------------
# 1. Context bundle (D13)
# --------------------------------------------------------------------------
@dataclass
class PlanStep:
    """One step of the tracked interview plan (D13). P3 will extend this — #321 only
    consumes `title` + `key_points` as orientation for the model; `done_signals` is
    carried through so the #322 tracker does not need a schema change to start using it."""

    id: str
    title: str
    key_points: list[str] = field(default_factory=list)
    done_signals: list[str] = field(default_factory=list)


@dataclass
class StarEntry:
    """One prepared answer. Situation/Task/Action/Result kept as separate fields so a
    future retriever can match on `tags` without re-parsing prose."""

    id: str
    title: str
    tags: list[str] = field(default_factory=list)
    situation: str = ""
    task: str = ""
    action: str = ""
    result: str = ""

    def as_prompt_block(self) -> str:
        parts = [f"- [{self.id}] {self.title}"]
        for label, value in (("S", self.situation), ("T", self.task), ("A", self.action), ("R", self.result)):
            if value:
                parts.append(f"    {label}: {value}")
        return "\n".join(parts)


@dataclass
class HonestyClaim:
    """One claim that must not round itself up under pressure, and what is actually true.

    This is the highest-consequence block in the bundle. A live copilot that suggests
    "tell them you've used Qdrant" when the candidate has not is worse than no copilot:
    the gap is recoverable, a claim that collapses under a follow-up question is not.
    It goes into the system prompt as a hard constraint, not as background."""

    claim: str
    truth: str

    def as_prompt_block(self) -> str:
        return f"- NEVER claim: {self.claim}\n    TRUE: {self.truth}"


@dataclass
class Tactic:
    """One user-authored strategic instruction — not a fact about the candidate, an
    instruction about HOW to use one (#324 fix 5, review 2026-09-14).

    Review finding: a coaching note living as prose inside `company_brief`/`job_description`
    ("Do not point this out as a gap. Turn it into the best question: ...") was not reflected
    in the live suggestion at the exact turn it anticipated (id17) — the model may or may not
    weight prose instructions buried in background material. Giving tactics their own tagged
    system-prompt block (`_tactics_block`) makes them a first-class instruction instead."""

    topic: str
    note: str

    def as_prompt_block(self) -> str:
        return f"- [{self.topic}] {self.note}"


# --- Question + rubric bank (D30) — the offline practice track's interview-side content ---
# A generated, deterministic-shaped block: `generate_context.py` authors it from the JD and
# `training.py` grades spoken answers against it. Only the *judgement* is an LLM call; the rubric
# structure is fixed (CLAUDE.md Determinism First). Optional like honesty_boundary — a bundle
# without it loads with an empty bank and the live copilot ignores it entirely.
RUBRIC_LEVELS = ("excellent", "adequate", "weak")
RUBRIC_LEVEL_SCORE = {"excellent": 2.0, "adequate": 1.0, "weak": 0.0, "missing": 0.0}


@dataclass
class RubricCriterion:
    """One scored dimension of an answer. `levels` describes what earns each band so the grader
    (and a human reading the report) sees the same yardstick."""

    id: str
    label: str
    weight: float = 1.0
    levels: dict[str, str] = field(default_factory=dict)  # RUBRIC_LEVELS -> descriptor


@dataclass
class Rubric:
    criteria: list[RubricCriterion] = field(default_factory=list)

    def max_score(self) -> float:
        """Deterministic ceiling: each criterion tops out at 'excellent' (2.0) x its weight."""
        return sum(RUBRIC_LEVEL_SCORE["excellent"] * c.weight for c in self.criteria)


@dataclass
class Question:
    """One mock-interview question with its scoring rubric."""

    id: str
    competency: str
    question: str
    language: str = "en"
    rubric: Rubric = field(default_factory=Rubric)


def _parse_question(index: int, raw: dict) -> Question:
    rubric_raw = raw.get("rubric") or {}
    criteria = [
        RubricCriterion(
            id=str(c.get("id", f"c{j}")),
            label=str(c.get("label", "")),
            weight=float(c.get("weight", 1.0)),
            levels={str(k): str(v) for k, v in (c.get("levels") or {}).items()},
        )
        for j, c in enumerate(rubric_raw.get("criteria", []))
    ]
    return Question(
        id=str(raw.get("id", f"q{index}")),
        competency=str(raw.get("competency", "")),
        question=str(raw.get("question", "")),
        language=str(raw.get("language", "en")),
        rubric=Rubric(criteria=criteria),
    )


@dataclass
class ContextBundle:
    """Everything the reasoning layer knows before a word is spoken."""

    session_id: str
    role: str
    company: str
    spoken_language: str
    suggestion_language: str
    job_description: str
    company_brief: str
    resume: str
    answer_bank: list[StarEntry]
    plan: list[PlanStep]
    honesty_boundary: list[HonestyClaim]
    placeholders: list[str]
    source_dir: Path
    # D30 — offline practice track. Empty for a live-interview bundle; the live copilot never
    # reads it. Populated by generate_context.py and consumed by training.py.
    question_bank: list[Question] = field(default_factory=list)
    # #324 fix 5 — OPTIONAL. A bundle without this key loads with an empty list, exactly like
    # question_bank/honesty_boundary before it: schema stays v2, old bundles load unchanged.
    tactics: list[Tactic] = field(default_factory=list)
    # #2039 (D30 amendment 2026-11-23) — OPTIONAL `candidate.grammatical_gender`: "feminine" /
    # "masculine", or None (unset). A fact the user states, never generated (D22). When set, the
    # suggestion prompt pins the first-person gender (Polish past tense -łam/-łem) so the model stops
    # guessing per suggestion; unset leaves the prompt byte-identical to the pre-#2039 one.
    candidate_gender: str | None = None

    def warn_lines(self) -> list[str]:
        """Named-as-placeholder sections. Printed at load so a fixture is never mistaken
        for the real thing — the failure mode this project has already shipped twice."""
        return [
            f"PLACEHOLDER: `{name}` is not real content yet — replace it before the interview."
            for name in self.placeholders
        ]


def _read_part(session_dir: Path, spec: object, label: str, placeholders: list[str]) -> str:
    """A bundle section is either inline text or a `{"file": ..., "status": ...}` pointer.
    `status: placeholder` is recorded rather than silently accepted."""
    if spec is None:
        placeholders.append(label)
        return ""
    if isinstance(spec, str):
        return spec.strip()
    if not isinstance(spec, dict):
        raise ValueError(f"bundle section {label!r} must be a string or an object, got {type(spec).__name__}")
    if spec.get("status") == "placeholder":
        placeholders.append(label)
    text = str(spec.get("text", "")).strip()
    filename = spec.get("file")
    if filename:
        path = session_dir / str(filename)
        if not path.is_file():
            raise FileNotFoundError(f"bundle section {label!r} points at a missing file: {path}")
        text = path.read_text(encoding="utf-8").strip()
    return text


def _list_section(raw_value: object, label: str, placeholders: list[str]) -> list:
    """A list-shaped bundle section (answer_bank, honesty_boundary) is normally a JSON list of
    real content. `generate_context.py` (D30) instead writes a `{"status": "placeholder"}` marker
    for a candidate-side section it must not synthesize (D22). Recognise that marker the way
    `_read_part` does for text sections — record the placeholder and yield an empty list — while
    a plain list (every bundle authored before this tool) passes straight through unchanged."""
    if isinstance(raw_value, dict):
        if raw_value.get("status") == "placeholder":
            placeholders.append(label)
        return []
    return list(raw_value or [])


CANDIDATE_GENDERS = ("feminine", "masculine")


def _parse_candidate_gender(raw_value: object) -> str | None:
    """`candidate: {"grammatical_gender": "feminine" | "masculine"}` -> the value, else None.

    Absent key, a missing/blank `grammatical_gender` or `null` -> None silently (old bundles load
    unchanged). A malformed `candidate` block or an unknown value -> None with a WARNING, never a
    raise: a typo here must not cost the user their live session."""
    if raw_value is None:
        return None
    if not isinstance(raw_value, dict):
        logger.warning("bundle `candidate` must be an object, got %s — ignored (gender unset)",
                       type(raw_value).__name__)
        return None
    value = raw_value.get("grammatical_gender")
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    normalized = str(value).strip().lower()
    if normalized not in CANDIDATE_GENDERS:
        logger.warning("bundle `candidate.grammatical_gender` %r is not one of %s — ignored (gender unset)",
                       value, "/".join(CANDIDATE_GENDERS))
        return None
    return normalized


def load_bundle(session: str, sessions_dir: Path | None = None) -> ContextBundle:
    """Load `<sessions_dir>/<session>/bundle.json`. Raises with a pointed message rather
    than half-loading: a bundle that silently lost its resume is worse than a hard stop."""
    root = sessions_dir or SESSIONS_DIR
    session_dir = Path(session) if Path(session).is_dir() else root / session
    manifest = session_dir / "bundle.json"
    # Fall back to the shipped examples/ so a bare id (e.g. `example_ai_engineer`) resolves out of
    # the box. Real bundles live under scripts/inputs/sessions/ (gitignored); the example ships
    # under examples/sessions/ so it can be committed. Only when no explicit sessions_dir was given.
    if not manifest.is_file() and sessions_dir is None:
        example_dir = PROJECT_ROOT / "examples" / "sessions" / session
        if (example_dir / "bundle.json").is_file():
            session_dir, manifest = example_dir, example_dir / "bundle.json"
    if not manifest.is_file():
        example_root = PROJECT_ROOT / "examples" / "sessions"
        available = sorted({
            p.parent.name
            for r in (root, example_root) if r.is_dir()
            for p in r.glob("*/bundle.json")
        })
        raise FileNotFoundError(
            f"no bundle at {manifest}. Available sessions: {', '.join(available) or '(none)'}"
        )
    raw = json.loads(manifest.read_text(encoding="utf-8"))

    version = int(raw.get("schema_version", 0))
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"bundle schema_version {version} not in {SUPPORTED_SCHEMA_VERSIONS} supported by this build"
        )

    placeholders: list[str] = []
    languages = raw.get("language", {})
    bundle = ContextBundle(
        session_id=str(raw.get("session_id") or session_dir.name),
        role=str(raw.get("role", "")),
        company=str(raw.get("company", "")),
        # The bundle may pin the languages for this session; env/CFG is the fallback,
        # and --suggestion-language overrides both (CLI > env > config, guides/coding_pipeline).
        spoken_language=str(languages.get("spoken") or settings.STT_LANGUAGE),
        suggestion_language=str(languages.get("suggestions") or settings.SUGGESTION_LANGUAGE),
        job_description=_read_part(session_dir, raw.get("job_description"), "job_description", placeholders),
        company_brief=_read_part(session_dir, raw.get("company_brief"), "company_brief", placeholders),
        resume=_read_part(session_dir, raw.get("resume"), "resume", placeholders),
        answer_bank=[
            StarEntry(
                id=str(e.get("id", f"star{i}")),
                title=str(e.get("title", "")),
                tags=[str(t) for t in e.get("tags", [])],
                situation=str(e.get("situation", "")),
                task=str(e.get("task", "")),
                action=str(e.get("action", "")),
                result=str(e.get("result", "")),
            )
            for i, e in enumerate(_list_section(raw.get("answer_bank"), "answer_bank", placeholders))
        ],
        plan=[
            PlanStep(
                id=str(s.get("id", f"p{i}")),
                title=str(s.get("title", "")),
                key_points=[str(k) for k in s.get("key_points", [])],
                done_signals=[str(k) for k in s.get("done_signals", [])],
            )
            for i, s in enumerate(raw.get("plan", []))
        ],
        honesty_boundary=[
            HonestyClaim(claim=str(h.get("claim", "")), truth=str(h.get("truth", "")))
            for h in _list_section(raw.get("honesty_boundary"), "honesty_boundary", placeholders)
        ],
        placeholders=placeholders,
        source_dir=session_dir,
        question_bank=[_parse_question(i, q) for i, q in enumerate(raw.get("question_bank", []))],
        tactics=[
            Tactic(topic=str(t.get("topic", "")), note=str(t.get("note", "")))
            for t in _list_section(raw.get("tactics"), "tactics", placeholders)
        ],
        candidate_gender=_parse_candidate_gender(raw.get("candidate")),
    )
    logger.info(
        "bundle %s loaded | role=%r company=%r | %d STAR, %d plan steps, %d honesty rows, "
        "%d practice questions | placeholders: %s",
        bundle.session_id, bundle.role, bundle.company, len(bundle.answer_bank), len(bundle.plan),
        len(bundle.honesty_boundary), len(bundle.question_bank), ", ".join(placeholders) or "none",
    )
    return bundle


# --------------------------------------------------------------------------
# 2. Trigger policy (G6) — deterministic, no model call
# --------------------------------------------------------------------------
# Polish interrogatives. Kept as a prefix set rather than exact forms so the many
# inflections (jaki/jaka/jakie/jakim/jakich...) are covered without listing all of them.
PL_INTERROGATIVE_PREFIXES = (
    "czy", "jak", "jaki", "jaka", "jakie", "jakim", "jakich", "jakiej", "jakas",
    "co", "czego", "czym", "czemu", "dlaczego", "kiedy", "gdzie", "ile", "ilu",
    "kto", "kogo", "komu", "kim", "ktory", "ktora", "ktore", "ktorego", "ktorych",
    "skad", "dokad", "po",
)
# Imperatives that open a request for an answer ("tell me about...", "opowiedz o...").
# These carry no question mark and no interrogative — the commonest interview opener.
# Stems, not exact forms: the same request arrives as an imperative ("opowiedz") or an
# infinitive after `prosze` ("prosze wyjasnic"), and Polish inflects both.
PL_PROMPT_VERBS = (
    # "opowi" (not "opowied"): covers the imperative/infinitive family ("opowiedz",
    # "opowiedzieć") AND the perfective-future 3rd person ("opowie", "on/Pan opowie") that
    # "niech Pan opowie" uses (#324 fix 1) — "opowiedzieć" drops its "d" in exactly that
    # conjugation ("opowiem, opowiesz, opowie, opowiemy..."), so the longer stem missed it.
    "opowi", "powiedz", "wyjasn", "wytlumacz", "opis", "podaj", "przedstaw",
    "omow", "porown", "zaproponuj", "przybliz", "wymien", "pokaz",
)
# "niech Pan/Pani <...> opowie" ("let Mr./Ms. tell us...") is Polish's other common indirect
# imperative, and the marker is routinely followed by a filler ("troche") or the addressee
# noun before the verb lands — "niech Pan opowie" alone already puts the verb at word index 2,
# past the words[:2] window a bare prompt verb is checked in. Once the marker itself is seen,
# the (short, single-sentence) tail after it is searched for the verb stem instead of only its
# first two words — #324 fix 1's exact miss ("moze niech Pan troche opowie o swoim doswiadczeniu").
PL_INDIRECT_IMPERATIVE_MARKERS = ("niech",)
EN_WH_WORDS = ("what", "how", "why", "when", "where", "which", "who", "whom", "whose")
# Auxiliaries only ask a question by SUBJECT INVERSION, which puts them first ("Do you...",
# "Would you..."). Accepted anywhere in the first three words they also match ordinary
# statements — "Now I *would* like to move on" was exactly that false positive (measured).
EN_AUXILIARIES = ("can", "could", "would", "will", "do", "does", "did", "is", "are", "have", "has")
EN_PROMPT_VERBS = ("tell", "describe", "explain", "walk", "give", "share", "compare", "show", "talk")

# Polish idioms that OPEN with an interrogative word and ask nothing. These are discourse
# markers, not a tuned threshold: "jak Pan widzi" = "as you can see", "co ciekawe" =
# "interestingly", "powiedzmy" = "let's say". Each one was a measured false positive.
PL_NOT_QUESTION_OPENERS = (
    ("jak", "pan", "widzi"), ("jak", "pani", "widzi"), ("jak", "widac"),
    ("jak", "mowilem"), ("jak", "mowilam"), ("jak", "wspomnialem"), ("jak", "juz"),
    ("co", "ciekawe"), ("co", "wiecej"), ("co", "prawda"), ("co", "wazne"),
    ("powiedzmy",),
)
# First person announcing their own intent ("I'd like to tell you about...") is a statement,
# not a request for an answer — and on a mixed-mono transcript it is usually the CANDIDATE
# talking, where a suggestion is worse than useless.
PL_FIRST_PERSON_INTENT = ("chcialbym", "chcialabym", "chce", "moge", "musze", "probuje", "sprobuje")

_DIACRITICS = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")


def _tokens(text: str) -> list[str]:
    """Lowercase, de-diacritic, punctuation-free words. De-diacritic because Whisper
    occasionally drops a Polish diacritic and 'ktory' must still match 'który'."""
    return re.findall(r"[a-z0-9']+", text.translate(_DIACRITICS).lower())


# Fallback language detector for CLEAN text (the --text one-shot, or an untagged transcript
# line). The live path uses Whisper's per-segment detection instead — this only decides the
# answer language when no detection tag is available. Both languages use the Latin alphabet,
# so a positive Polish signal (a diacritic, or a common Polish function word) means Polish;
# otherwise the text is treated as English.
_PL_DIACRITICS = set("ąćęłńóśźż")
_PL_MARKERS = frozenset({
    "czy", "jak", "jakie", "jaki", "jaka", "co", "gdzie", "kiedy", "dlaczego", "ktory",
    "ktora", "ktore", "pan", "pani", "prosze", "opowiedziec", "jest", "sie", "oraz",
    "moze", "pana", "swoim", "doswiadczenie", "powiedziec",
})


def detect_text_language(text: str) -> str:
    """Return "pl" or "en" for clean text, biased to Polish on any Polish signal."""
    lowered = text.lower()
    if any(ch in _PL_DIACRITICS for ch in lowered):
        return "pl"
    if set(_tokens(text)) & _PL_MARKERS:
        return "pl"
    return "en"


# #2057 — a COUNTING vote, for text that may hold both languages (a code-switched or speaker-merged
# segment). `detect_text_language` above answers "any Polish at all?", which is right for clean text
# and wrong for "<Polish lead-in>, can you describe how you …?". This counts function words that
# exist in only ONE of the two languages, plus Polish-diacritic words; ambiguous short words
# ("i", "a", "to", "on", "no") are in neither list. Suggestion section labels are dropped first, so
# the same vote reads a model's output too (replay_call's measure step).
EN_FUNCTION_WORDS = frozenset(
    "the and of in is my that for with it was this we as be have at by an are our which from not "
    "but or would you your their they them been has had will can how what when where why who "
    "about into than then there these those also just very more most such".split()
)
PL_FUNCTION_WORDS = frozenset(
    "w z na się że do nie jest jak mam moje mój był była przez dla co czy oraz które który która "
    "jako po tym ale od ze za bardzo ich jego jej tak też już może są być było mnie mi tego tej "
    "których także gdzie kiedy dlaczego bo więc gdy".split()
)
_PL_DIACRITIC_RE = re.compile(r"[ąćęłńóśźż]")
_VOTE_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_SECTION_LABEL_RE = re.compile(r"^\s*(POINT|EVIDENCE|DETAIL)\s*:\s*", re.IGNORECASE | re.MULTILINE)


def text_language_votes(text: str) -> tuple[int, int]:
    """(english_votes, polish_votes) for `text` — see the block comment above."""
    words = [w.lower() for w in _VOTE_WORD_RE.findall(_SECTION_LABEL_RE.sub("", text))]
    en = sum(1 for w in words if w in EN_FUNCTION_WORDS)
    pl = sum(1 for w in words if w in PL_FUNCTION_WORDS or _PL_DIACRITIC_RE.search(w))
    return en, pl


def question_language(text: str, tag: str | None) -> str:
    """The language a question was asked in, for "match" mode (#2057).

    `tag` is the transcript's per-segment STT tag. With no tag, the clean-text detector decides (the
    `--text` one-shot and untagged transcripts — unchanged). With a tag, the tag stands unless the
    TEXT votes decisively for the other language (`SUGGESTION_LANGUAGE_TEXT_MIN_VOTES` and
    `SUGGESTION_LANGUAGE_TEXT_RATIO`): the tag is a whole-segment vote that falls back to Polish when
    unsure, while the text is what the model is about to answer.

    The whole segment votes first; if that is not decisive, its LAST sentence votes alone. A
    segment that switches language ends in the new one (a Polish lead-in, then the English
    question), and a segment the shared VAD merged across a turn change ends with the latest
    speaker — so the tail is the better witness of what is being asked now."""
    tag = (tag or "").lower()
    if not tag:
        return detect_text_language(text)
    if not settings.SUGGESTION_LANGUAGE_TEXT_VOTE or tag not in ("en", "pl"):
        return tag
    alt = "en" if tag == "pl" else "pl"
    sentences = split_sentences(text)
    for part in (text, sentences[-1] if len(sentences) > 1 else ""):
        if part and _text_votes_for(part, alt):
            return alt
    return tag


def _text_votes_for(text: str, lang: str) -> bool:
    """Does `text` vote decisively for `lang` (see `question_language`)?"""
    en, pl = text_language_votes(text)
    votes, against = (en, pl) if lang == "en" else (pl, en)
    return (votes >= settings.SUGGESTION_LANGUAGE_TEXT_MIN_VOTES
            and votes >= settings.SUGGESTION_LANGUAGE_TEXT_RATIO * against)


def _sentence_opens_with_prompt_verb(sentence: str) -> bool:
    """Does THIS sentence open with an answer-requesting imperative? (#324 fix 1)

    Deliberately narrower than the full `looks_like_question` rule: only the imperative /
    prompt-verb branch is re-run per sentence, never the interrogative-prefix branch. A bare
    interrogative (`jak`/`co`/`czy`) is an everyday Polish subordinating conjunction ("nie
    wiem, co...", "nie wiadomo, czy...") and re-checking it at the head of every sentence in
    a multi-sentence monologue segment turns the rule into a spam generator — measured: doing
    that unscoped introduced 11 new false fires on a real-interview transcript (see reasoning.md).
    An answer-requesting imperative doesn't have that failure mode: it names an ADDRESSEE
    action ("opowiedz", "niech Pan opowie"), which essentially never appears embedded inside
    an unrelated statement.
    """
    words = _tokens(sentence)
    if not words:
        return False
    if any(tuple(words[: len(opener)]) == opener for opener in PL_NOT_QUESTION_OPENERS):
        return False
    if words[0] in PL_FIRST_PERSON_INTENT:
        return False
    if any(w.startswith(PL_PROMPT_VERBS) or w in EN_PROMPT_VERBS for w in words[:2]):
        return True
    # "niech Pan/Pani ... opowie" — see PL_INDIRECT_IMPERATIVE_MARKERS. Once the marker is
    # found the verb stem is searched for in the rest of the sentence, not just its first
    # two words: the marker itself, not position, is what makes this an imperative.
    for marker in PL_INDIRECT_IMPERATIVE_MARKERS:
        if marker in words:
            tail = words[words.index(marker) + 1 :]
            if any(w.startswith(PL_PROMPT_VERBS) for w in tail):
                return True
    return False


def looks_like_question(text: str, min_words: int | None = None) -> bool:
    """Should the ambient loop spend a model call on this segment? (G6)

    Fires on: an explicit `?`, an interrogative in the first three words (of the whole
    segment), an answer-requesting imperative in the first two words (ditto), OR — #324 fix
    1 — an answer-requesting imperative opening a LATER sentence merged into the same VAD
    segment. Interrogatives stay position-limited against the WHOLE segment on purpose (see
    `_sentence_opens_with_prompt_verb`'s docstring for why re-running that check per sentence
    is a precision trap); only the narrower imperative check is re-run per sentence, using
    the same splitter D23's `question_sentences` uses (`split_sentences`) rather than a
    second one.

    Reproduced miss this closes: "...ja musze Panu zadac kilka pytan... Wlasnie, moze niech
    Pan troche opowie o swoim doswiadczeniu." — the imperative sits at word ~23 of the merged
    segment (word 6 of its own, second, sentence), past every position window above.
    """
    floor = settings.SUGGESTION_MIN_WORDS if min_words is None else min_words
    words = _tokens(text)
    if len(words) < floor:
        return False
    if "?" in text:
        return True
    if any(tuple(words[: len(opener)]) == opener for opener in PL_NOT_QUESTION_OPENERS):
        return False
    head = words[:3]
    if any(w.startswith(PL_INTERROGATIVE_PREFIXES) or w in EN_WH_WORDS for w in head):
        # "po" only counts in "po co" — as a bare preposition it is everywhere.
        if head[0] != "po" or (len(words) > 1 and words[1] == "co"):
            return True
    if words[0] in EN_AUXILIARIES:
        return True
    if words[0] in PL_FIRST_PERSON_INTENT:
        return False
    if any(w.startswith(PL_PROMPT_VERBS) or w in EN_PROMPT_VERBS for w in words[:2]):
        return True
    sentences = split_sentences(text)
    return any(_sentence_opens_with_prompt_verb(sentence) for sentence in sentences[1:])


# #2058 — near-duplicate measure for the repeat guard (deterministic, fw:D2). Content tokens only:
# the section labels every suggestion carries, short words and the commonest function words of both
# languages would otherwise make any two suggestions look alike. De-diacritic like `_tokens`.
_SIMILARITY_STOPWORDS = frozenset(
    "point evidence detail none the and for with that this was have has are our you your from not "
    "but which would will can about into than then there these those also just very more most "
    "such what when where how why who they them their been its"
    " oraz jest nie sie ale jak czy tak tez juz moze byc bylo jako przez dla tym tego ktore ktory "
    "ktora mam moje moj bardzo gdy wiec ich jego jej mnie".split()
)


def _content_tokens(text: str) -> set[str]:
    return {w for w in _tokens(text) if len(w) >= 3 and w not in _SIMILARITY_STOPWORDS}


def suggestion_similarity(a: str, b: str) -> float:
    """Content-token Jaccard of two suggestions, 0..1 (1 = the same words). Two empty texts are 0,
    not 1: nothing said is not a repeat."""
    left, right = _content_tokens(a), _content_tokens(b)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


# --------------------------------------------------------------------------
# 3. The suggestion (D14)
# --------------------------------------------------------------------------
# The language rule sits at the END of the system block (session 18, 2026-09-14): Ollama caches the
# prompt PREFIX, and the rule changes whenever the transcript language flips (pl<->en). At the top it
# invalidated the whole ~12k-token bundle on every switch (measured 8.4 s TTFT vs 0.16 s cached);
# at the tail only the last few hundred tokens re-process. The rule is still inside the system turn.
SYSTEM_TEMPLATE = """You are a live interview copilot for a candidate in a job interview. \
The candidate is speaking RIGHT NOW and will read your output mid-answer, so it must be \
skimmable in about three seconds.

Output format — no preamble, no closing remark, nothing else. Emit the sections IN THIS ORDER,
because the candidate starts speaking from the first line while the rest is still arriving:
POINT: one or two sentences giving the single strongest thing to say first — name the concrete \
claim AND the reason, number or example behind it, not just a headline, so the line can stand on \
its own if the candidate says nothing else. Keep it under about 35 words and speakable verbatim: \
this is the line they read while drawing breath, so it must be sayable as written, just fuller \
than a slogan.
- three bullets, max twelve words each, that they can speak from next.
EVIDENCE: one concrete fact from THEIR resume or answer bank that backs it up, or "none".
DETAIL: two to four sentences of the fuller explanation, for them to draw on if the answer \
runs long or the interviewer digs in. This part arrives while they are already talking, so it \
can afford to be denser than the bullets — but it must still be speakable, not written prose.

Ground every claim in the candidate context below. If the context does not support an \
answer, say so in one bullet rather than inventing an achievement.

=== HONESTY BOUNDARY — HARDEST RULE IN THIS PROMPT ===
Each line below is a claim the candidate MUST NOT make, with what is actually true.
Never suggest wording that makes one of these claims, and never soften "has not done X"
into "has experience with X". If a question touches one of them, your POINT line must be
the TRUE version. A gap stated plainly costs the candidate nothing; a claim that collapses
under one follow-up question ends the process.
{honesty_boundary}

=== ROLE ===
{role} at {company}

=== JOB DESCRIPTION ===
{job_description}

=== COMPANY BRIEF ===
{company_brief}

=== CANDIDATE RESUME ===
{resume}

=== PREPARED ANSWERS (STAR) ===
{answer_bank}

=== INTERVIEW PLAN ===
{plan}

=== STRATEGIC TACTICS — TREAT AS INSTRUCTIONS, NOT BACKGROUND ===
Each line below is something the candidate decided IN ADVANCE about how to handle a specific \
topic — not a fact to cite, an instruction to follow when that topic comes up.
{tactics}

{candidate_voice}{language_rule}
"""

# Human-readable speaker labels for the conversation history (G9/#326). The transcript tags
# are terse channel names (them/you); the model reads these instead.
SPEAKER_LABELS = {"them": "Interviewer", "you": "You"}

USER_TEMPLATE = """Recent conversation ({spoken_name} transcript, oldest first; \
"Interviewer:" is the other party, "You:" is the candidate you are helping):
{history}{already_said}

The interviewer just said ({spoken_name}):
"{segment}"

Write the {suggestion_name} scaffold now."""

# #2058 — the repeat guard's "already said" block. It goes in the USER turn (never prefix-cached), so
# the cached system prefix is untouched, and it renders to "" with nothing said yet, so the prompt
# of a call's first suggestion — and of any run with the guard off — is byte-identical to before.
ALREADY_SAID_BLOCK = """

Earlier in THIS call you already suggested these opening lines (oldest first):
{items}
Do not repeat them. Give the question just asked its own point, and reuse an EVIDENCE item only \
if it is the one that genuinely fits this question."""

REPEAT_RETRY_NOTE = """
Your previous draft for this question repeated one of those lines almost word for word. Write a \
different POINT, and pick different evidence if the context has any."""


def already_said_block(points: list[str] | None, retry: bool = False) -> str:
    items = [p.strip() for p in (points or []) if p and p.strip()]
    if not items:
        return ""
    block = ALREADY_SAID_BLOCK.format(items="\n".join(f"- {p}" for p in items))
    return block + (REPEAT_RETRY_NOTE if retry else "")


def point_line(text: str) -> str:
    """The POINT line of a suggestion (what the candidate reads first), or its first line."""
    match = re.search(r"^\s*POINT\s*:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    if match:
        return match.group(1).strip()
    return next((ln.strip() for ln in text.splitlines() if ln.strip()), "")


@dataclass
class Suggestion:
    segment: str
    text: str
    language: str
    reply: LlmReply
    fired_because: str

    def render(self) -> str:
        return (
            f"\n--- SUGGESTION [{self.language}] ({self.fired_because}) "
            f"| {self.reply.cost_line()} ---\n{self.text}\n"
        )


# Two rules, not one template with the languages substituted in. Formatting the
# cross-lingual wording with spoken == target produced the self-contradiction
# "write your entire answer in Polish, never in Polish" — caught by a test, and a plausible
# contributor to llama3.2:3b abandoning the question entirely on the pl->pl path.
CROSS_LINGUAL_RULE = """LANGUAGE RULE — THIS IS NOT OPTIONAL:
The interview is spoken in {spoken_name}. You will therefore receive {spoken_name} text.
You MUST write your entire answer in {suggestion_name}, never in {spoken_name}.
Do not translate the question back. Do not explain the language choice.
Write only {suggestion_name}, even though the input is {spoken_name}."""

SAME_LANGUAGE_RULE = """LANGUAGE RULE — THIS IS NOT OPTIONAL:
The interview is spoken in {spoken_name} and you write in {spoken_name} too.
Do not repeat or translate the question. Answer it directly."""


def language_rule(spoken_name: str, suggestion_name: str) -> str:
    template = SAME_LANGUAGE_RULE if spoken_name == suggestion_name else CROSS_LINGUAL_RULE
    return template.format(spoken_name=spoken_name, suggestion_name=suggestion_name)


def _plan_block(bundle: ContextBundle) -> str:
    if not bundle.plan:
        return "(no plan loaded)"
    lines = []
    for step in bundle.plan:
        lines.append(f"- [{step.id}] {step.title}")
        for point in step.key_points:
            lines.append(f"    * {point}")
    return "\n".join(lines)


def _tactics_block(bundle: ContextBundle) -> str:
    """#324 fix 5 — optional, empty for every bundle authored before it (D30-style
    backward compatibility: an absent/empty section renders a placeholder line, not a
    missing template key)."""
    if not bundle.tactics:
        return "(none recorded)"
    return "\n".join(t.as_prompt_block() for t in bundle.tactics)


# #2039 — ONE line, rendered only when the bundle sets `candidate.grammatical_gender`. It sits inside
# the cached system prefix (a per-bundle constant) and BEFORE the language rule, which stays last
# (session-18b prefix-cache finding). Unset -> "" so the system prompt is byte-identical to pre-#2039.
CANDIDATE_VOICE_EXAMPLES = {
    "feminine": "-łam: \"wdrażałam\", \"nie miałam\" — never -łem",
    "masculine": "-łem: \"wdrażałem\", \"nie miałem\" — never -łam",
}
CANDIDATE_VOICE_RULE = (
    "CANDIDATE VOICE: you write as the candidate, in the first person, and the candidate uses "
    "{GENDER} grammatical gender — every form referring to the candidate must be {gender} "
    "(e.g. Polish past tense {example}), the same in every suggestion.\n\n"
)


def _candidate_voice(bundle: ContextBundle) -> str:
    gender = bundle.candidate_gender
    if gender not in CANDIDATE_VOICE_EXAMPLES:
        return ""
    return CANDIDATE_VOICE_RULE.format(GENDER=gender.upper(), gender=gender,
                                       example=CANDIDATE_VOICE_EXAMPLES[gender])


def resolve_languages(
    bundle: ContextBundle, segment: str,
    suggestion_language: str | None = None, spoken_language: str | None = None,
) -> tuple[str, str]:
    """Resolve (spoken, target) concrete language codes for one turn.

    `suggestion_language="match"` (the default) answers in the question's own language
    (user decision 2026-09-02). The question's language is `spoken_language` when the caller
    knows it (the live path reads it from the transcript's detection tag); otherwise it is
    detected from the segment text. In match mode spoken == target, so a Polish question
    yields a Polish scaffold and an English question an English one. A forced "en"/"pl" still
    answers in that language while `spoken` tracks the real question language, so the prompt's
    cross-lingual vs same-language rule is chosen correctly either way."""
    configured = (suggestion_language or bundle.suggestion_language).lower()
    spoken = (spoken_language or "").lower()
    if configured == "match":
        # #2057: the STT tag, unless the question's own text decisively says otherwise.
        lang = question_language(segment, spoken)
        return lang, lang
    # A pinned target never moves; the text vote only picks the right rule template (same vs cross).
    spoken = question_language(segment, spoken) if spoken else bundle.spoken_language.lower()
    return spoken, configured


# F1 / #1270 (e2e round 1, 2026-09-26): a bundle with NO honesty rows — every CV-only bundle Generate
# writes (D22 keeps the boundary a placeholder) — let the model answer "Tak, mam doświadczenie" to a
# time-series question the CV never mentions, and read a garbled "maszynaling" as machine TRANSLATION.
# When the boundary is empty this generic rule stands in for it.
# #2069 (D22 amendment 2026-11-29): the rule used to VANISH as soon as a bundle had one row, and drafted
# rows (#1271) make partial row sets the common case — a smoke with 4 confirmed rows still said "2 years"
# on the one topic they missed. So a bundle WITH rows now gets the rows (still first, still the hardest
# rule) and then the same generic rule scoped to every topic they do not list. Both renderings come from
# the one bullet tuple below so they cannot drift; the no-rows rendering is byte-identical to before.
_GENERIC_HONESTY_BULLETS: tuple[str, ...] = (
    "- The CANDIDATE RESUME and PREPARED ANSWERS below are the ONLY evidence of what the candidate has done. "
    "A skill, tool, method or domain not named there is something they have NOT done professionally.",
    "- Claim EXACTLY the level the evidence shows — no more, no less. If it names X or a direct part of X "
    "(a library, a project, a task), say that, at that level (e.g. scikit-learn listed → \"yes, in my own "
    "projects with scikit-learn, not in production\"). If it is silent on X, say \"not in production\" or "
    "\"not professionally\" — not a flat \"never\" — then bridge to the closest thing it DOES show, or to how "
    "they would approach X. Never inflate, and never borrow an unrelated project as proof of X.",
    "- When the evidence has nothing on the topic of a \"what did you use / how would you\" question, the "
    "POINT OPENS with \"Not something I've done professionally — I'd…\" (in the answer language) and continues "
    "hypothetically from general knowledge. Never use the present or past tense for work the evidence does "
    "not show, and never present an unrelated project or tool from the resume as the answer.",
    "- EVIDENCE must be a resume/answer-bank fact that DIRECTLY backs the POINT (the listed skill or the "
    "project that actually did it); if none does, write \"none\".",
    "- Speech-to-text garbles technical words. Read a question in its most likely meaning for THIS role "
    "(e.g. \"maszynaling\" = machine learning), never a literal but off-topic reading.",
)
EMPTY_HONESTY_RULE = "\n".join((
    "No specific claims are recorded for this candidate, so apply this rule to EVERY question:",
    *_GENERIC_HONESTY_BULLETS,
))
# #2069: the "2 years" came from the bundle's own resume text — its cover-letter section says "the last
# two years" while the dated job history puts the first LLM work in 2025. Rows-present bundles only for
# now: adding it to EMPTY_HONESTY_RULE would break the no-rows byte-identity this change guarantees.
CONFLICTING_DOCUMENTS_BULLET = (
    "- When the candidate's own documents disagree on a duration, date or level, use the more conservative "
    "DATED fact (job history with years, prepared answers), never the larger number: a cover letter, profile "
    "or summary is the candidate's own pitch, not evidence for \"N years\", \"fluent\" or \"led\"."
)
# #2069: measured on the synthetic bundle — "how did you deploy it on GPUs?" made the model invent the GPU
# model even with no rows (the how-question bullet above only covers "what did you use / how would you").
FALSE_PREMISE_BULLET = (
    "- A question may PRESUPPOSE work the evidence does not show (\"how did you deploy X?\", \"which GPUs "
    "did you use?\"). Never accept the premise: the POINT first says what the evidence actually shows, or "
    "that it is not something they have done professionally, then how they WOULD do it. Never invent a "
    "tool, vendor, hardware, setting or number to fill the gap."
)
UNLISTED_HONESTY_RULE = "\n".join((
    "For ANY topic NOT listed above — including any PART of a question the lines above do not cover — "
    "those lines do not protect the candidate, so apply this generic rule to EVERY question as well "
    "(where a listed line above covers a claim, that line wins):",
    _GENERIC_HONESTY_BULLETS[0],
    CONFLICTING_DOCUMENTS_BULLET,
    *_GENERIC_HONESTY_BULLETS[1:3],
    FALSE_PREMISE_BULLET,
    *_GENERIC_HONESTY_BULLETS[3:],
))


def honesty_block(bundle: ContextBundle) -> str:
    """The `{honesty_boundary}` slot: the recorded rows then the scoped generic rule (#2069), or the
    unscoped generic rule alone when the bundle records no rows (byte-identical to pre-#2069)."""
    if not bundle.honesty_boundary:
        return EMPTY_HONESTY_RULE
    rows = "\n".join(h.as_prompt_block() for h in bundle.honesty_boundary)
    return f"{rows}\n\n{UNLISTED_HONESTY_RULE}"


def build_messages(
    bundle: ContextBundle, segment: str, history: list[str] | None = None,
    suggestion_language: str | None = None, spoken_language: str | None = None,
    already_said: list[str] | None = None, retry: bool = False,
) -> tuple[str, str]:
    """Return (system, user). Separated from `suggest()` so a test can assert the
    asymmetry is *in the prompt* without spending a model call. `already_said` (#2058) is the
    POINT lines of this call's recent suggestions; `retry` adds the "you just repeated" note."""
    spoken, target = resolve_languages(bundle, segment, suggestion_language, spoken_language)
    spoken_name = LANGUAGE_NAMES.get(spoken, spoken)
    target_name = LANGUAGE_NAMES.get(target, target)
    system = SYSTEM_TEMPLATE.format(
        language_rule=language_rule(spoken_name, target_name),
        honesty_boundary=honesty_block(bundle),
        role=bundle.role or "(role not specified)",
        company=bundle.company or "(company not specified)",
        job_description=bundle.job_description or "(not loaded)",
        company_brief=bundle.company_brief or "(not loaded)",
        resume=bundle.resume or "(not loaded)",
        answer_bank="\n".join(e.as_prompt_block() for e in bundle.answer_bank) or "(none)",
        plan=_plan_block(bundle),
        tactics=_tactics_block(bundle),
        candidate_voice=_candidate_voice(bundle),
    )
    user = USER_TEMPLATE.format(
        spoken_name=spoken_name,
        suggestion_name=target_name,
        history="\n".join(history or []) or "(nothing yet)",
        already_said=already_said_block(already_said, retry),
        segment=segment.strip(),
    )
    return system, user


class Superseded(StreamCancelled):
    """Raised inside the token stream when a newer question has arrived (see SuggestionRunner).

    Subclasses `llm_client.StreamCancelled` so `llm_call` lets it through untouched instead of
    reporting a superseded suggestion as a backend failure."""


def suggest(
    bundle: ContextBundle, segment: str, history: list[str] | None = None,
    suggestion_language: str | None = None, backend: str | None = None,
    model: str | None = None, fired_because: str = "manual",
    on_token: Callable[[str], None] | None = None,
    spoken_language: str | None = None,
    already_said: list[str] | None = None, retry: bool = False,
) -> Suggestion:
    """One metered suggestion. Propagates BackendUnavailable — the caller decides whether
    a dead backend ends the session or just skips this segment.

    With `on_token` the text is streamed. That is the whole latency story: time-to-first-token
    is ~0.15 s regardless of prompt size, while waiting for the completed answer costs seconds.
    Streaming also makes a bigger, slower model affordable — what matters is when the POINT
    line lands, not when the last token does.
    """
    _spoken, target = resolve_languages(bundle, segment, suggestion_language, spoken_language)
    system, user = build_messages(bundle, segment, history, suggestion_language, spoken_language,
                                  already_said=already_said, retry=retry)
    reply = llm_call(
        user, system=system, backend=backend, model=model,
        max_tokens=settings.SUGGESTION_MAX_TOKENS, on_token=on_token,
    )
    return Suggestion(segment=segment.strip(), text=reply.text, language=target,
                      reply=reply, fired_because=fired_because)


def prefill_bundle(bundle: ContextBundle, backend: str | None = None, model: str | None = None) -> float:
    """Push the full system block through the LOCAL model once so Ollama caches the prompt prefix
    (session 18, 2026-09-14). The salience warm-up only loads the model; the first real question
    still paid the ~12k-token prefill (measured 6.9-7.4 s TTFT vs 0.16-0.24 s once cached). One
    1-token call here moves that cost to start-up. Local only: on a cloud backend a throwaway
    call would bill a cache write. Best-effort: a failure is logged, never raised. Returns seconds."""
    if (backend or "local") != "local":
        return 0.0
    started = time.perf_counter()
    try:
        system, user = build_messages(bundle, "Proszę opowiedzieć o sobie.", [])
        llm_call(user, system=system, backend=backend, model=model, max_tokens=1)
    except Exception as error:  # noqa: BLE001 - warming is best-effort by design
        logger.warning("bundle prefill failed (first question will pay the prefill): %s", error)
        return 0.0
    took = time.perf_counter() - started
    logger.info("bundle prefill | %.2fs | prompt prefix now cached on the local model", took)
    return took


# --------------------------------------------------------------------------
# #1292 (F8) — EVIDENCE post-check: blank a citation whose CV item is off-topic
# --------------------------------------------------------------------------
# With a CV-only bundle the 14b cites its favourite CV project for questions that project does not
# cover (e2e round 1 F8, measured on recorded-call replays). The honesty bullet ("EVIDENCE must DIRECTLY back the
# POINT") did not stop it, so this is a deterministic check on the finished text (fw:D2): map the
# EVIDENCE line to the resume item it cites, then require a topic word shared between that item and
# the question (or the POINT, on the item's first citation). Display-side: the suggestion is SHOWN
# with "EVIDENCE: none"; the model's text, the repeat guard and the prompt are untouched.
_EVIDENCE_LINE_RE = re.compile(r"^([ \t]*EVIDENCE[ \t]*:[ \t]*)(.*)$", re.IGNORECASE | re.MULTILINE)
_EVIDENCE_NONE = frozenset({"none", "brak", "nic", "n/a", "na", "-", "—"})
_RESUME_BULLET_RE = re.compile(r"^\s*(?:[•\-\*·▪◦]|\d+[.)])\s+")
_RESUME_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
# Words that name the KIND of thing asked about rather than a topic ("your experience with X",
# "in which project") — they would make any CV item look on-topic. Both languages, de-diacritic.
_TOPIC_STOPWORDS = frozenset(
    "experience experienced project projects work worked working time years year using used use "
    "example company role team doswiadczenie doswiadczenia doswiadczeniem projekt projektu projekcie "
    "projekty projektow praca pracy pracowal pracowala czas lat lata przyklad firma firmie zespol "
    "zespole rola".split()
)


@dataclass(frozen=True)
class ResumeItem:
    """One citable fact block of the candidate context: a resume bullet (with the heading it sits
    under) or paragraph, or one answer-bank entry. `group` names the CV item it belongs to — the
    role heading for the bullets of one job, the bullet itself for a standalone project line."""

    index: int
    group: str
    text: str


def resume_items(bundle: ContextBundle) -> list[ResumeItem]:
    """Split `bundle.resume` (+ the answer bank) into citable items. Lines starting with a bullet
    (•, -, *, ·, 1.) open an item, continuation lines join it; a `#` heading or a short title line
    (≤ 4 words, no digit, no closing punctuation) sets the context the following items carry."""
    blocks: list[list[str]] = []          # [section, sub-heading, text]
    section = sub = ""
    current: list[str] | None = None
    for raw in (bundle.resume or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if _RESUME_HEADING_RE.match(line):
            current, sub = None, _RESUME_HEADING_RE.sub("", line)
            continue
        if _RESUME_BULLET_RE.match(line):
            current = [section, sub, _RESUME_BULLET_RE.sub("", line)]
            blocks.append(current)
            continue
        if (len(line.split()) <= 4 and not line.endswith((".", ",", ";", ":"))
                and not any(ch.isdigit() for ch in line)):
            current, section, sub = None, line, ""
            continue
        if current is None:
            current = [section, sub, line]
            blocks.append(current)
        else:
            current[2] += " " + line
    items: list[ResumeItem] = []
    for section_name, sub_name, text in blocks:
        index = len(items)
        group = sub_name or f"{section_name}#{index}"
        items.append(ResumeItem(index=index, group=group, text=f"{section_name} {sub_name} {text}".strip()))
    for entry in bundle.answer_bank:
        index = len(items)
        items.append(ResumeItem(index=index, group=f"answer:{entry.id}", text=entry.as_prompt_block()))
    return items


def _topic_tokens(text: str) -> set[str]:
    return {w for w in _content_tokens(text) if w not in _TOPIC_STOPWORDS}


def _token_match(a: str, b: str) -> bool:
    """Equal, or one is the other plus an inflection ending — Polish case endings on English terms
    ("rag"/"ragi", "langchain"/"langchainem"): a 3-letter stem + 1 letter, or a ≥5-letter stem + up
    to 3. 4-letter words match only exactly, so "mode" never matches "model" or "modelu"."""
    if a == b:
        return True
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    extra = len(long_) - len(short)
    return long_.startswith(short) and ((len(short) == 3 and extra == 1) or (len(short) >= 5 and extra <= 3))


# An open invitation ("tell me about one of your projects", "opowie Pan o swoim doświadczeniu") is
# answered by ANY CV item, so the POINT may vouch for the item there in every mode. Stems, de-diacritic.
_INVITE_VERBS = PL_PROMPT_VERBS + EN_PROMPT_VERBS
_INVITE_NOUNS = ("projek", "project", "doswiadcz", "experienc", "siebie", "yourself", "background",
                 "karier", "career")


def invites_any_item(question: str) -> bool:
    words = _tokens(question)
    return (any(w.startswith(_INVITE_VERBS) for w in words)
            and any(w.startswith(_INVITE_NOUNS) for w in words))


def _shared(words: set[str], vocabulary: set[str]) -> set[str]:
    return {w for w in words if any(_token_match(w, v) for v in vocabulary)}


def item_vocabulary(item: ResumeItem, items: list[ResumeItem]) -> set[str]:
    """The item's topic words, plus those of any OTHER item that mostly restates it — ≥ 3 shared
    words making up ≥ half of that item's own words (a skills-list line naming the same techniques
    under its category, e.g. "Search: inverted index · tf-idf · fuzzy matching" lends "search" to a
    project line built from those techniques)."""
    own = _topic_tokens(item.text)
    vocabulary = set(own)
    for other in items:
        if other.index == item.index:
            continue
        theirs = _topic_tokens(other.text)
        shared = _shared(theirs, own)
        if len(shared) >= 3 and len(shared) * 2 >= len(theirs):
            vocabulary |= theirs
    return vocabulary


def cited_item(evidence: str, items: list[ResumeItem]) -> ResumeItem | None:
    """The item the EVIDENCE line cites: most shared content words (ties → the first), or None
    when it shares none with any item (unattributable — left alone)."""
    words = _content_tokens(evidence)
    best, best_score = None, 0
    for item in items:
        score = len(_shared(words, _content_tokens(item.text)))
        if score > best_score:
            best, best_score = item, score
    return best


@dataclass(frozen=True)
class EvidenceCheck:
    """The post-check's verdict. `verdict`: "none" (no EVIDENCE / already none), "unmatched" (cites
    nothing identifiable — kept), "supported" (kept), "stretch" (shown as none). `shared` = how many
    topic words linked the item to the question/POINT (counts only, never the words — call content).
    `point_vouched`: the POINT was allowed to vouch for the item (see `check_evidence`)."""

    text: str
    verdict: str
    item: ResumeItem | None = None
    point_vouched: bool = False
    shared: int = 0

    @property
    def blanked(self) -> bool:
        return self.verdict == "stretch"


EVIDENCE_CHECK_MODES = ("question", "reuse", "topic", "off")


def check_evidence(text: str, question: str, bundle: ContextBundle, mode: str | None = None,
                   cited_groups: set[str] | frozenset[str] = frozenset(),
                   items: list[ResumeItem] | None = None) -> EvidenceCheck:
    """Post-check one finished suggestion (#1292). Returns the text to SHOW and the verdict.

    The cited item must share a topic word (`_topic_tokens`, `_token_match`) with an anchor. Which
    anchor is `mode` (default `settings.SUGGESTION_EVIDENCE_CHECK`):
      "question" — the QUESTION only; the POINT may vouch only when the question is an open
                   invitation (`invites_any_item`). A fixated POINT is bent toward the item, so it
                   cannot vouch for it.
      "reuse"    — question-or-POINT for an item's first citation this call, question only for an
                   item already in `cited_groups`.
      "topic"    — question-or-POINT for every citation.
      "off"      — unchanged.
    Only the EVIDENCE line's value is rewritten; nothing else moves. An unknown mode is "question"."""
    mode = (mode or settings.SUGGESTION_EVIDENCE_CHECK).lower()
    match = _EVIDENCE_LINE_RE.search(text)
    if mode == "off" or match is None:
        return EvidenceCheck(text=text, verdict="none")
    evidence = match.group(2).strip()
    if not evidence or evidence.strip(" \"'.*`").lower() in _EVIDENCE_NONE:
        return EvidenceCheck(text=text, verdict="none")
    items = resume_items(bundle) if items is None else items
    item = cited_item(evidence, items)
    if item is None:
        return EvidenceCheck(text=text, verdict="unmatched")
    vocabulary = item_vocabulary(item, items)
    point_vouches = (mode == "topic" or invites_any_item(question)
                     or (mode == "reuse" and item.group not in cited_groups))
    anchor = _topic_tokens(question)
    if point_vouches:
        anchor |= _topic_tokens(point_line(text))
    shared = len(_shared(anchor, vocabulary))
    if shared:
        return EvidenceCheck(text=text, verdict="supported", item=item, point_vouched=point_vouches,
                             shared=shared)
    shown = text[:match.start(2)] + "none" + text[match.end(2):]
    return EvidenceCheck(text=shown, verdict="stretch", item=item, point_vouched=point_vouches)


class SuggestionRunner:
    """Runs one suggestion at a time in a worker thread, cancellable by the next question.

    The interviewer does not wait for the copilot. If a new question arrives while a
    suggestion is still streaming, that suggestion is now answering the wrong question — so it
    is abandoned mid-stream rather than left to finish and scroll the useful one off the screen.
    Cancellation is cooperative: `on_token` raises `Superseded`, which unwinds the HTTP stream.
    """

    def __init__(self, on_event: Callable[[dict], None] | None = None,
                 repeat_window: int | None = None) -> None:
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        # #322/D18: an optional structured mirror of what is printed, so the dashboard can
        # render the same stream without this class knowing a websocket exists. None (the
        # CLI path) keeps the stdout behaviour byte-identical.
        self._on_event = on_event
        self._seq = 0
        self._lock = threading.Lock()
        # #2058: one runner per call (run_ambient builds one), so this is "the last N of this call".
        window = settings.SUGGESTION_REPEAT_WINDOW if repeat_window is None else repeat_window
        # (suggestion text, the question it answered) — the question is what the re-ask
        # exemption compares (#2058 follow-up, see `reask_distances`).
        self._recent: deque[tuple[str, str]] = deque(maxlen=max(0, int(window)))
        # #1292: the CV items (groups) whose EVIDENCE was SHOWN earlier in this call, and the bundle's
        # items split once per bundle (the resume does not change mid-call).
        self._cited: set[str] = set()
        self._items: tuple[int, list[ResumeItem]] | None = None

    def _emit(self, **payload: object) -> None:
        if self._on_event is None:
            return
        try:
            self._on_event({"kind": "suggestion", **payload})
        except Exception:  # a broken consumer must never take down the interview
            logger.exception("suggestion event sink raised — continuing")

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def cancel(self, wait: float = 0.5) -> None:
        if self.busy:
            self._cancel.set()
            self._thread.join(timeout=wait)  # type: ignore[union-attr]

    def drain(self, timeout: float) -> None:
        """Let the last suggestion finish (used at shutdown) rather than cutting it off."""
        if self.busy:
            self._thread.join(timeout=timeout)  # type: ignore[union-attr]

    def start(self, stamp: str | None = None, **kwargs: object) -> None:
        """Supersede whatever is in flight, then stream a new suggestion to stdout.

        `stamp` is carried for the event sink only (it labels which transcript line the
        suggestion is answering) and is never passed to `suggest()`.
        """
        self.cancel()
        cancel = threading.Event()
        self._cancel = cancel
        remembered = self.recent()
        recent = [text for text, _question in remembered]
        segment = str(kwargs.get("segment", ""))
        # A re-ask (the interviewer asks the same question again) legitimately gets the same
        # answer: suggestions whose question resembles this one are left out of the check and
        # the hint, but stay in the window (they still count against a DIFFERENT question).
        exempt = self.reask_distances(segment, remembered)
        checked = [t for distance, t in enumerate(reversed(recent), start=1) if distance not in exempt][::-1]
        action = settings.SUGGESTION_REPEAT_ACTION.lower()
        threshold = settings.SUGGESTION_REPEAT_THRESHOLD
        hint = [point_line(t) for t in checked] if settings.SUGGESTION_REPEAT_HINT else []
        # The language this suggestion is actually written in (the event used to carry the
        # configured mode, so the panel badge read "match" — #2057).
        language = str(kwargs.get("suggestion_language") or "")
        bundle = kwargs.get("bundle")
        if isinstance(bundle, ContextBundle):
            _spoken, language = resolve_languages(
                bundle, str(kwargs.get("segment", "")), kwargs.get("suggestion_language"),  # type: ignore[arg-type]
                kwargs.get("spoken_language"),  # type: ignore[arg-type]
            )

        def attempt(sid: int, said: list[str], retry: bool) -> Suggestion:
            def emit(piece: str) -> None:
                if cancel.is_set():
                    raise Superseded
                print(piece, end="", flush=True)
                self._emit(phase="token", id=sid, text=piece)

            print(f"\n--- SUGGESTION [{language}] ({kwargs.get('fired_because')}) ---", flush=True)
            self._emit(phase="start", id=sid, stamp=stamp,
                       segment=str(kwargs.get("segment", "")), language=language,
                       fired_because=str(kwargs.get("fired_because") or ""))
            return suggest(on_token=emit, already_said=said or None, retry=retry,  # type: ignore[arg-type]
                           **kwargs)

        def work() -> None:
            sid = self._next_id()
            try:
                result = attempt(sid, hint, retry=False)
                status, note = "complete", result.reply.cost_line()
                # #2058: deterministic near-duplicate check against this call's recent suggestions.
                score, back = self.repeat_of(result.text, recent, exempt)
                if action in ("regenerate", "flag") and score < threshold and exempt:
                    # Observable, so a replay can count the exemption (and a false one shows).
                    same, same_back = self.repeat_of(result.text, recent)
                    if same >= threshold:
                        note = (f"re-ask: like the answer to the similar question {same_back} back "
                                f"(similarity {same:.2f}) — not a repeat | {note}")
                        logger.info("suggestion %d matches a re-asked question's answer (similarity %.2f)"
                                    " — exempt from the repeat guard", sid, same)
                if action in ("regenerate", "flag") and score >= threshold:
                    if action == "regenerate" and not cancel.is_set():
                        logger.info("suggestion %d repeats the one %d back (similarity %.2f) — regenerating",
                                    sid, back, score)
                        self._emit(phase="end", id=sid, status="replaced",
                                   note=f"near-duplicate of the suggestion {back} back "
                                        f"(similarity {score:.2f}) — regenerating")
                        sid = self._next_id()
                        result = attempt(sid, [point_line(t) for t in checked], retry=True)
                        score, back = self.repeat_of(result.text, recent, exempt)
                        note = result.reply.cost_line()
                    if score >= threshold:
                        status = "repeat"
                        note = f"repeats the suggestion {back} back (similarity {score:.2f}) | {note}"
                        logger.info("suggestion %d flagged as a repeat (similarity %.2f)", sid, score)
            except Superseded:
                print("\n[superseded — a newer question arrived]", flush=True)
                self._emit(phase="end", id=sid, status="superseded",
                           note="superseded — a newer question arrived")
                return
            except BackendUnavailable:
                # One dead call must not end the interview — the transcript keeps flowing.
                logger.exception("suggestion failed — continuing")
                print("\n[suggestion failed — see the log; the transcript is unaffected]", flush=True)
                self._emit(phase="end", id=sid, status="failed",
                           note="suggestion failed — see the log; the transcript is unaffected")
                return
            # The guard remembers what the MODEL wrote (unchanged #2058 behaviour); the post-check
            # below only changes what is shown.
            self.remember(result.text, segment)
            shown, note = self.evidence_post_check(sid, result.text, segment, bundle, note)
            print(f"\n[{note}]", flush=True)
            if shown != result.text:
                self._emit(phase="end", id=sid, status=status, note=note, text=shown)
            else:
                self._emit(phase="end", id=sid, status=status, note=note)

        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    # -- #1292 EVIDENCE post-check ----------------------------------------------------------
    def evidence_post_check(self, sid: int, text: str, question: str, bundle: object,
                            note: str) -> tuple[str, str]:
        """(text to show, end note). Without a bundle, or with the check off, both are unchanged.
        A blanked citation is logged with counts only — the line itself is call/CV content."""
        mode = settings.SUGGESTION_EVIDENCE_CHECK.lower()
        if mode == "off" or not isinstance(bundle, ContextBundle):
            return text, note
        if self._items is None or self._items[0] != id(bundle):
            self._items = (id(bundle), resume_items(bundle))
        with self._lock:
            cited = set(self._cited)
        check = check_evidence(text, question, bundle, mode=mode, cited_groups=cited, items=self._items[1])
        if check.verdict == "supported" and check.item is not None:
            with self._lock:
                self._cited.add(check.item.group)
        if not check.blanked:
            return text, note
        item = check.item.index if check.item is not None else -1
        why = ("cited item shares no topic word with the question or the POINT" if check.point_vouched
               else "cited item shares no topic word with the question")
        logger.info("suggestion %d: EVIDENCE (resume item %d) shown as none — %s (mode %s)",
                    sid, item, why, mode)
        return check.text, f"EVIDENCE shown as none — {why} | {note}"

    # -- #2058 repeat guard: the last N shown suggestions of THIS call --------------------
    def _next_id(self) -> int:
        with self._lock:
            self._seq += 1
            return self._seq

    def recent(self) -> list[tuple[str, str]]:
        """The remembered (suggestion text, question) pairs, oldest first."""
        with self._lock:
            return list(self._recent)

    def remember(self, text: str, question: str = "") -> None:
        with self._lock:
            self._recent.append((text, question))

    @staticmethod
    def reask_distances(question: str, remembered: list[tuple[str, str]]) -> set[int]:
        """Distances (1 = the latest) of remembered suggestions whose QUESTION resembles `question`:
        content-token Jaccard (`suggestion_similarity`) >= SUGGESTION_REPEAT_REASK_SIMILARITY.

        A recorded-call replay's false positive: an English re-ask of an earlier question (~1453 s) got the
        same, correct answer as the original (~1382 s) and was replaced, then flagged. That question
        pair scored 0.17 — the most alike pair of interviewer questions on the call (the next 0.12) —
        while the candidate had spoken five times in between, so "no candidate turn since the last
        fire" would not have exempted it. Across 27 older transcripts 1.2% of interviewer-question pairs
        within five questions of each other reach 0.15. 0 turns the exemption off."""
        floor = settings.SUGGESTION_REPEAT_REASK_SIMILARITY
        if floor <= 0 or not question.strip():
            return set()
        return {distance for distance, (_text, earlier) in enumerate(reversed(remembered), start=1)
                if suggestion_similarity(question, earlier) >= floor}

    @staticmethod
    def repeat_of(text: str, recent: list[str], exempt: set[int] | frozenset[int] = frozenset()
                  ) -> tuple[float, int]:
        """(best similarity, how many suggestions back it was; 0 = none) against `recent`, skipping
        the distances in `exempt` (re-asks, see `reask_distances`).

        The similarity of a pair is the larger of the whole-text and the POINT-line Jaccard: on a
        recorded-call replay two POINT lines came back verbatim (1.00) while their whole texts scored only
        0.44–0.45, and the POINT is what the candidate reads first."""
        best, back = 0.0, 0
        point = point_line(text)
        for distance, previous in enumerate(reversed(recent), start=1):
            if distance in exempt:
                continue
            score = max(suggestion_similarity(text, previous),
                        suggestion_similarity(point, point_line(previous)))
            if score > best:
                best, back = score, distance
        return best, back


# --------------------------------------------------------------------------
# The consumption seam (D19) — tail the transcript file
# --------------------------------------------------------------------------
LINE_RE = re.compile(r"^\[(\d\d:\d\d)-(\d\d:\d\d)\]\s*(?:(them|you)(?:\s*\(([a-z]{2})\))?:\s*)?(.+)$")


def parse_transcript_line(line: str) -> tuple[str, str | None, str | None, str] | None:
    """`[mm:ss-mm:ss] them (pl): text` -> (stamp, speaker, language, text). The speaker
    prefix is optional (G9/#326) and the `(language)` inside it is optional too (per-question
    answer language): an untagged line — a pre-#326 transcript, or a monitor-only run —
    yields speaker/language None, which downstream treats as the interviewer in the spoken
    language. Header (`#`) and blank lines return None."""
    line = line.rstrip("\n")
    if not line or line.startswith("#"):
        return None
    match = LINE_RE.match(line)
    if not match:
        return None
    return f"{match.group(1)}-{match.group(2)}", match.group(3), match.group(4), match.group(5).strip()


def newest_transcript(output_dir: Path | None = None) -> Path | None:
    candidates = sorted((output_dir or OUTPUT_DIR).glob("live_transcript_2*.txt"))
    return candidates[-1] if candidates else None


def follow_transcript(
    path: Path, stop_after_idle: float | None = None, from_start: bool = True,
    poll: float | None = None, stop_event: "threading.Event | None" = None,
):
    """Yield `(stamp, speaker, language, text)` from a transcript file as `live_transcribe.py` writes it.

    Tailing, not an in-process callback, is the D19 seam: the recorder is the
    irreplaceable artifact and must not share a process with a network call, the reasoning
    layer can attach or die mid-interview without touching the call, and a finished
    transcript replays through the identical code path.

    `stop_event` (#607 app mode) lets a manager end the tail cleanly when the recorder is
    stopped and a *new* transcript file will follow — it is checked only between lines, so a
    line already read is always yielded. `None` keeps the CLI/replay path byte-identical.
    """
    interval = settings.TRANSCRIPT_POLL_SECONDS if poll is None else poll
    with open(path, "r", encoding="utf-8") as handle:
        if not from_start:
            handle.seek(0, 2)
        idle = 0.0
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            line = handle.readline()
            if not line:
                if stop_after_idle is not None and idle >= stop_after_idle:
                    return
                time.sleep(interval)
                idle += interval
                continue
            idle = 0.0
            parsed = parse_transcript_line(line)
            if parsed is not None:
                yield parsed


@dataclass
class Controls:
    """Live, thread-safe switches the dashboard app (#607) flips while the ambient loop runs.

    The loop reads these at each fire decision, so a toggle takes effect on the next question
    without restarting anything. With `controls=None`, run_ambient uses its fixed `backend`/
    `model` args and always fires — the CLI and replay paths are byte-identical.

    `backend` maps the UI's suggestion-source switch: "local" = local-only Ollama, "cloud" =
    "local + api" (the BYOK Claude egress, opt-in and announced by llm_client — SI1/D14).
    """

    suggestions_on: bool = True
    backend: str = "local"
    model: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def snapshot(self) -> tuple[bool, str, str]:
        with self._lock:
            return self.suggestions_on, self.backend, self.model

    def set_suggestions(self, on: bool) -> None:
        with self._lock:
            self.suggestions_on = bool(on)

    def set_backend(self, backend: str, model: str = "") -> None:
        with self._lock:
            self.backend, self.model = backend, model


def run_ambient(
    bundle: ContextBundle, path: Path, backend: str, model: str,
    suggestion_language: str | None = None, stop_after_idle: float | None = None,
    from_start: bool = True, questions_only: bool | None = None, limit: int = 0,
    answer_speaker: str | None = None, gate: SalienceGate | None = None,
    sink: Callable[[dict], None] | None = None,
    controls: "Controls | None" = None, stop_event: "threading.Event | None" = None,
) -> int:
    """The ambient loop (D12): every transcript line in, a suggestion out when the
    trigger policy fires AND the salience gate agrees (D23). Returns the number of
    suggestions produced; the trigger-vs-gate split is logged and printed at the end.

    `sink` (#322/D18) receives the same decisions as a structured dict — one `line` event per
    transcript line and one `gate` event per D20-triggered question — so the dashboard renders
    exactly what this loop decided rather than re-deriving it. It is the loop's only concession
    to having a UI: with `sink=None` the CLI path is unchanged.
    """
    only_questions = settings.FIRE_ON_QUESTIONS_ONLY if questions_only is None else questions_only
    answer_speaker = (answer_speaker or settings.ANSWER_SPEAKER).lower()

    def emit(**payload: object) -> None:
        if sink is None:
            return
        try:
            sink(payload)
        except Exception:  # a broken consumer must never take down the interview
            logger.exception("ambient event sink raised — continuing")

    if gate is None:
        gate = SalienceGate(bundle, is_question=looks_like_question)
    if gate.active:
        print(f"  {gate.describe()}", flush=True)
        gate.warm()  # pay the client/model cost now, not on the first question of the call
    prefill_bundle(bundle, backend, model)  # cache the bundle prefix so question 1 streams at once
    history: list[str] = []
    fired = 0
    triggered = 0   # survived D20 — what the loop WOULD have fired before the gate
    gated = 0       # dropped by D23
    gate_ms: list[float] = []
    last_fire = 0.0
    # Constructed without the seam when there is no consumer, so a test double or any other
    # substitute for the runner needs no signature change to keep working (#322).
    runner = SuggestionRunner(on_event=sink) if sink is not None else SuggestionRunner()
    for stamp, speaker, language, text in follow_transcript(
        path, stop_after_idle=stop_after_idle, from_start=from_start, stop_event=stop_event
    ):
        who = speaker or "them"  # an untagged line is the interviewer (see parse_transcript_line)
        lang_note = f" ({language})" if language else ""
        print(f"\n[{stamp}] {who}{lang_note}: {text}", flush=True)
        # Emitted BEFORE any filtering: the dashboard's transcript is what was said, not what
        # the copilot chose to answer. A `you:` line and a gated-out question both still render.
        emit(kind="line", stamp=stamp, speaker=who, language=language, text=text,
             tagged=speaker is not None)
        # History carries the speaker label so the model knows which prior turns were the
        # interviewer's and which were the candidate's own (G9/#326). A skipped `you:` turn
        # still enters history — it is context the copilot should not repeat, just not answer.
        history.append(f"{SPEAKER_LABELS[who]}: {text}")
        history[:] = history[-settings.SUGGESTION_HISTORY_LINES:]

        # #607 app mode: the live switches. Read once per line. When suggestions are OFF the
        # line + meter still flow (emitted above) — only the trigger/gate/fire work is skipped,
        # so nothing touches a model or the GPU. `backend`/`model` are read live so the
        # "local + api" switch takes effect on the very next question.
        fire_backend, fire_model = backend, model
        if controls is not None:
            suggestions_on, fire_backend, fire_model = controls.snapshot()
            if not suggestions_on:
                continue

        # G9/#326: never answer the candidate's own turns. "any" restores channel-blind firing.
        if answer_speaker != "any" and who != answer_speaker:
            logger.info("segment skipped by speaker filter (speaker=%s, answering %s): %r", who, answer_speaker, text[:60])
            continue

        if only_questions and not looks_like_question(text):
            logger.info("segment skipped by trigger policy (not a question): %r", text[:60])
            continue
        triggered += 1

        # D23: the trigger says "a question", the gate says "worth a suggestion". Ordered
        # this way round on purpose — the free rule culls first, so the gate only ever runs
        # on what survived it. A gate failure fires (SALIENCE_FAIL_OPEN); see salience.py.
        verdict = gate.evaluate(text)
        if verdict.latency_ms:
            gate_ms.append(verdict.latency_ms)
        if not verdict.fire:
            gated += 1
            print(f"  [gate] dropped — {verdict.log_line()}", flush=True)
            logger.info("segment dropped by salience gate (%s): %r", verdict.log_line(), text[:60])
            # D23: a dropped question produces NO suggestion on screen. It is reported only as
            # a counter, so the user can see the gate is working without reading a non-answer.
            emit(kind="gate", stamp=stamp, fire=False, detail=verdict.log_line())
            continue
        if gate.active:
            logger.info("segment passed salience gate (%s)", verdict.log_line())
        # `text`/`language` ride along so a consumer (the D32 Q&A pairer, wired as a make_sink
        # consumer — D34) can bind the fired question straight off this event, rather than
        # inferring "the last them: line".
        emit(kind="gate", stamp=stamp, fire=True, detail=verdict.log_line(),
             text=text, language=language)

        since = time.monotonic() - last_fire
        # The cooldown does NOT apply while a suggestion is still streaming: a genuinely new
        # question must be able to supersede the one being written, or the copilot spends the
        # interview one question behind.
        if last_fire and since < settings.SUGGESTION_COOLDOWN_SECONDS and not runner.busy:
            logger.info("segment skipped: %.1fs into the %.1fs cooldown", since, settings.SUGGESTION_COOLDOWN_SECONDS)
            # NOT a gate event. The cooldown is a different reason for a blank panel and
            # counting it as a D23 drop puts a false number on screen — measured: the
            # `--no-salience` replay reported "2 dropped" with the gate switched OFF.
            emit(kind="skip", stamp=stamp, reason="cooldown",
                 detail=f"{since:.1f}s into the {settings.SUGGESTION_COOLDOWN_SECONDS:.0f}s cooldown")
            continue
        runner.start(
            stamp=stamp,
            bundle=bundle, segment=text, history=history[:-1],
            suggestion_language=suggestion_language or bundle.suggestion_language,
            spoken_language=language,  # the question's own language (match mode answers in it)
            backend=fire_backend, model=fire_model,
            fired_because="question" if only_questions else "every segment",
        )
        last_fire = time.monotonic()
        fired += 1
        if limit and fired >= limit:
            break
    runner.drain(timeout=settings.REASONING_TIMEOUT_SECONDS)
    if gate.active:
        median = sorted(gate_ms)[len(gate_ms) // 2] if gate_ms else 0.0
        summary = (f"salience gate: {triggered} question(s) passed the D20 trigger -> "
                   f"{triggered - gated} fired, {gated} dropped (median {median:.0f} ms/decision)")
        print(f"\n  {summary}", flush=True)
        logger.info(summary)
    return fired


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _selftest_heuristic(fixtures: Path) -> int:
    """Measure the trigger rule against labelled fixtures. No model, no GPU, no tokens."""
    cases = json.loads(fixtures.read_text(encoding="utf-8"))["cases"]
    tp = fp = fn = tn = 0
    misses: list[str] = []
    for case in cases:
        predicted = looks_like_question(case["text"])
        expected = bool(case["is_question"])
        if predicted and expected:
            tp += 1
        elif predicted and not expected:
            fp += 1
            misses.append(f"  FALSE POSITIVE [{case['lang']}] {case['text']}")
        elif not predicted and expected:
            fn += 1
            misses.append(f"  FALSE NEGATIVE [{case['lang']}] {case['text']}")
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(f"trigger heuristic on {len(cases)} labelled lines ({fixtures.name})")
    print(f"  TP {tp}  FP {fp}  FN {fn}  TN {tn}")
    print(f"  precision {precision:.2f}  recall {recall:.2f}  F1 {f1:.2f}")
    for line in misses:
        print(line)
    return 0


def _selftest_salience(fixtures: Path, session: str, backend: str | None,
                       model: str | None, threshold: float | None) -> int:
    """Score the D23 gate against labelled turns, the way `--selftest-heuristic` scores D20.

    Exits non-zero below the recorded baseline so a prompt or model change that quietly
    costs recall is caught. **The labels are IN-SAMPLE** — these 24 turns are the same ones
    the judge prompt was chosen against, exactly as D20's fixtures were. Treat the numbers
    as a regression guard, not an out-of-sample estimate.
    """
    doc = json.loads(fixtures.read_text(encoding="utf-8"))
    cases = doc["cases"]
    bundle = load_bundle(session)
    gate = SalienceGate(bundle, backend=backend, model=model, threshold=threshold,
                        enabled=True, is_question=looks_like_question)
    print(f"salience gate on {len(cases)} labelled turns ({fixtures.name})")
    print(f"  {gate.describe()}")
    print(f"  source: {doc['source']}")
    gate.warm()
    tp = fp = fn = tn = 0
    latencies: list[float] = []
    misses: list[str] = []
    for case in cases:
        verdict = gate.evaluate(case["text"])
        latencies.append(verdict.latency_ms)
        expected = bool(case["salient"])
        if verdict.fire and expected:
            tp += 1
        elif verdict.fire and not expected:
            fp += 1
            misses.append(f"  FALSE POSITIVE {case['stamp']} ({verdict.log_line()}) — {case['why']}")
        elif expected:
            fn += 1
            misses.append(f"  FALSE NEGATIVE {case['stamp']} ({verdict.log_line()}) — {case['why']}")
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    latencies.sort()
    median = latencies[len(latencies) // 2] if latencies else 0.0
    p90 = latencies[int(len(latencies) * 0.9)] if latencies else 0.0
    print(f"  TP {tp}  FP {fp}  FN {fn}  TN {tn}")
    print(f"  precision {precision:.2f}  recall {recall:.2f}  F1 {f1:.2f}")
    print(f"  fires {tp + fp}/{len(cases)} (the ungated trigger fires all {len(cases)})")
    print(f"  gate latency median {median:.0f} ms  p90 {p90:.0f} ms")
    for line in misses:
        print(line)
    print(f"  CAVEAT: {doc['caveat']}")

    floors = doc.get("baseline", {}).get(gate.backend)
    if not floors:
        print(f"  no recorded baseline for backend {gate.backend!r} — not gating on it")
        return 0
    failures = [
        f"{name} {value:.2f} < baseline {floor:.2f}"
        for name, value, floor in (
            ("precision", precision, floors["min_precision"]),
            ("recall", recall, floors["min_recall"]),
            ("F1", f1, floors["min_f1"]),
        )
        if value < floor - 1e-9
    ]
    if failures:
        print("  REGRESSION: " + "; ".join(failures))
        return 1
    print("  OK — at or above the recorded baseline")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--session", help="session id under scripts/inputs/sessions/ (or a path)")
    parser.add_argument("--text", help="one-shot: suggest for this transcript segment and exit")
    parser.add_argument("--watch", action="store_true", help="follow the newest live transcript in scripts/outputs/")
    parser.add_argument("--follow", help="follow this transcript file as it grows")
    parser.add_argument("--replay", help="read a finished transcript through the same seam")
    parser.add_argument("--suggestion-language", choices=("match", "en", "pl"), help="override SUGGESTION_LANGUAGE ('match' = answer in the question's language; default from settings)")
    parser.add_argument("--backend", choices=("local", "cloud"), help="override REASONING_BACKEND")
    parser.add_argument("--model", help="override the backend's model")
    parser.add_argument("--all-segments", action="store_true", help="fire on every segment, not only questions (G6 comparison)")
    parser.add_argument("--answer-speaker", choices=("them", "you", "any"), help="whose turns to answer (default: settings.ANSWER_SPEAKER = 'them', the interviewer only)")
    parser.add_argument("--limit", type=int, default=0, help="stop after N suggestions (0 = unlimited)")
    parser.add_argument("--wait-seconds", type=float, default=0.0, help="with --watch: wait this long for a transcript to appear")
    parser.add_argument("--idle-timeout", type=float, help="stop after this many seconds with no new line")
    parser.add_argument("--selftest-heuristic", action="store_true", help="measure the trigger rule against fixtures; no model call")
    parser.add_argument("--fixtures", default=str(PROJECT_ROOT / "tests" / "fixtures" / "question_fixtures.json"))
    parser.add_argument("--selftest-salience", action="store_true", help="measure the D23 salience gate against labelled turns (needs the local backend); non-zero on regression")
    parser.add_argument("--salience-fixtures", default=str(PROJECT_ROOT / "tests" / "fixtures" / "salience_fixtures.json"))
    parser.add_argument("--salience-backend", choices=("llm", "embed", "off"), help="override SALIENCE_BACKEND ('llm' = one-word YES/NO on the resident model; 'embed' = the measured-and-rejected cosine route)")
    parser.add_argument("--salience-model", help="override SALIENCE_MODEL (default: the local suggestion model, so the gate costs no extra VRAM)")
    parser.add_argument("--salience-threshold", type=float, help="override SALIENCE_THRESHOLD (embed backend only)")
    parser.add_argument("--no-salience", action="store_true", help="disable the D23 gate; every detected question fires (pre-#386 behaviour)")
    args = parser.parse_args()

    if args.selftest_heuristic:
        sys.exit(_selftest_heuristic(Path(args.fixtures)))
    if args.selftest_salience:
        salience_fixtures = Path(args.salience_fixtures)
        if not salience_fixtures.is_file():
            print(
                f"salience self-test skipped: {salience_fixtures.name} is a private, in-sample "
                "fixture (a real interview transcript) and is not shipped with this repo. "
                "Point --salience-fixtures at your own labelled set to run it."
            )
            sys.exit(0)
        sys.exit(_selftest_salience(
            salience_fixtures, args.session or "example_ai_engineer",
            args.salience_backend, args.salience_model, args.salience_threshold,
        ))
    if not args.session:
        parser.error("--session is required (or use --selftest-heuristic / --selftest-salience)")

    run_id = f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"  # TRK
    bundle = load_bundle(args.session)
    for warning in bundle.warn_lines():
        print(f"  {warning}", flush=True)

    backend = resolve_backend(args.backend)
    model = args.model or model_for(backend)
    target = args.suggestion_language or bundle.suggestion_language
    print(announce_backend(backend, model), flush=True)
    print(
        f"  session {bundle.session_id} | transcript {bundle.spoken_language} -> suggestions {target} "
        f"| trigger: {'questions only' if not args.all_segments and settings.FIRE_ON_QUESTIONS_ONLY else 'every segment'}",
        flush=True,
    )
    logger.info("run %s START | backend=%s model=%s | session=%s", run_id, backend, model, bundle.session_id)

    try:
        if args.text:
            _, resolved = resolve_languages(bundle, args.text, target)  # "match" -> the text's language
            print(f"\n--- SUGGESTION [{resolved}] (--text) ---", flush=True)
            result = suggest(
                bundle, args.text, suggestion_language=target, backend=backend, model=model,
                fired_because="--text", on_token=lambda p: print(p, end="", flush=True),
            )
            print(f"\n[{result.reply.cost_line()}]")
            fired = 1
        else:
            if args.follow or args.replay:
                path = Path(args.follow or args.replay)
            else:
                deadline = time.monotonic() + args.wait_seconds
                path = newest_transcript()
                while path is None and time.monotonic() < deadline:
                    time.sleep(0.25)
                    path = newest_transcript()
                if path is None:
                    logger.error("no live_transcript_*.txt in %s — start live_transcribe.py first", OUTPUT_DIR)
                    sys.exit(2)
            if not path.is_file():
                logger.error("transcript not found: %s", path)
                sys.exit(2)
            print(f"  following {path}", flush=True)
            gate = SalienceGate(
                bundle, backend=args.salience_backend, model=args.salience_model,
                threshold=args.salience_threshold,
                enabled=False if args.no_salience else None,
                is_question=looks_like_question,
            )
            fired = run_ambient(
                bundle, path, backend=backend, model=model, suggestion_language=target, gate=gate,
                stop_after_idle=args.idle_timeout if args.replay is None else (args.idle_timeout or 1.0),
                questions_only=not args.all_segments,
                limit=args.limit,
                answer_speaker=args.answer_speaker,
            )
    except BackendUnavailable:
        logger.exception("reasoning run failed")
        sys.exit(1)

    logger.info("run %s END | %d suggestion(s)", run_id, fired)
    print(f"\n=== {fired} suggestion(s) ===")


if __name__ == "__main__":
    main()
