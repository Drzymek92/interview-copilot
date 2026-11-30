"""Deterministic honesty-draft rules over the user's own CV (fw:D2, #2069 Part B — no model).

`duration_clash_drafts(cv_text, reference_date)` finds a CV's own "N years" claims that its dated
history does not back — e.g. a cover letter's "the last two years building LLM applications" while the
only dated LLM-related entry starts in 2025. Each clash becomes a draft `{claim, truth, cv_evidence}`
shaped like an LLM honesty draft; `generate_context.draft_honesty` adds it to the SIDECAR as
`source: "rule"`, pending, for the user to accept / edit / reject (D22 — never auto-accepted).

The rule, in order:
1. **Duration claims** — "N years", "N+ years", "the last N years", "over N years", "N-year", and Polish
   "N lat/lata/roku", "ostatnie N lata", "ponad N lat", "półtora roku"; N is a numeral (1–40, decimals
   allowed) or a number word 1–10 (en + pl, incl. Polish case forms). "… ago / old / temu" is not a claim.
2. **Dated history entries** — ranges (`2020 – 2022`, `2020-06 → 2021-12`, `Jul 2024 – Present`,
   `03/2021 – obecnie`), `since / from / od <date>`, and a standalone date (`In 2025 moved …` → ongoing
   to the reference date — the generous reading). Dates: `YYYY`, `YYYY-MM`, `MM/YYYY`, `MM.YYYY`,
   `<month name> YYYY` (en + pl). Full dates (`2026-08-28`, `28.08.2026`) are note dates, not history.
   Year-only dates resolve to 1 July (the midpoint, ±0.5 year); month dates to the 1st (start) or the
   end of the month (end); "present / obecnie / now" and any later date resolve to the reference date.
   An entry's TEXT is its dated sentence plus the undated lines after it (up to the next dated
   sentence, a blank line or a heading), plus the undated heading line right above it.
3. **Linking** — a claim links to an entry when (a) the claim sits inside that entry, (b) both mention
   the same TOPIC from the small vocabulary below (stem prefixes), or (c) they share a distinctive
   content word (≥ 4 letters, compared on its first 6, not a stop/generic CV word).
4. **Clash** — claimed years > years spanned by the UNION of the linked entries + `TOLERANCE_YEARS`
   (0.5). No linked dated entry → no row (never guess). `claim` = the CV's own clause + "(N years of
   <topic>)"; `truth` = "<topic> since <year> per the dated history (≈N years), not N years — say
   "since <year>" …"; `cv_evidence` = the earliest linked entry's dated sentence, VERBATIM (so
   `guard_drafts` passes it). The wording is measured, not cosmetic: without the CV's clause and the
   "say …" instruction the accepted row still let the 14b say "over two years" (W3c, 3/3 → 0/3).
Stdlib only; pure functions; nothing is written here. Details + measurements: `generate_context.md`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

TOLERANCE_YEARS = 0.5
MAX_RULE_ROWS = 4
_YEAR_DAYS = 365.25
_MAX_CLAIM_YEARS = 40.0

# -- duration claims ---------------------------------------------------------------------------
_NUMBER_WORDS = {
    # en
    "one": 1, "a": 1, "an": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10,
    # pl (nominative + common case forms)
    "jeden": 1, "jednego": 1, "jednym": 1, "półtora": 1.5, "poltora": 1.5,
    "dwa": 2, "dwóch": 2, "dwoch": 2, "dwu": 2, "dwoma": 2,
    "trzy": 3, "trzech": 3, "trzema": 3, "cztery": 4, "czterech": 4, "czterema": 4,
    "pięć": 5, "piec": 5, "pięciu": 5, "sześć": 6, "sześciu": 6, "siedem": 7, "siedmiu": 7,
    "osiem": 8, "ośmiu": 8, "dziewięć": 9, "dziewięciu": 9, "dziesięć": 10, "dziesięciu": 10,
}
_SINGULAR_ONLY = {"a", "an"}                       # "a year", never "a years"
_NUM = r"\d{1,2}(?:[.,]\d)?|" + "|".join(sorted((re.escape(w) for w in _NUMBER_WORDS), key=len, reverse=True))
_UNIT = r"years?|yrs?|lat(?:a|ach)?|roku|rok"
_MOD = (r"over|more\s+than|nearly|almost|about|around|some|the\s+(?:last|past)|last|past|"
        r"ponad|przeszło|blisko|około|ok\.|prawie|ostatnie|ostatnich|przez|od")
_DURATION = re.compile(
    rf"(?<![\w-])(?:(?P<mod>{_MOD})\s+)?(?P<num>{_NUM})\s*(?P<plus>\+)?(?:\s+|-)(?:(?:full|whole)\s+)?"
    rf"(?P<unit>{_UNIT})(?![\w])(?:\s*,?\s*(?:and\s+|i\s+)?(?P<months>\d{{1,2}})\s+(?:months?|mies\w*))?"
    rf"(?!\s+(?:ago|old|later|earlier|temu|później|wcześniej))",
    re.IGNORECASE,
)
# "*not* two years", "less than 3 years", "niecałe dwa lata" — a disclaimer, not a claim.
_NEGATED = re.compile(r"(?:\bnot|\bnie|\bnever|\bless\s+than|\bunder|\bmniej\s+niż|\bniecałe|\bniespełna)"
                      r"[\s*_]*$", re.IGNORECASE)

# -- dates -------------------------------------------------------------------------------------
_MONTHS = {
    1: r"jan(?:uary)?|sty(?:czeń|cznia|czen)?", 2: r"feb(?:ruary)?|lut(?:y|ego)?",
    3: r"mar(?:ch|zec|ca)?", 4: r"apr(?:il)?|kwi(?:ecień|etnia|ecien)?", 5: r"may|maj(?:a)?",
    6: r"june?|cze(?:rwiec|rwca)?", 7: r"july?|lip(?:iec|ca)?", 8: r"aug(?:ust)?|sie(?:rpień|rpnia|rpien)?",
    9: r"sep(?:t(?:ember)?)?|wrz(?:esień|eśnia|esien)?", 10: r"oct(?:ober)?|paź(?:dziernik|dziernika)?|paz",
    11: r"nov(?:ember)?|lis(?:topad|topada)?", 12: r"dec(?:ember)?|gru(?:dzień|dnia|dzien)?",
}
_MONTH_NAME = "|".join(f"(?:{alts})" for alts in _MONTHS.values())
_YEAR = r"(?:19[5-9]\d|20\d\d)"
_DATE = (rf"(?:(?:{_MONTH_NAME})\.?\s+{_YEAR}"            # Jul 2024 / lipiec 2024
         rf"|(?<![\d.])(?:0?[1-9]|1[0-2])\s*[/.]\s*{_YEAR}"  # 03/2021, 3.2021 (not 28.08.2026)
         rf"|{_YEAR}\s*[-/.]\s*(?:0[1-9]|1[0-2])(?![\d])(?!\s*[-/.]\s*\d)"   # 2022-01 (not 2026-08-28)
         rf"|{_YEAR})")
_PRESENT = (r"present|now|today|current(?:ly)?|ongoing|date|obecnie|teraz|nadal|dziś|dzis|dzisiaj|"
            r"aktualnie|chwili\s+obecnej|teraźniejszość")
_SEP = r"\s*(?:–|—|-|→|->|=>|\bto\b|\btill\b|\buntil\b|\bdo\b)\s*"
_DATE_ONLY = re.compile(rf"(?<![\w/.-])(?P<d>{_DATE})(?![\w]|[-/.]\d)", re.IGNORECASE)
_RANGE = re.compile(
    rf"(?<![\w/.-])(?P<a>{_DATE}){_SEP}(?:(?P<b>{_DATE})|(?P<now>{_PRESENT}))(?![\w]|[-/.]\d)",
    re.IGNORECASE,
)
_FULL_DATE = re.compile(rf"{_YEAR}\s*-\s*\d\d\s*-\s*\d\d|\b\d{{1,2}}\s*[./]\s*\d{{1,2}}\s*[./]\s*{_YEAR}")

# -- linking vocabulary ------------------------------------------------------------------------
# Topic -> stem prefixes (a token matches when it starts with a stem; short stems match exactly).
TOPICS: dict[str, tuple[str, ...]] = {
    "LLM / GenAI work": ("llm", "genai", "generative", "gpt", "chatgpt", "rag", "retrieval", "langchain",
                         "llamaindex", "prompt", "embedding", "vector", "chatbot", "agentic", "nlp",
                         "transformer", "openai", "ollama", "anthropic", "search", "wyszukiw", "semantic",
                         "językow", "jezykow"),
    "machine learning": ("ml", "machine", "maszynow", "pytorch", "tensorflow", "scikit", "sklearn",
                         "neural", "deep"),
    "Python": ("python", "django", "flask", "fastapi", "pandas", "numpy", "pydantic", "pytest"),
    "data analysis": ("analy", "analiz", "analit", "sql", "statist", "statyst", "looker", "tableau",
                      "dashboard", "kpi", "bigquery"),
    "cloud": ("aws", "azure", "gcp", "cloud", "chmur", "kubernetes", "docker", "sagemaker", "ecs"),
    "team leadership / management": ("manag", "lead", "kierow", "zarządz", "zarzadz", "coordinat",
                                     "koordyn", "mentor"),
    "backend development": ("backend", "back-end", "api", "microservice", "mikroserw"),
    "software development": ("software", "developer", "programmer", "programming", "programist", "engineer", "inżynier",
                             "inzynier", "coding"),
}
_STOP = set("""
a an the and or of in on at to for with by from as is are was were be been being this that these those it its
i me my we our you your he she they them their has have had having do does did not no but so if then than
also about over more than into out up down per via while when where which who whom what how all any each
other such only own same very can will just
years year yrs yr experience experienced work worked working works job jobs role roles team teams company
companies project projects last past spent spend building built build including include included used use
using daily production application applications solution solutions system systems service services client
clients customer customers employee employees business internal development develop developed developing
professional commercial hands-on hands various several many multiple across within based level present
now current currently since until today ongoing new led lead including etc complete completed degree
study studies studied months month time total remote hybrid onsite full part

lat lata roku rok oraz ale lub dla przez przy jest są był była było byli jako także też jego jej ich nie
się sie od do na w we z ze za po o u to ten ta te tym tej tego który która które których doświadczenie
doswiadczenie pracy praca pracuję pracuje pracowałem pracowałam projekt projekty projektów zespół zespole
firmie firma ostatnie ostatnich ponad około prawie obecnie nadal
""".split())
_TOKEN = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+(?=[\"'“(]?[A-ZĄĆĘŁŃÓŚŹŻ0-9])")
_HEADING = re.compile(r"^\s*(?:#{1,6}\s|\*\*[^*].*\*\*\s*$|__[^_].*__\s*$)")
_BULLET = re.compile(r"^\s*(?:[-*•·–]\s+|\d+[.)]\s+)")


@dataclass
class _Sentence:
    line: int
    text: str                 # verbatim slice of the CV line (stripped of surrounding whitespace)
    spans: list[tuple[date, date]] = field(default_factory=list)
    heading: bool = False
    blank_before: bool = False


@dataclass
class _Entry:
    sentence: _Sentence
    text_parts: list[str]
    spans: list[tuple[date, date]]

    @property
    def text(self) -> str:
        return " ".join(self.text_parts)

    @property
    def start(self) -> date:
        return min(s for s, _ in self.spans)


# -- parsing helpers -----------------------------------------------------------------------------
def _month_of(name: str) -> int | None:
    low = name.casefold().rstrip(".")
    for number, alts in _MONTHS.items():
        if re.fullmatch(alts, low, re.IGNORECASE):
            return number
    return None


def _parse_date(text: str, as_end: bool, ref: date) -> date | None:
    """A date token → a calendar date: month precision → 1st (start) / month end (end); year only →
    1 July; anything after `ref` → `ref`."""
    raw = text.strip()
    found: date | None = None
    if m := re.fullmatch(rf"(?P<y>{_YEAR})\s*[-/.]\s*(?P<m>\d{{1,2}})", raw):
        year, month = int(m["y"]), int(m["m"])
    elif m := re.fullmatch(rf"(?P<m>\d{{1,2}})\s*[/.]\s*(?P<y>{_YEAR})", raw):
        year, month = int(m["y"]), int(m["m"])
    elif m := re.fullmatch(rf"(?P<name>[^\W\d_]+)\.?\s+(?P<y>{_YEAR})", raw):
        year, month = int(m["y"]), _month_of(m["name"]) or 0
    elif re.fullmatch(_YEAR, raw):
        year, month = int(raw), 0
    else:
        return None
    if month == 0:
        found = date(year, 7, 1)
    elif not 1 <= month <= 12:
        return None
    elif as_end:
        found = (date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1))
    else:
        found = date(year, month, 1)
    return min(found, ref)


def _dated_spans(sentence: str, ref: date) -> list[tuple[date, date]]:
    """All history spans in one sentence: ranges first, then `since/od <date>` and standalone dates
    (both read as ongoing to `ref`). Full note dates are masked out first."""
    masked = _FULL_DATE.sub(lambda m: " " * len(m.group(0)), sentence)
    spans: list[tuple[date, date]] = []
    for m in _RANGE.finditer(masked):
        start = _parse_date(m["a"], False, ref)
        end = ref if m["now"] else _parse_date(m["b"], True, ref)
        if start and end and end >= start:
            spans.append((start, end))
        masked = masked[:m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
    for m in _DATE_ONLY.finditer(masked):
        start = _parse_date(m["d"], False, ref)
        if start and start <= ref:
            spans.append((start, ref))
    return spans


def _logical_lines(cv_text: str) -> list[tuple[int, str, bool, bool]]:
    """Hard-wrapped lines re-joined: `(first line no, text, is_heading, blank_before)`. A blank line, a
    heading or a bullet starts a new logical line; a heading is always its own. The joined text differs
    from the CV only in whitespace, which `guard_drafts` already collapses."""
    out: list[list] = []
    blank, after_heading = True, False
    for number, line in enumerate(cv_text.splitlines()):
        if not line.strip():
            blank = True
            continue
        heading = bool(_HEADING.match(line))
        if heading or blank or after_heading or _BULLET.match(line) or not out:
            out.append([number, line.strip(), heading, blank])
        else:
            out[-1][1] += " " + line.strip()
        blank, after_heading = False, heading
    return [tuple(item) for item in out]


def _split_sentences(cv_text: str, ref: date) -> list[_Sentence]:
    out: list[_Sentence] = []
    for number, line, heading, blank in _logical_lines(cv_text):
        pieces = [line] if heading else _SENTENCE_END.split(line)
        for i, piece in enumerate(pieces):
            text = piece.strip()
            if text:
                out.append(_Sentence(number, text, _dated_spans(text, ref), heading, blank and i == 0))
    return out


def _entries(sentences: list[_Sentence]) -> tuple[list[_Entry], dict[int, _Entry]]:
    """Group sentences into dated entries; returns the entries and sentence-index → entry."""
    entries: list[_Entry] = []
    owner: dict[int, _Entry] = {}
    current: _Entry | None = None
    for i, s in enumerate(sentences):
        if s.blank_before or (s.heading and not s.spans):
            current = None
        if s.spans:
            parts = [s.text]
            prev = sentences[i - 1] if i else None
            if prev is not None and prev.heading and not prev.spans and not s.blank_before:
                parts.insert(0, prev.text)                   # "### Role — Company" above "Jul 2024 – Present"
            current = _Entry(s, parts, list(s.spans))
            entries.append(current)
        elif current is not None:
            current.text_parts.append(s.text)
        if current is not None:
            owner[i] = current
    return entries, owner


def _tokens(text: str) -> list[str]:
    return [t.casefold() for t in _TOKEN.findall(text)]


def _stem_hit(token: str, stem: str) -> bool:
    return token == stem if len(stem) <= 3 else token.startswith(stem)


def _topics(text: str) -> set[str]:
    words = {piece for tok in _tokens(text) for piece in (tok, *tok.split("-"))}
    return {topic for topic, stems in TOPICS.items() if any(_stem_hit(w, s) for w in words for s in stems)}


def _content_stems(text: str) -> dict[str, str]:
    """Distinctive words → {6-char stem: word as written}; stop/generic words and short words dropped."""
    out: dict[str, str] = {}
    for word in _TOKEN.findall(text):
        for piece in (word, *word.split("-")):
            low = piece.casefold()
            if len(low) >= 4 and low not in _STOP and low not in _NUMBER_WORDS and _month_of(low) is None:
                out.setdefault(low[:6], piece)
    return out


def _union_years(spans: list[tuple[date, date]]) -> float:
    merged: list[list[date]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum((end - start).days for start, end in merged) / _YEAR_DAYS


def _claim_number(m: re.Match) -> float | None:
    """The claimed years (months added as twelfths), or None for a non-claim (negated, "a years", 0)."""
    raw = m["num"].casefold()
    if raw in _SINGULAR_ONLY and not re.fullmatch(r"year|yr|rok|roku", m["unit"].casefold()):
        return None
    if _NEGATED.search(m.string[:m.start()]):
        return None
    value = _NUMBER_WORDS.get(raw)
    if value is None:
        try:
            value = float(raw.replace(",", "."))
        except ValueError:
            return None
    value = float(value) + (int(m["months"]) / 12 if m["months"] else 0.0)
    return round(value, 2) if 0 < value <= _MAX_CLAIM_YEARS else None


_CLAUSE_END = re.compile(r"[,;:.!?()\[\]—–]|\s-\s")
_CLAUSE_MAX_WORDS = 14


def normalise_words(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def _claim_clause(sentence: str, m: re.Match) -> str:
    """The claim as the CV words it: from the duration phrase to the end of its clause (first comma,
    semicolon, bracket or dash after it), at most `_CLAUSE_MAX_WORDS` words, markdown emphasis dropped."""
    tail = sentence[m.end():]
    stop = _CLAUSE_END.search(tail)
    text = (m.group(0) + (tail[:stop.start()] if stop else tail)).replace("*", "").replace("_", " ")
    return " ".join(text.split()[:_CLAUSE_MAX_WORDS]).strip()


def _years_text(value: float) -> str:
    return f"{value:g} year" + ("" if value == 1 else "s")


# -- the rule ------------------------------------------------------------------------------------
def find_duration_claims(cv_text: str) -> list[dict]:
    """Every "N years" claim: `{years, plus, phrase, sentence}` (phrase/sentence verbatim)."""
    claims: list[dict] = []
    for s in _split_sentences(cv_text, date.today()):
        for m in _DURATION.finditer(s.text):
            years = _claim_number(m)
            if years is not None:
                claims.append({"years": years, "plus": bool(m["plus"]), "phrase": m.group(0).strip(),
                               "sentence": s.text})
    return claims


def find_dated_entries(cv_text: str, reference_date: date | None = None) -> list[dict]:
    """Every dated history entry: `{evidence (verbatim dated sentence), text, start, end, years}`."""
    ref = reference_date or date.today()
    entries, _ = _entries(_split_sentences(cv_text, ref))
    return [{"evidence": e.sentence.text, "text": e.text, "start": e.start,
             "end": max(end for _, end in e.spans), "years": round(_union_years(e.spans), 2)} for e in entries]


def duration_clash_drafts(cv_text: str, reference_date: date | None = None,
                          max_rows: int = MAX_RULE_ROWS) -> list[dict]:
    """The deterministic duration-clash rule (module docstring). Returns raw drafts
    `{claim, truth, cv_evidence, detail}`; `detail` holds the numbers the row was built from."""
    ref = reference_date or date.today()
    sentences = _split_sentences(cv_text or "", ref)
    entries, owner = _entries(sentences)
    if not entries:
        return []
    rows: list[dict] = []
    seen: set[tuple] = set()
    for index, s in enumerate(sentences):
        for m in _DURATION.finditer(s.text):
            claimed = _claim_number(m)
            if claimed is None:
                continue
            claim_topics, claim_stems = _topics(s.text), _content_stems(s.text)
            linked: list[_Entry] = []
            labels: list[str] = []
            for entry in entries:
                shared_topics = claim_topics & _topics(entry.text)
                shared_words = [w for stem, w in claim_stems.items() if stem in _content_stems(entry.text)]
                if owner.get(index) is entry or shared_topics or shared_words:
                    linked.append(entry)
                    labels += sorted(shared_topics) or shared_words[:1]
            if not linked:
                continue                                    # no dated entry to compare with — never guess
            spanned = _union_years([span for e in linked for span in e.spans])
            if claimed <= spanned + TOLERANCE_YEARS:
                continue
            earliest = min(linked, key=lambda e: e.start)
            key = (claimed, earliest.sentence.text)
            if key in seen:
                continue
            seen.add(key)
            topic = " / ".join(dict.fromkeys(labels)) or "this work"
            plus = "+" if m["plus"] else ""
            mod = (m["mod"] or "").strip().casefold()
            lead = {"over": "over ", "more than": "more than ", "ponad": "over ", "przeszło": "over "}.get(mod, "")
            said = _years_text(round(claimed, 1)).replace(" year", f"{plus} year", 1)
            # The CV's own wording leads the claim (it is what a question will echo); the normalised
            # "N years of <topic>" follows so the row also reads on its own.
            clause = _claim_clause(s.text, m)
            claim = f"{lead}{said} of {topic}"
            if normalise_words(clause) != normalise_words(m.group(0)):
                claim = f"{clause} ({claim})"
            since = earliest.start.year
            truth = (f"{topic[0].upper()}{topic[1:]} since {since} per the dated history "
                     f"(≈{_years_text(round(spanned, 1))}), not {lead}{said} — say \"since {since}\", "
                     f"never \"{lead}{said}\".")
            rows.append({"claim": claim, "truth": truth, "cv_evidence": earliest.sentence.text,
                         "detail": {"claimed_years": claimed, "dated_years": round(spanned, 2),
                                    "reference_date": ref.isoformat(), "linked_entries": len(linked),
                                    "claim_sentence": s.text}})
            if len(rows) >= max_rows:
                return rows
    return rows
