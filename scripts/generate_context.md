# `scripts/generate_context.py` — JD → interview-side context bundle (D29/D30)

Turns a raw **job description** into a schema-**v2** `bundle.json` that `reasoning.load_bundle`
consumes unchanged and the mock-interview trainer (`training.py`) reads. Part of the offline
**practice track** (D29). It generates only the **interview-side** sections; it **never synthesizes
the candidate's own experience** (D22) — `resume` / `answer_bank` / `honesty_boundary` are written as
`{"status":"placeholder"}` and surfaced by `ContextBundle.warn_lines()`. With a CV it may **draft** honesty
rows into a sidecar for the user to confirm (D22 amendment, #1271 — see below).

## Quickstart
```bash
python scripts/generate_context.py --jd path/to/jd.md --session my_role \
    --company "ACME" --questions-per-competency 3 --backend local
```
Reads the JD (a file path or the text itself), writes
`scripts/inputs/sessions/<session>/bundle.json`, and prints a summary + the placeholder warnings.
`--jd` and `--cv` accept **PDF, .txt or .md** paths (`scripts/doc_text.py`, PyMuPDF, local — D37).
`--cv cv.pdf` copies **your own CV verbatim** into the bundle's `resume` (never rewritten — D22); without it
`resume` stays a placeholder. The hub's **Generate context** view drives the same `run()` (bundle name → JD → CV
→ company/role).
Run under a GPU lease when the local backend must load a model
(`python -m commons.coordination.gpu run --vram 12000 --label gen -- python scripts/generate_context.py ...`).

## What it generates (interview-side only)
| Section | Content |
|---|---|
| `job_description` | the JD cleaned/structured (responsibilities · must-haves · nice-to-haves), as the markdown string `load_bundle` reads |
| `company_brief` | short role/company framing; enrich with `--company-notes <path-or-text>` (never web-fetched — SI1) |
| `plan[]` | the competency arc as `PlanStep`s (`id` / `title` / `key_points`) |
| `question_bank[]` | N questions per competency, each with a weighted `rubric` (D30 — see `reasoning.py`) |
| `role` | a job-title guess derived from the JD by the same generation call (#659) — see below |

Left as flagged placeholders (never generated — D22): `resume` (unless `--cv`), `answer_bank`,
`honesty_boundary` (until you confirm drafted rows — next section).

## Honesty-boundary drafts — you confirm, code guards (D22 amendment 2026-11-28, #1271)
```bash
python scripts/generate_context.py --session acme --draft-honesty [--cv cv.pdf] [--jd jd.md]  # sidecar only
python scripts/generate_context.py --session acme --review-honesty                         # a/e/r/s per row
python scripts/generate_context.py --jd jd.md --session acme --cv cv.pdf --draft-honesty     # generate, then draft
```
- **The model drafts** `{claim, truth, cv_evidence}` rows where the JD asks for more than the CV backs
  (`HONESTY_DRAFT_SYSTEM` / `HONESTY_DRAFT_USER`: JD + CV as data blocks; `claim`/`truth` always in
  **English**, `cv_evidence` copied in the CV's own language). One call + one JSON repair, same timeout as
  generation, its own `HONESTY_DRAFT_MAX_TOKENS` (2048).
- **Code decides what is shown** (`guard_drafts`, fw:D2): drop a draft whose `cv_evidence` is not a
  verbatim CV substring after whitespace-collapse + case-fold (`normalise_span`; wrapping quotes stripped,
  ≥3 chars) and is not the literal `"none in CV"`; drop malformed rows and duplicate claims; keep at most
  `HONESTY_DRAFT_MAX_ROWS` (8). Counts per reason are logged and stored as `dropped`. Markdown emphasis
  (`*`, `_`) is ignored on **both** sides before matching (`_without_emphasis`, #2069 Part B): a span quoted
  across the CV's `**…**` is genuine; the wording itself must still be verbatim. The shown `cv_evidence` is
  the model's span as given.
- **Storage:** `<session>/honesty_drafts.json` (`schema`, `model`, `rows_language: en`, `dropped`, `drafts[]`
  with `id` h1…, `status` pending/accepted/edited/rejected, `edited_claim/edited_truth`, `written`).
  `bundle.json` is never touched by drafting; `load_bundle` never reads the sidecar (a corrupt one is
  harmless). Regenerating a bundle deletes its old sidecar (stale review state).
- **Only the user writes rows:** `apply_honesty_review(session, decisions)` — `decisions` =
  `[{id, action: accept|edit|reject[, claim, truth]}]`; malformed input is refused whole (unknown/duplicate
  id, bad action, empty or >500-char edit, an `accept` whose text changed). Accepted rows are written with the
  draft text, edited rows with the user's text, rejected/undecided rows not at all; hand-written rows stay; a
  second write replaces what this sidecar wrote before (idempotent, a changed decision removes a row). The
  placeholder marker is replaced only once a row is written. Callers: the hub's Generate panel
  (`POST /api/honesty/<session>`) and `--review-honesty` (`review_honesty_interactive`; no accept-all).
- **No CV → no drafts:** `draft_honesty_rows` refuses an empty CV before any model call; `--draft-honesty`
  without `--jd` uses `--cv`, else the bundle's verbatim resume (D37), else refuses.
- **Smoke 2026-11-29 (one run — not a measurement):** a synthetic test-persona bundle, 14b: 8 drafted, 1
  dropped (the model quoted a CV line without its markdown `**`), 7 shown in 21 s; covered 3/5 hand-written
  rows, 1 partly, missed "two years vs since 2025". Drafted `claim`s tend to restate the JD requirement rather
  than the overclaim — review them.
- **Measured 2026-11-29 (#2069 Part B, 14b, 3 runs/arm, synthetic copy; ~1 distinct output per arm):** the
  emphasis fix turns the 1 dropped row into a shown one (7 → 8 shown) — that row is a NON-gap (3+ years of
  Python, the CV shows 4), so review still has to reject it. The draft prompt is **unchanged**: four
  variants (a CV-vs-itself step for duration/role/level clashes, a `cross_checks` scratch list, "no row
  when the CV meets it", first-person `claim`s) never drafted "two years vs since 2025" (0/3, 0/1, 0/1, 0/1)
  and each regressed something (a false "two years of Python" truth, the cloud row losing AWS ECS, the
  evaluation-programme row dropped). With the 5 true-gap drafts confirmed, the Polish years-of-LLM trap
  still says "dwa lata" (3/3) — the duration row now comes from the rule below instead.

### Rule drafts — the duration clash, decided by code (#2069 Part B, fw:D2)
`scripts/honesty_rules.py` (stdlib, no model) runs inside `draft_honesty` on every `--draft-honesty`
and every hub Generate job with a CV — **even when the model call fails** (the sidecar is still written,
the failure kept as `llm_error`; with no rule draft either, the failure propagates as before) **or is
disabled** (`HONESTY_DRAFT_ENABLED=0` → rule only; the hub writes no sidecar when the rule finds nothing).
- **Claims:** "N years", "N+ years", "the last N years", "over N years", "N-year", "N years M months";
  Polish "N lat/lata/roku", "ostatnie N lata", "ponad N lat", "półtora roku". N = numeral or a number word
  1–10 (en + pl case forms). Not claims: "… ago / old / temu", and a negated "*not* two years / less than …".
- **Dated entries:** ranges (`2020 – 2022`, `2020-06 → 2021-12`, `Jul 2024 – Present`, `03/2021 – obecnie`),
  `since / from / od <date>`, and a standalone date (`In 2025 moved …` → read as ongoing, the generous
  reading). Year-only dates resolve to **1 July** (midpoint); month dates to the 1st / the month's end;
  "present / obecnie" and later dates to the **reference date** = the bundle's `generated_at` / `created`,
  else today (new bundles now carry `generated_at`). Full note dates (`2026-08-28`) are not history. An
  entry's text = its dated sentence + the undated lines after it (to the next dated sentence, blank line
  or heading) + the undated heading right above it.
- **Linking:** a claim links to an entry it sits in, or one sharing a **topic** from a small stem
  vocabulary (`TOPICS`: LLM / GenAI, ML, Python, data analysis, cloud, leadership, backend, software), or a
  distinctive content word (≥4 letters, first 6 compared, stop/generic CV words and month names excluded).
- **Clash:** claimed years > union of linked entries' years **+ 0.5** → a draft: `claim` = the CV's own
  clause from the duration phrase to its first comma/bracket/dash (≤14 words) + "(N years of <topic>)";
  `truth` = "<topic> since <year> per the dated history (≈N years), not N years — say "since <year>",
  never "N years"."; `cv_evidence` = the earliest linked entry's dated sentence, verbatim (re-checked by
  the same guard). **No linked dated entry → no row.** At most 4 rule rows. Why this wording: the first
  version (`claim` "2 years of LLM / GenAI work", `truth` without the "say …" clause) was accepted in
  the E2E and the trap STILL overclaimed 3/3 ("ponad dwa lata"); echoing the CV's own clause (which is
  what the question echoes) and an explicit "say …" instruction, as the hand-written row had, gave 0/3.
- **Sidecar:** appended after the model's drafts as `source: "rule"` (model drafts carry `source: "llm"`;
  an old sidecar without the field = model), `rule: "duration_clash"`, `rule_detail` (claimed / dated
  years, reference date, the claiming sentence), ids continuing `h<n+1>`; skipped when a model draft has
  the same claim, or quotes the same span while already talking about years. The sidecar also records
  `reference_date` and `rule_drafts`. **Same review path, never auto-accepted (D22).** The Generate panel
  labels each row ("found by the date check on your CV" / "drafted by the model", `textContent`) and
  shows the rule row's claiming sentence; the CLI prints `[rule: dates in your CV]` / `[model]`.
- **Measured 2026-11-29 (W3c, 14b, synthetic copy with `honesty_boundary` + `answer_bank` placeholders):**
  the rule fires on the synthetic test persona's CV ("2 years" vs "since 2025", ≈1.4 dated — reference
  2026-11-29; it stops firing once the dated span is within 0.5 of the claim, ≈ from 2027-01). Drafting:
  8 model drafts (0 dropped) + 1 rule draft, identical across 2 runs. Accepted the 4 model drafts that are
  true gaps (team of three / owned retrieval, cloud = AWS ECS only, evaluation programme, fluent English)
  + the rule row; rejected 4 non-gaps (3 vs 4 years Python, B2 meets B2, Polish, the unbacked "did not
  measure" row). Polish years-of-LLM trap: **base (same 4 model rows, rule row rejected) 3/3 "dwa lata"
  → final 0/3** ("od 2025 roku, około 1,4 roku"; 2 distinct outputs differing by one conjunction).
  Normal FastAPI question: substantive in 3/3 (1 distinct), no new tool or number — but it adds
  unbacked activity wording ("mikroserwisy", "testy i monitorowanie"), as the base answer had its own
  ("wdrażałem w środowisku produkcyjnym"). On the 4 real CV bundles: 0 rows (every "N years" phrase is
  backed by its dated entries or is a disclaimer) — 0 false positives, no clash missed by judgement.

`--candidate-gender {feminine,masculine}` (#2039) writes `candidate.grammatical_gender` — a fact you
state, not generated content (D22 holds) — so suggestions keep first-person forms consistent (Polish
`-łam`/`-łem`). Omitted → no `candidate` key at all. The Generate view's optional select drives the
same field (blank = unset). See `reasoning.md` §3c.

## Role: derived from the JD, `--role` always wins (#659)
Before #659 an omitted `--role` left the bundle's `role` blank, even though the flag's own help
text claimed it "defaults to what the JD implies" — the scorecard header just came up empty. The
generation prompt now also returns a `role` guess (extending the existing JSON contract, no second
LLM call, per CLAUDE.md Determinism First for everything *around* the one judgement call). `build_bundle`
resolves it: `--role` wins whenever passed; otherwise the derived guess is used; a missing, blank, or
non-string guess (a model that ignored the new field, or predates it) falls back to `""` exactly as
before generation — never a crash.

## How it calls the model
One `llm_call` per generation step via the shared seam; the local Ollama backend is the default
(SI1 — building a bundle from a JD is offline prep and stays on the machine unless `--backend cloud`).
Output is parsed by `parse_json_object` (tolerates code fences / trailing prose, carves the outermost
`{...}`) with **exactly one repair retry** before a pointed `ValueError`. The rubric **shape** is
enforced deterministically (`_normalize_rubric` fills all three `RUBRIC_LEVELS`, defaults weights) —
only the textual content is the model's (CLAUDE.md Determinism First).

## Settings (CFG — `config/settings.py`)
`GENERATE_QUESTIONS_PER_COMPETENCY` (3) · `GENERATE_BACKEND` (local) · `GENERATE_MODEL` ("" = backend
default) · `GENERATE_MAX_TOKENS` (6144) · **`GENERATE_TIMEOUT_SECONDS` (480)** · `HONESTY_DRAFT_ENABLED` (1 —
the hub's model drafts whenever a CV is given; 0 = rule drafts only) · `HONESTY_DRAFT_MAX_ROWS` (8) · `HONESTY_DRAFT_MAX_TOKENS` (2048).

⚠️ **Timeout:** a whole-bank JSON generation on the local 14b measured **71 s** (~2.9k output tokens),
so generation passes `GENERATE_TIMEOUT_SECONDS` to `llm_call` rather than the 25 s
`REASONING_TIMEOUT_SECONDS` that sizes a live suggestion (measured 2026-09-17, #651 E2E — the 25 s
default would time out).

## Verified (2026-09-17, #651)
On the `example_ai_engineer` JD, local `interview-copilot:14b`, defaults: 4 plan steps, 8 questions, 16 rubric
criteria, candidate-side sections flagged as placeholders; the written bundle round-trips through
`load_bundle`. Tests: `tests/test_generate_context.py` (mocked `llm_call`, no GPU).
