# fomc_phrases: phrase reuse and revival in FOMC statements

This pipeline measures how much of each FOMC statement is new language, how much is
carried over from the last meeting, and how much brings back phrases that had dropped
out for a while. It runs entirely offline on the statements already in this repo and
uses no downloaded models.

```bash
make all        # load -> clean -> phrase history -> measures -> plots, then tests
make test       # tests only
make distclean  # delete generated files (inside this directory only)
```

By default it uses the parent project's virtualenv (`../.venv`: pandas, pyarrow,
scikit-learn, PyYAML, pytest). To use another interpreter, run `make all PY=/path/to/python`.
Every parameter is in [config.yaml](config.yaml).

## Input

The pipeline reads `../data/raw/fomc_statements/` and never writes to it:

| file | used for |
|---|---|
| `text/<YYYY-MM-DD>.txt` | raw statement text, one file per statement (227 files) |
| `statements.csv` | release dates; text cross-checked against the `.txt` files (identical up to whitespace) |
| `source_communications.csv` | minutes, whose headers give the meeting calendar used for meeting type and gaps |

Source: `vtasca/fed-statement-scraping` (see `SOURCE.txt` there).

## Pipeline

| step | module | output |
|---|---|---|
| 0. load and audit | `load.py` | `data/processed/statements.parquet` (date, meeting_type, raw_text, release_date, source_file), `outputs/coverage_report.md` |
| 1. clean | `clean.py` | `data/processed/sentences.parquet`, `outputs/stripped_log.csv`, `outputs/stripped_summary.csv` |
| 2. phrase history | `phrases.py`, `text.py` | `data/processed/tokens.parquet`, `data/processed/ngram_history.parquet` |
| 3. measures | `measures.py` | `outputs/measures.csv`, `outputs/revived_phrases.csv` |
| 4. plots | `plots.py` | `outputs/figures/*.svg` |

### 0. Meeting type and coverage

The source repeats a scheduled meeting's minutes on every conference call that
those minutes cover. Within one minutes release, the row whose date matches the
meeting named in the minutes header is the scheduled meeting. Any statement that
is not on a scheduled-meeting date is classed **unscheduled**. `calendar.overrides`
in the config corrects the one case this rule gets wrong (2020-03-15, the emergency
meeting held in place of the scheduled March 17-18 meeting).

Results (details in `outputs/coverage_report.md`):

- 227 statements, 2000-02-02 to 2026-10-28: 214 scheduled, 13 unscheduled.
- From 2000 on, every year has all of its scheduled meetings: 8 a year, except 2020
  with 7 and 2026 with 7 so far (Dec 9 is still ahead).
- **Gap: all of 1999 is missing.** The source starts in 2000. The 1999 calendar in
  config.yaml was entered by hand and could not be checked against a local source.
  Not every 1999 meeting had a statement anyway.
- No duplicate dates and no duplicate texts.
- Dating quirks, kept as the source has them and listed in the report:
  - 2008-08-08 is the 2008-08-05 meeting.
  - Four 2009 meetings are dated on their first day rather than their second.
  - Some unscheduled actions are dated on the day of the call rather than the
    announcement (2008-01-21 was announced on 2008-01-22).
  - 2019-10-04 was released on 2019-10-11.

### 1. Cleaning

1. Normalise unicode (dashes, quotes, non-breaking spaces).
2. **Line rules** (`cleaning.line_rules`) remove whole raw lines: "For immediate
   release", "Release Date:", web-page navigation, "Implementation Note issued …",
   related-release headlines, and the 2026 "approved the following statement … by a
   N-M vote:" preamble.
3. Reflow the paragraphs and split them into sentences. The splitter is rule-based
   and protects abbreviations (`U.S.`, `Jr.`, `St.`), middle initials and decimals.
4. **Sentence rules** (`cleaning.sentence_rules`) remove sentences:
   - the voting record and alternate-member notes;
   - the reasons given for dissents;
   - discount-rate request lists ("approved the requests submitted by the Boards of
     Directors of the Federal Reserve Banks of …") and the discount-rate definition;
   - media contacts, "more information … website", and the Desk technical-note
     sentence;
   - PDF link lists and fragments with no sentence-final punctuation.
5. **Span rules** (`cleaning.span_rules`) remove the Desk directive that
   2019-10-04 and 2020-03-23 quote in full. Its lead-in sentence ("…the following
   domestic policy directive:") is removed by a sentence rule.

Each removed piece is written to `outputs/stripped_log.csv` as (date, stage, rule,
text). `outputs/stripped_summary.csv` gives counts per statement. Result: 2,915
sentences kept, 734 pieces removed. "In a related action, the Board of Governors
approved a … discount rate" is **kept**, because it is policy content.

### 2. Phrase history

- Tokens are lowercased. Numbers become `<num>` and month names become `<month>`
  ("since the Committee met in `<month>`"), so the measures track wording rather than
  numbers. Possessive `'s` is dropped and punctuation is ignored. Both masks can be
  switched off in the config.
- **Lemmatisation** is rule-based: suffix rules plus an irregular-forms table. A
  candidate lemma is accepted only if that word form appears somewhere in the
  corpus, so "continued" becomes "continue" but "need" is left alone.
  `text.lemma_keep` lists words to leave as they are (incoming, timing, housing,
  measured, …). The vocabulary check uses the whole corpus. That only affects how a
  surface form is normalised; the history itself is strictly backward-looking.
- 3- to 5-grams (`ngrams.n_min`, `ngrams.n_max`) are taken **within sentences**.
  Each statement is the set of its distinct n-grams.
- For every (meeting t, n-gram g) the table records:
  - `first_use_date`: date of the first meeting that used g;
  - `last_prior_use_date`: the last meeting before t that used g;
  - `n_prior_uses`: the number of earlier meetings that used g;
  - `dormancy`: the number of meetings since that last use in which g was **not**
    used. 0 means g was used at the previous meeting.

  Each n-gram is then classed:
  - **new**: never used before;
  - **recent**: dormancy ≤ `recent_max_dormancy` (default 0);
  - **revived**: anything else, binned by `dormancy_bins` (1–4, 5–12, 13+).
- **Only scheduled statements form the history** (`sequence.unscheduled: score_only`).
  The dormancy clock counts scheduled statements. An unscheduled statement is scored
  against the scheduled history before it as a separate event, but its phrases never
  enter the history. So the scheduled meeting after it is compared with the previous
  *scheduled* statement, and a return to the usual template is not counted as revival.
  Before this change, 30 Oct 2019 (after the 4 Oct repo announcement) scored 0.94
  revived after 1–4 meetings; it now scores 0.96 reused from the previous meeting and 0
  revived. Other options: `exclude` (drop unscheduled statements) and `history` (the
  old behaviour).
- `history_meetings` is the number of scheduled statements before t. A dormancy of d
  needs at least d + 1 of them, so `measures.csv` adds `observable_<bin>` flags. With
  history starting in Feb 2000, the 13+ bin is first observable at 2001-11-06.

### 3. Measures (`outputs/measures.csv`, one row per meeting)

| column | definition |
|---|---|
| `share_new` | never-before-used n-grams / distinct n-grams in the statement |
| `share_recent` | n-grams also used at the previous meeting / distinct n-grams |
| `share_revived_1_4`, `_5_12`, `_13p` | revived n-grams in each dormancy bin / distinct n-grams |
| `share_revived` | sum of the revived bins |
| `tfidf_dissim_prev` | 1 − cosine(TF-IDF(t), TF-IDF(previous scheduled statement)) on the cleaned, lemmatised text |
| `in_history` | true for statements that build the history (scheduled) |
| `history_meetings` | scheduled statements before t |
| `observable_<bin>` | whether t has enough history for that bin's lower edge |

`share_new + share_recent + Σ share_revived_* = 1` for every meeting. All shares use
**all** distinct n-grams as the denominator, not only the revived ones. A statement
with no history before it is flagged `is_first`: every n-gram in it is new by
construction, so plots leave it out. "Recent" and "previous" always mean the previous
scheduled statement.

The TF-IDF measure is a one-step baseline in the style of Ehrmann and Talmi (2020).
With `tfidf.idf: expanding` (the default), the IDF is fitted on the scheduled
statements before t plus t itself, so there is no look-ahead. Set it to `full` for the
in-sample version. Unigrams are the default (`tfidf.ngram_range`).

`outputs/revived_phrases.csv` has one row per revival: ngram, n, dormancy, bin,
prior use date, revival date, the reviving statement's meeting type, first use date,
and number of prior uses.

### 4. Plots

`outputs/figures/<measure>.svg` holds one chart per measure, and
`outputs/figures/overview.svg` holds all of them stacked. Chair terms (`chairs` in
the config) are shaded. The line joins scheduled statements only; unscheduled ones
are hollow rings off the line. A dashed line on each revived-bin panel marks where
that bin becomes observable. Hovering a point shows its date, type, Chair and value. The charts are hand-written SVG
because matplotlib is not installed and nothing could be downloaded. They follow
the viewer's light or dark mode.

**Chair after Powell:** no local file names the successor (the voting lists stop after
2026-04-29). The `Warsh` entry in `chairs` was supplied by hand and starts 2026-05-16,
the day after Powell's term ended; no 2026 meeting falls between those dates.

## Tests

- `tests/test_clean.py`: the sentence splitter (initials, abbreviations, quotes);
  removal and logging of each boilerplate type; the directive span rule.
- `tests/test_dormancy.py`: new, recent and revived classification; dormancy
  counting and bin edges (1, 4, 5, 12, 13); no look-ahead; shares summing to 1;
  tokeniser masks and lemmatiser; n-gram windows.

## Caveats

- **No pre-2000 history.** Nothing earlier than 2000 exists locally. To give the
  long-dormancy bins history from 1994, put `<YYYY-MM-DD>.txt` statements in a folder
  and list it under `paths.extra_history_dirs`. Statements before
  `sequence.outcome_start` (2000-01-01) build the history but get no output rows. They
  count as scheduled unless listed in `calendar.overrides`, so add the intermeeting
  moves there. Before 2000 the Fed issued statements mostly when policy changed, so the
  pre-2000 clock would count statements rather than meetings.
- Lemmatisation is heuristic. Check the `tokens` vs `lemmas` columns in
  `data/processed/tokens.parquet` and extend `lemma_keep` / `lemma_irregular` as
  needed.
- Unscheduled statements (2007-08, 2008-03, 2010-05 swap lines, 2019-10-04) are
  different documents and still score high on `share_new` and `tfidf_dissim_prev`.
  They no longer affect any other statement's scores. Filter on `meeting_type` before
  you pool them.
- Raw novelty drifts with era: the median `share_new` at scheduled meetings is about
  0.3 under Greenspan and 0.08 under Powell. Normalise against a rolling baseline or
  add era controls before regressing on it. `share_new` also correlates 0.88 with
  `tfidf_dissim_prev`; the revived bins are far less correlated with it (13+: 0.15).
- Generated parquet files under `data/processed/` are git-ignored, following the
  parent repo's rule against committing data. The derived outputs in `outputs/` are
  committed so they can be audited.
