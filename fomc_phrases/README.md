# fomc_phrases: phrase reuse and revival in FOMC statements

This pipeline measures how much of each FOMC statement is new language, how much is
carried over from the last meeting, and how much brings back phrases that had dropped
out for a while. It uses no downloaded models. Apart from `make fetch`, which
downloads the 1994-1999 statements from FRASER once, it runs offline.

```bash
make fetch      # once: download the 20 FRASER 1994-1999 statements (only networked step)
make all        # load -> clean -> phrase history -> measures -> plots -> merge, then tests
make test       # tests only
make distclean  # delete untracked generated files (inside this directory only)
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

It also reads `data/external/fraser/`, which holds 1994-1999 statements from
FRASER (St. Louis Fed). They are used as **history only**; see
[its README](data/external/fraser/README.md):

| file | used for |
|---|---|
| `meetings_1994_1999.csv` | all 58 FOMC meetings and telephone conferences 1994-1999: calendar, meeting type, and which ones have a statement (20) |
| `statements/<YYYY-MM-DD>.txt` | the 20 statement texts, fetched by `make fetch` (git-ignored) |
| `download_log.csv` | URL, HTTP status, bytes, sha256 and fetch time for each text |

## Pipeline

| step | module | output |
|---|---|---|
| 0. load and audit | `load.py` | `data/processed/statements.parquet` (date, meeting_type, raw_text, release_date, source_file), `outputs/coverage_report.md` |
| 1. clean | `clean.py` | `data/processed/sentences.parquet`, `outputs/stripped_log.csv`, `outputs/stripped_summary.csv` |
| 2. phrase history | `phrases.py`, `text.py` | `data/processed/tokens.parquet`, `data/processed/ngram_history.parquet` |
| 3. measures | `measures.py` | `outputs/measures.csv`, `outputs/revived_phrases.csv` |
| 4. plots | `plots.py` | `outputs/figures/*.svg` |
| 5. merge | `merge.py` | `outputs/merged_fomc.csv`, `outputs/merge_report.md` |

### 0. Meeting type and coverage

The source repeats a scheduled meeting's minutes on every conference call that
those minutes cover. Within one minutes release, the row whose date matches the
meeting named in the minutes header is the scheduled meeting. Any statement that
is not on a scheduled-meeting date is classed **unscheduled**. `calendar.overrides`
in the config corrects the one case this rule gets wrong (2020-03-15, the emergency
meeting held in place of the scheduled March 17-18 meeting).

Results (details in `outputs/coverage_report.md`):

- Outcome period: 227 statements, 2000-02-02 to 2026-10-28, 214 scheduled and 13
  unscheduled. There are no gaps: every year has all of its scheduled meetings (8 a
  year, except 2020 with 7 and 2026 with 7 so far, since Dec 9 is still ahead).
- History only (FRASER): 20 statements from 1994-02-04 to 1999-12-21, 18 scheduled
  and 2 telephone conferences (1994-04-18, 1998-10-15). Of the 48 scheduled meetings
  in 1994-1999, 30 issued no statement. That is expected: before 2000 the FOMC issued
  a statement mainly when it changed policy (and, from May 1999, its bias). 1999 has 6
  statements; the February and March 1999 meetings issued none.
- No duplicate dates and no duplicate texts.
- Ten statements are re-dated to the day they became public (`calendar.date_corrections`).
  The raw files are untouched and the original date is kept as `source_date`:
  - 2008-08-08 is a source typo for the 2008-08-05 meeting.
  - Four 2009 meetings were dated on their first day rather than their second.
  - Five unscheduled actions were dated on the call rather than the announcement
    (2007-08-16, 2008-01-21, 2008-03-10, 2008-10-07, and 2019-10-04, released 2019-10-11).

### 1. Cleaning

1. Normalise unicode (dashes, quotes, non-breaking spaces).
2. **Line rules** (`cleaning.line_rules`) remove whole raw lines: "For immediate
   release", "Release Date:", web-page navigation, "Implementation Note issued …",
   related-release headlines, and the 2026 "approved the following statement … by a
   N-M vote:" preamble.
3. **Prefix rules** (`cleaning.prefix_rules`) cut lead-ins that the hard-wrapped
   pre-2000 texts glue onto the first policy sentence ("The Federal Reserve released the
   following statement after today's … meeting:", "… announced the following policy
   actions:"). The rest of the sentence is kept.
4. Reflow the paragraphs and split them into sentences. The splitter is rule-based
   and protects abbreviations (`U.S.`, `Jr.`, `St.`), middle initials and decimals.
5. **Sentence rules** (`cleaning.sentence_rules`) remove sentences:
   - the voting record and alternate-member notes;
   - the reasons given for dissents;
   - discount-rate request lists ("approved the requests submitted by the Boards of
     Directors of the Federal Reserve Banks of …") and the discount-rate definition;
   - media contacts, "more information … website", and the Desk technical-note
     sentence;
   - PDF link lists and fragments with no sentence-final punctuation.
6. **Span rules** (`cleaning.span_rules`) remove the Desk directive that
   2019-10-11 and 2020-03-23 quote in full. Its lead-in sentence ("…the following
   domestic policy directive:") is removed by a sentence rule.

Each removed piece is written to `outputs/stripped_log.csv` as (date, stage, rule,
text). `outputs/stripped_summary.csv` gives counts per statement. Result across all 247
statements: 3,004 sentences kept, 868 pieces removed. "In a related action, the Board of Governors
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
  Before this change, 30 Oct 2019 (after the 11 Oct repo announcement) scored 0.94
  revived after 1–4 meetings; it now scores 0.96 reused from the previous meeting and 0
  revived. Other options: `exclude` (drop unscheduled statements) and `history` (the
  old behaviour).
- `history_meetings` is the number of scheduled statements before t. A dormancy of d
  needs at least d + 1 of them, so `measures.csv` adds `observable_<bin>` flags. With
  the FRASER history, Feb 2000 already has 18 scheduled statements behind it, so every
  bin is observable over the whole outcome period. Without it, 13+ would only become
  observable at 2001-11-06.
- Statements before `sequence.outcome_start` (2000-01-01) build the history but get no
  rows in `measures.csv` or `revived_phrases.csv`. **Pre-2000 the clock counts
  statements, not meetings**: the 30 scheduled meetings without a statement do not
  advance it. For example, a phrase used on 1997-03-25 and again on 1998-09-29 has
  dormancy 0 ("recent"), because no statement was issued between them, although 11
  scheduled meetings were held. For phrases last used before 2000, dormancy is therefore
  a lower bound in meetings. From May 1999 on, every scheduled meeting has a statement,
  so the two clocks agree.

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
| `<m>_dev`, `<m>_z` | era-normalised versions of each measure (see below) |

`share_new + share_recent + Σ share_revived_* = 1` for every meeting. All shares use
**all** distinct n-grams as the denominator, not only the revived ones. A statement
with no history before it is flagged `is_first`: every n-gram in it is new by
construction, so plots leave it out. "Recent" and "previous" always mean the previous
scheduled statement.

**Era normalisation.** Statements became far more templated over time: the median
`share_new` at scheduled meetings is 0.30 under Greenspan and 0.08 under Powell. For
every measure in `normalise.measures`, `measures.csv` adds:
- `<m>_dev`: m minus the mean of the last `normalise.window` (16, about two years)
  scheduled statements strictly before t;
- `<m>_z`: that deviation divided by the same window's s.d.

The window never includes t or anything later, and it never includes unscheduled
statements; an unscheduled statement is compared with the scheduled ones before it.
Rows with fewer than `min_periods` (8) earlier values get NaN.

Each Chair's median `share_new_z` lies between −0.47 and −0.26 for Greenspan, Bernanke,
Yellen and Powell, so the era level is gone. (Medians sit below zero because the
measures are right-skewed.) Two things to watch:
- **Use `_dev` before `_z` for the revival bins.** In quiet stretches the rolling s.d.
  is tiny, so small spikes become very large z-scores. For example, 13+ revival of
  0.02 in June 2001 gives z = 5.6.
- **Normalising raises revival's overlap with dissimilarity.** Detrended 13+ revival
  correlates 0.49 with detrended `tfidf_dissim_prev` at scheduled meetings, against
  0.25 for the raw series. Part of the raw independence came from the two series
  drifting differently across eras. Within an era, revival and dissimilarity move
  together more than the raw numbers suggest.

`chair` is in every row for era fixed effects as an alternative.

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
that bin becomes observable. `outputs/figures/overview_normalised.svg` stacks the
`_dev` series, with a zero line at the trailing mean. Hovering a point shows its date,
type, Chair and value. The charts are hand-written SVG
because matplotlib is not installed and nothing could be downloaded. They follow
the viewer's light or dark mode.

**Chair after Powell:** no local file names the successor (the voting lists stop after
2026-04-29). The `Warsh` entry in `chairs` was supplied by hand and starts 2026-05-16,
the day after Powell's term ended; no 2026 meeting falls between those dates.

### 4a. Policy-decision controls (`outputs/controls.csv`)

Read from the cleaned statement text by `controls.py`:

| column | definition |
|---|---|
| `target_lower`, `target_upper` | announced target (equal before the 2008-12-16 range) |
| `rate_change_bps` | change in `target_upper` from the previous statement of either type; 2008-12-16 is -75 by this convention |
| `guidance_regime` | first matching pattern in `controls.guidance_regimes` |
| `guidance_change` | 1 if the regime differs from the last statement that had one |
| `stance_change` | `none` / `tighter` / `looser` / `ambiguous` direction of that change |

Rate changes are checked against the stated move and verb wherever the text gives them.
Directions are coded with a note each (drafted by the author and an LLM in two passes), in `data/manual/guidance_transitions.csv`;
the build fails unless that table lists exactly the changes the patterns find. The codes
are a judgment call and the patterns were written with the whole sample in view.
Balance-sheet decisions (QE, taper, runoff) are not controlled for.

### 5. Merge with surprises (`outputs/merged_fomc.csv`)

`make merge` left-joins `measures.csv` to the parent repo's point-in-time GSS factors
(`../data/surprises/fomc_gss_pit.csv`, written by `pit-text fomc-gss`) on the day of public
release, one row per statement. `in_sample` marks scheduled statements with a surprise
(214 of 214). `outputs/merge_report.md` lists everything unmatched.

The 2019-10-11 statement has no surprise: USMPD's event is timed 2019-10-04 11:00, a week
before the release date in our source, so its window misses the release. USMPD's
2020-03-19, 2020-03-31 and 2020-08-27 events have no statement text here.

## Tests

- `tests/test_clean.py`: the sentence splitter (initials, abbreviations, quotes);
  removal and logging of each boilerplate type; the directive span rule; a
  hard-wrapped FRASER text with a lead-in prefix.
- `tests/test_dormancy.py`: new, recent and revived classification; dormancy
  counting and bin edges (1, 4, 5, 12, 13); no look-ahead; unscheduled statements
  scored without entering the history; TF-IDF "previous" skipping them; shares summing
  to 1; tokeniser masks and lemmatiser; n-gram windows.

## Caveats

- **Pre-2000 history is sparse.** It has 20 statements over six years, mostly at policy
  changes, and their style is different ("Chairman Alan Greenspan announced today…",
  "degree of pressure on reserve positions"). Revivals of pre-2000 phrases (499 rows in
  `revived_phrases.csv`) are real, but the dormancy of phrases first used before 2000
  counts statements, not meetings. Filter on `prior_use_date` if that matters.
- Lemmatisation is heuristic. Check the `tokens` vs `lemmas` columns in
  `data/processed/tokens.parquet` and extend `lemma_keep` / `lemma_irregular` as
  needed.
- Unscheduled statements (2007-08, 2008-03, 2010-05 swap lines, 2019-10-11) are
  different documents and still score high on `share_new` and `tfidf_dissim_prev`.
  They no longer affect any other statement's scores. Filter on `meeting_type` before
  you pool them.
- Raw novelty drifts with era; use the `_dev` / `_z` columns or Chair fixed effects
  (see "Era normalisation"). `share_new` correlates 0.88 with `tfidf_dissim_prev` raw
  and 0.86 detrended, so it adds little beyond the Ehrmann-Talmi control. The revival
  bins overlap less, but detrending raises 13+ revival's correlation from 0.25 to 0.49.
- In 2000-2001 the trailing window still contains the sparse, differently worded
  pre-2000 statements, so the baseline is off there. For example,
  `share_revived_1_4_dev` sits below zero through 2000-2001. Consider dropping the
  first two years of the `_dev` / `_z` series or setting `outcome_start` later.
- Generated parquet files under `data/processed/` are git-ignored, following the
  parent repo's rule against committing data. The derived outputs in `outputs/` are
  committed so they can be audited.
