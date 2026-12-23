# Forward test

The design in this repository was committed after a first full run, as the
[README timeline](../README.md#timeline) shows. A design chosen after seeing results can fit them by
luck. This test guards against that: it applies the design, unchanged, to meetings that had not
happened when it was frozen.

The test has been active since 23 December 2026. It covers every scheduled FOMC meeting from
1 January 2027 to 31 December 2028.

## What is frozen

The tag `forward-test-2027` fixes `config_fomc.yaml` (SHA-256
`f2a6a94294b66c9f041e741b2a63371d3e376fab145074a10e80ba8f4b85d262`), the model code under `src/` and
`fomc_phrases/`, the stance codes and the guidance patterns.

Code needed to collect new inputs is added in separate commits. The diff of `src/`, `fomc_phrases/`
and `config_fomc.yaml` against the tag will be reported with the result, and any change to them is
reported as a deviation.

## Procedure

1. Take the statement text from the Federal Reserve Board's press release.
2. Compute the path surprise with the frozen `pit_text.ingest.gss` code, from the first USMPD release
   that contains the meeting. Earlier events keep their committed values.
3. Leave the existing guidance patterns and stance codes as they are. Code each new guidance change
   by the [rule below](#coding-guidance-changes).
4. Refit each model on all events available before the meeting, exactly as in the historical run, and
   score it once.

The primary outcome is ΔR² for the signed path surprise, for each of the six configured measures
(ChronoBERT, TF-IDF, LDA, revival, novelty and the contaminated benchmark). It is pooled over all
forward events, with the same block bootstrap.

## Coding guidance changes

This rule was adopted on 23 December 2026, before any forward meeting.

If a scheduled statement matches no pattern, add one pattern for its guidance sentence to
`controls.guidance_regimes` in `fomc_phrases/config.yaml`. Every earlier statement must keep its
regime.

If the regime differs from the previous statement's, add one row to
`fomc_phrases/data/manual/guidance_transitions.csv`. The code is `tighter`, `looser` or `ambiguous`,
relative to the previous statement. A switch between two known patterns also counts as a change. Judge
it on the new statement; it does not inherit the code of an earlier switch. If the regime is the
same, the code is `none`.

The coder may use the statement, earlier statements, and the existing patterns and codes. The coder
may not use prices or yields, news or commentary, the press conference, the minutes, or any forecast
or score from this repository. The note in the row says who coded it, a person or a named model, and
any exposure to the market reaction.

Push the pattern and the code to GitHub within seven days of the statement, and before anyone
downloads a USMPD release that contains the meeting or computes its surprise.

A pushed code is final. If a code is late, or was made with excluded information, the meeting stays
in the test and the result is also reported without it.

Patterns and codes added under this rule are listed with the result. They are not further deviations.

## Deviations so far

All three were made before any forward meeting.

### 23 December 2026: wording

This page was reworded to read more plainly. No rule, date or number changed. The
[earlier wording](https://github.com/aarushbathula/fomc-statement-text/blob/36ff1d7/docs/forward-test.md)
is in the history.

### 23 December 2026: the coding rule

Step 3 used to read: "Guidance patterns and stance codes are not edited. A statement that matches no
pattern is coded as no guidance change." The frozen code could not do that. It stops when a scheduled
statement matches no pattern, and when a guidance change has no row in `guidance_transitions.csv`.

The old step also gave no code for a switch between known patterns. And 60 of the 66 past changes
used wording not seen before, so the benchmark would have missed most changes. The rule above
replaces it. No code changed.

### 22 December 2026: code review

A routine code review and clean-up changed five files after the tag:

- `src/pit_text/ingest/surprises.py` rejects blank or infinite target and path values.
- `src/pit_text/config.py` drops the phrase table from the synthetic smoke run.
- `src/pit_text/cli.py` writes probes of selected vintages to separate files.
- `fomc_phrases/Makefile` and `fomc_phrases/README.md`: `distclean` keeps tracked files.

No model, feature or stance code changed.
