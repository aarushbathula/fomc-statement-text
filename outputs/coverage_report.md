# Coverage report: local FOMC statements

- History-only statements (before `sequence.outcome_start`, from `extra_history_dirs` or the main source): **0** - none available locally, so the phrase history starts with the first statement in 2000
- Outcome statements: **227** (214 scheduled, 13 unscheduled)
- Date range: **2000-02-02 to 2026-10-28**
- Calendar checked against: scheduled meetings parsed from the minutes headers in `source_communications.csv` (2000 on) plus a hand-entered, unverified 1999 list in config.yaml; window 1999-01-01 to 2026-10-28.

## Per year

| year | statements | scheduled | unscheduled | scheduled meetings in calendar |
|---|---|---|---|---|
| 1999 | 0 | 0 | 0 | 8 |
| 2000 | 8 | 8 | 0 | 8 |
| 2001 | 11 | 8 | 3 | 8 |
| 2002 | 8 | 8 | 0 | 8 |
| 2003 | 8 | 8 | 0 | 8 |
| 2004 | 8 | 8 | 0 | 8 |
| 2005 | 8 | 8 | 0 | 8 |
| 2006 | 8 | 8 | 0 | 8 |
| 2007 | 10 | 8 | 2 | 8 |
| 2008 | 11 | 8 | 3 | 8 |
| 2009 | 8 | 8 | 0 | 8 |
| 2010 | 9 | 8 | 1 | 8 |
| 2011 | 8 | 8 | 0 | 8 |
| 2012 | 8 | 8 | 0 | 8 |
| 2013 | 8 | 8 | 0 | 8 |
| 2014 | 8 | 8 | 0 | 8 |
| 2015 | 8 | 8 | 0 | 8 |
| 2016 | 8 | 8 | 0 | 8 |
| 2017 | 8 | 8 | 0 | 8 |
| 2018 | 8 | 8 | 0 | 8 |
| 2019 | 9 | 8 | 1 | 8 |
| 2020 | 10 | 7 | 3 | 7 |
| 2021 | 8 | 8 | 0 | 8 |
| 2022 | 8 | 8 | 0 | 8 |
| 2023 | 8 | 8 | 0 | 8 |
| 2024 | 8 | 8 | 0 | 8 |
| 2025 | 8 | 8 | 0 | 8 |
| 2026 | 7 | 7 | 0 | 7 |

## Unscheduled statements

- 2001-01-03: conference call folded into another meeting's minutes
- 2001-04-18: conference call folded into another meeting's minutes
- 2001-09-17: conference call folded into another meeting's minutes
- 2007-08-10: conference call folded into another meeting's minutes
- 2007-08-16: conference call folded into another meeting's minutes
- 2008-01-21: conference call folded into another meeting's minutes
- 2008-03-10: conference call folded into another meeting's minutes
- 2008-10-07: conference call folded into another meeting's minutes
- 2010-05-09: conference call folded into another meeting's minutes
- 2019-10-04: conference call folded into another meeting's minutes
- 2020-03-03: conference call folded into another meeting's minutes
- 2020-03-15: config override
- 2020-03-23: no minutes of its own

## Gaps: scheduled meetings with no statement

- 1999-02-03 (1999 calendar entered by hand, not verified locally)
- 1999-03-30 (1999 calendar entered by hand, not verified locally)
- 1999-05-18 (1999 calendar entered by hand, not verified locally)
- 1999-06-30 (1999 calendar entered by hand, not verified locally)
- 1999-08-24 (1999 calendar entered by hand, not verified locally)
- 1999-10-05 (1999 calendar entered by hand, not verified locally)
- 1999-11-16 (1999 calendar entered by hand, not verified locally)
- 1999-12-21 (1999 calendar entered by hand, not verified locally)

The source starts in February 2000, so all of 1999 is missing. In 1999 the FOMC did not yet issue a statement after every meeting (that began in 2000), so some 1999 meetings had no statement at all. Which 1999 statements exist cannot be checked without a source that is not available locally.

Upcoming scheduled meetings listed in the source (not gaps): 2026-12-09, 2027-01-27, 2027-03-17, ...

## Duplicates and date checks

- Duplicate dates: none
- Identical texts (after whitespace normalisation): none
- Statements 3 days apart or less: 2007-08-07 & 2007-08-10
- .txt vs statements.csv: 0 txt-only, 0 csv-only, 0 with different text after whitespace normalisation
- Release date differs from meeting date: 2019-10-04 released 2019-10-11
- Source dates the meeting 2008-08-08, but its minutes header says 2008-08-05 (kept the source date)
- Source dates the meeting 2009-03-17, but its minutes header says 2009-03-18 (kept the source date)
- Source dates the meeting 2009-08-11, but its minutes header says 2009-08-12 (kept the source date)
- Source dates the meeting 2009-09-22, but its minutes header says 2009-09-23 (kept the source date)
- Source dates the meeting 2009-12-15, but its minutes header says 2009-12-16 (kept the source date)

Dates are as the source gives them. For some unscheduled actions that is the day of the call, not the public announcement (e.g. 2008-01-21 was announced on 2008-01-22).
