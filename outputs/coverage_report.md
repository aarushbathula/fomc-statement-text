# Coverage report: local FOMC statements

- History-only statements (before `sequence.outcome_start`): **20**, 1994-02-04 to 1999-12-21
- Outcome statements: **227** (214 scheduled, 13 unscheduled)
- Date range: **2000-02-02 to 2026-10-28**
- Calendar checked against: scheduled meetings parsed from the minutes headers in `source_communications.csv` (2000 on) plus the FRASER 1994-1999 meeting list; window 1994-01-01 to 2026-10-28.

## Per year

| year | statements | scheduled | unscheduled | scheduled meetings in calendar |
|---|---|---|---|---|
| 1994 | 6 | 5 | 1 | 8 |
| 1995 | 3 | 3 | 0 | 8 |
| 1996 | 1 | 1 | 0 | 8 |
| 1997 | 1 | 1 | 0 | 8 |
| 1998 | 3 | 2 | 1 | 8 |
| 1999 | 6 | 6 | 0 | 8 |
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

- 1994-04-18: telephone conference (FRASER, history only)
- 1998-10-15: telephone conference (FRASER, history only)
- 2001-01-03: conference call folded into another meeting's minutes
- 2001-04-18: conference call folded into another meeting's minutes
- 2001-09-17: conference call folded into another meeting's minutes
- 2007-08-10: conference call folded into another meeting's minutes
- 2007-08-17: conference call folded into another meeting's minutes
- 2008-01-22: conference call folded into another meeting's minutes
- 2008-03-11: conference call folded into another meeting's minutes
- 2008-10-08: conference call folded into another meeting's minutes
- 2010-05-09: conference call folded into another meeting's minutes
- 2019-10-11: conference call folded into another meeting's minutes
- 2020-03-03: conference call folded into another meeting's minutes
- 2020-03-15: config override
- 2020-03-23: no minutes of its own

## Gaps: scheduled meetings with no statement

From 2000-01-01 (outcome period):
- none

Before 2000-01-01 (history only): 30 scheduled meetings without a statement. Before 2000 the FOMC issued a statement mainly when it changed policy (and, from May 1999, its bias), so this is expected rather than missing data. The 1994-1999 calendar and statements come from FRASER (see data/external/fraser/README.md).
- 1994: 07-06, 09-27, 12-20
- 1995: 03-28, 05-23, 08-22, 09-26, 11-15
- 1996: 03-26, 05-21, 07-03, 08-20, 09-24, 11-13, 12-17
- 1997: 02-05, 05-20, 07-02, 08-19, 09-30, 11-12, 12-16
- 1998: 02-04, 03-31, 05-19, 07-01, 08-18, 12-22
- 1999: 02-03, 03-30

Upcoming scheduled meetings listed in the source (not gaps): 2026-12-09, 2027-01-27, 2027-03-17, ...

## Duplicates and date checks

- Duplicate dates: none
- Identical texts (after whitespace normalisation): none
- Statements 3 days apart or less: 2007-08-07 & 2007-08-10
- .txt vs statements.csv: 0 txt-only, 0 csv-only, 0 with different text after whitespace normalisation
- Source dates the meeting 2008-08-08, but its minutes header says 2008-08-05
- Source dates the meeting 2009-03-17, but its minutes header says 2009-03-18
- Source dates the meeting 2009-08-11, but its minutes header says 2009-08-12
- Source dates the meeting 2009-09-22, but its minutes header says 2009-09-23
- Source dates the meeting 2009-12-15, but its minutes header says 2009-12-16

Dates corrected to the day of public release (`calendar.date_corrections`; raw files untouched):
- 2007-08-16 -> 2007-08-17
- 2008-01-21 -> 2008-01-22
- 2008-03-10 -> 2008-03-11
- 2008-08-08 -> 2008-08-05
- 2008-10-07 -> 2008-10-08
- 2009-03-17 -> 2009-03-18
- 2009-08-11 -> 2009-08-12
- 2009-09-22 -> 2009-09-23
- 2009-12-15 -> 2009-12-16
- 2019-10-04 -> 2019-10-11
