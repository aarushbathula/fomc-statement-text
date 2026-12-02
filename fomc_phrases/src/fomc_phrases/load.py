"""Step 0: load the local statements, classify meetings, audit coverage.

Reads (never writes) the raw folder named in config.yaml:
  text/<date>.txt               raw statement text, one file per statement
  statements.csv                same texts + release date (cross-checked)
  source_communications.csv     minutes; their headers give the meeting calendar

Writes data/processed/statements.parquet and outputs/coverage_report.md.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

import pandas as pd

from .config import load_config

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
_M = "|".join(MONTHS)
# "October 27-28, 2026", "April 30-May 1, 2013", "March 20, 2001", and the
# 2007-2011 style "on Tuesday, October 30, 2007 ... continued on Wednesday, October 31, 2007".
HEADER_DATE = re.compile(
    rf"({_M})\s+(\d{{1,2}})(?:\s*[^\w\s,]{{1,3}}\s*(?:({_M})\s+)?(\d{{1,2}}))?,\s*(\d{{4}})")


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def minutes_header_end_date(text: str, head_chars: int = 400) -> date | None:
    """Last meeting day named in the first `head_chars` of a minutes document."""
    head = _norm_ws(str(text))[:head_chars]
    found = []
    for m1, d1, m2, d2, y in HEADER_DATE.findall(head):
        month = MONTHS.index(m2 or m1) + 1
        day = int(d2 or d1)
        try:
            found.append(date(int(y), month, day))
        except ValueError:
            continue
    return max(found) if found else None


def scheduled_from_minutes(minutes: pd.DataFrame, tol_days: int) -> tuple[set[date], list[dict]]:
    """Scheduled meeting dates (in the source's dating) and date-mismatch notes.

    The source repeats a scheduled meeting's minutes on every conference call
    folded into it, so within one minutes release the row whose date equals
    the header's meeting date is the scheduled meeting; the rest are calls.
    """
    scheduled, notes = set(), []
    for rel, grp in minutes.groupby("release_date"):
        header = minutes_header_end_date(grp["Text"].iloc[0])
        dates = sorted(grp["date"])
        if header is None:
            notes.append({"release_date": rel, "issue": "no header date parsed", "rows": dates})
            continue
        if header in dates:
            scheduled.add(header)
            continue
        near = [d for d in dates if abs((d - header).days) <= tol_days]
        if near:
            pick = min(near, key=lambda d: abs((d - header).days))
            scheduled.add(pick)
            notes.append({"release_date": rel, "issue": "date mismatch",
                          "source_date": pick, "minutes_header_date": header})
        else:
            # Header names a meeting with no row of its own (e.g. minutes of
            # an earlier meeting re-attached to a later call). Calendar still
            # gets the header date.
            scheduled.add(header)
            notes.append({"release_date": rel, "issue": "header meeting has no row",
                          "minutes_header_date": header, "rows": dates})
    return scheduled, notes


def apply_date_corrections(df: pd.DataFrame, corrections: dict[date, date]) -> pd.DataFrame:
    """Move statements to the day they were made public, keeping `source_date`."""
    missing = sorted(set(corrections) - set(df["date"]))
    if missing:
        raise ValueError(f"date_corrections name dates with no statement: {missing}")
    df = df.copy()
    df["source_date"] = df["date"]
    moved = df["date"].isin(list(corrections))
    df["date"] = [corrections.get(d, d) for d in df["date"]]
    df.loc[moved, "release_date"] = df.loc[moved, "date"]
    if df["date"].duplicated().any():
        raise ValueError("date_corrections produce duplicate statement dates")
    return df


def load_statements(cfg: dict) -> tuple[pd.DataFrame, dict]:
    p = cfg["paths"]
    files = sorted(p["raw_text_dir"].glob("*.txt"))
    rows = [{"date": date.fromisoformat(f.stem), "raw_text": f.read_text(encoding="utf-8"),
             "source_file": str(f.relative_to(p["raw_text_dir"].parent))} for f in files]
    df = pd.DataFrame(rows)

    csv = pd.read_csv(p["raw_statements_csv"])
    csv["date"] = pd.to_datetime(csv["Date"]).dt.date
    csv["release_date"] = pd.to_datetime(csv["Release Date"]).dt.date
    df = df.merge(csv[["date", "release_date", "Text"]], on="date", how="left")
    audit = {
        "txt_not_in_csv": sorted(df.loc[df["Text"].isna(), "date"]),
        "csv_not_in_txt": sorted(set(csv["date"]) - set(df["date"])),
        "txt_csv_text_differs": sorted(
            d for d, a, b in zip(df["date"], df["raw_text"], df["Text"])
            if isinstance(b, str) and _norm_ws(a) != _norm_ws(b)),
    }
    df = df.drop(columns="Text")

    comms = pd.read_csv(p["raw_communications_csv"])
    comms["date"] = pd.to_datetime(comms["Date"]).dt.date
    comms["release_date"] = pd.to_datetime(comms["Release Date"]).dt.date
    minutes = comms[comms["Type"] == "Minute"]
    scheduled, notes = scheduled_from_minutes(minutes, cfg["calendar"]["header_match_tolerance_days"])
    audit["minutes_notes"] = notes
    audit["future_scheduled"] = sorted(comms.loc[comms["Type"] == "Scheduled Meeting", "date"])

    overrides = {date.fromisoformat(k): v for k, v in (cfg["calendar"].get("overrides") or {}).items()}
    df["meeting_type"] = ["scheduled" if d in scheduled else "unscheduled" for d in df["date"]]
    for d, t in overrides.items():
        df.loc[df["date"] == d, "meeting_type"] = t
    audit["overrides"] = overrides
    audit["has_minutes_row"] = set(minutes["date"])

    sched_calendar = {d for d in scheduled if overrides.get(d) != "unscheduled"}

    # History-only statements listed in extra manifests (e.g. FRASER 1994-1999).
    extra, known = [], set(df["date"])
    for man in p.get("extra_history_manifests") or []:
        mf = pd.read_csv(man, dtype=str, keep_default_na=False)
        for r in mf.itertuples():
            dt = date.fromisoformat(r.end_date)
            if r.kind == "scheduled" and overrides.get(dt) != "unscheduled":
                sched_calendar.add(dt)
            f = man.parent / "statements" / f"{r.end_date}.txt"
            if not r.statement_file or dt in known:
                continue
            if not f.exists():
                raise FileNotFoundError(f"{f} missing: run `make fetch`")
            extra.append({"date": dt, "raw_text": f.read_text(encoding="utf-8"),
                          "source_file": str(f.relative_to(man.parent.parent)), "release_date": dt,
                          "meeting_type": overrides.get(dt, r.kind)})
    audit["extra_history"] = sorted(e["date"] for e in extra)
    if extra:
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    corrections = {date.fromisoformat(a): date.fromisoformat(b)
                   for a, b in (cfg["calendar"].get("date_corrections") or {}).items()}
    df = apply_date_corrections(df, corrections)
    audit["date_corrections"] = corrections
    audit["scheduled_calendar"] = sorted({corrections.get(d, d) for d in sched_calendar})
    audit["has_minutes_row"] = {corrections.get(d, d) for d in audit["has_minutes_row"]}
    outcome_start = date.fromisoformat(cfg["sequence"]["outcome_start"])
    df["history_only"] = df["date"] < outcome_start
    df = df.sort_values("date").reset_index(drop=True)
    return df[["date", "meeting_type", "history_only", "raw_text", "release_date", "source_file", "source_date"]], audit


def coverage_report(df: pd.DataFrame, audit: dict, cfg: dict) -> str:
    start = date.fromisoformat(cfg["calendar"]["coverage_start"])
    last = df["date"].max()
    stmt_dates = set(df["date"])
    cal = [d for d in audit["scheduled_calendar"] if start <= d <= last]
    missing = [d for d in cal if d not in stmt_dates]

    hist_only, outc = df[df["history_only"]], df[~df["history_only"]]
    L = ["# Coverage report: local FOMC statements", ""]
    L += [f"- History-only statements (before `sequence.outcome_start`): **{len(hist_only)}**" + (f", {hist_only['date'].min()} to {hist_only['date'].max()}"
                                              if len(hist_only) else
                                              " - none available locally, so the phrase history starts with "
                                              "the first statement in 2000")]
    n_s = int((outc.meeting_type == "scheduled").sum())
    L += [f"- Outcome statements: **{len(outc)}** ({n_s} scheduled, {len(outc) - n_s} unscheduled)",
          f"- Date range: **{outc['date'].min()} to {last}**",
          f"- Calendar checked against: scheduled meetings parsed from the minutes headers "
          f"in `source_communications.csv` (2000 on) plus the FRASER 1994-1999 meeting list; "
          f"window {start} to {last}.", ""]

    L += ["## Per year", "", "| year | statements | scheduled | unscheduled | scheduled meetings in calendar |",
          "|---|---|---|---|---|"]
    years = range(start.year, last.year + 1)
    for y in years:
        sub = df[pd.to_datetime(df["date"]).dt.year == y]
        nc = sum(1 for d in cal if d.year == y)
        L.append(f"| {y} | {len(sub)} | {(sub.meeting_type == 'scheduled').sum()} | "
                 f"{(sub.meeting_type == 'unscheduled').sum()} | {nc} |")
    L.append("")

    L += ["## Unscheduled statements", ""]
    for r in df[df.meeting_type == "unscheduled"].itertuples():
        why = ("telephone conference (FRASER, history only)" if r.history_only
               else "config override" if r.date in audit["overrides"]
               else "conference call folded into another meeting's minutes"
               if r.date in audit["has_minutes_row"] else "no minutes of its own")
        L.append(f"- {r.date}: {why}")
    L.append("")

    outcome_start = date.fromisoformat(cfg["sequence"]["outcome_start"])
    L += ["## Gaps: scheduled meetings with no statement", "",
          f"From {outcome_start} (outcome period):"]
    late = [d for d in missing if d >= outcome_start]
    L += [f"- {d}" for d in late] or ["- none"]
    early = [d for d in missing if d < outcome_start]
    L += ["", f"Before {outcome_start} (history only): {len(early)} scheduled meetings without a statement. "
          "Before 2000 the FOMC issued a statement mainly when it changed policy (and, from May 1999, its "
          "bias), so this is expected rather than missing data. The 1994-1999 calendar and statements "
          "come from FRASER (see data/external/fraser/README.md)."]
    by_year: dict[int, list[str]] = {}
    for d in early:
        by_year.setdefault(d.year, []).append(d.strftime("%m-%d"))
    L += [f"- {y}: {', '.join(v)}" for y, v in sorted(by_year.items())] + [""]
    if audit["future_scheduled"]:
        L.append(f"Upcoming scheduled meetings listed in the source (not gaps): "
                 f"{', '.join(map(str, audit['future_scheduled'][:3]))}, ...")
        L.append("")

    L += ["## Duplicates and date checks", ""]
    dup_dates = df["date"][df["date"].duplicated()].tolist()
    norm = df["raw_text"].map(_norm_ws)
    dup_text = df.loc[norm.duplicated(keep=False), "date"].tolist()
    close = [(a, b) for a, b in zip(df["date"][:-1], df["date"][1:]) if (b - a).days <= 3]
    L += [f"- Duplicate dates: {dup_dates or 'none'}",
          f"- Identical texts (after whitespace normalisation): {dup_text or 'none'}",
          f"- Statements 3 days apart or less: {', '.join(f'{x} & {y}' for x, y in close) or 'none'}",
          f"- .txt vs statements.csv: {len(audit['txt_not_in_csv'])} txt-only, "
          f"{len(audit['csv_not_in_txt'])} csv-only, {len(audit['txt_csv_text_differs'])} with "
          f"different text after whitespace normalisation"]
    rel = df[df["date"] != df["release_date"]]
    for r in rel.itertuples():
        L.append(f"- Release date differs from meeting date: {r.date} released {r.release_date}")
    for n in audit["minutes_notes"]:
        if n["issue"] == "date mismatch":
            L.append(f"- Source dates the meeting {n['source_date']}, but its minutes header says "
                     f"{n['minutes_header_date']}"
                     f"{'' if n['source_date'] in audit['date_corrections'] else ' (NOT corrected)'}")
        else:
            L.append(f"- Minutes released {n['release_date']}: {n['issue']} "
                     f"({ {k: v for k, v in n.items() if k not in ('release_date', 'issue')} })")
    L += ["", "Dates corrected to the day of public release (`calendar.date_corrections`; raw files untouched):"]
    L += [f"- {a} -> {b}" for a, b in sorted(audit["date_corrections"].items())] + [""]
    return "\n".join(str(x) for x in L)


def main(cfg_path: str | None = None) -> None:
    cfg = load_config(cfg_path)
    df, audit = load_statements(cfg)
    out = cfg["paths"]["processed_dir"] / "statements.parquet"
    df.to_parquet(out, index=False)
    rep = coverage_report(df, audit, cfg)
    (cfg["paths"]["output_dir"] / "coverage_report.md").write_text(rep)
    print(rep)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
