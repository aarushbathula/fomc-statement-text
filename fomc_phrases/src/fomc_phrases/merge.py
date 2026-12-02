"""Step 5: join statement measures to point-in-time GSS target/path surprises.

Matches on the day of public release (dates are corrected in load.py), then
keeps every statement: `surprise_status` says whether it has a surprise.
A statement and a surprise sharing a *source* date but not a release date are
not joined, because the market window then misses the release.

Writes outputs/merged_fomc.csv and outputs/merge_report.md.
"""
from __future__ import annotations

import pandas as pd

from .config import load_config

GSS_COLS = ["event_datetime", "target", "path", "n_train", "fit_through"]


def merge_measures(m: pd.DataFrame, gss: pd.DataFrame, source_dates: pd.DataFrame,
                   outcome_start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per statement, GSS events left unmatched since outcome_start).

    `date` is datetime in both frames; gss `date` is the ET day of the event.
    """
    out = m.merge(source_dates, on="date", how="left", validate="one_to_one")
    out = out.merge(gss, on="date", how="left", validate="one_to_one")
    out["surprise_status"] = out["path"].notna().map({True: "matched", False: "no_event_on_release_date"})
    out["in_sample"] = out["path"].notna() & (out["meeting_type"] == "scheduled")
    lead = ["date", "source_date", "surprise_status", "in_sample"] + [c for c in GSS_COLS if c in out]
    out = out[lead + [c for c in out.columns if c not in lead]]
    unmatched = gss[(gss["date"] >= outcome_start) & ~gss["date"].isin(m["date"])]
    return out, unmatched


def main(cfg_path: str | None = None) -> None:
    cfg = load_config(cfg_path)
    p = cfg["paths"]
    m = pd.read_csv(p["output_dir"] / "measures.csv", parse_dates=["date"])
    gss = pd.read_csv(p["gss_csv"])
    # event_datetime carries its own ET offset, so the first ten characters are the ET day
    gss.insert(0, "date", pd.to_datetime(gss["event_datetime"].str[:10]))
    src = pd.read_parquet(p["processed_dir"] / "statements.parquet")[["date", "source_date"]]
    src = src.assign(date=pd.to_datetime(src["date"]), source_date=pd.to_datetime(src["source_date"]).dt.date)
    start = pd.Timestamp(cfg["sequence"]["outcome_start"])
    out, unmatched = merge_measures(m, gss, src, start)
    controls = pd.read_csv(p["output_dir"] / "controls.csv", parse_dates=["date"])
    out = out.merge(controls, on="date", how="left", validate="one_to_one", indicator=True)
    if (out["_merge"] != "both").any() or len(controls) != len(out):
        raise ValueError("controls.csv and measures.csv cover different statements")
    out = out.drop(columns="_merge")
    out["date"] = out["date"].dt.date
    out.to_csv(p["output_dir"] / "merged_fomc.csv", index=False, float_format="%.6f")

    none = out[out["surprise_status"] != "matched"]
    L = ["# Merge report: phrase measures x point-in-time GSS surprises", "",
         f"- Statements: **{len(out)}**; with a surprise: **{int(out['path'].notna().sum())}**",
         f"- Scheduled with a surprise (`in_sample`): **{int(out['in_sample'].sum())}** of "
         f"{int((out['meeting_type'] == 'scheduled').sum())}",
         f"- Dates corrected: {int((out['date'] != out['source_date']).sum())}", "",
         "## Statements without a surprise", ""]
    L += [f"- {r.date} (source date {r.source_date}, {r.meeting_type})" for r in none.itertuples()] or ["- none"]
    L += ["", f"## GSS events since {start.date()} without a statement", ""]
    L += [f"- {r.event_datetime}: target {r.target:.3f}, path {r.path:.3f}" for r in unmatched.itertuples()] or ["- none"]
    rep = "\n".join(L) + "\n"
    (p["output_dir"] / "merge_report.md").write_text(rep)
    print(rep)


if __name__ == "__main__":
    main()
