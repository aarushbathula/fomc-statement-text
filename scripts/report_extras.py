"""Figure, sub-period gains and economic magnitudes from the committed results.

Reads summary.csv and event_predictions.csv; refits nothing. Sub-period rows are
post hoc. Run after run_fomc_baseline.py:

    python scripts/report_extras.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pit_text.analysis.inference import gain_inference  # noqa: E402

OUT = ROOT / "reports" / "fomc-baseline-replacement"
DESIGNS = {"original_spec": "Primary", "posthoc_controls_only": "(a) controls only",
           "posthoc_text_pit_only": "(b) text point-in-time"}
MEASURES = {"tfidf": "TF-IDF", "revival": "Revival", "novelty": "Novelty"}
PERIODS = [("2006–2008", "2006-01-01", "2009-01-01"),
           ("2009–2015 (zero lower bound)", "2009-01-01", "2016-01-01"),
           ("2016–2026", "2016-01-01", "2027-01-01")]


def magnitudes(summary: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Translate ΔR² bounds into RMSE of the path surprise, in basis points."""
    rows = []
    s = summary[(summary.design == "original_spec") & (summary.target == "path")]
    p = pred[(pred.design == "original_spec") & (pred.target == "path") & (pred.measure == "decision_only")]
    rmse_mean = float(np.sqrt(((p.y_true - p.y_bench) ** 2).mean())) * 100  # pp -> bp
    for r in s.itertuples():
        r2 = r.r2_decision_only
        rmse_dec = rmse_mean * np.sqrt(1 - r2)
        rows.append({"measure": r.measure, "rmse_mean_bp": rmse_mean, "rmse_decision_bp": rmse_dec,
                     "rmse_cut_at_upper_bound_bp": rmse_dec - rmse_mean * np.sqrt(1 - r2 - r.gain_hi)})
    return pd.DataFrame(rows)


def subperiods(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pred = pred.assign(event_datetime=pd.to_datetime(pred.event_datetime, utc=True))
    base_all = pred[(pred.design == "original_spec") & (pred.measure == "decision_only")]
    for target in ("path", "abs_path"):
        for m in MEASURES:
            full_all = pred[(pred.design == "original_spec") & (pred.measure == m) & (pred.target == target)]
            for label, lo, hi in PERIODS:
                w = lambda d: d[(d.event_datetime >= pd.Timestamp(lo, tz="UTC")) & (d.event_datetime < pd.Timestamp(hi, tz="UTC"))]
                b, f = w(base_all[base_all.target == target]), w(full_all)
                g = gain_inference(b, f)
                rows.append({"target": target, "measure": m, "period": label, "n": len(b),
                             "r2_gain": g["gain"], "gain_lo": g["gain_lo"], "gain_hi": g["gain_hi"]})
    return pd.DataFrame(rows)


def figure(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"original_spec": "#257de0", "posthoc_controls_only": "#f47230", "posthoc_text_pit_only": "#00b894"}
    ink, ink2 = "#191919", "#666666"
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharex=True, sharey=True)
    for ax, target, title in zip(axes, ("path", "abs_path"), ("Signed path surprise (primary)", "Absolute path surprise")):
        y = 0
        ticks, labels = [], []
        for m, mname in MEASURES.items():
            for k, (d, dname) in enumerate(DESIGNS.items()):
                r = summary[(summary.design == d) & (summary.target == target) & (summary.measure == m)]
                if r.empty or (m == "tfidf" and d == "posthoc_text_pit_only"):
                    continue  # TF-IDF is unchanged in (b): identical to primary
                r = r.iloc[0]
                yy = y - 0.25 * k
                ax.plot([r.gain_lo * 100, r.gain_hi * 100], [yy, yy], color=colors[d], lw=2, solid_capstyle="round")
                ax.plot(r.r2_gain * 100, yy, "o", ms=6, color=colors[d], mec="white", mew=1.5,
                        label=dname if (target == "path" and m == "revival") else None)
            ticks.append(y - 0.25)
            labels.append(mname)
            y -= 1
        ax.axvline(0, color=ink2, lw=1)
        ax.set_yticks(ticks, labels, color=ink)
        ax.set_title(title, color=ink, fontsize=10, loc="left")
        ax.set_xlabel("ΔR² vs decision only (points), 95% CI", color=ink2, fontsize=9)
        ax.tick_params(colors=ink2, length=0)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.legend(frameon=False, fontsize=8, loc="upper center", ncol=3, labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)


def main() -> None:
    summary = pd.read_csv(OUT / "summary.csv")
    pred = pd.read_csv(OUT / "event_predictions.csv")
    magnitudes(summary, pred).to_csv(OUT / "magnitudes.csv", index=False, float_format="%.4f")
    subperiods(pred).to_csv(OUT / "subperiods.csv", index=False, float_format="%.4f")
    figure(summary, OUT / "delta_r2.png")


if __name__ == "__main__":
    main()
