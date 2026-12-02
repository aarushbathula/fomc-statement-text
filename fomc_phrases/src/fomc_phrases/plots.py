"""Step 4b: one SVG per measure over time, Chair terms shaded.

Pure-Python SVG (matplotlib is not installed in this environment). Each point
carries a native <title> tooltip. Unscheduled meetings are hollow rings.
Statements with no history before them are left out (every n-gram is new by
construction). The line joins scheduled statements only. Revived-bin panels
mark where that bin's dormancy first becomes observable.

Writes outputs/figures/<measure>.svg and outputs/figures/overview.svg.
"""
from __future__ import annotations

import math
from datetime import date
from html import escape

import pandas as pd

from .config import load_config

MEASURES = {
    "share_new": "Share of never-before-used n-grams",
    "share_recent": "Share of n-grams reused from the previous meeting",
    "share_revived": "Share of revived n-grams (all dormancy)",
    "share_revived_1_4": "Share revived after 1-4 dormant meetings",
    "share_revived_5_12": "Share revived after 5-12 dormant meetings",
    "share_revived_13p": "Share revived after 13+ dormant meetings",
    "tfidf_dissim_prev": "TF-IDF cosine dissimilarity to previous statement",
}

STYLE = """
<style>
  .surface { fill: #fcfcfb; }
  .band-a { fill: #efeee9; } .band-b { fill: #fcfcfb; }
  .grid { stroke: #e3e2dc; stroke-width: 1; }
  .axis { stroke: #8a8984; stroke-width: 1; }
  .t1 { fill: #0b0b0b; font: 600 15px system-ui, sans-serif; }
  .t2 { fill: #52514e; font: 12px system-ui, sans-serif; }
  .t3 { fill: #6f6e69; font: 11px system-ui, sans-serif; }
  .line { fill: none; stroke: #2a78d6; stroke-width: 2; stroke-linejoin: round; }
  .pt { fill: #2a78d6; } .pt-u { fill: #fcfcfb; stroke: #2a78d6; stroke-width: 2; }
  .hit { fill: transparent; } .hit:hover + .pt, .hit:hover + .pt-u { stroke: #0b0b0b; stroke-width: 2; }
  @media (prefers-color-scheme: dark) {
    .surface, .band-b, .pt-u { fill: #1a1a19; } .band-a { fill: #262624; }
    .grid { stroke: #33332f; } .axis { stroke: #77766f; }
    .t1 { fill: #f0efec; } .t2 { fill: #c3c2b7; } .t3 { fill: #a3a29a; }
    .line { stroke: #3987e5; } .pt { fill: #3987e5; } .pt-u { stroke: #3987e5; }
  }
</style>"""


def _nice_max(v: float) -> float:
    if v <= 0:
        return 1.0
    mag = 10 ** math.floor(math.log10(v))
    for f in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if f * mag >= v:
            return f * mag
    return 10 * mag


def panel(df: pd.DataFrame, col: str, title: str, chairs: list[dict], x0: float, y0: float,
          w: float, h: float, t0: date, t1: date, subtitle: str | None = None,
          observable_from: date | None = None) -> str:
    left, right, top, bottom = 46, 12, 44 if subtitle else 30, 26
    pw, ph = w - left - right, h - top - bottom
    span = (t1 - t0).days

    def X(d):
        return x0 + left + pw * (d - t0).days / span

    vals = df[col].dropna()
    lo = min(0.0, float(vals.min())) if len(vals) else 0.0
    hi = float(vals.max()) if len(vals) else 1.0
    if lo == 0:
        ymin, ymax = 0.0, _nice_max(hi)
        step = ymax / 4
    else:  # round tick step, axis on whole steps so 0 is a tick
        step = _nice_max((hi - lo) / 4)
        ymin, ymax = math.floor(lo / step) * step, math.ceil(hi / step) * step

    def Y(v):
        return y0 + top + ph * (ymax - v) / (ymax - ymin)

    out = [f'<text class="t1" x="{x0 + left}" y="{y0 + 18}">{escape(title)}</text>']
    if subtitle:
        out.append(f'<text class="t2" x="{x0 + left}" y="{y0 + 34}">{escape(subtitle)}</text>')
    for i, c in enumerate(chairs):
        a, b = max(date.fromisoformat(c["start"]), t0), min(date.fromisoformat(c["end"]), t1)
        if a >= b:
            continue
        out.append(f'<rect class="band-{"ab"[i % 2]}" x="{X(a):.1f}" y="{y0 + top}" '
                   f'width="{X(b) - X(a):.1f}" height="{ph}"/>')
        if X(b) - X(a) > 40:
            out.append(f'<text class="t3" x="{X(a) + 4:.1f}" y="{y0 + top + 13}">{escape(c["name"])}</text>')
    if ymin < 0:
        out.append(f'<line class="axis" x1="{x0 + left}" x2="{x0 + left + pw}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    for k in range(int(round((ymax - ymin) / step)) + 1):
        v = ymin + step * k
        out.append(f'<line class="grid" x1="{x0 + left}" x2="{x0 + left + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
        lab = f"{v:.2f}".rstrip("0").rstrip(".") if ymax - ymin < 10 else f"{v:.0f}"
        out.append(f'<text class="t3" x="{x0 + left - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{lab}</text>')
    for yr in range(t0.year + 1, t1.year + 1):
        if yr % 2 == 0:
            xx = X(date(yr, 1, 1))
            out.append(f'<line class="axis" x1="{xx:.1f}" x2="{xx:.1f}" y1="{y0 + top + ph}" y2="{y0 + top + ph + 4}"/>')
            out.append(f'<text class="t3" x="{xx:.1f}" y="{y0 + top + ph + 17}" text-anchor="middle">{yr}</text>')
    out.append(f'<line class="axis" x1="{x0 + left}" x2="{x0 + left + pw}" y1="{y0 + top + ph}" y2="{y0 + top + ph}"/>')

    if observable_from and observable_from > t0:
        xx = X(observable_from)
        out.append(f'<line class="axis" stroke-dasharray="4 3" x1="{xx:.1f}" x2="{xx:.1f}" '
                   f'y1="{y0 + top}" y2="{y0 + top + ph}"/>')
        out.append(f'<text class="t3" x="{xx + 4:.1f}" y="{y0 + top + 28}">bin observable from here</text>')
    d = df.dropna(subset=[col])
    # The line joins history (scheduled) statements only; unscheduled ones are separate events.
    pts = " ".join(f"{X(r.date):.1f},{Y(getattr(r, col)):.1f}" for r in d[d["in_history"]].itertuples())
    out.append(f'<polyline class="line" points="{pts}"/>')
    for r in d.itertuples():
        v = getattr(r, col)
        cx, cy = X(r.date), Y(v)
        tip = f"{r.date} ({r.meeting_type}, {r.chair}): {v:.3f}"
        out.append(f'<g><title>{escape(tip)}</title><circle class="hit" cx="{cx:.1f}" cy="{cy:.1f}" r="7"/>'
                   + (f'<circle class="pt-u" cx="{cx:.1f}" cy="{cy:.1f}" r="4"/>' if r.meeting_type == "unscheduled"
                      else f'<circle class="pt" cx="{cx:.1f}" cy="{cy:.1f}" r="1.8"/>') + "</g>")
    return "\n".join(out)


def svg(width: int, height: int, body: str, label: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" aria-label="{escape(label)}">{STYLE}\n'
            f'<rect class="surface" width="{width}" height="{height}"/>\n{body}\n</svg>\n')


def main(cfg_path: str | None = None) -> None:
    cfg = load_config(cfg_path)
    m = pd.read_csv(cfg["paths"]["output_dir"] / "measures.csv", parse_dates=["date"])
    m["date"] = m["date"].dt.date
    m = m[~m["is_first"]]
    t0, t1 = date(m["date"].min().year, 1, 1), date(m["date"].max().year + 1, 1, 1)
    fig = cfg["paths"]["figures_dir"]
    note = ("Bands: Chair terms. Line: scheduled statements. Rings: unscheduled, scored against "
            "the scheduled history. Hover for values.")

    def obs(col):
        c = f"observable_{col.replace('share_revived_', '')}"
        if col.startswith("share_revived_") and c in m:
            ok = m.loc[m[c], "date"]
            return ok.min() if len(ok) else None
        return None
    for col, title in MEASURES.items():
        body = panel(m, col, title, cfg["chairs"], 0, 0, 960, 340, t0, t1, subtitle=note,
                     observable_from=obs(col))
        (fig / f"{col}.svg").write_text(svg(960, 340, body, title))
    w, h = 960, 230
    body = "\n".join(panel(m, c, t, cfg["chairs"], 0, i * h, w, h, t0, t1, observable_from=obs(c))
                     for i, (c, t) in enumerate(MEASURES.items()))
    body += f'\n<text class="t2" x="46" y="{len(MEASURES) * h + 16}">{escape(note)}</text>'
    (fig / "overview.svg").write_text(svg(w, len(MEASURES) * h + 26, body, "All measures over time"))
    # Era-normalised: deviation from the trailing window of scheduled statements.
    nz = cfg.get("normalise") or {}
    dev = {f"{c}_dev": f"{t}, minus trailing {nz.get('window')}-statement mean"
           for c, t in MEASURES.items() if f"{c}_dev" in m}
    if dev:
        body = "\n".join(panel(m, c, t, cfg["chairs"], 0, i * h, w, h, t0, t1)
                         for i, (c, t) in enumerate(dev.items()))
        body += (f'\n<text class="t2" x="46" y="{len(dev) * h + 16}">'
                 f'{escape(note + " Zero line: no change from the trailing mean.")}</text>')
        (fig / "overview_normalised.svg").write_text(
            svg(w, len(dev) * h + 26, body, "Era-normalised measures over time"))
    print(f"wrote {len(MEASURES) + 1 + bool(dev)} figures to {fig}")


if __name__ == "__main__":
    main()
