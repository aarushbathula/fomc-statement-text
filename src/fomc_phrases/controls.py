"""Step 5a: policy-decision controls, read from the statement text.

rate_change_bps  change in the announced target against the previous statement
                 of either meeting type. For a range the upper bound is used
                 (so 2008-12-16, 1 percent to 0-1/4, is -75). Cross-checked
                 against the stated move and the verb; a conflict raises.
guidance_regime  which of config `controls.guidance_regimes` the text matches
                 (first match wins). Statements matching none carry the last
                 regime forward if unscheduled; a scheduled one raises.
stance_change    none / tighter / looser / ambiguous: the hand-coded direction,
                 in data/manual/guidance_transitions.csv, of each regime change.
                 The table must list exactly the changes the patterns find.

The regimes were written with the whole sample in view. They are a control for
the announced decision, not a point-in-time text measure.

Writes outputs/controls.csv.
"""
from __future__ import annotations

import re
from fractions import Fraction

import pandas as pd

from .config import load_config

NUM = r"(\d+(?:[-\s]\d+/\d+|/\d+)?)"
SUBJECT = re.compile(r"federal funds rate", re.I)
LEVELS = [
    re.compile(rf"federal funds rate\b[^;]{{0,90}}?\b(?:to|at|of)\s+(?:{NUM}\s+to\s+)?{NUM}\s+percent\b(?!age)", re.I),
    re.compile(rf"\b{NUM}\s+to\s+{NUM}\s+percent\s+target range for the federal funds rate", re.I),
]
MOVE_BPS = re.compile(r"federal funds rate (?:by )?(\d+) basis points", re.I)
MOVE_PP = re.compile(rf"federal funds rate by {NUM} percentage point", re.I)
# "decided to raise ... target", so that conditional "appropriate to raise" never counts
VERB = re.compile(r"(?:voted|decided)\b[^.;]{0,30}?\bto (raise|lower|keep|maintain|leave)\b[^.;]{0,20}?target", re.I)


def parse_num(s: str) -> float:
    """'5-1/4', '1 3/4', '1/4', '2' -> float."""
    parts = re.split(r"[-\s]+", s.strip())
    return float(sum(Fraction(p) for p in parts))


def parse_decision(sentences: list[str]) -> dict:
    """{'lower','upper','stated_bps','verb'} from a statement's sentences (None where absent)."""
    out = {"lower": None, "upper": None, "stated_bps": None, "verb": None}
    for s in sentences:
        s = re.sub(r"\s+", " ", s)
        if not SUBJECT.search(s):
            continue
        if out["upper"] is None:
            for rx in LEVELS:
                if m := rx.search(s):
                    lo, hi = m.group(1), m.group(2)
                    out["upper"] = parse_num(hi)
                    out["lower"] = parse_num(lo) if lo else out["upper"]
                    break
        if out["verb"] is None and (m := VERB.search(s)):
            out["verb"] = m.group(1).lower()
            if m := MOVE_BPS.search(s):
                out["stated_bps"] = int(m.group(1))
            elif m := MOVE_PP.search(s):
                out["stated_bps"] = round(100 * parse_num(m.group(1)))
    return out


def rate_path(dec: pd.DataFrame) -> pd.DataFrame:
    """Carry levels forward, difference them, and check against the stated move."""
    dec = dec.copy()
    dec[["lower", "upper"]] = dec[["lower", "upper"]].astype(float)
    dec["level_stated"] = dec["upper"].notna()
    dec[["lower", "upper"]] = dec[["lower", "upper"]].ffill()
    dec["rate_change_bps"] = (dec["upper"].diff() * 100).round()
    sign = {"raise": 1, "lower": -1}
    for r in dec.dropna(subset=["rate_change_bps"]).itertuples():
        want = sign.get(r.verb, 0) if isinstance(r.verb, str) else None
        got = (r.rate_change_bps > 0) - (r.rate_change_bps < 0)
        if want is not None and want != got:
            raise ValueError(f"{r.date}: verb {r.verb!r} but change {r.rate_change_bps} bps")
        if pd.notna(r.stated_bps) and r.stated_bps != abs(r.rate_change_bps):
            raise ValueError(f"{r.date}: states {r.stated_bps} bps but levels imply {r.rate_change_bps}")
    return dec


def match_regime(text: str, regimes: list[dict]) -> str | None:
    for g in regimes:
        if re.search(g["pattern"], text, re.I):
            return g["name"]
    return None


def guidance_path(st: pd.DataFrame, transitions: pd.DataFrame) -> pd.DataFrame:
    """Add guidance_change and stance_change; `st` has date (str), guidance_regime."""
    st = st.copy()
    st["guidance_regime"] = st["guidance_regime"].ffill()
    prev = st["guidance_regime"].shift(1)
    st["guidance_change"] = (prev.notna() & (st["guidance_regime"] != prev)).astype(int)
    found = {(r.date, p, r.guidance_regime)
             for r, p in zip(st.itertuples(), prev) if r.guidance_change}
    coded = set(zip(transitions["date"], transitions["from"], transitions["to"]))
    if found != coded:
        raise ValueError(f"guidance transitions: detected but not coded {sorted(found - coded)}; "
                         f"coded but not detected {sorted(coded - found)}")
    st["stance_change"] = st["date"].map(transitions.set_index("date")["direction"]).fillna("none")
    return st


def build(cfg: dict) -> pd.DataFrame:
    p, c = cfg["paths"], cfg["controls"]
    st = pd.read_parquet(p["processed_dir"] / "statements.parquet")[["date", "meeting_type", "history_only"]]
    sents = pd.read_parquet(p["processed_dir"] / "sentences.parquet").sort_values(["date", "sent_idx"])
    by = sents.groupby("date")["text"].apply(list)
    st = st.sort_values("date").reset_index(drop=True)
    st = st[st["date"].astype(str) >= c["seed_from"]].reset_index(drop=True)
    texts = [by.get(d, []) for d in st["date"]]
    dec = rate_path(pd.concat([st, pd.DataFrame([parse_decision(t) for t in texts])], axis=1))
    flat = [re.sub(r"\s+", " ", " ".join(t)) for t in texts]
    dec["guidance_regime"] = [match_regime(t, c["guidance_regimes"]) for t in flat]
    dec["date"] = dec["date"].astype(str)
    need = (~dec["history_only"]) & (dec["meeting_type"] == "scheduled")
    for col, bad in (("target level", need & ~dec["level_stated"]),
                     ("guidance regime", need & dec["guidance_regime"].isna())):
        if bad.any():
            raise ValueError(f"scheduled statements with no {col}: {dec.loc[bad, 'date'].tolist()}")
    trans = pd.read_csv(p["guidance_transitions"], dtype=str)
    allowed = {"tighter", "looser", "ambiguous"}
    if not set(trans["direction"]) <= allowed or trans["date"].duplicated().any():
        raise ValueError(f"{p['guidance_transitions']}: directions must be in {allowed}, one row per date")
    dec = guidance_path(dec, trans)
    dec = dec[~dec["history_only"]].rename(columns={"lower": "target_lower", "upper": "target_upper"})
    return dec[["date", "target_lower", "target_upper", "rate_change_bps", "guidance_regime",
                "guidance_change", "stance_change"]].reset_index(drop=True)


def main(cfg_path: str | None = None) -> None:
    cfg = load_config(cfg_path)
    out = build(cfg)
    out.to_csv(cfg["paths"]["output_dir"] / "controls.csv", index=False)
    print(f"wrote controls.csv ({len(out)} rows)")
    print(out["rate_change_bps"].value_counts().sort_index().to_string())
    print(out["stance_change"].value_counts().to_string())


if __name__ == "__main__":
    main()
