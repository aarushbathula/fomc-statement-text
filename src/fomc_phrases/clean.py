"""Step 1: split statements into sentences and strip non-policy boilerplate.

Three passes, all driven by config.yaml `cleaning`:
  1. line_rules     drop whole raw lines (web chrome, release headers, links)
  2. prefix_rules   cut lead-ins glued to a sentence ("...the following policy actions:")
     sentence_rules drop sentences (voting record, media contact, ...)
  3. span_rules     drop runs of sentences (the quoted Desk directive)
Every dropped line/sentence is logged with its rule so it can be audited.

Writes data/processed/sentences.parquet (kept sentences),
outputs/stripped_log.csv (every dropped piece) and
outputs/stripped_summary.csv (per statement counts).
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

from .config import load_config

_CHAR_MAP = {" ": " ", " ": " ", " ": " ", " ": " ", "‑": "-",
             "‐": "-", "–": "-", "—": " - ", "‘": "'", "’": "'",
             "“": '"', "”": '"'}
_DOT = "․"  # placeholder for a protected period (one-dot leader)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    for a, b in _CHAR_MAP.items():
        text = text.replace(a, b)
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")


def compile_rules(rules: dict) -> dict[str, re.Pattern]:
    return {k: re.compile(v, re.I) for k, v in (rules or {}).items()}


def apply_line_rules(text: str, rules: dict[str, re.Pattern]) -> tuple[list[str], list[tuple[str, str]]]:
    """Return paragraphs (reflowed) and the (rule, line) pairs removed."""
    kept_lines, dropped = [], []
    for line in text.split("\n"):
        hit = next((name for name, rx in rules.items() if line.strip() and rx.fullmatch(line)), None)
        if hit:
            dropped.append((hit, line.strip()))
            kept_lines.append("")  # removing a line also ends its paragraph
        else:
            kept_lines.append(line)
    paras = re.split(r"\n\s*\n", "\n".join(kept_lines))
    paras = [re.sub(r"\s+", " ", p).strip() for p in paras]
    return [p for p in paras if p], dropped


def split_sentences(paragraph: str, abbreviations: list[str]) -> list[str]:
    """Rule-based splitter that protects abbreviations, initials and decimals."""
    s = paragraph
    for ab in sorted(abbreviations, key=len, reverse=True):
        s = re.sub(rf"(?<![\w.]){re.escape(ab)}\.", ab.replace(".", _DOT) + _DOT, s)
    s = re.sub(r"(?<![\w.])([A-Z])\.(?=\s)", rf"\1{_DOT}", s)  # middle initials: "Jerome H. Powell"
    parts = re.split(r'(?<=[.!?])(["\')\]]*)\s+(?=["\'(\[]?[A-Z0-9$])', s)
    # re.split with a capture group interleaves the captured closers; glue them back
    out, i = [], 0
    while i < len(parts):
        seg = parts[i] + (parts[i + 1] if i + 1 < len(parts) else "")
        out.append(seg)
        i += 2
    return [o.replace(_DOT, ".").strip() for o in out if o.strip()]


def clean_statement(raw: str, cfg_clean: dict) -> tuple[list[dict], list[dict]]:
    """Return (kept sentences, dropped pieces) for one statement."""
    line_rules = compile_rules(cfg_clean.get("line_rules"))
    sent_rules = compile_rules(cfg_clean.get("sentence_rules"))
    spans = {k: (re.compile(v["start"], re.I), re.compile(v["end"], re.I))
             for k, v in (cfg_clean.get("span_rules") or {}).items()}

    paras, dropped_lines = apply_line_rules(normalize(raw), line_rules)
    dropped = [{"stage": "line", "rule": r, "text": t} for r, t in dropped_lines]

    sents = [(pi, s) for pi, p in enumerate(paras) for s in split_sentences(p, cfg_clean["abbreviations"])]
    prefixes = compile_rules(cfg_clean.get("prefix_rules"))
    kept, open_span = [], None
    for pi, s in sents:
        for name, rx in prefixes.items():
            m = rx.match(s)
            if m and m.end() < len(s):
                dropped.append({"stage": "prefix", "rule": name, "text": m.group(0).strip()})
                s = s[m.end():]
        if open_span:
            dropped.append({"stage": "span", "rule": open_span, "text": s})
            if spans[open_span][1].search(s):
                open_span = None
            continue
        span_hit = next((k for k, (st, _) in spans.items() if st.search(s)), None)
        if span_hit:
            dropped.append({"stage": "span", "rule": span_hit, "text": s})
            if not spans[span_hit][1].search(s):
                open_span = span_hit
            continue
        rule = next((k for k, rx in sent_rules.items() if rx.search(s)), None)
        if rule:
            dropped.append({"stage": "sentence", "rule": rule, "text": s})
        else:
            kept.append({"para_idx": pi, "text": s})
    for i, k in enumerate(kept):
        k["sent_idx"] = i
    return kept, dropped


def main(cfg_path: str | None = None) -> None:
    cfg = load_config(cfg_path)
    p = cfg["paths"]
    st = pd.read_parquet(p["processed_dir"] / "statements.parquet")
    sent_rows, drop_rows, summ = [], [], []
    for r in st.itertuples():
        kept, dropped = clean_statement(r.raw_text, cfg["cleaning"])
        sent_rows += [{"date": r.date, **k} for k in kept]
        drop_rows += [{"date": r.date, **d} for d in dropped]
        by_rule = pd.Series([d["rule"] for d in dropped]).value_counts().to_dict() if dropped else {}
        summ.append({"date": r.date, "meeting_type": r.meeting_type,
                     "n_sentences_kept": len(kept), "n_pieces_stripped": len(dropped),
                     "chars_kept": sum(len(k["text"]) for k in kept),
                     "chars_stripped": sum(len(d["text"]) for d in dropped),
                     "rules": "; ".join(f"{k}={v}" for k, v in sorted(by_rule.items()))})
    sents = pd.DataFrame(sent_rows)[["date", "sent_idx", "para_idx", "text"]]
    sents.to_parquet(p["processed_dir"] / "sentences.parquet", index=False)
    pd.DataFrame(drop_rows, columns=["date", "stage", "rule", "text"]).to_csv(
        p["output_dir"] / "stripped_log.csv", index=False)
    summary = pd.DataFrame(summ)
    summary.to_csv(p["output_dir"] / "stripped_summary.csv", index=False)
    print(f"{len(sents)} sentences kept, {len(drop_rows)} pieces stripped across {len(st)} statements")
    print(pd.DataFrame(drop_rows)["rule"].value_counts().to_string())


if __name__ == "__main__":
    main()
