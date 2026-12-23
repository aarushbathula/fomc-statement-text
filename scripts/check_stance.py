"""Can language models read the direction of an FOMC statement? Reads no prices.

    python scripts/stage_fomc_inputs.py --no-fraser --repair-encoding --output data/fomc-repaired
    python scripts/fetch_staff_drafts.py
    python scripts/check_stance.py

A logistic regression on sentence vectors learns hawkish from dovish on other central banks' labelled
sentences. A change of text scores the sentences added minus the sentences removed. Models and
labels all predate the year of the meeting. Writes reports/stance-check/results.csv.

The first run downloads 26 ChronoBERT checkpoints (16 GB) and 7 DatedGPT models (19 GB).
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from score_press_conferences import REPORT as PRESS
from score_press_conferences import WCB, WCB_SHA, clean, digest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from stage_fomc_inputs import fetch_checked

from pit_text.embed import HFEncoder

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data" / "stance-check"
MODELS = {"ChronoBERT": "manelalab/chrono-bert-v1-{}1231", "DatedGPT": "datedgpt/datedgpt-{}-base"}
LAST_EDITION = 2024
PENALTY = 0.001  # best of 0.0001 to 1 for both models, on labelled sentences from FOMC minutes
DATEDGPT_TRAIN = 2700
BLOCK, DRAWS = 8, 5000

DECISION = re.compile(r"(?:(?:decided|voted)(?: today)? to|committee (?:will (?:maintain|keep)|is keeping|maintained))\b"
                      r"[^.;]{0,120}?federal funds(?: rate)?[^.;,]{0,60}?percent\b"
                      r"|current [^.;,]{0,40}target range for the federal funds rate remains appropriate", re.I)
RATES = re.compile(r"discount rate|primary credit rate|remuneration rate|brings the decline in the target", re.I)


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def sentences(text):
    """Sentences keyed by their words, without the announced rate decision."""
    out = {}
    for sentence in re.split(r"(?<=[.;!?])\s+(?=[A-Z\"])", text):
        if not RATES.search(sentence):
            sentence = DECISION.sub(" ", sentence)
            key = words(sentence)
            if len(key) >= 4:
                out[" ".join(key)] = re.sub(r"\s+", " ", sentence).strip().lower()
    return out


def shift(score, before, after, centred):
    """Mean score of added sentences (+) and removed ones (-). ``centred`` takes out the two texts'
    average score, so that length alone gives zero."""
    a, b = sentences(before), sentences(after)
    added, removed = [b[k] for k in b if k not in a], [a[k] for k in a if k not in b]
    if not added and not removed:
        return 0.0
    middle = np.mean([score[s] for s in [*a.values(), *b.values()]]) if centred else 0
    return (sum(score[s] - middle for s in added) - sum(score[s] - middle for s in removed)) / (len(added) + len(removed))


def load_labels():
    """Other central banks' sentences, y = 1 hawkish, -1 dovish, 0 neither. dropped_labels.txt lists
    those that share half or more of their five-word sequences with a statement or a staff draft."""
    d = pd.concat([pd.read_parquet(fetch_checked(WCB.format(part), WORK / "labels" / f"{part}.parquet", sha))
                   for part, sha in WCB_SHA.items()])
    d = d[d.bank_name != "fomc"]
    d = pd.DataFrame({"text": clean(d.sentences), "year": d.year, "bank": d.bank_name,
                      "y": d.stance_label.map({"hawkish": 1, "dovish": -1, "neutral": 0, "irrelevant": 0})})
    if d.isna().any().any():
        raise ValueError("unreadable label or year")
    dropped = set((PRESS / "dropped_labels.txt").read_text().split())
    return d[~d.text.map(digest).isin(dropped)].drop_duplicates(["text", "bank"]).reset_index(drop=True)


def embed(model, edition, texts):
    """Mean-pooled last-layer vector of each text, cached by model edition."""
    path, have = WORK / model / f"{edition}.npz", {}
    if path.exists():
        saved = np.load(path)
        have = dict(zip(saved["texts"].tolist(), saved["vectors"]))
    todo = sorted(set(texts) - set(have), key=lambda t: (len(t), t))
    if todo:
        import torch

        encoder = HFEncoder(MODELS[model].format(edition), batch_size=32)
        encoder.tokenizer.pad_token = encoder.tokenizer.pad_token or encoder.tokenizer.eos_token
        ids = encoder.tokenizer(todo, truncation=True, max_length=256)["input_ids"]
        with torch.autocast("cpu", torch.bfloat16):
            vectors = encoder.encode([SimpleNamespace(input_ids=i) for i in ids], "mean")
        have.update(zip(todo, vectors.astype(np.float32)))
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part.npz")
        np.savez(part, texts=np.array(list(have)), vectors=np.stack(list(have.values())))
        part.replace(path)
    return np.stack([have[t] for t in texts])


def score_year(model, year, labels, texts):
    """P(hawkish) - P(dovish) for each sentence, using only labels and a model edition from before ``year``."""
    past = labels[labels.year < year]
    if model == "DatedGPT":
        past = past.sample(min(len(past), DATEDGPT_TRAIN), random_state=0)
    todo = sorted({s for text in texts for s in sentences(text).values()})
    vectors = embed(model, min(year - 1, LAST_EDITION), past.text.tolist() + todo)
    fit = make_pipeline(StandardScaler(), LogisticRegression(C=PENALTY, max_iter=2000)).fit(vectors[:len(past)], past.y)
    p = fit.predict_proba(vectors[len(past):])
    return dict(zip(todo, p[:, 2] - p[:, 0]))  # classes are in the order -1, 0, 1


def shifts(model, labels, pairs, centred):
    """The shift of each (date, before, after) row. Rows are in date order."""
    out = []
    for year, rows in pairs.groupby(pairs.date.str[:4].astype(int)):
        score = score_year(model, year, labels, [*rows.before, *rows.after])
        out += [shift(score, b, a, centred) for b, a in zip(rows.before, rows.after)]
    return np.array(out)


def share_above(gap, level):
    """Share of positive gaps, ties half, with a circular block-bootstrap interval."""
    win = (gap > 0) + 0.5 * (gap == 0)
    starts = np.random.default_rng(0).integers(0, len(win), (DRAWS, -(-len(win) // BLOCK)))
    rows = ((starts[:, :, None] + np.arange(BLOCK)) % len(win)).reshape(DRAWS, -1)[:, :len(win)]
    return win.mean(), *np.quantile(win[rows].mean(1), [(1 - level) / 2, (1 + level) / 2])


def main():
    docs = pd.read_parquet(ROOT / "data/fomc-repaired/processed/documents.parquet").sort_values("available_at")
    drafts = pd.read_csv(WORK / "drafts.csv").rename(columns={"easier": "before", "tighter": "after"})
    labels = load_labels()
    pairs = pd.DataFrame({"date": docs.doc_id.str[:10], "before": docs.text.shift(), "after": docs.text}).iloc[1:]
    codes = pd.read_csv(ROOT / "fomc_phrases/outputs/merged_fomc.csv").set_index("date").stance_change
    codes = pairs.date.map(codes).map({"tighter": 1, "looser": -1}).fillna(0).to_numpy()

    coded = codes != 0
    auc = roc_auc_score(codes[coded] == 1, shifts("ChronoBERT", labels, pairs, False)[coded])
    rows = [("first", "ChronoBERT", "stance codes", coded.sum(), auc, np.nan, np.nan),
            ("first", "ChronoBERT", "staff drafts", len(drafts),
             *share_above(shifts("ChronoBERT", labels, drafts, False), 0.95))]
    for model, start in (("ChronoBERT", "2008"), ("DatedGPT", "2014")):  # the first DatedGPT ends in 2013
        use = drafts[drafts.date >= start]
        rows.append(("second", model, "staff drafts", len(use), *share_above(shifts(model, labels, use, True), 0.975)))
    out = pd.DataFrame(rows, columns=["attempt", "model", "check", "meetings", "score", "low", "high"])
    out.to_csv(ROOT / "reports/stance-check/results.csv", index=False, float_format="%.4f")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
