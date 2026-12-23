"""Score the Chair's press-conference sentences: hawkishness, surprise and novelty. Reads no prices.

    python scripts/build_press_conferences.py             # transcripts and timings, first
    python scripts/score_press_conferences.py words       # first scorer, word counts: its check
    python scripts/score_press_conferences.py train 2011  # second scorer; also 2015, 2019 and 2023
    python scripts/score_press_conferences.py check       # the second scorer's check
    python scripts/score_press_conferences.py measure     # sentence_scores.csv and its checks

Training takes about 20 CPU minutes a model. Rules, fixed before each step:
reports/press-conference-tests/rules.md.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
from build_press_conferences import OUT as WORK
from build_press_conferences import norm
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from stage_fomc_inputs import fetch_checked

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "press-conference-tests"

WCB = "https://huggingface.co/datasets/gtfintechlab/all_annotated_sentences_25000/resolve/4f0f2a418e336cac4cb3177a86765ad511ca38d5/5768/{}-00000-of-00001.parquet"  # noqa: E501
TDW = "https://raw.githubusercontent.com/gtfintechlab/fomc-hawkish-dovish/98646987452b326507479cf641571b33814bb73f/data/annotated_data/manual-pc-split.xlsx"  # noqa: E501
WCB_SHA = {
    "train": "3087b4c87872942a1699b241865138484dc13da3b0a540638b3654d6d6256b7f",
    "test": "5974572ec5e523a5f4ae849b89f50e33cc517b46369829c854c5f54ed525b1c1",
    "val": "a0040d76fedb454ec5e0a6e2a5c00ef4ddd5b623584e9a830167f58772af557a",
}
TDW_SHA = "a0f3aca90f20dfc51c70fe4e2f022472106825b205bd826d735186895f8f9ae7"

BLOCK_STARTS, BLOCK_YEARS = (2011, 2015, 2019, 2023), 4
EPOCHS, RATE, BATCH, TOKENS, SEED = 2, 3e-5, 32, 96, 0
PASS_AUC, DRAWS = 0.70, 5000
NEIGHBOURS, MIN_WORDS, MIN_PRIOR = 10, 6, 3
YEAR = pd.Timedelta(days=365)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def clean(sentences):
    return sentences.str.replace(r"\s+", " ", regex=True).str.strip().str.lower()


def date_by_transcript(sentences, transcripts):
    """The one conference whose transcript holds each sentence, or 0 if none or several do."""
    texts = {date: norm(" ".join(rows)) for date, rows in transcripts.groupby("date").text}
    found = [[date for date, text in texts.items() if sentence in text] for sentence in map(norm, sentences)]
    return [dates[0] if len(dates) == 1 else 0 for dates in found]


def load_labels(transcripts):
    """Outside sentences with y = 1 hawkish, -1 dovish, 0 neither. ``conference`` is 0 unless from one.

    The years supplied with the press-conference file belong to other sentences, so each one is
    dated by the transcript that contains it. dropped_labels.txt lists sentences that share half
    or more of their five-word sequences with an FOMC statement or a staff draft of one."""
    folder = WORK / "labels"
    banks = pd.concat([pd.read_parquet(fetch_checked(WCB.format(part), folder / f"{part}.parquet", sha))
                       for part, sha in WCB_SHA.items()])
    banks = banks[banks.bank_name != "fomc"]  # FOMC minutes describe the same meetings
    banks = pd.DataFrame({"text": clean(banks.sentences), "year": banks.year, "source": banks.bank_name, "conference": 0,
                          "y": banks.stance_label.map({"hawkish": 1, "dovish": -1, "neutral": 0, "irrelevant": 0})})
    press = pd.read_excel(fetch_checked(TDW, folder / "press.xlsx", TDW_SHA))
    press["label"] = pd.to_numeric(press.label, errors="coerce")  # "-" marks a sentence the annotators split
    press = press[press.label.notna()]
    press = pd.DataFrame({"text": clean(press.sentence), "source": "fed_press", "y": press.label.map({0: -1, 1: 1, 2: 0})})
    press["conference"] = date_by_transcript(press.text, transcripts)
    press = press[press.conference > 0].assign(year=lambda rows: rows.conference // 10000)
    labels = pd.concat([banks, press])
    if labels.isna().any().any():
        raise ValueError("unreadable label or year")
    dropped = set((REPORT / "dropped_labels.txt").read_text().split())
    labels = labels[~labels.text.map(digest).isin(dropped)].drop_duplicates(["text", "source"])
    return labels.astype({"y": int, "year": int}).reset_index(drop=True)


def chair_sentences(transcripts):
    chair = transcripts[transcripts.role == "chair"].sort_values(["date", "start_s"], kind="stable")
    return chair.assign(words=chair.text.str.split().str.len()).reset_index(drop=True)


# ---------------------------------------------------------------- scorers: P(hawkish) - P(dovish)

def word_scores(past, texts):
    """First scorer: logistic regression on 1- and 2-word sequences."""
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                          LogisticRegression(C=1.0, max_iter=2000)).fit(past.text, past.y)
    p = model.predict_proba(texts)
    return p[:, 2] - p[:, 0]  # classes are in the order -1, 0, 1


def encode(tokenizer, texts):
    return tokenizer(texts, truncation=True, max_length=TOKENS, padding=True, return_tensors="pt")


def model_scores(model, tokenizer, texts):
    import torch

    model.eval()
    order, scores = np.argsort([len(text) for text in texts]), np.zeros(len(texts))
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
        for i in range(0, len(order), 64):
            rows = order[i:i + 64]
            p = model(**encode(tokenizer, [texts[j] for j in rows])).logits.float().softmax(-1).numpy()
            scores[rows] = p[:, 2] - p[:, 0]
    return scores


def batches(order, texts):
    """Shuffled batches of similar length, to waste less padding."""
    for i in range(0, len(order), BATCH * 20):
        chunk = sorted(order[i:i + BATCH * 20], key=lambda j: len(texts[j]))
        parts = [chunk[k:k + BATCH] for k in range(0, len(chunk), BATCH)]
        yield from (parts[k] for k in np.random.permutation(len(parts)))


def fine_tune(first, past):
    """Second scorer: the ChronoBERT edition that ends before ``first``, trained on earlier labels."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    texts, y = past.text.tolist(), torch.tensor(past.y.to_numpy() + 1)
    name = f"manelalab/chrono-bert-v1-{first - 1}1231"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3)
    steps = EPOCHS * math.ceil(len(texts) / BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    model.train()
    step = 0
    for _ in range(EPOCHS):
        for rows in batches(np.random.permutation(len(texts)), texts):
            with torch.autocast("cpu", torch.bfloat16):
                logits = model(**encode(tokenizer, [texts[j] for j in rows])).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), y[rows])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            if step % 50 == 0:
                print(f"{first}: step {step}/{steps}, loss {loss.item():.3f}", flush=True)
    return model, tokenizer


def saved(name, rows, keys):
    """Scores written by ``train`` for exactly these rows, in this order."""
    scores = pd.concat([pd.read_parquet(WORK / f"{name}_{first}.parquet") for first in BLOCK_STARTS]).sort_index()
    if not (scores.index.equals(rows.index) and scores[keys].equals(rows[keys])):
        raise ValueError(f"the saved {name} do not match the current sentences: train again")
    return scores.score


# ---------------------------------------------------------------- the scorers' check

def judged(labels):
    """Labelled press-conference sentences that are hawkish or dovish."""
    return labels[(labels.conference > 0) & (labels.y != 0)]


def check_scorer(rows, level):
    """AUC of hawkish against dovish, with an interval that resamples conferences."""
    groups = [(group.y.to_numpy() == 1, group.score.to_numpy()) for _, group in rows.groupby("conference")]
    rng, draws = np.random.default_rng(SEED), []
    for _ in range(DRAWS):
        y, score = map(np.concatenate, zip(*(groups[i] for i in rng.integers(len(groups), size=len(groups)))))
        if 0 < y.sum() < len(y):
            draws.append(roc_auc_score(y, score))
    auc = roc_auc_score(rows.y == 1, rows.score)
    low, high = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    verdict = "passes" if auc >= PASS_AUC and low > 0.5 else "fails"
    print(f"AUC {auc:.3f}, {level:.1%} interval [{low:.3f}, {high:.3f}], {len(rows)} sentences, "
          f"{len(groups)} conferences: {verdict}")


# ---------------------------------------------------------------- surprise and novelty

def compare(now, before):
    """Add surprise and novelty to one conference's sentences, given those of the year before."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    earlier = vectorizer.fit_transform(before.text)
    similarity = (vectorizer.transform(now.text) @ earlier.T).toarray()
    top = np.argpartition(-similarity, NEIGHBOURS, axis=1)[:, :NEIGHBOURS]
    weight = np.take_along_axis(similarity, top, axis=1)
    total = weight.sum(1)
    matched = (weight * before.score.to_numpy()[top]).sum(1) / np.where(total > 0, total, 1)
    expected = np.where(total > 0, matched, before.score.mean())
    return now.assign(surprise=now.score - expected, novelty=1 - similarity.max(1))


def compare_all(chair):
    """Measure every conference with enough others in the year before it."""
    groups = dict(list(chair[chair.words >= MIN_WORDS].groupby("day")))
    done = []
    for day, rows in groups.items():
        before = [groups[d] for d in groups if day - YEAR <= d < day]
        if len(before) >= MIN_PRIOR:
            done.append(compare(rows, pd.concat(before)))
    return pd.concat(done)


def check_measure(name, x, y):
    """One-sided permutation test that the rank correlation is positive."""
    rng, a, b = np.random.default_rng(SEED), rankdata(x), rankdata(y)
    rho = np.corrcoef(a, b)[0, 1]
    draws = np.array([np.corrcoef(a, rng.permutation(b))[0, 1] for _ in range(10_000)])
    p = (1 + np.sum(draws >= rho)) / (1 + len(draws))
    print(f"{name}: rho {rho:+.3f}, p {p:.4f}, {len(x)} conferences: {'passes' if p < 0.05 else 'fails'}")


def measure(chair):
    chair["day"] = pd.to_datetime(chair.date.astype(str))
    measured = compare_all(chair)
    out = chair.join(measured[["surprise", "novelty"]])
    out[["date", "section", "start_s", "words", "score", "surprise", "novelty"]].to_csv(
        REPORT / "sentence_scores.csv", index=False, float_format="%.5f")

    facts = pd.read_csv(ROOT / "fomc_phrases/outputs/merged_fomc.csv", parse_dates=["date"]).set_index("date")
    means = measured.groupby("day")[["surprise", "novelty"]].mean()
    rate = facts.rate_change_bps.reindex(sorted(chair.day.unique()))
    usual = pd.Series({day: rate[(rate.index >= day - YEAR) & (rate.index < day)].mean() for day in means.index})
    table = means.assign(tighter=rate - usual, rewritten=facts.tfidf_dissim_prev)
    for name, column, fact in (("surprise and a tighter decision", "surprise", "tighter"),
                               ("novelty and a rewritten statement", "novelty", "rewritten")):
        rows = table.dropna(subset=[fact])
        check_measure(name, rows[column], rows[fact])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("words", "check", "measure"):
        steps.add_parser(name)
    steps.add_parser("train").add_argument("first", type=int, choices=BLOCK_STARTS)
    args = parser.parse_args()

    transcripts = pd.read_csv(WORK / "sentences.csv")
    if args.step == "words":
        labels = load_labels(transcripts)
        check_scorer(pd.concat([rows.assign(score=word_scores(labels[labels.year < year], rows.text))
                                for year, rows in judged(labels).groupby("year")]), 0.95)
    elif args.step == "train":
        labels, years = load_labels(transcripts), range(args.first, args.first + BLOCK_YEARS)
        model, tokenizer = fine_tune(args.first, labels[labels.year < args.first])
        test, chair = judged(labels), chair_sentences(transcripts)
        for name, rows in (("check", test[test.year.isin(years)]), ("scores", chair[(chair.date // 10000).isin(years)])):
            rows = rows.assign(score=model_scores(model, tokenizer, rows.text.str.lower().tolist()))
            rows.to_parquet(WORK / f"{name}_{args.first}.parquet")
    elif args.step == "check":
        rows = judged(load_labels(transcripts))
        check_scorer(rows.assign(score=saved("check", rows, ["conference", "text"])), 0.975)
    else:
        chair = chair_sentences(transcripts)
        measure(chair.assign(score=saved("scores", chair, ["date", "text"]).round(5)))


if __name__ == "__main__":
    main()
