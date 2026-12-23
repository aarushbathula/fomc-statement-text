"""Do prices move, minute by minute, with the Chair's words? The three tests in rules.md.

    python scripts/run_press_conference_tests.py [folder with the price files]

Prints effects and p-values, never prices. Databento's licence restricts sharing anything
derived from its data, so ask before publishing the output.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "press-conference-tests"
WINDOWS = REPORT / "price_windows.csv"
PRICES = ROOT / "data" / "press-conferences" / "prices"  # git-ignored

# Databento's continuous futures: v.0 is the contract that traded most the day before.
MAIN = "ZF.v.0"
OTHERS = {"ZT.v.0": "2-year futures", "ZN.v.0": "10-year futures", "ES.v.0": "S&P 500 futures"}
UNSCHEDULED = "2020-03-03"
DEGRADED = {"2024-09-18", "2025-09-17"}  # Databento reports reduced quality
MINUTES, MIN_QUOTED = 60, 45
LAGS = 3
DRAWS = 5000


def price_file(folder, date):
    return folder / f"{date}.bbo-1m.csv"


def price_changes(quotes, start):
    """One-minute changes in the midpoint, in basis points of price, for the hour after ``start``.

    A minute without a record had no new quote, so the last one still stands."""
    quotes = quotes.drop_duplicates("ts_recv", keep="last").set_index("ts_recv").sort_index()
    mid = (quotes.bid_px_00 + quotes.ask_px_00) / 2
    grid = pd.date_range(start, periods=MINUTES + 1, freq="min")
    if mid.reindex(grid[1:]).notna().sum() < MIN_QUOTED:
        return None
    return 1e4 * np.diff(np.log(mid.dropna().reindex(grid, method="ffill").to_numpy()))


def by_minute(sentences, values):
    """Sum of ``values`` over the sentences that start in each minute."""
    minute = (sentences.start_s // 60).astype(int)
    keep = minute.between(0, MINUTES - 1)
    return np.bincount(minute[keep], values[keep], minlength=MINUTES)


def total_by_minute(column):
    """Each minute's sum of ``column``, after removing the conference average."""
    def path(sentences, section=None):
        sentences = sentences.dropna(subset=[column])
        values = sentences[column] - sentences[column].mean()
        return by_minute(sentences, values.where(sentences.section == section, 0.0) if section else values)
    return path


def novelty_by_minute(sentences, section=None):
    """Each minute's word-weighted novelty, as a distance from the average."""
    sentences = sentences.dropna(subset=["novelty"])
    if section:
        sentences = sentences[sentences.section == section]
    average = np.average(sentences.novelty, weights=sentences.words)
    words = by_minute(sentences, sentences.words)
    return by_minute(sentences, (sentences.novelty - average) * sentences.words) / np.where(words > 0, words, 1)


def size(changes):
    """Absolute changes, as multiples of the conference's average."""
    return np.abs(changes) / np.nanmean(np.abs(changes))


def lagged(path, later=0):
    """The path in the same minute and the LAGS - 1 before it, or ``later`` minutes after those."""
    padded = np.concatenate([np.zeros(LAGS), path, np.zeros(LAGS + later)])
    return np.column_stack([padded[LAGS + later - k:LAGS + later - k + MINUTES] for k in range(LAGS)])


def moments(y, x):
    """Cross-products within a conference. Regressions on many samples only need to add these."""
    ok = np.isfinite(y)
    x, y = x[ok] - x[ok].mean(0), y[ok] - y[ok].mean()
    return x.T @ x, x.T @ y


def total_and_t(xx, xy):
    """Sum of the lag coefficients and its t-statistic, clustered by conference."""
    bread = np.linalg.pinv(xx.sum(0))
    beta = bread @ xy.sum(0)
    weights = (xy - xx @ beta) @ bread.sum(0)
    return beta.sum(), beta.sum() / np.sqrt(np.sum(weights ** 2))


def estimate(changes, designs, seed=0):
    """Sum of the lag coefficients, p-value from swapped conferences, and resampled 95% interval."""
    rng, n = np.random.default_rng(seed), len(changes)
    crossed = [[moments(y, x) for x in designs] for y in changes]
    all_xx = np.array([[pair[0] for pair in row] for row in crossed])
    all_xy = np.array([[pair[1] for pair in row] for row in crossed])
    own = np.arange(n)
    xx, xy = all_xx[own, own], all_xy[own, own]
    total, t = total_and_t(xx, xy)
    swapped = np.empty(DRAWS)
    for i in range(DRAWS):
        order = rng.permutation(n)
        while (order == own).any():
            order = rng.permutation(n)
        swapped[i] = total_and_t(all_xx[own, order], all_xy[own, order])[1]
    resampled = [total_and_t(xx[pick], xy[pick])[0] for pick in rng.integers(n, size=(DRAWS, n))]
    p = (1 + np.sum(np.abs(swapped) >= abs(t))) / (DRAWS + 1)
    return total, p, *np.percentile(resampled, [2.5, 97.5])


def out_of_sample(dates, changes, designs):
    """Share of variance explained from 2016, predicting each conference from earlier ones only."""
    parts = [moments(y, x) for y, x in zip(changes, designs)]
    error = base = 0.0
    for i, date in enumerate(dates):
        if date < "2016":
            continue
        beta = np.linalg.pinv(sum(xx for xx, _ in parts[:i])) @ sum(xy for _, xy in parts[:i])
        ok = np.isfinite(changes[i])
        y, x = changes[i][ok], designs[i][ok]
        error += np.sum((y - (x - x.mean(0)) @ beta) ** 2)
        base += np.sum(y ** 2)
    return 1 - error / base


def load(folder):
    """Prices and sentences by date, for the conferences the tests can use."""
    scores = pd.read_csv(REPORT / "sentence_scores.csv", dtype={"date": str})
    scores["date"] = pd.to_datetime(scores.date).dt.strftime("%Y-%m-%d")
    sentences = dict(list(scores[scores.date != UNSCHEDULED].groupby("date")))
    clock = pd.read_csv(WINDOWS).set_index("date").scheduled_start_new_york
    prices = {}
    for date in sentences:
        quotes = pd.read_csv(price_file(folder, date), parse_dates=["ts_recv"])
        start = pd.Timestamp(f"{date} {clock[date]}", tz="America/New_York").tz_convert("UTC")
        prices[date] = {symbol: price_changes(quotes[quotes.symbol == symbol], start) for symbol in (MAIN, *OTHERS)}
    return prices, sentences


def main(folder=PRICES):
    prices, sentences = load(Path(folder))
    signed = "Price change, bp; should be negative"
    tests = ((f"Tone. {signed}", "score", total_by_minute("score"), np.asarray, -1, 0.05),
             (f"Surprise. {signed}", "surprise", total_by_minute("surprise"), np.asarray, -1, 0.05 / 3),
             ("Novelty. Size of move; should be positive", "novelty", novelty_by_minute, size, 1, 0.05 / 3))
    for title, column, path, outcome, sign, level in tests:
        dates = [date for date in prices if sentences[date][column].notna().any()]

        def sample(symbol=MAIN, section=None, later=0, skip=()):
            kept = [date for date in dates if prices[date][symbol] is not None and date not in skip]
            return (kept, [outcome(prices[date][symbol]) for date in kept],
                    [lagged(path(sentences[date], section), later) for date in kept])

        def show(name, **choice):
            total, p, low, high = estimate(*sample(**choice)[1:])
            print(f"{name:32} {total:+.3f}  [{low:+.3f}, {high:+.3f}]  p = {p:.4f}")
            return total * sign > 0 and p < level

        print(f"\n{title}. {len(sample()[0])} conferences, needs p < {level:.4f}")
        print("Result:", "passes" if show("MAIN: 5-year futures") else "no detectable effect")
        for symbol, name in OTHERS.items():
            show(name, symbol=symbol)
        if column == "score":
            show("5-year, prepared opening only", section="opening")
        show("5-year, questions only", section="questions")
        show("5-year, without degraded days", skip=DEGRADED)
        for minutes in (2, 5):
            show(f"5-year, words {minutes} minutes later", later=minutes + LAGS - 1)
        if column == "score":
            print(f"Out of sample from 2016: {out_of_sample(*sample()):+.3%} of variance")


if __name__ == "__main__":
    main(*sys.argv[1:])
