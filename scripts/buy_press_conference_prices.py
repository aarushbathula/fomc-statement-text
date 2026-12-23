"""Buy minute quotes for futures around each press conference from Databento, after showing the cost.

    uv run --no-project --python 3.12 --with databento scripts/buy_press_conference_prices.py

The API key is typed at a prompt and never saved. Nothing is bought until you type yes, and never
above LIMIT dollars. Finished files are skipped, so they are not paid for twice.
Databento limits its data to internal use: data/ is git-ignored and must stay that way.
"""
import csv
import getpass
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import databento as db
import requests
from run_press_conference_tests import MAIN, OTHERS, PRICES, WINDOWS, price_file

LIMIT = 5.00
ATTEMPTS = 6


def retry(call):
    """Call again after a server or connection error, up to ATTEMPTS times."""
    for attempt in range(ATTEMPTS):
        try:
            return call()
        except (db.BentoServerError, requests.ConnectionError, requests.Timeout):
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(2 ** attempt)


def query(window):
    return {"dataset": "GLBX.MDP3", "symbols": [MAIN, *OTHERS], "stype_in": "continuous", "schema": "bbo-1m",
            "start": window["window_start_utc"], "end": window["window_end_utc"]}


def download(client, window):
    """Save one conference and return its number of rows."""
    prices = retry(lambda: client.timeseries.get_range(**query(window))).to_df()
    path = price_file(PRICES, window["date"])
    part = path.with_suffix(".part")
    prices.to_csv(part)
    part.rename(path)
    return len(prices)


def main():
    with open(WINDOWS, newline="") as file:
        windows = [window for window in csv.DictReader(file) if not price_file(PRICES, window["date"]).exists()]
    if not windows:
        sys.exit("All files are already downloaded.")
    client = db.Historical(getpass.getpass("Databento API key: "))
    with ThreadPoolExecutor(4) as pool:
        cost = sum(pool.map(lambda window: retry(lambda: client.metadata.get_cost(**query(window))), windows))
        print(f"Cost: ${cost:.2f} for {len(windows)} files")
        if cost > LIMIT:
            sys.exit(f"That is above the ${LIMIT:.2f} limit, so nothing was bought.")
        if input("Type yes to buy: ").strip().lower() != "yes":
            sys.exit("Nothing was bought.")
        PRICES.mkdir(parents=True, exist_ok=True)
        rows = list(pool.map(lambda window: download(client, window), windows))
    print(f"Saved {len(rows)} files, {sum(rows):,} rows")
    if empty := [window["date"] for window, count in zip(windows, rows) if not count]:
        print("No prices in:", " ".join(empty))


if __name__ == "__main__":
    main()
