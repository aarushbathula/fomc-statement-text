"""FOMC statements drafted by Fed staff before each meeting: alternative A (easiest) to C or D (tightest).

    python -m pip install pdfplumber
    python scripts/fetch_staff_drafts.py

Reads the Bluebook and Tealbook B PDFs listed in reports/stance-check/draft_sources.csv and writes
data/stance-check/drafts.csv. The drafts are marked-up copies of the previous statement, so
struck-out words are found by the line drawn through them and dropped. About three minutes on 4 CPU cores.
"""
from __future__ import annotations

import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from stage_fomc_inputs import fetch_checked

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "reports" / "stance-check" / "draft_sources.csv"
WORK = ROOT / "data" / "stance-check"

HEAD = re.compile(r"^(?:PRELIMINARY DRAFT OF )?"
                  r"(?:.*\bSTATEMENT\s*[–—-]\s*)?(?:[A-Z]+(?:[ /–-][A-Z]+)*\s+\d{4}\s+)?ALTERNATIVE\s+([A-D])[’']?"
                  r"(?:\s+FOR\s+[A-Z/ –-]+\d{4}(?:\s+FOMC)?)?$", re.I)
STOP = re.compile(r"^(THE CASE FOR|IMPLEMENTATION|.*DIRECTIVE|NOTE|TABLE|LONG-RUN|ARGUMENTS|OVERVIEW|DISCUSSION|RISKS|"
                  r"DEBT|MODEL|DRAFT|The directive for Alternative|For Alternative [A-D], the|Note:|Release Date|"
                  r"Decisions Regarding|"
                  r"(?:.*[–—-] ?)?(?:[A-Z]+ ){1,3}FOMC STATEMENT\b)|^\(?\d\d\)|^[*†] ")
JUNK = re.compile(r"^(Page \d+ of \d+|\d+ of \d+|Authorized for Public Release.*|.*Class I+ FOMC.*|Alternatives|"
                  r"\(This page.*|\[?Intentionally.*|\W*)$", re.I)
FRACTIONS = {"¼": "1/4", "½": "1/2", "¾": "3/4", "⅛": "1/8"}


def struck(word: dict, rules: list[tuple]) -> bool:
    """A thin horizontal rule crosses the middle of the word. An underline sits lower."""
    height, middle = word["bottom"] - word["top"], (word["top"] + word["bottom"]) / 2
    covered = sum(max(0, min(x1, word["x1"]) - max(x0, word["x0"])) for x0, x1, y in rules if abs(y - middle) < 0.22 * height)
    return covered > 0.5 * (word["x1"] - word["x0"])


def lines(page) -> list[tuple[str, str]]:
    """(whole line, line without struck-out words), margins excluded."""
    rules = [(r["x0"], r["x1"], (r["top"] + r["bottom"]) / 2) for r in page.rects + page.lines
             if abs(r["bottom"] - r["top"]) < 2.5 and r["x1"] - r["x0"] > 1]
    rows = defaultdict(list)
    for w in page.extract_words(extra_attrs=["upright"]):
        if w["upright"] and w["x1"] > 0.1 * page.width and w["x0"] < 0.9 * page.width:
            rows[round(w["bottom"] / 3)].append(w)
    out = []
    for _, row in sorted(rows.items()):
        row.sort(key=lambda w: w["x0"])
        out.append((re.sub(r"\s*[–—]\s*", "—", " ".join(w["text"] for w in row)).strip(),
                    " ".join(w["text"] for w in row if not struck(w, rules))))
    return out


def tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    for symbol, plain in FRACTIONS.items():
        text = re.sub(r"(?<=\d)\s?" + symbol, "-" + plain, text).replace(symbol, plain)
    text = re.sub(r"(^|(?<=[.;:?”\"] ))\d\.(?: (?=\S)|\s*$)", "", text)              # paragraph numbers
    text = re.sub(r"[\[\]]", "", text).replace("’", "'")
    text = re.sub(r"(?<= )(?![aA] )[A-Za-z] ", "", text)                    # letters of the vertical page tab
    return re.sub(r"\s+([.,;:])", r"\1", text).strip()


def statements(pages: list[list[tuple[str, str]]]) -> dict[str, str]:
    """Text under each 'Alternative X' heading. A draft ends at a new heading, or at a page break
    that follows a full stop unless the next page goes on with a numbered paragraph."""
    found, current = {}, None
    for page in pages:
        top = True
        for whole, kept in page:
            heading = HEAD.match(whole)
            if heading:
                name = heading.group(1).upper()
                if len(" ".join(found.get(name, []))) < 200:
                    found[name], current = [], name
                else:
                    current = None
                continue
            if JUNK.match(whole):
                continue
            ended = current and found[current] and re.search(r"[.\]]$", found[current][-1].strip())
            if STOP.match(whole) or (top and ended and not re.match(r"\[?\d\.|[a-z]", whole)):
                current = None
            top = False
            if current and kept:
                found[current].append(kept)
    return {name: tidy(" ".join(text)) for name, text in found.items()}


def pair(drafts: dict[str, str]) -> tuple[str, str] | None:
    """The easiest and tightest draft. Where either leaves the first paragraph blank, both start at the second."""
    tightest = drafts.get("D", drafts.get("C"))
    if "A" not in drafts or tightest is None:
        return None
    both = drafts["A"], tightest
    if any(re.search(r"met in ?(?:…|\.\.\.)", text) for text in both):
        both = tuple(text[text.index("Consistent with its statutory mandate"):] for text in both)
    return both


def read(job: tuple[str, str, str]) -> tuple[str, dict[str, str]]:
    import pdfplumber

    date, url, sha = job
    with pdfplumber.open(fetch_checked(url, WORK / "pdf" / Path(url).name, sha)) as pdf:
        return date, statements([lines(p) for p in pdf.pages])


def main() -> None:
    jobs = list(pd.read_csv(LIST, dtype=str).itertuples(index=False, name=None))
    with ProcessPoolExecutor() as pool:
        found = [(date, pair(drafts)) for date, drafts in pool.map(read, jobs)]
    WORK.mkdir(parents=True, exist_ok=True)
    rows = [(date, *both) for date, both in found if both]
    pd.DataFrame(rows, columns=["date", "easier", "tighter"]).to_csv(WORK / "drafts.csv", index=False)
    print(f"{len(rows)} of {len(found)} meetings have one easiest and one tightest draft; without:",
          *(date for date, both in found if not both))


if __name__ == "__main__":
    main()
