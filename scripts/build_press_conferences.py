"""Timed, speaker-labelled sentences for the FOMC press conferences.

The Board's transcripts name the speakers but carry no times. This recognises the speech in
the Board's recordings and matches it to the transcript word by word. The text kept is the
transcript's. Times are seconds from the Chair's first word, not clock times: only the
scheduled start is published. The recordings' own captions are not used, because in some
the clock jumps by up to a minute.

    pip install faster-whisper      # also needs ffmpeg and pdftotext (poppler)
    python scripts/build_press_conferences.py

The first run takes about two CPU minutes per conference and caches the recognised words;
delete words/<date>.csv to redo one.
Output, git-ignored: sentences.csv and coverage.csv in data/press-conferences/.
"""
from __future__ import annotations

import csv
import datetime
import difflib
import json
import re
import subprocess
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "press-conferences"
FED = "https://www.federalreserve.gov"
ACCOUNT = "66043936001"  # the Board's account with its video host, Brightcove
MIN_RUN = 3  # consecutive words that must agree to count as a match
LEAD, MAX_PAUSE = 10, 8  # a longer pause (s) within the first LEAD matched words is not the Chair's
MIN_MATCHED = 0.8  # a lower share means the wrong recording or audio too poor to time

NAME = r"(?:Mc)?[A-ZÀ-Þ][A-ZÀ-Þ.’'-]*"
SPEAKER = re.compile(rf"\s{{3,}}({NAME}(?:\s+{NAME}){{0,4}}[.:]|CHAIR(?:MAN)? {NAME})\s+(.*)")
PAGE_EDGE = re.compile(r"\s*(?:Page )?\d+ of \d+\s*|\s*[A-Z][a-z]+ \d+(?:[–-]\d+)?, \d{4}\s.*(?:FINAL|PRELIMINARY)\s*")
FOOTNOTE = re.compile(r"^\s*(\d{1,2})\s*$", re.M)  # its number, alone on a line below the speech
STAFF = ["MICHELLE SMITH", "JOE PAVEL"]
ABBREVIATION = re.compile(r"(?:[A-Za-z]\.)+|(?:Mr|Ms|Mrs|Dr|Ph\.D|St|vs|ex)\.")


def get(url, **headers):
    request = urllib.request.Request(url, headers={"User-Agent": "research-script/1.0", **headers})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def conference_pages():
    """{YYYYMMDD: page address}. The Board has used both presconf and pressconf."""
    found = {}
    for name in ["fomccalendars", *(f"fomchistorical{y}" for y in range(2011, datetime.date.today().year))]:
        try:
            html = get(f"{FED}/monetarypolicy/{name}.htm").decode()
        except urllib.error.HTTPError as error:
            if error.code == 404 and name != "fomccalendars":  # recent years are not archived yet
                continue
            raise
        found |= {date: page for page, date in re.findall(r"(/monetarypolicy/fomcpress?conf(\d{8})\.htm)", html)}
    return dict(sorted(found.items()))


def transcript(date):
    pdf = get(f"{FED}/mediacenter/files/FOMCpresconf{date}.pdf")
    return subprocess.run(["pdftotext", "-layout", "-", "-"], input=pdf, check=True, capture_output=True).stdout.decode()


def recognised(date, page):
    """[(word, seconds)] heard in the recording, cached."""
    cache = OUT / "words" / f"{date}.csv"
    if not cache.exists():
        part = cache.with_suffix(".part")
        with open(part, "w", newline="") as f:
            csv.writer(f).writerows(recognise(page))
        part.rename(cache)
    with open(cache, newline="") as f:
        return [(word, float(t)) for word, t in csv.reader(f)]


def recognise(page):
    from faster_whisper import WhisperModel

    player = get(f"https://players.brightcove.net/{ACCOUNT}/default_default/index.min.js").decode()
    key = re.search(r'policyKey:"([^"]+)"', player)[1]  # public: every visitor's browser sends it
    video = re.search(r'data-video-id="(\d+)"', get(FED + page).decode())[1]
    record = json.loads(get(f"https://edge.api.brightcove.com/playback/v1/accounts/{ACCOUNT}/videos/{video}",
                            Accept=f"application/json;pk={key}"))
    files = [s for s in record["sources"] if s.get("container") == "MP4" and s["src"].startswith("https:")]
    url = min(files, key=lambda s: s["height"])["src"]
    pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-rw_timeout", "60000000", "-i", url, "-ac", "1", "-ar",
                          "16000", "-f", "s16le", "-"], check=True, capture_output=True).stdout
    audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    if len(audio) / 16000 < record["duration"] / 1000 - 5:  # ffmpeg exits 0 when the download is cut off
        raise OSError(f"{page}: recording cut short")
    model = WhisperModel("tiny.en", device="cpu", compute_type="int8", cpu_threads=1)
    segments, _ = model.transcribe(audio, language="en", word_timestamps=True, beam_size=1, vad_filter=True,
                                   condition_on_previous_text=False)
    return [(word, round(w.start, 2)) for s in segments for w in s.words if (word := norm(w.word))]


def norm(word):
    return re.sub(r"[^a-z0-9]", "", word.lower())


def turns(text):
    """[(speaker, words)] from pdftotext -layout output."""
    out = []
    for page in text.split("\f"):
        page = "\n".join(line for line in page.splitlines() if not PAGE_EDGE.fullmatch(line))
        speech, *notes = FOOTNOTE.split(page)
        for number in notes[::2]:
            speech = re.sub(rf"(?:(?<=[a-z][.,?”])\s*|(?<=\d[.,?”])\s+){number}(?!\S)", "", speech)
        for line in speech.splitlines():
            if m := SPEAKER.match(line):
                out.append((" ".join(m[1].rstrip(".:").split()), m[2].split()))
            elif out and (new := line.split()):
                words = out[-1][1]
                broken = words and words[-1].endswith(("-", "—"))  # a compound split across lines, unless "low- and"
                if broken and not (words[-1].endswith("-") and new[0] in ("and", "or")):
                    words[-1] += new.pop(0)
                words += new
    return out


def role(speaker):
    if speaker.startswith("CHAI"):  # also CHAIMRAN and CHAIRIMAN
        return "chair"
    return "staff" if difflib.get_close_matches(speaker, STAFF, cutoff=0.9) else "reporter"  # some names are misspelled


def sentence_ends(words):
    ends = [k + 1 for k, w in enumerate(words[:-1])
            if re.search(r"\w.*[.?!][”\"’)]*$", w) and not ABBREVIATION.fullmatch(w)]
    return [*ends, len(words)]


def align(words, heard):
    """Time of each word, and whether it was matched. Unmatched words are interpolated, or
    extrapolated at the average pace before the first match and after the last."""
    blocks = difflib.SequenceMatcher(None, [norm(w) for w in words], [w for w, _ in heard], autojunk=False).get_matching_blocks()
    known = {m.a + k: heard[m.b + k][1] for m in blocks if m.size >= MIN_RUN for k in range(m.size)}
    for a, b in pairwise(sorted(known)[:LEAD]):
        if known[b] - known[a] > MAX_PAUSE:  # words before it were heard in the silence before the speech
            known = {k: t for k, t in known.items() if k >= b}
    matched = [k in known for k in range(len(words))]
    if len(known) < 2:
        return [0.0] * len(words), matched
    first, last = min(known), max(known)
    pace = (known[last] - known[first]) / (last - first)
    known[0] = known[first] - first * pace
    known[len(words) - 1] = known[last] + (len(words) - 1 - last) * pace
    at = sorted(known)
    return np.interp(range(len(words)), at, [known[k] for k in at]).tolist(), matched


def build(date, text, heard):
    """(sentence rows, coverage row) for one conference."""
    spoken = turns(text)
    if not spoken or role(spoken[0][0]) != "chair":
        raise ValueError(f"{date}: the transcript does not open with the Chair")
    times, matched = align([w for _, words in spoken for w in words], heard)
    rows, base = [], 0
    for turn, (speaker, words) in enumerate(spoken):
        for a, b in pairwise([0, *sentence_ends(words)]):
            rows.append({"date": date, "turn": turn, "speaker": speaker, "role": role(speaker),
                         "section": "questions" if turn else "opening", "start_s": round(times[base + a] - times[0], 2),
                         "matched": round(np.mean(matched[base + a:base + b]), 2), "text": " ".join(words[a:b])})
        base += len(words)
    share = np.mean(matched)
    return rows, {"date": date, "words": base, "matched": round(share, 3), "used": bool(share >= MIN_MATCHED)}


def conference(date, page):
    return build(date, transcript(date), recognised(date, page))


def main():
    (OUT / "words").mkdir(parents=True, exist_ok=True)
    pages = conference_pages()
    with ProcessPoolExecutor() as pool:
        rows, coverage = zip(*pool.map(conference, pages, pages.values()))
    coverage = pd.DataFrame(coverage)
    pd.DataFrame([r for c, used in zip(rows, coverage.used) if used for r in c]).to_csv(OUT / "sentences.csv", index=False)
    coverage.to_csv(OUT / "coverage.csv", index=False)
    print(f"{coverage.used.sum()} of {len(coverage)} conferences timed; left out: {', '.join(coverage.date[~coverage.used])}")


if __name__ == "__main__":
    main()
