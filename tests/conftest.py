"""Shared builders. All test data is synthetic and flagged as such."""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from pit_text.asof import Store
from pit_text.schemas import Document, Surprise

ET = ZoneInfo("America/New_York")
WORDS = (
    "inflation growth liquidity repo stance accommodative tightening dollar credit "
    "output food fuel core projection risks balanced withdrawal durable transmission"
).split()


def et(y, m, d, hh=10, mm=0) -> datetime:
    return datetime(y, m, d, hh, mm, tzinfo=ET)


def make_doc(when: datetime, text: str, doc_type="statement", available_at=None, doc_id=None) -> Document:
    return Document(
        doc_id=doc_id or f"{when:%Y-%m-%d}_{doc_type}",
        doc_type=doc_type,
        period=when.astimezone(ET).date(),
        text=text,
        available_at=available_at or when,
        synthetic=True,
    )


def make_surprise(when: datetime, target: float, path: float, lag=timedelta(hours=24)) -> Surprise:
    return Surprise(
        event_id=f"{when.astimezone(ET):%Y-%m-%dT%H%M}",
        event_datetime=when,
        target=target,
        path=path,
        available_at=when + lag,
        synthetic=True,
    )


def make_world(n=16, seed=0, start=None, with_minutes=True):
    """n events ~45 days apart, each with a statement (and minutes 14 days later)."""
    rng = np.random.default_rng(seed)
    start = start or et(2018, 2, 7)
    docs, surs = [], []
    for i in range(n):
        when = start + timedelta(days=45 * i)
        text = " ".join(rng.choice(WORDS, size=40))
        docs.append(make_doc(when, text))
        if with_minutes:
            docs.append(
                make_doc(when, "minutes " + " ".join(rng.choice(WORDS, size=40)), "minutes",
                         available_at=when + timedelta(days=14, hours=7))
            )
        surs.append(make_surprise(when, float(rng.normal()), float(rng.normal())))
    return docs, surs


@pytest.fixture
def world():
    return make_world()


@pytest.fixture
def store(world):
    return Store(*world)


class FakeTokenizer:
    """Whitespace tokenizer with the slice of the HF interface the pipeline uses."""

    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0
    model_max_length = 64

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True, **_):
        import re

        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        ids = [3 + (sum(map(ord, text[a:b])) % 50) for a, b in spans]
        return {"input_ids": ids, "offset_mapping": spans}


class FakeEncoder:
    """Deterministic 6-d 'embedding' (bag of token ids); counts encode calls."""

    def __init__(self, repo_id="fake"):
        self.repo_id = repo_id
        self.tokenizer = FakeTokenizer()
        self.calls = 0
        self.chunks_seen = 0

    def encode(self, chunks, pooling):
        self.calls += 1
        self.chunks_seen += len(chunks)
        out = np.zeros((len(chunks), 6), dtype=np.float32)
        for i, c in enumerate(chunks):
            for tok in c.input_ids[1:-1]:
                out[i, tok % 6] += 1.0
            if pooling == "mean":
                out[i] /= max(len(c.input_ids) - 2, 1)
        return out
