from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import FakeTokenizer
from pit_text.chunking import ChunkConfig, chunk_document

TOK = FakeTokenizer()


@given(
    words=st.lists(st.text(alphabet="abcdefgh", min_size=1, max_size=6), min_size=1, max_size=200),
    window=st.integers(min_value=3, max_value=40),
    data=st.data(),
)
@settings(max_examples=200, deadline=None)
def test_chunks_cover_whole_doc_and_map_back(words, window, data):
    stride = data.draw(st.integers(min_value=1, max_value=window - 2))
    cfg = ChunkConfig(window=window, stride=stride)
    text = "  ".join(words)
    chunks = chunk_document("d", text, TOK, cfg)
    full = TOK(text)
    ids, offsets = full["input_ids"], full["offset_mapping"]

    covered = set()
    for i, c in enumerate(chunks):
        assert c.doc_id == "d" and c.chunk_idx == i
        assert len(c.input_ids) <= cfg.window                       # never over the limit
        assert c.input_ids[0] == TOK.cls_token_id and c.input_ids[-1] == TOK.sep_token_id
        assert list(c.input_ids[1:-1]) == ids[c.token_start:c.token_end]   # token mapping
        assert text[c.char_start:c.char_end].split() == words[c.token_start:c.token_end]  # char mapping
        assert (c.char_start, c.char_end) == (offsets[c.token_start][0], offsets[c.token_end - 1][1])
        covered.update(range(c.token_start, c.token_end))
    assert covered == set(range(len(ids)))                          # nothing dropped
    assert chunks[0].token_start == 0 and chunks[-1].token_end == len(ids)
    for a, b in zip(chunks, chunks[1:]):
        assert a.token_start < b.token_start <= a.token_end         # ordered, no gaps


def test_short_doc_is_one_chunk():
    chunks = chunk_document("d", "a b c", TOK, ChunkConfig(window=10, stride=4))
    assert len(chunks) == 1 and (chunks[0].token_start, chunks[0].token_end) == (0, 3)


def test_overlap_matches_stride():
    chunks = chunk_document("d", " ".join("w" * 1 for _ in range(30)), TOK, ChunkConfig(window=12, stride=6))
    assert [(c.token_start, c.token_end) for c in chunks] == [(0, 10), (6, 16), (12, 22), (18, 28), (20, 30)]


def test_config_validation_and_hash():
    with pytest.raises(ValueError):
        ChunkConfig(window=10, stride=9)  # would skip a token between windows
    assert ChunkConfig(10, 4).hash() == ChunkConfig(10, 4).hash() != ChunkConfig(10, 5).hash()
    with pytest.raises(ValueError):
        chunk_document("d", "a b", TOK, ChunkConfig(window=128, stride=64))  # > model_max_length
    with pytest.raises(ValueError):
        chunk_document("d", "   ", TOK, ChunkConfig(window=10, stride=4))
