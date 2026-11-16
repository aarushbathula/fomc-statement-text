"""Split long documents into overlapping token windows.

Chunking always uses the tokenizer shipped with the checkpoint that will embed
the text, so the pipeline never substitutes a later tokenizer on its own.

Caveat, checked on the Hub: every ChronoBERT vintage ships the *same*
tokenizer file, and its vocabulary was fit on modern text (" Obama", " Biden",
" COVID" and " Brexit" are single tokens even in the 1999 checkpoint). The
tokenizer is therefore not point-in-time. What that leaks is only where
word-piece boundaries fall; the embeddings of those tokens were trained on
pre-cutoff text. Nothing in this repo can fix it, so it is documented instead.

``window`` counts tokens *including* the two special tokens added to each
chunk, so a chunk is never longer than the model's limit. The default is 1,024.
The checkpoints declare a maximum of 8,192, but that number is inherited from
the ModernBERT architecture config and is probably not the sequence length the
ChronoBERT vintages were pretrained with, so longer windows are untested ground.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, List, Tuple

N_SPECIAL = 2  # [CLS] ... [SEP]


@dataclass(frozen=True)
class ChunkConfig:
    window: int = 1024
    stride: int = 896

    def __post_init__(self):
        if not 0 < self.stride <= self.window - N_SPECIAL:
            raise ValueError("stride must be in (0, window - 2], otherwise tokens would be skipped")

    @property
    def content(self) -> int:
        return self.window - N_SPECIAL

    def hash(self) -> str:
        """Stable key for the embedding cache: changing the config must miss."""
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_idx: int
    token_start: int  # half-open [start, end) into the doc's content tokens
    token_end: int
    char_start: int   # half-open span into the doc's text
    char_end: int
    input_ids: Tuple[int, ...]  # with special tokens, ready for the model


def chunk_document(doc_id: str, text: str, tokenizer: Any, cfg: ChunkConfig) -> List[Chunk]:
    """Tokenise once, then slide a window of ``cfg.content`` tokens by ``cfg.stride``.

    Every content token lands in at least one chunk (the last window is
    anchored so nothing is dropped), and each chunk records the token and
    character span it came from, so chunk-level output maps back to the text.
    """
    limit = getattr(tokenizer, "model_max_length", None)
    if limit is not None and cfg.window > limit:
        raise ValueError(f"window {cfg.window} exceeds the checkpoint's max length {limit}")
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False)
    ids, offsets = list(enc["input_ids"]), list(enc["offset_mapping"])
    n = len(ids)
    if n == 0:
        raise ValueError(f"document {doc_id!r} has no tokens")
    starts = list(range(0, max(n - cfg.content, 0) + 1, cfg.stride))
    if starts[-1] + cfg.content < n:  # remainder not reached by the stride grid
        starts.append(n - cfg.content)
    chunks = []
    for i, s in enumerate(starts):
        e = min(s + cfg.content, n)
        chunks.append(
            Chunk(
                doc_id=doc_id,
                chunk_idx=i,
                token_start=s,
                token_end=e,
                char_start=offsets[s][0],
                char_end=offsets[e - 1][1],
                input_ids=(tokenizer.cls_token_id, *ids[s:e], tokenizer.sep_token_id),
            )
        )
    return chunks
