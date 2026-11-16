"""Per-vintage document embeddings with a parquet cache.

Lookahead control: the caller says which checkpoint to use (a ``Vintage``
obtained from ``AsOf.select_vintage``); this module never picks one itself. The
vintage is part of the cache key, so the same document embedded for a 2019
event and a 2023 event is stored twice, once per checkpoint, and the two can
never be confused.

Cache key: ``(doc_id, vintage, pooling, chunk_cfg_hash)`` plus a hash of the
text, so an edited document with a reused ``doc_id`` is a miss, not a stale hit.
Weights are loaded only when there is at least one miss.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .asof import AsOf, Fitted
from .chunking import Chunk, ChunkConfig, chunk_document
from .schemas import Document, Example, Vintage

log = logging.getLogger(__name__)

Embedder = Callable[[Sequence[Document], Vintage], Dict[str, "DocEmbedding"]]


@dataclass
class DocEmbedding:
    doc_id: str
    chunks: np.ndarray      # (n_chunks, dim): chunk-level output, kept
    spans: pd.DataFrame     # chunk_idx, token_start, token_end, char_start, char_end
    doc: np.ndarray         # (dim,): mean over chunks


class HFEncoder:
    """A Hugging Face encoder, loaded lazily (tokenizer and weights separately)."""

    def __init__(self, repo_id: str, device: str = "cpu", batch_size: int = 4):
        self.repo_id, self.device, self.batch_size = repo_id, device, batch_size
        self._tokenizer = None
        self._model = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.repo_id)
        return self._tokenizer

    @property
    def model(self):
        if self._model is None:
            from transformers import AutoConfig, AutoModel

            log.info("loading weights for %s on %s", self.repo_id, self.device)
            config = AutoConfig.from_pretrained(self.repo_id)
            if hasattr(config, "reference_compile"):
                config.reference_compile = False  # ModernBERT: no torch.compile on CPU
            self._model = AutoModel.from_pretrained(self.repo_id, config=config).to(self.device).eval()
        return self._model

    def encode(self, chunks: Sequence[Chunk], pooling: str) -> np.ndarray:
        import torch

        pad = self.tokenizer.pad_token_id
        out = []
        for i in range(0, len(chunks), self.batch_size):
            batch = [c.input_ids for c in chunks[i : i + self.batch_size]]
            width = max(len(b) for b in batch)
            ids = torch.tensor([list(b) + [pad] * (width - len(b)) for b in batch], device=self.device)
            mask = torch.tensor([[1] * len(b) + [0] * (width - len(b)) for b in batch], device=self.device)
            with torch.no_grad():
                hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
            if pooling == "cls":
                pooled = hidden[:, 0]
            elif pooling == "mean":
                m = mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * m).sum(1) / m.sum(1)
            else:
                raise ValueError(f"unknown pooling {pooling!r}")
            out.append(pooled.float().cpu().numpy())
        return np.concatenate(out)


@lru_cache(maxsize=2)  # a run walks vintages in order; keep few sets of weights in RAM
def get_encoder(repo_id: str, device: str = "cpu", batch_size: int = 4) -> HFEncoder:
    return HFEncoder(repo_id, device, batch_size)


def _text_sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


class EmbeddingCache:
    """One parquet file per (vintage, pooling, chunk config); one row per chunk."""

    COLUMNS = ["doc_id", "text_sha", "vintage", "point_in_time", "pooling", "chunk_cfg_hash",
               "chunk_idx", "token_start", "token_end", "char_start", "char_end", "embedding"]

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._frames: Dict[Path, pd.DataFrame] = {}

    def _path(self, vintage: Vintage, pooling: str, cfg_hash: str) -> Path:
        return self.directory / f"{vintage.repo_id.replace('/', '__')}__{pooling}__{cfg_hash}.parquet"

    def _frame(self, path: Path) -> pd.DataFrame:
        if path not in self._frames:
            self._frames[path] = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=self.COLUMNS)
        return self._frames[path]

    def get(self, doc: Document, vintage: Vintage, pooling: str, cfg_hash: str) -> Optional[pd.DataFrame]:
        df = self._frame(self._path(vintage, pooling, cfg_hash))
        rows = df[(df["doc_id"] == doc.doc_id) & (df["text_sha"] == _text_sha(doc.text))]
        return rows.sort_values("chunk_idx") if len(rows) else None

    def put(self, rows: pd.DataFrame, vintage: Vintage, pooling: str, cfg_hash: str) -> None:
        path = self._path(vintage, pooling, cfg_hash)
        old = self._frame(path)
        old = old[~old["doc_id"].isin(rows["doc_id"])]  # replace stale text versions
        self._frames[path] = rows if old.empty else pd.concat([old, rows], ignore_index=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._frames[path].to_parquet(path, index=False)


def embed_documents(
    docs: Sequence[Document],
    vintage: Vintage,
    cache: EmbeddingCache,
    chunk_cfg: ChunkConfig,
    pooling: str = "mean",
    encoder_factory: Callable[[str], Any] = get_encoder,
) -> Dict[str, DocEmbedding]:
    """Embed ``docs`` with ``vintage``, computing only what the cache lacks."""
    cfg_hash = chunk_cfg.hash()
    found = {d.doc_id: cache.get(d, vintage, pooling, cfg_hash) for d in docs}
    missing = [d for d in docs if found[d.doc_id] is None]
    if missing:
        log.info("embedding %d docs with %s (%d cached)", len(missing), vintage.repo_id, len(docs) - len(missing))
        encoder = encoder_factory(vintage.repo_id)
        chunks: List[Chunk] = []
        sha = {d.doc_id: _text_sha(d.text) for d in missing}
        for d in missing:
            chunks.extend(chunk_document(d.doc_id, d.text, encoder.tokenizer, chunk_cfg))
        vectors = encoder.encode(chunks, pooling)
        rows = pd.DataFrame(
            {
                "doc_id": [c.doc_id for c in chunks],
                "text_sha": [sha[c.doc_id] for c in chunks],
                "vintage": vintage.repo_id,
                "point_in_time": vintage.point_in_time,
                "pooling": pooling,
                "chunk_cfg_hash": cfg_hash,
                "chunk_idx": [c.chunk_idx for c in chunks],
                "token_start": [c.token_start for c in chunks],
                "token_end": [c.token_end for c in chunks],
                "char_start": [c.char_start for c in chunks],
                "char_end": [c.char_end for c in chunks],
                "embedding": [v.astype(np.float32) for v in vectors],
            }
        )
        cache.put(rows, vintage, pooling, cfg_hash)
        for d in missing:
            found[d.doc_id] = cache.get(d, vintage, pooling, cfg_hash)
    out = {}
    for d in docs:
        rows = found[d.doc_id]
        mat = np.stack([np.asarray(v, dtype=np.float32) for v in rows["embedding"]])
        spans = rows[["chunk_idx", "token_start", "token_end", "char_start", "char_end"]].reset_index(drop=True)
        out[d.doc_id] = DocEmbedding(d.doc_id, mat, spans, mat.mean(axis=0))
    return out


class EmbeddingFeaturizer:
    """Embeddings -> point-in-time PCA scores, as a per-window featurizer.

    At each window: (1) ``resolve_model(asof)`` picks the encoder (for Chrono,
    the vintage strictly before ``t``); (2) every document public before ``t``
    is embedded with *that* encoder, so train and test live in one space;
    (3) the PCA basis is fit on those past embeddings only. The returned
    transform is stamped with ``fit_asof`` and carries the chosen encoder, so
    the event's own text is embedded by the model that was selected before it.
    """

    def __init__(
        self,
        name: str,
        resolve_model: Callable[[AsOf], Vintage],
        embedder: Embedder,
        pca_components: int,
        corpus_doc_types: Optional[Sequence[str]] = None,
    ):
        self.name = name
        self.resolve_model = resolve_model
        self.embedder = embedder
        self.pca_components = pca_components
        self.corpus_doc_types = corpus_doc_types

    def fit(self, asof: AsOf) -> Fitted[Callable[[Sequence[Example]], np.ndarray]]:
        model = self.resolve_model(asof)
        corpus = asof.documents(self.corpus_doc_types)
        asof.guard(corpus)
        if len(corpus) < 2:
            raise ValueError(f"{self.name}: fewer than 2 documents public before {asof.t.isoformat()}; raise min_train")
        emb = self.embedder(corpus, model)
        X = np.stack([emb[d.doc_id].doc for d in corpus])
        k = min(self.pca_components, X.shape[0] - 1, X.shape[1])
        pca = PCA(n_components=k, random_state=0).fit(X)

        def transform(examples: Sequence[Example]) -> np.ndarray:
            docs = [d for ex in examples for d in ex.docs]
            e = self.embedder(docs, model)
            rows = [np.mean([e[d.doc_id].doc for d in ex.docs], axis=0) for ex in examples]
            return pca.transform(np.stack(rows))

        return asof.stamp(transform, model=model.repo_id, point_in_time=model.point_in_time, n_components=k)
