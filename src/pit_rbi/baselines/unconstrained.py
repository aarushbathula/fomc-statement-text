"""CONTAMINATED benchmark: the same embedding pipeline with a modern encoder.

This featurizer deliberately violates the lookahead invariant in exactly one
place, the encoder: a model such as ModernBERT was trained on text from after
most of the sample, so it "knows" what later happened. Everything downstream
(PCA basis, scaler, penalty, coefficients) is still point-in-time, so the gap
between this and the Chrono results isolates contamination from the encoder.

It exists only for that comparison. Its name carries the word CONTAMINATED so
no output table can be read as a clean result.
"""
from __future__ import annotations

from typing import Optional, Sequence

from ..embed import Embedder, EmbeddingFeaturizer
from ..schemas import Vintage

CONTAMINATED_NAME = "unconstrained[CONTAMINATED]"


def unconstrained_featurizer(
    repo_id: str,
    embedder: Embedder,
    pca_components: int,
    corpus_doc_types: Optional[Sequence[str]] = None,
) -> EmbeddingFeaturizer:
    model = Vintage(repo_id=repo_id, cutoff=None, point_in_time=False)
    return EmbeddingFeaturizer(CONTAMINATED_NAME, lambda asof: model, embedder, pca_components, corpus_doc_types)
