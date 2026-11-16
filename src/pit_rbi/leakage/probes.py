"""Masked-fact probes: does a checkpoint know things from after its cutoff?

The lookahead guarantee of the whole pipeline rests on the claim that each
ChronoBERT vintage was trained only on text up to its cutoff. That claim is
taken from the model authors; this module is an independent check on it. Each
probe is a sentence with one ``[MASK]`` whose answer became public on
``fact_date``. A vintage should be able to fill probes dated on/before its
cutoff and should *fail* probes dated after it. A post-cutoff probe that passes
is flagged: either the checkpoint leaks, or the probe is guessable without
knowing the fact (inspect ``top_predictions`` before concluding anything).

Scoring is deliberately crude: a probe passes if any answer starts with one of
the top-k predicted tokens (so the first word-piece of a multi-token name
counts). Probes live in YAML so more can be added without touching code.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from ..schemas import Vintage

MASK = "[MASK]"
MaskFiller = Callable[[str, int], List[str]]  # (text with [MASK], top_k) -> predicted tokens


class Probe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    answers: List[str]
    fact_date: date
    note: Optional[str] = None

    @field_validator("text")
    @classmethod
    def _one_mask(cls, v: str) -> str:
        if v.count(MASK) != 1:
            raise ValueError("probe text must contain exactly one [MASK]")
        return v


def load_probes(path: Path) -> List[Probe]:
    probes = [Probe.model_validate(p) for p in yaml.safe_load(Path(path).read_text())["probes"]]
    if len({p.id for p in probes}) != len(probes):
        raise ValueError("duplicate probe id")
    return probes


class HFMaskFiller:
    """Top-k fill-mask predictions from one checkpoint (weights loaded lazily)."""

    def __init__(self, repo_id: str, device: str = "cpu"):
        self.repo_id, self.device = repo_id, device
        self._tok = self._model = None

    def __call__(self, text: str, top_k: int) -> List[str]:
        import torch
        from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

        if self._model is None:
            self._tok = AutoTokenizer.from_pretrained(self.repo_id)
            config = AutoConfig.from_pretrained(self.repo_id)
            if hasattr(config, "reference_compile"):
                config.reference_compile = False
            self._model = AutoModelForMaskedLM.from_pretrained(self.repo_id, config=config).to(self.device).eval()
        enc = self._tok(text.replace(MASK, self._tok.mask_token), return_tensors="pt").to(self.device)
        pos = enc["input_ids"][0].tolist().index(self._tok.mask_token_id)
        with torch.no_grad():
            logits = self._model(**enc).logits[0, pos]
        return [self._tok.decode(i) for i in logits.topk(top_k).indices.tolist()]


def is_correct(predictions: Sequence[str], answers: Sequence[str]) -> bool:
    preds = [p.strip().lower() for p in predictions]
    for a in (a.strip().lower() for a in answers):
        if any(p == a or (len(p) >= 3 and a.startswith(p)) for p in preds if p):
            return True
    return False


def run_probes(
    vintages: Sequence[Vintage],
    probes: Sequence[Probe],
    filler_factory: Callable[[str], MaskFiller] = HFMaskFiller,
    top_k: int = 5,
) -> pd.DataFrame:
    """Long table, one row per (vintage, probe)."""
    rows = []
    for v in vintages:
        filler = filler_factory(v.repo_id)  # dropped after this vintage, freeing its weights
        for p in probes:
            preds = filler(p.text, top_k)
            correct = is_correct(preds, p.answers)
            post = v.cutoff is None or p.fact_date > v.cutoff
            rows.append(
                {
                    "vintage": v.repo_id,
                    "cutoff": v.cutoff,
                    "probe": p.id,
                    "fact_date": p.fact_date,
                    "post_cutoff": post,
                    "correct": correct,
                    # A point-in-time model answering a post-cutoff fact needs a look.
                    "flag": bool(v.point_in_time and post and correct),
                    "top_predictions": " | ".join(s.strip() for s in preds),
                }
            )
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Vintage-level view: pre- vs post-cutoff accuracy and what got flagged."""
    out = []
    for vintage, g in results.groupby("vintage", sort=True):
        pre, post = g[~g.post_cutoff], g[g.post_cutoff]
        out.append(
            {
                "vintage": vintage,
                "cutoff": g.cutoff.iloc[0],
                "n_pre": len(pre),
                "pre_cutoff_acc": pre.correct.mean() if len(pre) else float("nan"),
                "n_post": len(post),
                "post_cutoff_acc": post.correct.mean() if len(post) else float("nan"),
                "flagged": ", ".join(g[g.flag].probe) or "-",
            }
        )
    return pd.DataFrame(out)


def pivot(results: pd.DataFrame) -> pd.DataFrame:
    """Vintage x probe grid: 'ok'/'-' before the cutoff, '.'/'LEAK?' after it."""
    def cell(r) -> str:
        if r.post_cutoff:
            return "LEAK?" if r.correct else "."
        return "ok" if r.correct else "-"

    return results.assign(cell=results.apply(cell, axis=1)).pivot(index="vintage", columns="probe", values="cell")
