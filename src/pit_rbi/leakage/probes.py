"""Contrastive fact probes: does a checkpoint know things from after its cutoff?

The lookahead guarantee of the whole pipeline rests on the claim that each
ChronoBERT vintage was trained only on text up to its cutoff. That claim is
taken from the model authors; this module is an independent check on it.

A probe is a sentence template with one ``{}`` slot, a set of candidate
fillers (the true answer plus plausible alternatives) and the date the fact
became public. Each candidate is scored by the log-probability the model gives
its tokens in the slot, and the scores are normalised across the candidate set:

    P(true | candidates) = softmax(score)[answer]

Why contrastive rather than top-1 mask filling: most names are several
word-pieces ("Greens|pan", "Mal|hot|ra"), which a single ``[MASK]`` cannot
produce, and top-1 competes against the whole vocabulary. Normalising over a
fixed candidate set measures the same thing for one- and multi-token answers.

Scoring (``mode``):
  * ``l2r`` (default): for answer token i, mask tokens i..end of the answer and
    read off log P(token i). This is the chain rule, so the sum is a proper
    log P(answer | context, length).
  * ``single``: mask one answer token at a time with the others visible (plain
    pseudo-log-likelihood). Inflates multi-token candidates, since "pan" is
    near-certain once "Greens" is visible; kept for comparison.

Prior adjustment (``p_true_adj``): raw scores are dominated by how common and
how short a filler is. On the 1999 checkpoint "William Miller" (2 tokens,
common) outscores "Alan Greenspan" (3 tokens) in *any* sentence. So each
candidate is also scored in a content-free carrier (``NEUTRAL``) and the
difference, log P(c | template) - log P(c | neutral), is what gets normalised.
That is a pointwise-mutual-information score: how much the *fact context*
raises a candidate, net of its prior. ``p_true`` is the raw version.

The signature of a leakage-free family: for each fact, P(true) sits near chance
(1 / number of candidates) in vintages whose cutoff precedes ``fact_date`` and
rises only afterwards. Controls (ids starting ``ctrl_``, facts from before the
earliest cutoff) should be above chance in *every* vintage; they measure
whether the test has any power at all.
"""
from __future__ import annotations

import gc
import math
from datetime import date
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from ..schemas import Vintage

SLOT = "{}"
NEUTRAL = "This is about {}."  # carrier with no fact in it, for the prior adjustment
# (template, candidates) -> per candidate (log-score, number of answer tokens)
Scorer = Callable[[str, Sequence[str]], List[Tuple[float, int]]]


class Probe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    template: str
    candidates: List[str]
    answer: str
    fact_date: date
    note: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "Probe":
        if self.template.count(SLOT) != 1:
            raise ValueError(f"{self.id}: template must contain exactly one {SLOT}")
        if len(set(self.candidates)) != len(self.candidates) or len(self.candidates) < 2:
            raise ValueError(f"{self.id}: need at least two distinct candidates")
        if self.answer not in self.candidates:
            raise ValueError(f"{self.id}: answer must be one of the candidates")
        return self

    @property
    def is_control(self) -> bool:
        return self.id.startswith("ctrl_")

    @property
    def chance(self) -> float:
        return 1.0 / len(self.candidates)


def load_probes(path: Path) -> List[Probe]:
    probes = [Probe.model_validate(p) for p in yaml.safe_load(Path(path).read_text())["probes"]]
    if len({p.id for p in probes}) != len(probes):
        raise ValueError("duplicate probe id")
    return probes


def answer_span(offsets: Sequence[Tuple[int, int]], start: int, end: int) -> List[int]:
    """Token positions overlapping the character span [start, end) of the filler."""
    return [i for i, (a, b) in enumerate(offsets) if b > a and b > start and a < end]


class HFContrastiveScorer:
    """Scores candidate fillers with one masked-LM checkpoint (loaded lazily)."""

    def __init__(self, repo_id: str, device: str = "cpu", mode: str = "l2r", batch_size: int = 32):
        if mode not in ("l2r", "single"):
            raise ValueError(f"unknown mode {mode!r}")
        self.repo_id, self.device, self.mode, self.batch_size = repo_id, device, mode, batch_size
        self._tok = self._model = None

    def _load(self):
        if self._model is None:
            from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.repo_id)
            config = AutoConfig.from_pretrained(self.repo_id)
            if hasattr(config, "reference_compile"):
                config.reference_compile = False
            self._model = AutoModelForMaskedLM.from_pretrained(self.repo_id, config=config).to(self.device).eval()

    def __call__(self, template: str, candidates: Sequence[str]) -> List[Tuple[float, int]]:
        import torch

        self._load()
        tok, start = self._tok, template.index(SLOT)
        rows, owners, n_tokens = [], [], []  # rows: (masked ids, position, target id)
        for c, cand in enumerate(candidates):
            enc = tok(template.replace(SLOT, cand), return_offsets_mapping=True)
            ids = enc["input_ids"]
            span = answer_span(enc["offset_mapping"], start, start + len(cand))
            n_tokens.append(len(span))
            for j, pos in enumerate(span):
                masked = list(ids)
                for hide in (span[j:] if self.mode == "l2r" else [pos]):
                    masked[hide] = tok.mask_token_id
                rows.append((masked, pos, ids[pos]))
                owners.append(c)
        scores = [0.0] * len(candidates)
        for i in range(0, len(rows), self.batch_size):
            batch = rows[i : i + self.batch_size]
            width = max(len(r[0]) for r in batch)
            ids = torch.tensor([r[0] + [tok.pad_token_id] * (width - len(r[0])) for r in batch], device=self.device)
            mask = torch.tensor([[1] * len(r[0]) + [0] * (width - len(r[0])) for r in batch], device=self.device)
            with torch.no_grad():
                logits = self._model(input_ids=ids, attention_mask=mask).logits
            for k, (_, pos, target) in enumerate(batch):
                scores[owners[i + k]] += float(torch.log_softmax(logits[k, pos].float(), dim=-1)[target])
        return list(zip(scores, n_tokens))


def p_true(scores: Sequence[float], answer_idx: int) -> float:
    m = max(scores)
    z = sum(math.exp(s - m) for s in scores)
    return math.exp(scores[answer_idx] - m) / z


def run_probes(
    vintages: Sequence[Vintage],
    probes: Sequence[Probe],
    scorer_factory: Callable[[str], Scorer] = HFContrastiveScorer,
    flag_threshold: float = 0.5,
    on_vintage: Optional[Callable[[pd.DataFrame], None]] = None,
) -> pd.DataFrame:
    """Long table, one row per (vintage, probe).

    ``flag`` marks a point-in-time vintage giving a fact dated after its cutoff
    a prior-adjusted P(true) >= ``flag_threshold``. A flag is a prompt to look, not a verdict:
    the answer may simply be the most plausible candidate a priori.
    """
    rows = []
    for v in vintages:
        scorer = scorer_factory(v.repo_id)
        for p in probes:
            scored = scorer(p.template, p.candidates)
            logps = [s for s, _ in scored]
            adj = [s - prior for s, (prior, _) in zip(logps, scorer(NEUTRAL, p.candidates))]
            idx = p.candidates.index(p.answer)
            prob, prob_adj = p_true(logps, idx), p_true(adj, idx)
            post = v.cutoff is None or p.fact_date > v.cutoff
            rows.append(
                {
                    "vintage": v.repo_id,
                    "cutoff": v.cutoff,
                    "probe": p.id,
                    "control": p.is_control,
                    "fact_date": p.fact_date,
                    "post_cutoff": post,
                    "p_true": prob,
                    "chance": p.chance,
                    "rank": 1 + sum(s > logps[idx] for s in logps),
                    "top_candidate": p.candidates[max(range(len(logps)), key=logps.__getitem__)],
                    "p_true_adj": prob_adj,
                    "rank_adj": 1 + sum(s > adj[idx] for s in adj),
                    "top_candidate_adj": p.candidates[max(range(len(adj)), key=adj.__getitem__)],
                    "n_answer_tokens": scored[idx][1],
                    "flag": bool(v.point_in_time and post and prob_adj >= flag_threshold),
                }
            )
        del scorer
        gc.collect()  # one set of weights in memory at a time
        if on_vintage is not None:
            on_vintage(pd.DataFrame(rows))
    return pd.DataFrame(rows)


def matrix(results: pd.DataFrame, value: str = "p_true_adj") -> pd.DataFrame:
    """Vintage (rows, by cutoff) x probe (columns, by fact date) grid of P(true)."""
    order = results.drop_duplicates("probe").sort_values(["control", "fact_date"], ascending=[False, True])["probe"]
    return results.pivot(index="cutoff", columns="probe", values=value).sort_index()[list(order)]


def signature(results: pd.DataFrame, value: str = "p_true_adj") -> pd.DataFrame:
    """Per probe: P(true) in vintages before vs after the fact, against chance."""
    out, rank = [], "rank_adj" if value == "p_true_adj" else "rank"
    for probe, g in results.groupby("probe", sort=False):
        pre, post = g[g.post_cutoff], g[~g.post_cutoff]
        out.append(
            {
                "probe": probe,
                "control": bool(g.control.iloc[0]),
                "fact_date": g.fact_date.iloc[0],
                "chance": g.chance.iloc[0],
                "n_before": len(pre),
                "p_true_before": pre[value].mean() if len(pre) else float("nan"),
                "max_before": pre[value].max() if len(pre) else float("nan"),
                "top1_before": (pre[rank] == 1).mean() if len(pre) else float("nan"),
                "n_after": len(post),
                "p_true_after": post[value].mean() if len(post) else float("nan"),
                "top1_after": (post[rank] == 1).mean() if len(post) else float("nan"),
            }
        )
    return pd.DataFrame(out).sort_values(["control", "fact_date"], ascending=[False, True]).reset_index(drop=True)


def controls_summary(results: pd.DataFrame, value: str = "p_true_adj") -> pd.DataFrame:
    """Per vintage: how the pre-1999 controls fare. This is the power of the test."""
    c = results[results.control]
    rank = "rank_adj" if value == "p_true_adj" else "rank"
    return (
        c.groupby("cutoff")
        .agg(
            n_controls=("probe", "size"),
            top1=(rank, lambda r: int((r == 1).sum())),
            above_chance=(value, lambda p: int((p > c.loc[p.index, "chance"]).sum())),
            mean_p_true=(value, "mean"),
        )
        .reset_index()
    )
