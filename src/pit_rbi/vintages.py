"""ChronoBERT checkpoint registry and point-in-time selection.

The registry is discovered from the Hugging Face Hub (never hardcoded) and
cached to JSON. Only names and cutoff dates live here; weights are downloaded
lazily by ``embed.get_encoder`` the first time a vintage is actually needed.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence

from .asof import LookaheadError
from .schemas import Vintage, to_utc


class RegistryError(RuntimeError):
    """The Hub listing does not look the way this code expects. Stop and look."""


def parse_cutoff(repo_id: str, pattern: str) -> Optional[date]:
    m = re.match(pattern, repo_id)
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y%m%d").date()


def _hub_repo_ids(org: str) -> List[str]:
    from huggingface_hub import HfApi

    return [m.id for m in HfApi().list_models(author=org)]


def fetch_registry(
    org: str,
    pattern: str,
    confirmed: str,
    list_repo_ids: Callable[[str], Iterable[str]] = _hub_repo_ids,
) -> List[Vintage]:
    """Build the registry from the Hub listing for ``org``.

    Fails loudly (listing everything it saw) if the naming pattern does not
    match or the one confirmed checkpoint is missing, because a silently wrong
    cutoff date is a lookahead bug that no downstream test could catch.
    """
    names = sorted(list_repo_ids(org))
    vintages = []
    for name in names:
        try:
            cutoff = parse_cutoff(name, pattern)
        except ValueError as exc:
            raise RegistryError(f"{name!r} matches the pattern but has an unparseable date: {exc}")
        if cutoff is not None:
            vintages.append(Vintage(repo_id=name, cutoff=cutoff))
    found = {v.repo_id for v in vintages}
    if confirmed not in found:
        raise RegistryError(
            f"expected checkpoint {confirmed!r} not matched by pattern {pattern!r}. "
            f"Repos found under {org!r}: {names}"
        )
    cutoffs = [v.cutoff for v in vintages]
    if len(set(cutoffs)) != len(cutoffs):
        raise RegistryError(f"two checkpoints share a cutoff date: {sorted(found)}")
    return sorted(vintages, key=lambda v: v.cutoff)


def save_registry(vintages: Sequence[Vintage], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "vintages": [v.model_dump(mode="json") for v in vintages],
    }
    path.write_text(json.dumps(payload, indent=2))


def load_registry(path: Path) -> List[Vintage]:
    return [Vintage.model_validate(v) for v in json.loads(path.read_text())["vintages"]]


def get_registry(org: str, pattern: str, confirmed: str, cache: Path, refresh: bool = False) -> List[Vintage]:
    """Cached registry; hits the Hub only when the cache is missing or on refresh."""
    if cache.exists() and not refresh:
        return load_registry(cache)
    vintages = fetch_registry(org, pattern, confirmed)
    save_registry(vintages, cache)
    return vintages


def select_vintage(t: datetime, registry: Sequence[Vintage], override: Optional[str] = None) -> Vintage:
    """Latest checkpoint whose cutoff is **strictly before** the date of ``t``.

    Strict, because a checkpoint with cutoff D may contain text published at
    any time on day D, including after an announcement made on D. The date of
    ``t`` is taken in UTC: RBI events are in IST (UTC+5:30), so the UTC date is
    never later than the local date and the rule can only err towards an older
    checkpoint.

    ``override`` forces a specific checkpoint (smoke mode) but is still subject
    to the same strict check, so an override can never introduce lookahead.
    """
    day = to_utc(t).date()
    if override is not None:
        match = [v for v in registry if v.repo_id == override]
        if not match:
            raise KeyError(f"override {override!r} is not in the registry")
        if not match[0].cutoff < day:
            raise LookaheadError(f"override {override} (cutoff {match[0].cutoff}) is not before {day}")
        return match[0]
    eligible = [v for v in registry if v.point_in_time and v.cutoff < day]
    if not eligible:
        raise LookaheadError(f"no checkpoint has a cutoff strictly before {day}")
    return max(eligible, key=lambda v: v.cutoff)
