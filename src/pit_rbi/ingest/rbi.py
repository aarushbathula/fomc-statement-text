"""STUB: turn files dropped into ``data/raw/`` into ``Document`` records.

No web scraping happens here. You download RBI documents by hand, name them

    YYYY-MM-DD_<doc_type>[_anything].<txt|html|htm|pdf>

where the date is the *meeting / announcement date in IST* and ``doc_type`` is
one of ``statement``, ``minutes``, ``governor_statement``, ``other``.

``available_at`` (when the document became public) is the field the lookahead
guard runs on. It defaults to ``date + release_defaults[doc_type]`` from
config.yaml (e.g. minutes: 14 days later at 17:00 IST), and can be set exactly
per file in an optional ``data/raw/manifest.csv`` with columns
``filename, available_at[, doc_type, period]``. Getting this wrong in the
*early* direction is a lookahead bug, so when unsure, err late.

# TODO(scraping, deliberately not implemented): URL patterns to verify by hand
# before automating anything. These are from memory and UNVERIFIED:
#   Press releases (resolutions, minutes):
#     https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=<id>
#   Governor's statements:
#     https://www.rbi.org.in/Scripts/bs_viewcontent.aspx?Id=<id>
#   Monetary policy index pages:
#     https://www.rbi.org.in/Scripts/Annualpolicy.aspx
#   The press-release page prints a release timestamp; use it for manifest.csv.
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Dict, List
from zoneinfo import ZoneInfo

import pandas as pd

from ..config import ReleaseDefault
from ..schemas import Document

log = logging.getLogger(__name__)

SYNTHETIC_PREFIX = "SYNTHETIC_"
FILENAME_RE = re.compile(
    r"^(?:SYNTHETIC_)?(?P<date>\d{4}-\d{2}-\d{2})_(?P<type>governor_statement|statement|minutes|other)"
    r"(?:_[^.]*)?\.(?:txt|html?|pdf)$"
)


def extract_text(path: Path) -> str:
    """Plain text from txt / html / pdf. TODO: strip RBI page chrome, tables, footers."""
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix in (".html", ".htm"):
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        return soup.get_text(" ", strip=True)
    if suffix == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    raise ValueError(f"unsupported file type: {path.name}")


def default_available_at(period: date, rule: ReleaseDefault, tz: str) -> datetime:
    hh, mm = (int(x) for x in rule.time.split(":"))
    return datetime.combine(period + timedelta(days=rule.days_after), time(hh, mm), tzinfo=ZoneInfo(tz))


def ingest_raw(
    raw_dir: Path,
    release_defaults: Dict[str, ReleaseDefault],
    tz: str = "Asia/Kolkata",
    synthetic: bool = False,
) -> List[Document]:
    raw_dir = Path(raw_dir)
    manifest: Dict[str, dict] = {}
    if (raw_dir / "manifest.csv").exists():
        manifest = pd.read_csv(raw_dir / "manifest.csv", dtype=str).set_index("filename").to_dict(orient="index")

    docs = []
    for path in sorted(p for p in raw_dir.iterdir() if p.is_file()):
        if path.name in ("manifest.csv", ".gitkeep"):
            continue
        row = {k: v for k, v in manifest.get(path.name, {}).items() if isinstance(v, str) and v}
        m = FILENAME_RE.match(path.name)
        if not m and not {"doc_type", "period"} <= set(row):
            log.warning("skipping %s: name does not match YYYY-MM-DD_<doc_type>.* and no manifest row", path.name)
            continue
        if path.name.startswith(SYNTHETIC_PREFIX) != synthetic:
            raise ValueError(f"{path.name}: SYNTHETIC_ prefix and synthetic={synthetic} disagree")
        doc_type = row.get("doc_type") or m.group("type")
        period = date.fromisoformat(row.get("period") or m.group("date"))
        if "available_at" in row:
            available_at = datetime.fromisoformat(row["available_at"])
            if available_at.tzinfo is None:  # manifest times without offset are local (IST)
                available_at = available_at.replace(tzinfo=ZoneInfo(tz))
        else:
            available_at = default_available_at(period, release_defaults[doc_type], tz)
        text = extract_text(path).strip()
        if not text:
            log.warning("skipping %s: no text extracted", path.name)
            continue
        docs.append(
            Document(doc_id=path.stem, doc_type=doc_type, period=period, text=text,
                     available_at=available_at, source=path.name, synthetic=synthetic)
        )
    return docs


def save_documents(docs: List[Document], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([d.model_dump() for d in docs]).to_parquet(path, index=False)


def load_documents(path: Path) -> List[Document]:
    return [Document.model_validate(r) for r in pd.read_parquet(path).to_dict(orient="records")]
