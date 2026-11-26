"""Load config.yaml and resolve its paths relative to the config file."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    base = path.resolve().parent
    cfg["paths"] = {k: [(base / x).resolve() for x in (v or [])] if isinstance(v, list) or v is None
                    else (base / v).resolve() for k, v in cfg["paths"].items()}
    for k in ("processed_dir", "output_dir", "figures_dir"):
        cfg["paths"][k].mkdir(parents=True, exist_ok=True)
    return cfg
