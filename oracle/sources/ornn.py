"""Ornn Compute Price Index (OCPI): the index that settles Polymarket and Kalshi GPU markets.

Free tier: three months of daily settled values, no key. We store every value we
see so our history grows past the free window.
"""
from __future__ import annotations

import csv
from pathlib import Path
from urllib.parse import quote

from oracle.http import get_json

BASE = "https://data.ornn.com/api/public-index/gpu/{gpu}/index-history"

# Ornn gpu_type -> short code used in market slugs and file names
GPUS = {
    "h100": "H100 SXM",
    "h200": "H200",
    "b200": "B200",
    "b300": "B300",
    "a100": "A100 SXM4",
}


def fetch(code: str) -> list[tuple[str, float]]:
    """Return [(YYYY-MM-DD, value)] for one GPU, oldest first."""
    d = get_json(BASE.format(gpu=quote(GPUS[code])))
    if not d.get("success"):
        raise RuntimeError(f"Ornn {code}: {d}")
    return [(r["timestamp"][:10], float(r["index_value"])) for r in d["data"]]


def path(data_dir: Path, code: str) -> Path:
    return data_dir / "ornn" / f"{code}.csv"


def load(data_dir: Path, code: str) -> list[tuple[str, float]]:
    p = path(data_dir, code)
    if not p.exists():
        return []
    with p.open() as f:
        return [(r["date"], float(r["value"])) for r in csv.DictReader(f)]


def update(data_dir: Path, code: str) -> list[tuple[str, float]]:
    """Merge fresh values into the stored series. Newer publications win, so
    a revised value replaces the provisional one."""
    merged = dict(load(data_dir, code))
    merged.update(dict(fetch(code)))
    rows = sorted(merged.items())
    p = path(data_dir, code)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "value"])
        w.writerows(rows)
    return rows
