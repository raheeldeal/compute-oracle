"""Vast.ai marketplace snapshots: a supply-side read that may lead the Ornn index.

Each run records, per GPU:
  - available GPUs and their asking price quantiles (per GPU-hour, GPU-weighted)
  - unavailable GPUs (rented or offline) -> utilisation = unavailable / total
Rising utilisation or rising asks should show up in transacted prices (Ornn) later.
Vast keeps no history, so these snapshots can't be rebuilt after the fact: the
longer this runs, the more valuable the series.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from oracle.http import get_json

URL = "https://console.vast.ai/api/v0/bundles/"
GPU_NAMES = {"h100": "H100 SXM", "h200": "H200", "b200": "B200", "a100": "A100 SXM4"}
FIELDS = ["ts", "gpu", "offers", "gpus", "p10", "p50", "p90", "unavailable_gpus", "utilisation"]


def _offers(name: str, rentable: bool) -> list[dict]:
    q = {"gpu_name": {"eq": name}, "rentable": {"eq": rentable}, "limit": 3000}
    return get_json(URL, {"q": json.dumps(q)}).get("offers", [])


def _wquantile(px: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(px)
    cw = np.cumsum(w[o]) / w.sum()
    return float(px[o][np.searchsorted(cw, q)])


def snapshot(code: str, ts: str | None = None) -> dict:
    name = GPU_NAMES[code]
    avail = [o for o in _offers(name, True) if o.get("dph_total") and o.get("num_gpus")]
    unavail = _offers(name, False)
    px = np.array([o["dph_total"] / o["num_gpus"] for o in avail])
    w = np.array([o["num_gpus"] for o in avail], float)
    gpus = int(w.sum())
    un = int(sum(o.get("num_gpus") or 0 for o in unavail))
    row = {"ts": ts or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "gpu": code,
           "offers": len(avail), "gpus": gpus, "unavailable_gpus": un,
           "utilisation": round(un / (un + gpus), 4) if un + gpus else None}
    for k, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
        row[k] = round(_wquantile(px, w, q), 4) if len(px) else None
    return row


def append(data_dir: Path, rows: list[dict]) -> None:
    p = data_dir / "vast" / "offers.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if p.exists():  # migrate older files that lack the newer columns
        with p.open() as f:
            r = csv.DictReader(f)
            if r.fieldnames != FIELDS:
                existing = list(r)
    if existing or not p.exists():
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
            w.writeheader()
            w.writerows(existing)
    with p.open("a", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS, restval="").writerows(rows)


def load(data_dir: Path) -> list[dict]:
    p = data_dir / "vast" / "offers.csv"
    if not p.exists():
        return []
    with p.open() as f:
        return list(csv.DictReader(f))
