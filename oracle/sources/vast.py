"""Vast.ai live offers: a supply-side read on GPU prices that may lead the index.

We log count and price quantiles of rentable on-demand offers per GPU each run.
Not used by the model yet; it becomes a feature once we have enough history.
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


def snapshot(code: str) -> dict:
    q = {"gpu_name": {"eq": GPU_NAMES[code]}, "rentable": {"eq": True},
         "type": "on-demand", "limit": 1000}
    offers = get_json(URL, {"q": json.dumps(q)}).get("offers", [])
    # dph_total is per instance; normalise to per GPU-hour
    px = np.array([o["dph_total"] / max(o.get("num_gpus") or 1, 1) for o in offers
                   if o.get("dph_total")])
    gpus = int(sum(o.get("num_gpus") or 0 for o in offers))
    row = {"ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "gpu": code,
           "offers": len(px), "gpus": gpus}
    for k, qv in (("p10", 10), ("p50", 50), ("p90", 90)):
        row[k] = round(float(np.percentile(px, qv)), 4) if len(px) else None
    return row


def append(data_dir: Path, rows: list[dict]) -> None:
    p = data_dir / "vast" / "offers.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ts", "gpu", "offers", "gpus", "p10", "p50", "p90"])
        if new:
            w.writeheader()
        w.writerows(rows)
