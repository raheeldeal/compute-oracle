"""Runpod public GPU catalogue (no API key needed).

Runpod's list prices change rarely, but its stock status (Low / Medium / High)
moves with demand, so it's a cheap second read on supply tightness next to
Vast's utilisation. Logged hourly; it enters the model only if lead-lag shows
it leads the Ornn index.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

import requests

URL = "https://api.runpod.io/graphql"
QUERY = ("query { gpuTypes { id securePrice communityPrice "
         "lowestPrice(input:{gpuCount:1}){ uninterruptablePrice stockStatus } } }")
GPU_IDS = {"h100": "NVIDIA H100 80GB HBM3", "h200": "NVIDIA H200", "b200": "NVIDIA B200",
           "b300": "NVIDIA B300 SXM6 AC", "a100": "NVIDIA A100-SXM4-80GB"}
STOCK = {"Low": 1, "Medium": 2, "High": 3}
FIELDS = ["ts", "gpu", "secure_price", "community_price", "lowest_price", "stock"]


def snapshot(ts: str | None = None) -> list[dict]:
    r = requests.post(URL, json={"query": QUERY}, timeout=30,
                      headers={"User-Agent": "compute-oracle/0.1"})
    r.raise_for_status()
    by_id = {g["id"]: g for g in r.json()["data"]["gpuTypes"]}
    ts = ts or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for code, gid in GPU_IDS.items():
        g = by_id.get(gid)
        if not g:
            continue
        lp = g.get("lowestPrice") or {}
        rows.append({"ts": ts, "gpu": code, "secure_price": g.get("securePrice") or None,
                     "community_price": g.get("communityPrice") or None,
                     "lowest_price": lp.get("uninterruptablePrice"),
                     "stock": STOCK.get(lp.get("stockStatus"))})
    return rows


def append(data_dir: Path, rows: list[dict]) -> None:
    p = data_dir / "runpod" / "prices.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def load(data_dir: Path) -> list[dict]:
    p = data_dir / "runpod" / "prices.csv"
    if not p.exists():
        return []
    with p.open() as f:
        return list(csv.DictReader(f))
