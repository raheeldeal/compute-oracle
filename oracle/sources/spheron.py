"""Spheron GPU rental pages: public on-demand and spot prices, no key needed.

Each /gpu-rental/<gpu>/ page is a static Next.js build that embeds the current
on-demand and spot price per GPU-hour plus the number of live offers. Spheron
rebuilds these pages every few days, so we log both our fetch time and their
`lastModified` date and let the index decide how stale is too stale.
"""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import requests

URL = "https://www.spheron.network/gpu-rental/{gpu}/"
GPUS = ["h100", "h200", "b200", "b300", "a100"]
FIELDS = ["ts", "gpu", "on_demand", "spot", "offers", "source_date"]
_NEXT = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)


def _price(s) -> float | None:
    m = re.search(r"\d+(\.\d+)?", s or "")
    return float(m.group()) if m else None


def parse(html: str) -> dict:
    m = _NEXT.search(html)
    if not m:
        raise ValueError("no __NEXT_DATA__ on page")
    p = json.loads(m.group(1))["props"]["pageProps"]
    return {"on_demand": _price(p.get("onDemandPrice")), "spot": _price(p.get("spotPrice")),
            "offers": p.get("offerCount"), "source_date": p.get("lastModified")}


def snapshot(ts: str | None = None) -> list[dict]:
    ts = ts or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for g in GPUS:
        try:
            r = requests.get(URL.format(gpu=g), timeout=30, headers={"User-Agent": "compute-oracle/0.1"})
            r.raise_for_status()
            rows.append({"ts": ts, "gpu": g, **parse(r.text)})
        except Exception as e:  # one bad page shouldn't drop the others
            print(f"spheron {g} failed: {e}")
    return rows


def append(data_dir: Path, rows: list[dict]) -> None:
    p = data_dir / "spheron" / "prices.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def load(data_dir: Path) -> list[dict]:
    p = data_dir / "spheron" / "prices.csv"
    if not p.exists():
        return []
    with p.open() as f:
        return list(csv.DictReader(f))
