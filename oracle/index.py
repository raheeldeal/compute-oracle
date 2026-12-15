"""Open GPU Index (OGI): a neutral, reproducible on-demand GPU price index.

Method v0.1 (also published on the site, keep the two in sync):

1. Inputs are public on-demand prices per GPU-hour, logged hourly from venues
   we don't trade with or against:
     - Vast.ai marketplace: GPU-weighted median ask of available offers (p50)
     - Runpod Secure Cloud list price
     - Runpod Community Cloud list price
     - Spheron on-demand price
   Floor inputs (cheapest realistic capacity): Vast p10 ask, Runpod Community,
   Spheron spot.
2. Each venue contributes its latest observation if it is under 48 hours old.
3. OGI = median of the eligible venue prices. Median, equal weight per venue,
   so no single venue moves the index on its own. Published only with >= 2 venues.
4. OGI Floor = lowest eligible floor input.
5. Daily history: for each UTC day, take each venue's median price that day,
   then the median across venues.
6. Ornn's OCPI is shown as an external reference and never enters the index.

Everything here runs from the CSVs in data/, so anyone can rebuild every number.
"""
from __future__ import annotations

import json
import shutil
import statistics
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from oracle.sources import ornn, runpod, spheron, vast

METHOD_VERSION = "0.1"
MAX_AGE = timedelta(hours=48)
MIN_VENUES = 2
LABELS = {"h100": "H100 SXM", "h200": "H200", "b200": "B200", "b300": "B300", "a100": "A100 80GB"}

# Heuristic discount bands vs on-demand for committed terms. NOT observed data:
# a v0 prior from public reserved-vs-on-demand list pricing, to be replaced by
# anonymised buyer quotes as they come in. Published on the site as such.
TERM_BANDS = {
    "on_demand": {"label": "On-demand / no commitment", "lo": 0.00, "hi": 0.05},
    "1_3mo": {"label": "1 to 3 months", "lo": 0.05, "hi": 0.15},
    "6mo": {"label": "6 months", "lo": 0.10, "hi": 0.25},
    "12mo": {"label": "12 months", "lo": 0.20, "hi": 0.35},
    "24mo": {"label": "24 months or more", "lo": 0.30, "hi": 0.45},
}

VENUES = {
    "vast": "Vast.ai marketplace (median ask)",
    "runpod_secure": "Runpod Secure Cloud",
    "runpod_community": "Runpod Community Cloud",
    "spheron": "Spheron on-demand",
}


def _f(x) -> float | None:
    try:
        v = float(x)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def observations(data_dir: Path) -> list[dict]:
    """Flatten every venue CSV into rows of ts, gpu, venue, kind, price."""
    obs = []

    def add(ts, gpu, venue, kind, price, source_date=None):
        p = _f(price)
        if p is not None:
            obs.append({"ts": ts, "gpu": gpu, "venue": venue, "kind": kind, "price": p,
                        "source_date": source_date})

    for r in vast.load(data_dir):
        add(r["ts"], r["gpu"], "vast", "index", r.get("p50"))
        add(r["ts"], r["gpu"], "vast", "floor", r.get("p10"))
    for r in runpod.load(data_dir):
        add(r["ts"], r["gpu"], "runpod_secure", "index", r.get("secure_price"))
        add(r["ts"], r["gpu"], "runpod_community", "index", r.get("community_price"))
        add(r["ts"], r["gpu"], "runpod_community", "floor", r.get("community_price"))
    for r in spheron.load(data_dir):
        add(r["ts"], r["gpu"], "spheron", "index", r.get("on_demand"), r.get("source_date"))
        add(r["ts"], r["gpu"], "spheron", "floor", r.get("spot"), r.get("source_date"))
    return obs


def _ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def current(obs: list[dict], gpu: str, now: datetime) -> dict:
    latest: dict[tuple, dict] = {}
    for o in obs:
        if o["gpu"] != gpu or now - _ts(o["ts"]) > MAX_AGE or _ts(o["ts"]) > now:
            continue
        k = (o["venue"], o["kind"])
        if k not in latest or o["ts"] >= latest[k]["ts"]:
            latest[k] = o
    idx = [o for (v, k), o in latest.items() if k == "index"]
    flo = [o for (v, k), o in latest.items() if k == "floor"]
    prices = [o["price"] for o in idx]
    return {
        "index": round(statistics.median(prices), 3) if len(prices) >= MIN_VENUES else None,
        "floor": round(min(o["price"] for o in flo), 3) if flo else None,
        "low": round(min(prices), 3) if prices else None,
        "high": round(max(prices), 3) if prices else None,
        "venues": sorted(
            [{"venue": o["venue"], "name": VENUES[o["venue"]], "price": round(o["price"], 3),
              "floor": round(latest[(o["venue"], "floor")]["price"], 3) if (o["venue"], "floor") in latest else None,
              "ts": o["ts"], "source_date": o["source_date"]} for o in idx],
            key=lambda v: v["price"]),
    }


def daily(obs: list[dict], gpu: str) -> list[dict]:
    by = defaultdict(lambda: defaultdict(list))  # (day, kind) -> venue -> prices
    for o in obs:
        if o["gpu"] == gpu:
            by[(o["ts"][:10], o["kind"])][o["venue"]].append(o["price"])
    days = sorted({d for d, _ in by})
    out = []
    for d in days:
        iv = [statistics.median(p) for p in by[(d, "index")].values()]
        fv = [statistics.median(p) for p in by[(d, "floor")].values()]
        out.append({"date": d,
                     "index": round(statistics.median(iv), 3) if len(iv) >= MIN_VENUES else None,
                     "floor": round(min(fv), 3) if fv else None,
                     "venues": len(iv)})
    return out


def build(data_dir: Path, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    obs = observations(data_dir)
    gpus = {}
    for g, label in LABELS.items():
        cur = current(obs, g, now)
        hist = {h["date"]: h for h in daily(obs, g)}
        orn = ornn.load(data_dir, g)
        for d, v in orn:
            hist.setdefault(d, {"date": d, "index": None, "floor": None, "venues": 0})["ornn"] = v
        gpus[g] = {"label": label, **cur,
                   "ornn": {"date": orn[-1][0], "value": orn[-1][1]} if orn else None,
                   "history": [hist[d] for d in sorted(hist)]}
    return {"generated": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "method_version": METHOD_VERSION,
            "max_age_hours": MAX_AGE.total_seconds() / 3600, "min_venues": MIN_VENUES,
            "venues": VENUES, "term_bands": TERM_BANDS, "gpus": gpus}


def write_site(root: Path, out: Path) -> dict:
    """Copy the static site to `out` and add data/index.json plus the raw CSVs."""
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(root / "site", out)
    data = build(root / "data")
    (out / "data").mkdir(exist_ok=True)
    (out / "data" / "index.json").write_text(json.dumps(data, indent=1))
    for sub in ("vast", "runpod", "spheron", "ornn"):
        src = root / "data" / sub
        if src.exists():
            shutil.copytree(src, out / "data" / "raw" / sub)
    return data
