"""Do marketplace listings lead the Ornn index, and by how many days?

For each GPU and each Vast signal (median ask, utilisation), we average the
snapshots per UTC day, take daily changes, and correlate signal change on day
t-k with Ornn change on day t, for k = 0..MAX_LAG. A real lead shows up as a
significant correlation at k >= 1.

Significance: |r| > 2/sqrt(n) (about the 95% level for no correlation).
Below MIN_DAYS of overlapping data we report "not enough data" instead of a number.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from oracle.sources import ornn, vast

MAX_LAG = 7
MIN_DAYS = 21
SIGNALS = ["p50", "utilisation"]


def daily_vast(rows: list[dict], gpu: str, field: str) -> dict[str, float]:
    by_day = defaultdict(list)
    for r in rows:
        if r["gpu"] == gpu and r.get(field) not in (None, ""):
            by_day[r["ts"][:10]].append(float(r[field]))
    return {d: float(np.mean(v)) for d, v in by_day.items()}


def analyse(data_dir: Path) -> dict:
    rows = vast.load(data_dir)
    out = {}
    for gpu in vast.GPU_NAMES:
        idx = dict(ornn.load(data_dir, gpu))
        for field in SIGNALS:
            sig = daily_vast(rows, gpu, field)
            days = sorted(set(sig) & set(idx))
            key = f"{gpu}:{field}"
            if len(days) < MIN_DAYS:
                out[key] = {"status": f"not enough data ({len(days)} of {MIN_DAYS} days)"}
                continue
            s = np.diff(np.log([sig[d] for d in days])) if field == "p50" else np.diff([sig[d] for d in days])
            o = np.diff(np.log([idx[d] for d in days]))
            res = []
            for k in range(MAX_LAG + 1):
                a, b = (s[:-k], o[k:]) if k else (s, o)
                if len(a) < 10:
                    break
                r = float(np.corrcoef(a, b)[0, 1])
                res.append({"lag_days": k, "r": round(r, 3), "n": len(a),
                            "significant": abs(r) > 2 / np.sqrt(len(a))})
            best = max(res[1:], key=lambda x: abs(x["r"]), default=None)
            out[key] = {"status": "ok", "best_lead": best, "by_lag": res}
    return out


def render(res: dict) -> list[str]:
    L = ["## Do Vast listings lead the index?", "",
         "| GPU : signal | Result |", "|---|---|"]
    for k, v in res.items():
        if v["status"] != "ok":
            L.append(f"| {k} | {v['status']} |")
        else:
            b = v["best_lead"]
            verdict = (f"leads by {b['lag_days']}d (r={b['r']}, n={b['n']})" if b and b["significant"]
                       else "no significant lead yet")
            L.append(f"| {k} | {verdict} |")
    return L + [""]
