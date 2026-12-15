"""Walk-forward backtest: is the model calibrated on months we already know?

For every day d in a finished month, fit on data up to d and forecast that
month's average. Score against the realised average with:
  - CRPS (lower is better), vs a naive baseline
  - PIT histogram (uniform if calibrated)
  - Brier on synthetic strikes spaced like Polymarket's (about 3.5% apart)
"""
from __future__ import annotations

from datetime import date

import numpy as np

from oracle.model import month_average_samples, month_days, prob_above

MIN_HISTORY = 20


def crps(samples: np.ndarray, x: float) -> float:
    s = np.sort(samples)[:: max(1, len(samples) // 2000)]
    return float(np.mean(np.abs(s - x)) - 0.5 * np.mean(np.abs(s[:, None] - s[None, :])))


def naive_samples(series, month, n=4000, seed=0) -> np.ndarray:
    """Baseline: remaining days equal the last value plus random-walk noise."""
    rng = np.random.default_rng(seed)
    obs = dict(series)
    last_d = date.fromisoformat(series[-1][0])
    days = month_days(month)
    known = [obs[d.isoformat()] for d in days if d.isoformat() in obs]
    fut = [d for d in days if d > last_d]
    vol = np.std(np.diff(np.log([v for _, v in series])))
    if not fut:
        return np.full(n, np.mean(known))
    h = np.array([(d - last_d).days for d in fut])
    paths = series[-1][1] * np.exp(vol * np.sqrt(h)[None, :] * rng.standard_normal((n, 1)))
    return (sum(known) + paths.sum(axis=1)) / len(days)


def run(series: list[tuple[str, float]], n: int = 4000) -> dict:
    obs = dict(series)
    dates = [d for d, _ in series]
    months = sorted({d[:7] for d in dates})
    rows = []
    for month in months:
        days = month_days(month)
        if not all(d.isoformat() in obs for d in days):
            continue  # month not complete
        realised = round(float(np.mean([obs[d.isoformat()] for d in days])), 2)
        # forecast from the last day of the previous month through the second-to-last day
        for i, d in enumerate(dates):
            if not (days[0].isoformat() <= dates[min(i + 1, len(dates) - 1)] <= days[-1].isoformat()):
                continue
            if d >= days[-1].isoformat() or i + 1 < MIN_HISTORY:
                continue
            hist = series[: i + 1]
            avg, info = month_average_samples(hist, month, n=n, seed=i)
            base = naive_samples(hist, month, n=n, seed=i)
            level = np.median(avg)
            strikes = np.round(level * (1 + 0.035 * np.arange(-4, 5)), 2)
            brier = np.mean([(prob_above(avg, k) - (realised > k)) ** 2 for k in strikes])
            brier_b = np.mean([(prob_above(base, k) - (realised > k)) ** 2 for k in strikes])
            rows.append({
                "asof": d, "month": month, "known_days": info["known_days"], "realised": realised,
                "median": round(float(level), 3), "pit": float(np.mean(avg <= realised)),
                "crps": crps(avg, realised), "crps_naive": crps(base, realised),
                "brier": float(brier), "brier_naive": float(brier_b),
                "_dev": np.sort(avg)[::max(1, n // 400)] - level,
            })
    if not rows:
        return {"rows": [], "summary": {}, "spread": 1.0}
    # spread multiplier: widen or narrow the forecast so it is calibrated on history
    grid = np.linspace(0.6, 3.0, 25)
    scores = [np.mean([crps(r["median"] + k * r["_dev"], r["realised"]) for r in rows]) for k in grid]
    spread = float(grid[int(np.argmin(scores))])
    pit_k = np.array([np.mean(r["median"] + spread * r["_dev"] <= r["realised"]) for r in rows])
    for r in rows:
        r.pop("_dev")
    pit = np.array([r["pit"] for r in rows])
    summary = {
        "forecasts": len(rows),
        "months": sorted({r["month"] for r in rows}),
        "crps": round(float(np.mean([r["crps"] for r in rows])), 4),
        "crps_naive": round(float(np.mean([r["crps_naive"] for r in rows])), 4),
        "brier": round(float(np.mean([r["brier"] for r in rows])), 4),
        "brier_naive": round(float(np.mean([r["brier_naive"] for r in rows])), 4),
        # share of realised outcomes inside the model's central 50% and 90% intervals
        "cover50": round(float(np.mean((pit > 0.25) & (pit < 0.75))), 3),
        "cover90": round(float(np.mean((pit > 0.05) & (pit < 0.95))), 3),
        "spread": round(spread, 2),
        "crps_calibrated": round(float(min(scores)), 4),
        "cover90_calibrated": round(float(np.mean((pit_k > 0.05) & (pit_k < 0.95))), 3),
    }
    return {"rows": rows, "summary": summary, "spread": spread}
