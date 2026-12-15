"""Nowcast model for monthly-average OCPI contracts.

Daily log index y_t = L_t + e_t
  L_t = L_{t-1} + eta_t,        eta ~ N(0, q)     slow-moving market level
  e_t = phi * e_{t-1} + eps_t,  eps ~ N(0, r)     day-to-day noise that mean-reverts

Fitted with a Kalman filter over a parameter grid. Instead of picking one best
parameter set we keep the posterior weight of every grid point and sample from
it, so parameter uncertainty flows into the forecast. That matters with only
~90 days of history.

The monthly average is mean(known finalized days) blended with simulated
remaining days, so mid-month most of the answer is already locked in.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

PHI_GRID = np.linspace(0.0, 0.95, 20)
Q_MULT = np.logspace(-4, 0, 14)
R_MULT = np.logspace(-1.5, 0.3, 14)
BURN_IN = 3


@dataclass
class Fit:
    phi: np.ndarray  # (G,)
    q: np.ndarray
    r: np.ndarray
    w: np.ndarray  # posterior weights over grid
    m0: np.ndarray  # filtered level mean (G,)
    m1: np.ndarray  # filtered noise mean
    P00: np.ndarray
    P01: np.ndarray
    P11: np.ndarray

    def summary(self) -> dict:
        def wm(x):
            return float(np.sum(self.w * x))
        return {"phi": round(wm(self.phi), 3), "level_sd_daily": round(float(np.sqrt(wm(self.q))), 4),
                "noise_sd_daily": round(float(np.sqrt(wm(self.r))), 4),
                "level": round(float(np.exp(wm(self.m0))), 3)}


def fit(values: list[float]) -> Fit:
    y = np.log(np.asarray(values, dtype=float))
    if len(y) < 10:
        raise ValueError("need at least 10 observations")
    vd = float(np.var(np.diff(y))) or 1e-4
    phi, qm, rm = np.meshgrid(PHI_GRID, Q_MULT, R_MULT, indexing="ij")
    phi, q, r = phi.ravel(), qm.ravel() * vd, rm.ravel() * vd

    m0 = np.full_like(phi, y[0])
    m1 = np.zeros_like(phi)
    P00 = np.full_like(phi, 1.0)  # diffuse level prior
    P01 = np.zeros_like(phi)
    P11 = r / (1 - phi**2)
    ll = np.zeros_like(phi)
    for t, yt in enumerate(y):
        if t > 0:  # predict
            P00, P01, P11 = P00 + q, phi * P01, phi**2 * P11 + r
            m1 = phi * m1
        v = yt - (m0 + m1)
        S = P00 + 2 * P01 + P11
        K0, K1 = (P00 + P01) / S, (P01 + P11) / S
        m0, m1 = m0 + K0 * v, m1 + K1 * v
        P00, P01, P11 = P00 - K0**2 * S, P01 - K0 * K1 * S, P11 - K1**2 * S
        if t >= BURN_IN:
            ll += -0.5 * (np.log(2 * np.pi * S) + v**2 / S)
    w = np.exp(ll - ll.max())
    w /= w.sum()
    return Fit(phi, q, r, w, m0, m1, P00, P01, P11)


def simulate_path(f: Fit, horizon: int, n: int = 20000, seed: int = 0) -> np.ndarray:
    """Simulated index values (price space) for the next `horizon` days. Shape (n, horizon)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(f.w), size=n, p=f.w)
    phi, q, r = f.phi[idx], f.q[idx], f.r[idx]
    # draw the current state from its filtered posterior
    a, b, c = f.P00[idx], f.P01[idx], f.P11[idx]
    l11 = np.sqrt(np.maximum(a, 0))
    l21 = np.where(l11 > 0, b / np.where(l11 > 0, l11, 1), 0)
    l22 = np.sqrt(np.maximum(c - l21**2, 0))
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    L = f.m0[idx] + l11 * z1
    e = f.m1[idx] + l21 * z1 + l22 * z2
    out = np.empty((n, horizon))
    for h in range(horizon):
        L = L + np.sqrt(q) * rng.standard_normal(n)
        e = phi * e + np.sqrt(r) * rng.standard_normal(n)
        out[:, h] = np.exp(L + e)
    return out


def month_days(month: str) -> list[date]:
    y, m = map(int, month.split("-"))
    return [date(y, m, d) for d in range(1, calendar.monthrange(y, m)[1] + 1)]


def month_average_samples(series: list[tuple[str, float]], month: str, n: int = 20000,
                          seed: int = 0) -> tuple[np.ndarray, dict]:
    """Samples of the month's average index given everything observed in `series`."""
    obs = dict(series)
    last = date.fromisoformat(series[-1][0])
    days = month_days(month)
    known = [obs[d.isoformat()] for d in days if d.isoformat() in obs]
    future = [d for d in days if d > last]
    if len(known) + len(future) != len(days):
        raise ValueError(f"gap in data for {month}")
    f = fit([v for _, v in series])
    if future:
        horizon = (future[-1] - last).days
        paths = simulate_path(f, horizon, n=n, seed=seed)
        cols = [(d - last).days - 1 for d in future]
        fut_sum = paths[:, cols].sum(axis=1)
    else:
        fut_sum = np.zeros(n)
    avg = (sum(known) + fut_sum) / len(days)
    info = {"known_days": len(known), "total_days": len(days), "known_mean":
            round(float(np.mean(known)), 4) if known else None, **f.summary()}
    return avg, info


def prob_above(avg_samples: np.ndarray, strike: float) -> float:
    """P(round(avg, 2) > strike), the Polymarket resolution rule."""
    p = float(np.mean(np.round(avg_samples, 2) > strike + 1e-9))
    return min(max(p, 0.001), 0.999)


def months_between(start: date, end_month: str) -> int:
    y, m = map(int, end_month.split("-"))
    return (date(y, m, 1) - date(start.year, start.month, 1)).days


def next_day(d: str) -> str:
    return (date.fromisoformat(d) + timedelta(days=1)).isoformat()
