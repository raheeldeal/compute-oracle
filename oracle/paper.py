"""Paper trading against live Polymarket quotes. No real orders are ever sent.

Rules (v1, deliberately conservative):
  - Only months that end within MAX_DAYS_TO_EXPIRY days (the nowcast edge).
  - Only GPUs whose backtest is calibrated (90% interval covers >= 80%).
  - Buy YES at the ask if model_p - ask - fee >= MIN_EDGE.
    Buy NO at (1 - bid) if (1 - model_p) - (1 - bid) - fee >= MIN_EDGE.
  - Size with quarter Kelly, capped per market and by total exposure per event.
  - One position per market. We top up only if the edge grows, never average down blindly.
  - Model probabilities are clamped to [0.03, 0.97] before sizing.
  - Taker fee: shares * FEE_RATE * p * (1 - p) (Polymarket's formula).
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, fields
from datetime import date, datetime, timezone
from pathlib import Path

BANKROLL = 10_000.0
KELLY = 0.25
MAX_PER_MARKET = 500.0
MAX_PER_EVENT = 1_500.0
MIN_EDGE = 0.05
FEE_RATE = 0.05
MAX_DAYS_TO_EXPIRY = 45
# never trust the model past these bounds: tails are where a 90-day fit is weakest
P_FLOOR, P_CAP = 0.03, 0.97
MIN_COVER90 = 0.8


@dataclass
class Trade:
    ts: str
    event_slug: str
    gpu: str
    month: str
    strike: float
    side: str  # YES or NO
    price: float  # paid per share, before fee
    shares: float
    fee: float
    cost: float  # price * shares + fee
    model_p: float  # model probability of the side bought
    edge: float
    status: str = "open"  # open | won | lost
    pnl: float = 0.0


def fee(shares: float, p: float) -> float:
    return round(shares * FEE_RATE * p * (1 - p), 5)


def kelly_stake(p: float, price: float, bankroll: float) -> float:
    """Kelly fraction for a binary contract bought at `price` with win prob `p`."""
    if price <= 0 or price >= 1:
        return 0.0
    f = (p - price) / (1 - price)
    return max(0.0, f) * KELLY * bankroll


def ledger_path(data_dir: Path) -> Path:
    return data_dir / "paper" / "trades.csv"


def load(data_dir: Path) -> list[Trade]:
    p = ledger_path(data_dir)
    if not p.exists():
        return []
    floats = {"strike", "price", "shares", "fee", "cost", "model_p", "edge", "pnl"}
    with p.open() as f:
        return [Trade(**{k: float(v) if k in floats else v for k, v in r.items()})
                for r in csv.DictReader(f)]


def save(data_dir: Path, trades: list[Trade]) -> None:
    p = ledger_path(data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k.name for k in fields(Trade)])
        w.writeheader()
        for t in trades:
            w.writerow(asdict(t))


def days_to_expiry(month: str, today: date) -> int:
    y, m = map(int, month.split("-"))
    end = date(y + (m == 12), m % 12 + 1, 1)
    return (end - today).days


def settle(trades: list[Trade], resolutions: dict[tuple[str, float], float]) -> int:
    """Close trades whose market resolved. resolutions: (event_slug, strike) -> 1.0/0.0 for YES."""
    n = 0
    for t in trades:
        if t.status != "open":
            continue
        yes = resolutions.get((t.event_slug, t.strike))
        if yes is None:
            continue
        won = (yes == 1.0) == (t.side == "YES")
        t.status = "won" if won else "lost"
        t.pnl = round((t.shares if won else 0.0) - t.cost, 2)
        n += 1
    return n


def decide(quotes, probs: dict[tuple[str, float], float], tradeable: set[str],
           trades: list[Trade], today: date, ts: str) -> tuple[list[Trade], list[dict]]:
    """Return (new trades, signal table for the report)."""
    realised = sum(t.pnl for t in trades if t.status != "open")
    bankroll = BANKROLL + realised
    held = {(t.event_slug, t.strike): t for t in trades if t.status == "open"}
    event_exposure: dict[str, float] = {}
    for t in trades:
        if t.status == "open":
            event_exposure[t.event_slug] = event_exposure.get(t.event_slug, 0) + t.cost

    new, signals = [], []
    for q in quotes:
        key = (q.event_slug, q.strike)
        if q.closed or key not in probs or q.bid is None or q.ask is None:
            continue
        p = min(max(probs[key], P_FLOOR), P_CAP)
        dte = days_to_expiry(q.month, today)
        yes_edge = p - q.ask - FEE_RATE * q.ask * (1 - q.ask)
        no_price = round(1 - q.bid, 4)
        no_edge = (1 - p) - no_price - FEE_RATE * no_price * (1 - no_price)
        side, price, edge, p_side = (("YES", q.ask, yes_edge, p) if yes_edge >= no_edge
                                     else ("NO", no_price, no_edge, 1 - p))
        sig = {"event": q.event_slug, "gpu": q.gpu, "month": q.month, "strike": q.strike,
               "bid": q.bid, "ask": q.ask, "model_p": round(p, 3), "best_side": side,
               "edge": round(edge, 3), "dte": dte, "action": ""}
        signals.append(sig)

        if q.gpu not in tradeable:
            sig["action"] = "skip: model not calibrated for this GPU"
            continue
        if dte > MAX_DAYS_TO_EXPIRY:
            sig["action"] = "watch: too far out"
            continue
        if edge < MIN_EDGE:
            continue
        if key in held:
            h = held[key]
            if h.side != side or edge < h.edge + 0.03:
                sig["action"] = f"hold {h.side}"
                continue
        stake = min(kelly_stake(p_side, price, bankroll), MAX_PER_MARKET,
                    MAX_PER_EVENT - event_exposure.get(q.event_slug, 0))
        if stake < 10:
            sig["action"] = "edge but no room"
            continue
        shares = round(stake / price, 2)
        f = fee(shares, price)
        t = Trade(ts=ts, event_slug=q.event_slug, gpu=q.gpu, month=q.month, strike=q.strike,
                  side=side, price=price, shares=shares, fee=f, cost=round(shares * price + f, 2),
                  model_p=round(p_side, 4), edge=round(edge, 4))
        new.append(t)
        event_exposure[q.event_slug] = event_exposure.get(q.event_slug, 0) + t.cost
        sig["action"] = f"PAPER BUY {side} ${t.cost:.0f}"
    return new, signals


def mark_to_market(trades: list[Trade], quotes) -> dict:
    mids = {(q.event_slug, q.strike): ((q.bid or 0) + (q.ask or 0)) / 2 for q in quotes
            if q.bid is not None and q.ask is not None}
    open_cost = open_value = 0.0
    for t in trades:
        if t.status != "open":
            continue
        m = mids.get((t.event_slug, t.strike))
        if m is None:
            continue
        value = t.shares * (m if t.side == "YES" else 1 - m)
        open_cost += t.cost
        open_value += value
    realised = sum(t.pnl for t in trades if t.status != "open")
    settled = [t for t in trades if t.status != "open"]
    return {"bankroll_start": BANKROLL, "realised_pnl": round(realised, 2),
            "open_cost": round(open_cost, 2), "open_mtm": round(open_value, 2),
            "unrealised_pnl": round(open_value - open_cost, 2),
            "trades": len(trades), "settled": len(settled),
            "win_rate": round(sum(t.status == "won" for t in settled) / len(settled), 3) if settled else None}


def now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def dumps(x) -> str:
    return json.dumps(x, indent=2, default=str)
