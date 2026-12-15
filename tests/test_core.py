import numpy as np

from oracle import paper
from oracle.model import month_average_samples, prob_above
from oracle.sources.polymarket import parse


def series(n=60, level=3.0, start="2026-10-01"):
    from datetime import date, timedelta
    d0 = date.fromisoformat(start)
    rng = np.random.default_rng(1)
    return [((d0 + timedelta(i)).isoformat(), round(level * float(np.exp(0.03 * rng.standard_normal())), 2))
            for i in range(n)]


def test_complete_month_is_known_exactly():
    s = series(70)  # Oct 1 .. Dec 9: October fully known
    avg, info = month_average_samples(s, "2026-10", n=500)
    oct_vals = [v for d, v in s if d.startswith("2026-10")]
    assert info["known_days"] == 31
    assert np.allclose(avg, np.mean(oct_vals))


def test_partial_month_centres_near_level():
    avg, info = month_average_samples(series(70), "2026-12", n=4000)
    assert info["known_days"] == 9
    assert 2.8 < np.median(avg) < 3.2


def test_prob_above_uses_cent_rounding():
    assert prob_above(np.array([2.904] * 10), 2.90) == 0.001  # rounds to 2.90, not above
    assert prob_above(np.array([2.906] * 10), 2.90) == 0.999  # rounds to 2.91


def test_kelly_and_fee():
    assert paper.kelly_stake(0.5, 0.6, 1000) == 0
    assert abs(paper.kelly_stake(0.7, 0.5, 1000) - 0.4 * paper.KELLY * 1000) < 1e-9
    assert paper.fee(100, 0.5) == 100 * paper.FEE_RATE * 0.25


def test_settle():
    t = paper.Trade("t", "ev", "h100", "2026-12", 2.9, "NO", 0.6, 100, 1.0, 61.0, 0.7, 0.08)
    paper.settle([t], {("ev", 2.9): 0.0})
    assert t.status == "won" and t.pnl == 39.0


def test_parse_polymarket_event():
    ev = [{"slug": "h100-average-rental-price-in-december-2026", "markets": [{
        "groupItemTitle": "Above $2.90", "clobTokenIds": '["1","2"]', "outcomePrices": '["0.4","0.6"]',
        "bestBid": 0.37, "bestAsk": 0.38, "volume": "100", "closed": False}]}]
    q = parse(ev, "ts")[0]
    assert (q.gpu, q.month, q.strike, q.bid, q.ask) == ("h100", "2026-12", 2.9, 0.37, 0.38)
