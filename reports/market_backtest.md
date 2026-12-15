# Model vs market on settled contracts (Oct and Nov 2026)

**Verdict: no proven edge yet.** The model is about as accurate as the market. Its paper profit comes from a single GPU (A100) and disappears if Ornn data reaches us one day later than assumed.

What was tested: 8 settled Polymarket "end of month" bracket events (H100, H200, B200, A100 × Oct, Nov). These contracts pay on the Ornn value of a single day. For every day each market traded, the model was fit only on Ornn data published before that day, then compared with the market's daily price. Trading rules: $100 per signal, entry at the daily price plus a 1c half-spread plus the taker fee, 5c minimum edge.

| | Data lag 1 day | Data lag 2 days |
|---|---|---|
| Bracket-days scored | 1,968 | 1,920 |
| Brier score, model vs market (lower is better) | 0.0816 vs 0.0862 | 0.0832 vs 0.0855 |
| Log loss, model vs market | 0.272 vs 0.277 | 0.276 vs 0.275 |
| Paper trades | 532 | 517 |
| Paper P&L / ROI | +$3,713 / +6.8% | +$173 / +0.3% |
| ROI H100 / H200 / B200 / A100 | -0% / -37% / -17% / +82% | -9% / -41% / -23% / +82% |

## Read

- **Accuracy is a tie.** The model is slightly better on Brier and level on log loss. The market isn't dumb.
- **The profit is all A100.** It held up at both lags, but it's 2 events in a thin, low-volume market. H200 and B200 lost money.
- **These were single-day contracts.** One day's value is mostly noise, which the model can't beat. The open December contracts settle on the monthly average, and by mid-month about half of that is already known. That's where the model's structural edge should show. We'll know when they settle on Jan 1.

## Changes this implies

1. Keep paper trading the December monthly-average markets. Score model vs market at settlement: that's the real test.
2. Don't raise risk on H200. It was the worst performer in this test, and the live book currently has a NO position on it.
3. Next edge to add: a faster read on the index. Vast and SF Compute listings, collected from today, could lead the index.

Reproduce: `python -m oracle.market_backtest --lag 1` (or `--lag 2`). Raw numbers are in `market_backtest_lag1.json` and `market_backtest_lag2.json`.
