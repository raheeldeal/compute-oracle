# compute-oracle

**Open GPU Index (OGI):** https://raheeldeal.github.io/compute-oracle/ is a neutral, open-method on-demand GPU price index built from the hourly venue snapshots in `data/`, plus a quote checker for buyers. Method: `oracle/index.py` and `site/method.html`. Rebuild locally with `python -m oracle.cli site`. Deployed by `.github/workflows/pages.yml` after every data run.


Nowcasts the monthly average of the Ornn GPU rental price index (OCPI) and paper-trades the Polymarket contracts that settle on it. Polymarket lists 32 such events for H100, H200, B200 and B300.

**Paper trading only.** No code here can place a real order.

## How it works

1. **Collect.** Pull Ornn's free daily index for H100, H200, B200, B300 and A100. We store every value, so our history grows past Ornn's 3-month free window. We also log every Polymarket GPU quote and a Vast.ai on-demand price snapshot. Both are data we can't get back later.
2. **Model.** Log index = slow random-walk level + AR(1) daily noise. It's fitted with a Kalman filter over a parameter grid, with posterior weights so parameter uncertainty carries into the forecast. The month average = known finalized days + simulated remaining days.
3. **Calibrate.** A walk-forward backtest on completed months fits a spread multiplier per GPU. A GPU trades only if its calibrated 90% interval covers at least 80% of outcomes.
4. **Paper trade.** We buy whichever side has at least 5c of edge after Polymarket's taker fee (`shares * 0.05 * p * (1-p)`). Sizing is quarter Kelly with a $500 cap per market and $1,500 per event. We only trade months settling within 45 days, and model probabilities are clamped to [0.03, 0.97].
5. **Report.** `reports/latest.md`, plus one file per day in `reports/daily/`.

GitHub Actions runs the full pipeline twice a day (`daily.yml`). It also snapshots Ornn, Polymarket quotes, Vast listings and Runpod prices and stock every hour (`snapshot.yml`), and commits the data.

## Where the edge could come from

The model code isn't a moat. Anyone with Claude can write it in an afternoon. The candidates are:

1. **Data nobody can backfill.** Ornn's free tier shows only 3 months. Vast and Polymarket keep no history of listings or order books. Every hourly snapshot here is a dataset a late copycat can't rebuild.
2. **A leading signal.** If marketplace asks or utilisation move before transacted prices, the bot knows the next index print before the market prices it in. `oracle/leadlag.py` measures this as data accumulates. It needs 21+ days.
3. **Discipline at small size.** These markets trade $1-4M per event. Professionals ignore them, while humans anchor and react late. Edge here is real but capped.

## Run locally

```
pip install -r requirements.txt
python -m pytest -q tests
python -m oracle.cli run        # full pipeline
python -m oracle.cli backtest   # calibration only
```

## Layout

- `oracle/sources/`: Ornn, Polymarket, Vast, Runpod, Spheron collectors
- `oracle/index.py`: Open GPU Index calculation and site build
- `site/`: static site (index, quote check, methodology, open data)
- `oracle/model.py`: state-space nowcast
- `oracle/backtest.py`: walk-forward scoring and spread calibration
- `oracle/paper.py`: paper trading rules and ledger
- `data/`: index history, quote snapshots, model forecasts, paper ledger
- `reports/`: daily markdown reports

## Known limits (v1)

- Only about 2.5 months of history, so calibration is thin.
- B200 trends, and the model misses that, so it's excluded from trading.
- Kalshi GPU markets look dormant (Dec 2026 was finalized early), so there's no Kalshi collector yet.
- Vast listings are collected hourly but not yet in the model; they go in once lead-lag shows a significant lead.
- SF Compute has no public price API, and its signup routes to a sales call for buyers. Runpod's public catalogue (list prices + stock level) is collected instead.
