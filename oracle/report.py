"""Markdown daily report: what the index did, what the model thinks, what we paper-traded."""
from __future__ import annotations


def _fmt(x, nd=2):
    return "" if x is None else f"{x:.{nd}f}"


def render(ts, series, cal, tradeable, dists, signals, new, trades, book, settled) -> str:
    L = [f"# Compute oracle daily report, {ts[:10]}", "",
         "Paper trading only. No real orders are sent.", ""]

    L += ["## Book", "",
          f"- Realised P&L: **${book['realised_pnl']:,.2f}** on a ${book['bankroll_start']:,.0f} paper bankroll",
          f"- Open positions: ${book['open_cost']:,.2f} cost, ${book['open_mtm']:,.2f} marked at mid "
          f"(unrealised ${book['unrealised_pnl']:,.2f})",
          f"- Trades: {book['trades']} total, {book['settled']} settled"
          + (f", win rate {book['win_rate']:.0%}" if book["win_rate"] is not None else ""),
          f"- New today: {len(new)}. Settled today: {settled}.", ""]
    opens = [t for t in trades if t.status == "open"]
    if opens:
        up = sum(t.cost for t in opens if t.side == "YES")
        down = sum(t.cost for t in opens if t.side == "NO")
        L += [f"- Direction: ${up:,.0f} on prices above strike, ${down:,.0f} on below. "
              "Positions across strikes of one month are the same bet, so treat them as one.", ""]

    L += ["## Ornn index (latest daily settle)", "", "| GPU | Last | Date | 14d mean | Backtest CRPS vs naive | 90% cover | Trading |",
          "|---|---|---|---|---|---|---|"]
    for g, s in series.items():
        if not s:
            continue
        c = cal.get(g, {})
        last14 = sum(v for _, v in s[-14:]) / min(14, len(s))
        L.append(f"| {g.upper()} | ${s[-1][1]:.2f} | {s[-1][0]} | ${last14:.2f} | "
                 f"{_fmt(c.get('crps_calibrated'), 3)} vs {_fmt(c.get('crps_naive'), 3)} | "
                 f"{_fmt(c.get('cover90_calibrated'), 2)} | {'yes' if g in tradeable else 'no'} |")
    L.append("")

    L += ["## Monthly average forecasts", "", "| GPU | Month | Known days | Known mean | Median | 90% range |",
          "|---|---|---|---|---|---|"]
    for (g, m), d in sorted(dists.items()):
        L.append(f"| {g.upper()} | {m} | {d['known_days']}/{d['total_days']} | {_fmt(d['known_mean'])} | "
                 f"${d['median']:.2f} | ${d['p05']:.2f} to ${d['p95']:.2f} |")
    L.append("")

    near = [s for s in signals if s["dte"] <= 45]
    L += ["## Signals, contracts settling within 45 days", "",
          "| Market | Strike | Bid / Ask | Model P(yes) | Best side | Edge after fee | Action |",
          "|---|---|---|---|---|---|---|"]
    for s in sorted(near, key=lambda s: (s["gpu"], s["month"], s["strike"])):
        L.append(f"| {s['gpu'].upper()} {s['month']} | ${s['strike']:.2f} | {s['bid']:.3f} / {s['ask']:.3f} | "
                 f"{s['model_p']:.3f} | {s['best_side']} | {s['edge']:+.3f} | {s['action']} |")
    L.append("")

    far = sorted([s for s in signals if s["dte"] > 45 and s["edge"] >= 0.05], key=lambda s: -s["edge"])[:10]
    if far:
        L += ["## Biggest disagreements further out (watch only, model is weak this far ahead)", "",
              "| Market | Strike | Bid / Ask | Model P(yes) | Side | Edge |", "|---|---|---|---|---|---|"]
        for s in far:
            L.append(f"| {s['gpu'].upper()} {s['month']} | ${s['strike']:.2f} | {s['bid']:.3f} / {s['ask']:.3f} | "
                     f"{s['model_p']:.3f} | {s['best_side']} | {s['edge']:+.3f} |")
        L.append("")

    opens = [t for t in trades if t.status == "open"]
    if opens:
        L += ["## Open paper positions", "", "| Opened | Market | Strike | Side | Price | Shares | Cost | Model P |",
              "|---|---|---|---|---|---|---|---|"]
        for t in opens:
            L.append(f"| {t.ts[:10]} | {t.gpu.upper()} {t.month} | ${t.strike:.2f} | {t.side} | {t.price:.3f} | "
                     f"{t.shares:.0f} | ${t.cost:.2f} | {t.model_p:.3f} |")
        L.append("")
    return "\n".join(L)
