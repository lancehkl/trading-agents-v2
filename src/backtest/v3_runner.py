"""V3 Breakout backtest runner — supports long + short positions.

Usage:
    python -m src.backtest.v3_runner
    python -m src.backtest.v3_runner --long-only
    python -m src.backtest.v3_runner --compare
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.strategy.v3_breakout_engine import V3BreakoutEngine

TICK_VALUE = 50.0
COST_PER_SIDE = 160.0
ROUND_TRIP = COST_PER_SIDE * 2
MTX_MARGIN = 119_250.0

DATA_CANDIDATES = [
    ROOT / "data" / "MXF_Daily_Clean_2020_to_now.parquet",
    ROOT / "data" / "TXF_Daily_Real.parquet",
]


def run_backtest(
    data: pd.DataFrame,
    initial_capital: float = 350_000.0,
    allow_short: bool = True,
    entry_period: int = 20,
    exit_period: int = 10,
    adx_threshold: float = 20.0,
    trail_atr_mult: float = 2.5,
) -> tuple[pd.Series, list[dict], dict]:
    strategy = V3BreakoutEngine(
        product="MXF",
        entry_period=entry_period,
        exit_period=exit_period,
        adx_threshold=adx_threshold,
        trail_atr_mult=trail_atr_mult,
        allow_short=allow_short,
    )

    df = data.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    realized_equity = initial_capital
    position = 0
    direction = 0  # +1 long, -1 short
    entry_price = None
    entry_date = None
    entry_reason = ""
    highest_high = None
    lowest_low = None

    equity_points = []
    trades = []

    for i in range(1, len(df)):
        today = df.index[i]
        row = df.iloc[i]
        close = float(row["close"])
        high = float(row["high"])
        low = float(row["low"])

        # Signal from bar[i] data (same_day_close style)
        data_slice = df.iloc[: i + 1]
        exec_price = close

        sig = strategy.generate_signal(
            data=data_slice,
            current_position=position,
            entry_price=entry_price,
            equity=realized_equity,
            highest_high=highest_high,
            lowest_low=lowest_low,
            contracts=position,
            direction=direction,
        )

        # ── Close position ──
        if sig.action == "close" and position > 0 and entry_price is not None:
            if direction == 1:
                pnl_pts = exec_price - entry_price
            else:
                pnl_pts = entry_price - exec_price
            pnl_twd = pnl_pts * position * TICK_VALUE - ROUND_TRIP * position
            realized_equity += pnl_twd
            trades.append({
                "entry_date": str(entry_date.date()),
                "exit_date": str(today.date()),
                "entry_price": entry_price,
                "exit_price": exec_price,
                "contracts": position,
                "direction": direction,
                "pnl_pts": pnl_pts,
                "pnl_twd": pnl_twd,
                "reason": sig.reason,
                "entry_reason": entry_reason,
            })
            position = 0
            direction = 0
            entry_price = None
            entry_date = None
            entry_reason = ""
            highest_high = None
            lowest_low = None

        # ── Buy (long entry) ──
        elif sig.action == "buy" and position == 0:
            n = sig.contracts if sig.contracts > 0 else 1
            if n * MTX_MARGIN > realized_equity:
                equity_points.append((today, realized_equity))
                continue
            realized_equity -= COST_PER_SIDE * n
            position = n
            direction = 1
            entry_price = exec_price
            entry_date = today
            entry_reason = sig.reason
            highest_high = high
            lowest_low = None

        # ── Sell short ──
        elif sig.action == "sell_short" and position == 0:
            n = sig.contracts if sig.contracts > 0 else 1
            if n * MTX_MARGIN > realized_equity:
                equity_points.append((today, realized_equity))
                continue
            realized_equity -= COST_PER_SIDE * n
            position = n
            direction = -1
            entry_price = exec_price
            entry_date = today
            entry_reason = sig.reason
            highest_high = None
            lowest_low = low

        # ── Update trailing extremes ──
        if position > 0:
            if direction == 1:
                if highest_high is None or high > highest_high:
                    highest_high = high
            elif direction == -1:
                if lowest_low is None or low < lowest_low:
                    lowest_low = low

        # ── MTM equity ──
        if position > 0 and entry_price is not None:
            if direction == 1:
                unrealized = (close - entry_price) * position * TICK_VALUE
            else:
                unrealized = (entry_price - close) * position * TICK_VALUE
            mtm_equity = realized_equity + unrealized
        else:
            mtm_equity = realized_equity

        equity_points.append((today, mtm_equity))

    # Force-close at end
    if position > 0 and entry_price is not None:
        last_row = df.iloc[-1]
        last_date = df.index[-1]
        exit_price = float(last_row["close"])
        if direction == 1:
            pnl_pts = exit_price - entry_price
        else:
            pnl_pts = entry_price - exit_price
        pnl_twd = pnl_pts * position * TICK_VALUE - ROUND_TRIP * position
        realized_equity += pnl_twd
        trades.append({
            "entry_date": str(entry_date.date()),
            "exit_date": str(last_date.date()),
            "entry_price": entry_price,
            "exit_price": exit_price,
            "contracts": position,
            "direction": direction,
            "pnl_pts": pnl_pts,
            "pnl_twd": pnl_twd,
            "reason": "end-of-backtest liquidation",
            "entry_reason": entry_reason,
        })
        if equity_points and equity_points[-1][0] == last_date:
            equity_points[-1] = (last_date, realized_equity)

    ec = pd.Series(
        [e for _, e in equity_points],
        index=pd.DatetimeIndex([d for d, _ in equity_points]),
        name="equity_twd",
    )
    metrics = _compute_metrics(ec, trades, initial_capital)
    return ec, trades, metrics


def _compute_metrics(ec, trades, initial_capital):
    if ec.empty or not trades:
        return {}
    years = (ec.index[-1] - ec.index[0]).days / 365.25
    final = float(ec.iloc[-1])
    cagr = ((final / initial_capital) ** (1 / max(years, 1e-9)) - 1) * 100
    roll_max = ec.cummax()
    drawdown = (ec - roll_max) / roll_max
    mdd = float(drawdown.min()) * 100
    daily_ret = ec.pct_change().dropna()
    sharpe = (daily_ret.mean() / daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else np.nan
    calmar = cagr / abs(mdd) if mdd != 0 else np.nan
    pnls = [t["pnl_twd"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    win_rate = len(wins) / len(trades) * 100 if trades else 0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.nan

    long_trades = [t for t in trades if t["direction"] == 1]
    short_trades = [t for t in trades if t["direction"] == -1]
    long_pnl = sum(t["pnl_twd"] for t in long_trades)
    short_pnl = sum(t["pnl_twd"] for t in short_trades)

    return {
        "CAGR_%": round(cagr, 2),
        "MDD_%": round(mdd, 2),
        "Sharpe": round(float(sharpe), 3) if not np.isnan(sharpe) else "n/a",
        "Calmar": round(float(calmar), 3) if not np.isnan(calmar) else "n/a",
        "Win_Rate_%": round(win_rate, 2),
        "Profit_Factor": round(float(profit_factor), 3) if not np.isnan(profit_factor) else "n/a",
        "Total_Trades": len(trades),
        "Long_Trades": len(long_trades),
        "Short_Trades": len(short_trades),
        "Long_PnL": round(long_pnl, 0),
        "Short_PnL": round(short_pnl, 0),
        "Final_Equity": round(final, 0),
    }


def _load_data():
    for p in DATA_CANDIDATES:
        if p.exists():
            df = pd.read_parquet(p)
            df.index = pd.to_datetime(df.index)
            if hasattr(df.index, "tz") and df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df = df.sort_index()
            print(f"Data: {p.name}  ({len(df)} bars, {df.index[0].date()} -> {df.index[-1].date()})")
            return df
    raise FileNotFoundError("No data file found")


def main():
    parser = argparse.ArgumentParser(description="V3 Breakout backtest")
    parser.add_argument("--long-only", action="store_true")
    parser.add_argument("--compare", action="store_true", help="Compare with V2b")
    parser.add_argument("--entry-period", type=int, default=20)
    parser.add_argument("--exit-period", type=int, default=10)
    parser.add_argument("--adx-threshold", type=float, default=20.0)
    parser.add_argument("--trail-mult", type=float, default=2.5)
    args = parser.parse_args()

    df = _load_data()

    print(f"\nV3 Breakout  entry={args.entry_period} exit={args.exit_period} "
          f"ADX>={args.adx_threshold} trail={args.trail_mult}x "
          f"short={'off' if args.long_only else 'on'}")

    ec, trades, metrics = run_backtest(
        df,
        allow_short=not args.long_only,
        entry_period=args.entry_period,
        exit_period=args.exit_period,
        adx_threshold=args.adx_threshold,
        trail_atr_mult=args.trail_mult,
    )

    print(f"\n{'=' * 50}")
    print(f"  V3 Breakout  ({'long+short' if not args.long_only else 'long-only'})")
    print(f"{'=' * 50}")
    for k, v in metrics.items():
        print(f"  {k:<16} {v}")

    if args.compare:
        print(f"\n{'=' * 50}")
        print(f"  V2b EMA (same_day_close) for comparison")
        print(f"{'=' * 50}")
        from src.backtest.engine import BacktestEngine
        from src.strategy.v2b_engine import V2bEngine

        v2b_engine = BacktestEngine(
            strategy=V2bEngine(product="MXF"),
            initial_capital=350_000,
            exec_timing="same_day_close",
        )
        v2b_result = v2b_engine.run(df)
        for k, v in v2b_result.metrics.items():
            print(f"  {k:<16} {v}")

        print(f"\n{'=' * 50}")
        print(f"  HEAD-TO-HEAD")
        print(f"{'=' * 50}")
        for k in ["CAGR_%", "MDD_%", "Sharpe", "Calmar", "Win_Rate_%", "Profit_Factor", "Total_Trades", "Final_Equity"]:
            v3 = metrics.get(k, "n/a")
            v2 = v2b_result.metrics.get(k, "n/a")
            try:
                delta = f"{float(v3) - float(v2):+.2f}"
            except (TypeError, ValueError):
                delta = "-"
            print(f"  {k:<16} V3={str(v3):>10}  V2b={str(v2):>10}  delta={delta}")


if __name__ == "__main__":
    main()
