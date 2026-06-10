"""V4 Hybrid backtest runner."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.strategy.v4_hybrid_engine import V4HybridEngine

TICK_VALUE = 50.0
COST_PER_SIDE = 160.0
ROUND_TRIP = COST_PER_SIDE * 2
MTX_MARGIN = 119_250.0

DATA_CANDIDATES = [
    ROOT / "data" / "MXF_Daily_Clean_2020_to_now.parquet",
    ROOT / "data" / "TXF_Daily_Real.parquet",
]


def run_backtest(data, initial_capital=350_000.0, **kwargs):
    strategy = V4HybridEngine(product="MXF", **kwargs)
    df = data.copy()
    df.index = pd.to_datetime(df.index)
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index()

    realized_equity = initial_capital
    position = 0
    entry_price = None
    entry_date = None
    entry_reason = ""
    highest_high = None
    pyramided = False

    equity_points = []
    trades = []

    for i in range(1, len(df)):
        today = df.index[i]
        row = df.iloc[i]
        close = float(row["close"])
        high = float(row["high"])
        data_slice = df.iloc[:i + 1]
        exec_price = close

        sig = strategy.generate_signal(
            data=data_slice, current_position=position,
            entry_price=entry_price, equity=realized_equity,
            highest_high=highest_high, contracts=position,
        )

        if sig.action == "close" and position > 0 and entry_price is not None:
            pnl_pts = exec_price - entry_price
            pnl_twd = pnl_pts * position * TICK_VALUE - ROUND_TRIP * position
            realized_equity += pnl_twd
            trades.append({
                "entry_date": str(entry_date.date()), "exit_date": str(today.date()),
                "entry_price": entry_price, "exit_price": exec_price,
                "contracts": position, "pnl_pts": pnl_pts, "pnl_twd": pnl_twd,
                "reason": sig.reason, "entry_reason": entry_reason,
            })
            position = 0
            entry_price = None
            entry_date = None
            entry_reason = ""
            highest_high = None
            pyramided = False

        elif sig.action == "buy" and position == 0:
            n = sig.contracts if sig.contracts > 0 else 1
            if n * MTX_MARGIN > realized_equity:
                equity_points.append((today, realized_equity))
                continue
            realized_equity -= COST_PER_SIDE * n
            position = n
            entry_price = exec_price
            entry_date = today
            entry_reason = sig.reason
            highest_high = high
            pyramided = False

        elif sig.action == "add" and position > 0 and not pyramided and entry_price is not None:
            add_n = sig.contracts if sig.contracts > 0 else 1
            total = position + add_n
            if total * MTX_MARGIN > realized_equity:
                if position > 0:
                    if highest_high is None or high > highest_high:
                        highest_high = high
                    unrealized = (close - entry_price) * position * TICK_VALUE
                    equity_points.append((today, realized_equity + unrealized))
                continue
            entry_price = (entry_price * position + exec_price * add_n) / total
            realized_equity -= COST_PER_SIDE * add_n
            position = total
            pyramided = True

        if position > 0:
            if highest_high is None or high > highest_high:
                highest_high = high

        if position > 0 and entry_price is not None:
            unrealized = (close - entry_price) * position * TICK_VALUE
            equity_points.append((today, realized_equity + unrealized))
        else:
            equity_points.append((today, realized_equity))

    # Force close
    if position > 0 and entry_price is not None:
        last = df.iloc[-1]
        last_date = df.index[-1]
        ep = float(last["close"])
        pnl_pts = ep - entry_price
        pnl_twd = pnl_pts * position * TICK_VALUE - ROUND_TRIP * position
        realized_equity += pnl_twd
        trades.append({
            "entry_date": str(entry_date.date()), "exit_date": str(last_date.date()),
            "entry_price": entry_price, "exit_price": ep,
            "contracts": position, "pnl_pts": pnl_pts, "pnl_twd": pnl_twd,
            "reason": "end-of-backtest", "entry_reason": entry_reason,
        })
        if equity_points and equity_points[-1][0] == last_date:
            equity_points[-1] = (last_date, realized_equity)

    ec = pd.Series([e for _, e in equity_points],
                   index=pd.DatetimeIndex([d for d, _ in equity_points]), name="equity")
    return ec, trades, _metrics(ec, trades, initial_capital)


def _metrics(ec, trades, cap):
    if ec.empty or not trades:
        return {}
    years = (ec.index[-1] - ec.index[0]).days / 365.25
    final = float(ec.iloc[-1])
    cagr = ((final / cap) ** (1 / max(years, 1e-9)) - 1) * 100
    roll_max = ec.cummax()
    dd = (ec - roll_max) / roll_max
    mdd = float(dd.min()) * 100
    dr = ec.pct_change().dropna()
    sharpe = (dr.mean() / dr.std() * np.sqrt(252)) if dr.std() > 0 else np.nan
    calmar = cagr / abs(mdd) if mdd != 0 else np.nan
    pnls = [t["pnl_twd"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    wr = len(wins) / len(trades) * 100
    gp, gl = sum(wins), abs(sum(losses))
    pf = gp / gl if gl > 0 else np.nan
    return {
        "CAGR_%": round(cagr, 2), "MDD_%": round(mdd, 2),
        "Sharpe": round(float(sharpe), 3) if not np.isnan(sharpe) else "n/a",
        "Calmar": round(float(calmar), 3) if not np.isnan(calmar) else "n/a",
        "Win_Rate_%": round(wr, 2),
        "Profit_Factor": round(float(pf), 3) if not np.isnan(pf) else "n/a",
        "Total_Trades": len(trades), "Final_Equity": round(final, 0),
    }


def _load():
    for p in DATA_CANDIDATES:
        if p.exists():
            df = pd.read_parquet(p)
            df.index = pd.to_datetime(df.index)
            if hasattr(df.index, "tz") and df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df = df.sort_index()
            print(f"Data: {p.name}  ({len(df)} bars)")
            return df
    raise FileNotFoundError("No data")


def main():
    df = _load()

    # V4 Hybrid
    ec4, tr4, m4 = run_backtest(df)
    print(f"\n{'='*50}\n  V4 Hybrid (EMA+Donchian+RSI)\n{'='*50}")
    for k, v in m4.items():
        print(f"  {k:<16} {v}")

    # V2b comparison
    from src.backtest.engine import BacktestEngine
    from src.strategy.v2b_engine import V2bEngine
    v2b = BacktestEngine(strategy=V2bEngine(product="MXF"), initial_capital=350_000, exec_timing="same_day_close")
    r2 = v2b.run(df)
    print(f"\n{'='*50}\n  V2b EMA (baseline)\n{'='*50}")
    for k, v in r2.metrics.items():
        print(f"  {k:<16} {v}")

    print(f"\n{'='*50}\n  HEAD-TO-HEAD\n{'='*50}")
    for k in ["CAGR_%", "MDD_%", "Sharpe", "Calmar", "Win_Rate_%", "Profit_Factor", "Total_Trades", "Final_Equity"]:
        v4 = m4.get(k, "n/a")
        v2 = r2.metrics.get(k, "n/a")
        try:
            d = f"{float(v4) - float(v2):+.2f}"
        except:
            d = "-"
        winner = ""
        try:
            if k == "MDD_%":
                winner = " <<< V4" if float(v4) > float(v2) else " <<< V2b"
            elif k in ("CAGR_%", "Sharpe", "Calmar", "Profit_Factor", "Final_Equity"):
                winner = " <<< V4" if float(v4) > float(v2) else " <<< V2b"
        except:
            pass
        print(f"  {k:<16} V4={str(v4):>10}  V2b={str(v2):>10}  {d:>8}{winner}")


if __name__ == "__main__":
    main()
