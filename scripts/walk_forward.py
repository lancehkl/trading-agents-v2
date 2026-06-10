"""Walk-Forward Validation: Train 2020-2023, Test 2024-2026."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.strategy.v2b_engine import V2bEngine
from src.strategy.common.indicators import atr as calc_atr

TICK_VALUE, COST_PER_SIDE, MTX_MARGIN = 50.0, 160.0, 119250.0
SPLIT = "2024-01-01"


def compute_adx(df):
    high, low = df["high"], df["low"]
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    atr_v = calc_atr(df, 14)
    plus_di = 100 * plus_dm.ewm(span=14, adjust=False).mean() / atr_v.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(span=14, adjust=False).mean() / atr_v.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(span=14, adjust=False).mean()


def run_period(df, adx_series, cd, adx_f, start_eq=350_000.0):
    strategy = V2bEngine(
        product="MXF", ema_fast=30, ema_slow=100,
        confirm_days=cd, trail_atr_mult=2.0,
    )
    eq = start_eq
    pos = 0
    ep = None
    hh = None
    pyramided = False
    equity_pts = []
    trades = []

    for i in range(1, len(df)):
        today = df.index[i]
        c = float(df.iloc[i]["close"])
        sig = strategy.generate_signal(df.iloc[: i + 1], pos, ep, eq, hh, pos)

        if sig.action == "buy" and pos == 0 and adx_f:
            if i < len(adx_series) and float(adx_series.iloc[i]) < adx_f:
                equity_pts.append((today, eq))
                continue

        if sig.action == "close" and pos > 0 and ep:
            pnl = (c - ep) * pos * TICK_VALUE - COST_PER_SIDE * 2 * pos
            eq += pnl
            trades.append(pnl)
            pos = 0
            ep = None
            hh = None
            pyramided = False
        elif sig.action == "buy" and pos == 0:
            n = sig.contracts or 1
            if n * MTX_MARGIN > eq:
                equity_pts.append((today, eq))
                continue
            eq -= COST_PER_SIDE * n
            pos = n
            ep = c
            hh = c
            pyramided = False
        elif sig.action == "add" and pos > 0 and not pyramided and ep:
            add_n = sig.contracts or 1
            total = pos + add_n
            if total * MTX_MARGIN <= eq:
                ep = (ep * pos + c * add_n) / total
                eq -= COST_PER_SIDE * add_n
                pos = total
                pyramided = True

        if pos > 0 and (hh is None or c > hh):
            hh = c
        unr = (c - ep) * pos * TICK_VALUE if pos > 0 and ep else 0
        equity_pts.append((today, eq + unr))

    if pos > 0 and ep:
        pnl = (float(df["close"].iloc[-1]) - ep) * pos * TICK_VALUE - COST_PER_SIDE * 2 * pos
        eq += pnl
        trades.append(pnl)

    ec = pd.Series(
        [e for _, e in equity_pts],
        index=pd.DatetimeIndex([d for d, _ in equity_pts]),
    )
    return ec, trades


def metrics(ec, trades, start_eq):
    if ec.empty or not trades:
        return None
    years = (ec.index[-1] - ec.index[0]).days / 365.25
    if years <= 0:
        return None
    final = float(ec.iloc[-1])
    cagr = ((final / start_eq) ** (1 / years) - 1) * 100
    mdd = float(((ec - ec.cummax()) / ec.cummax()).min() * 100)
    dr = ec.pct_change().dropna()
    sharpe = float(dr.mean() / dr.std() * np.sqrt(252)) if dr.std() > 0 else 0
    calmar = cagr / abs(mdd) if mdd != 0 else 0
    wins = [t for t in trades if t > 0]
    gl = abs(sum(t for t in trades if t <= 0))
    pf = sum(t for t in trades if t > 0) / gl if gl > 0 else 0
    wr = len(wins) / len(trades) * 100 if trades else 0
    return {
        "CAGR": cagr, "MDD": mdd, "Sharpe": sharpe, "Calmar": calmar,
        "PF": pf, "WR": wr, "Trades": len(trades), "Final": final,
    }


def print_row(label, m):
    if m:
        print(
            f"  {label:<25} {m['CAGR']:>5.1f}% {m['MDD']:>6.1f}% "
            f"{m['Sharpe']:>7.3f} {m['Calmar']:>7.3f} {m['PF']:>6.3f} "
            f"{m['WR']:>4.0f}% {m['Trades']:>4}"
        )
    else:
        print(f"  {label:<25} (no data)")


def main():
    df = pd.read_parquet(ROOT / "data" / "MXF_Daily_Clean_2020_to_now.parquet")
    df.index = pd.to_datetime(df.index)
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index()

    adx_all = compute_adx(df)

    train = df[df.index < SPLIT]
    adx_train = adx_all[adx_all.index < SPLIT]

    print("=" * 80)
    print("  WALK-FORWARD VALIDATION")
    print(f"  Train: {train.index[0].date()} -> {train.index[-1].date()} ({len(train)} bars)")
    print(f"  Test:  {SPLIT} -> {df.index[-1].date()} ({len(df[df.index >= SPLIT])} bars)")
    print("=" * 80)

    configs = [
        ("V2b Original (CD=3)", 3, None),
        ("V2b CD=2", 2, None),
        ("V2b CD=2 + ADX>20", 2, 20),
        ("V2b CD=2 + ADX>25", 2, 25),
        ("V2b CD=3 + ADX>25", 3, 25),
    ]

    # IN-SAMPLE
    print(f"\n  --- IN-SAMPLE (2020-2023) ---")
    print(f"  {'Config':<25} {'CAGR':>6} {'MDD':>7} {'Sharpe':>7} {'Calmar':>7} {'PF':>6} {'WR':>5} {'Tr':>4}")
    print("  " + "-" * 70)

    for label, cd, adx_f in configs:
        ec, trades = run_period(train, adx_train, cd, adx_f)
        m = metrics(ec, trades, 350_000)
        print_row(label, m)

    # OUT-OF-SAMPLE: run full data, extract OOS portion
    print(f"\n  --- OUT-OF-SAMPLE (2024-2026) ---")
    print(f"  {'Config':<25} {'CAGR':>6} {'MDD':>7} {'Sharpe':>7} {'Calmar':>7} {'PF':>6} {'WR':>5} {'Tr':>4}")
    print("  " + "-" * 70)

    for label, cd, adx_f in configs:
        # Run full backtest, split equity at SPLIT
        ec_full, _ = run_period(df, adx_all, cd, adx_f)

        # Extract OOS portion
        oos_ec = ec_full[ec_full.index >= SPLIT]
        if oos_ec.empty:
            print_row(label, None)
            continue

        oos_start = float(oos_ec.iloc[0])

        # Recount OOS trades
        strategy = V2bEngine(
            product="MXF", ema_fast=30, ema_slow=100,
            confirm_days=cd, trail_atr_mult=2.0,
        )
        eq = 350_000.0
        pos = 0
        ep = None
        hh = None
        pyramided = False
        oos_trades = []

        for i in range(1, len(df)):
            today = df.index[i]
            c = float(df.iloc[i]["close"])
            in_oos = str(today.date()) >= SPLIT
            sig = strategy.generate_signal(df.iloc[: i + 1], pos, ep, eq, hh, pos)

            if sig.action == "buy" and pos == 0 and adx_f:
                if i < len(adx_all) and float(adx_all.iloc[i]) < adx_f:
                    continue

            if sig.action == "close" and pos > 0 and ep:
                pnl = (c - ep) * pos * TICK_VALUE - COST_PER_SIDE * 2 * pos
                eq += pnl
                if in_oos:
                    oos_trades.append(pnl)
                pos = 0
                ep = None
                hh = None
                pyramided = False
            elif sig.action == "buy" and pos == 0:
                n = sig.contracts or 1
                if n * MTX_MARGIN > eq:
                    continue
                eq -= COST_PER_SIDE * n
                pos = n
                ep = c
                hh = c
                pyramided = False
            elif sig.action == "add" and pos > 0 and not pyramided and ep:
                add_n = sig.contracts or 1
                total = pos + add_n
                if total * MTX_MARGIN <= eq:
                    ep = (ep * pos + c * add_n) / total
                    eq -= COST_PER_SIDE * add_n
                    pos = total
                    pyramided = True

            if pos > 0 and (hh is None or c > hh):
                hh = c

        if pos > 0 and ep:
            pnl = (float(df["close"].iloc[-1]) - ep) * pos * TICK_VALUE - COST_PER_SIDE * 2 * pos
            oos_trades.append(pnl)

        m = metrics(oos_ec, oos_trades, oos_start) if oos_trades else None
        print_row(label, m)

    print()
    print("  If OOS results for ADX-filtered versions are similar or better")
    print("  than V2b Original, the improvement is NOT overfitting.")


if __name__ == "__main__":
    main()
