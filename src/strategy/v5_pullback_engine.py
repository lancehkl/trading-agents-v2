"""V5 Pullback Engine — Mean Reversion within Trend.

Buy the dip in an uptrend. Completely different approach from V2b.

Entry: EMA(200) rising (long-term uptrend confirmed)
     + close > EMA(200) (price above trend)
     + RSI(5) < rsi_entry (short-term oversold = pullback)
     + close > EMA(200) - 1*ATR (not too far below trend — still healthy)

Exit:  RSI(5) > rsi_exit (bounce complete) OR
       Trailing stop: highest_high - trail_mult * ATR OR
       close < EMA(200) (trend broken)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from src.strategy.common.indicators import atr as calc_atr, ema as calc_ema

_MTX_MARGIN = 119_250.0


@dataclass
class Signal:
    action: str
    contracts: int
    reason: str
    stop_loss: float | None = None


def _anti_martingale(equity, ladder=None):
    if not ladder:
        ladder = [
            {"equity": 350_000, "contracts": 2},
            {"equity": 480_000, "contracts": 3},
            {"equity": 600_000, "contracts": 4},
        ]
    n = 1
    for e in sorted(ladder, key=lambda x: x["equity"]):
        if equity >= e["equity"]:
            n = e["contracts"]
    return min(n, max(1, math.floor(equity / _MTX_MARGIN)))


def _third_wednesday(dt_date):
    import calendar
    y, m = dt_date.year, dt_date.month
    c = calendar.monthcalendar(y, m)
    weds = [w[calendar.WEDNESDAY] for w in c if w[calendar.WEDNESDAY] != 0]
    return date(y, m, weds[2])


class V5PullbackEngine:
    def __init__(
        self,
        product="MTX",
        ema_trend=200,
        ema_fast=20,
        rsi_period=5,
        rsi_entry=35,
        rsi_exit=70,
        atr_period=14,
        trail_atr_mult=2.0,
        ladder=None,
    ):
        self.product = product.upper()
        self.ema_trend = ema_trend
        self.ema_fast = ema_fast
        self.rsi_period = rsi_period
        self.rsi_entry = rsi_entry
        self.rsi_exit = rsi_exit
        self.atr_period = atr_period
        self.trail_atr_mult = trail_atr_mult
        self.ladder = ladder

    def generate_signal(
        self, data, current_position=0, entry_price=None,
        equity=350_000.0, highest_high=None, contracts=0,
    ) -> Signal:
        min_bars = self.ema_trend + 20
        if len(data) < min_bars:
            return Signal("hold", 0, f"warmup: {len(data)} bars")

        ind = self._compute(data)
        latest = ind.iloc[-1]
        close = float(latest["close"])
        high = float(latest["high"])
        atr_v = float(latest["atr"])
        ema_t = float(latest["ema_trend"])
        ema_f = float(latest["ema_fast"])
        rsi_v = float(latest["rsi"])
        ema_slope = float(latest["ema_trend_slope"])
        cur_ts = data.index[-1]

        if not (atr_v > 0 and ema_t > 0):
            return Signal("hold", 0, "indicators not ready")

        n = _anti_martingale(equity, self.ladder)

        # Settlement
        if current_position > 0 and cur_ts.date() == _third_wednesday(cur_ts.date()):
            return Signal("close", contracts or current_position, "settlement")
        if current_position == 0 and cur_ts.date() == _third_wednesday(cur_ts.date()):
            return Signal("hold", 0, "settlement day")

        # ── In position ──
        if current_position > 0 and entry_price is not None:
            hh = max(highest_high or high, high)
            trail_stop = hh - self.trail_atr_mult * atr_v

            # Trailing stop
            if close < trail_stop:
                return Signal("close", contracts or current_position,
                    f"trailing stop: {close:.0f} < {trail_stop:.0f}", trail_stop)

            # Trend broken
            if close < ema_t and ema_f < ema_t:
                return Signal("close", contracts or current_position,
                    f"trend broken: close={close:.0f} < EMA{self.ema_trend}={ema_t:.0f}")

            # RSI profit target (bounce complete)
            if rsi_v >= self.rsi_exit:
                return Signal("close", contracts or current_position,
                    f"RSI exit: RSI={rsi_v:.0f} >= {self.rsi_exit}")

            return Signal("hold", contracts or current_position, "holding", trail_stop)

        # ── Flat: pullback entry ──
        trend_up = close > ema_t and ema_slope > 0
        oversold = rsi_v <= self.rsi_entry
        not_too_far = close > ema_t - 1.5 * atr_v  # still near trend

        if trend_up and oversold and not_too_far:
            trail_stop = close - self.trail_atr_mult * atr_v
            return Signal("buy", n,
                f"pullback entry: RSI({self.rsi_period})={rsi_v:.0f} <= {self.rsi_entry}, "
                f"trend up (EMA{self.ema_trend}={ema_t:.0f})",
                trail_stop)

        return Signal("hold", 0,
            f"no entry (trend={'up' if trend_up else 'down'}, RSI={rsi_v:.0f})")

    def _compute(self, df):
        ind = df.copy()
        ind["atr"] = calc_atr(df, self.atr_period)
        ind["ema_trend"] = calc_ema(df["close"], self.ema_trend)
        ind["ema_fast"] = calc_ema(df["close"], self.ema_fast)
        ind["ema_trend_slope"] = ind["ema_trend"].diff(10)

        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_gain = gain.ewm(alpha=1/self.rsi_period, min_periods=self.rsi_period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/self.rsi_period, min_periods=self.rsi_period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        ind["rsi"] = 100 - (100 / (1 + rs))
        return ind
