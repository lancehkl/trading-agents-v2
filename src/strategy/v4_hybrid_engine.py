"""V4 Hybrid Engine — EMA Trend Filter + Donchian Entry + RSI Momentum.

Combines V2b's proven EMA trend filter with faster Donchian breakout entries
and RSI momentum confirmation. Long-only.

Entry: EMA(100) rising (trend filter)
     + close > Donchian upper(20) (breakout timing)
     + RSI(14) > 50 (momentum confirmation)
     + RSI(14) < 75 (not overbought)

Exit:  Trailing stop: highest_high - trail_mult × ATR
     + close < EMA(100) (trend reversal)
     + Settlement day
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from src.strategy.common.indicators import atr as calc_atr, ema as calc_ema

logger = logging.getLogger(__name__)

_TICK_VALUE = {"MTX": 50.0, "MXF": 50.0, "TX": 200.0, "TXF": 200.0}
_MTX_MARGIN = 119_250.0


@dataclass
class Signal:
    action: str
    contracts: int
    reason: str
    stop_loss: float | None = None

    def __str__(self) -> str:
        return f"Signal({self.action!r}, n={self.contracts}, {self.reason!r})"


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


class V4HybridEngine:
    def __init__(
        self,
        product="MTX",
        ema_trend=100,
        ema_fast=20,
        donchian_period=20,
        rsi_period=14,
        rsi_entry_low=50,
        rsi_entry_high=75,
        atr_period=14,
        trail_atr_mult=2.0,
        confirm_days=2,
        ladder=None,
    ):
        product = product.upper()
        if product not in _TICK_VALUE:
            raise ValueError(f"Invalid product: {product}")
        self.product = product
        self.ema_trend = ema_trend
        self.ema_fast = ema_fast
        self.donchian_period = donchian_period
        self.rsi_period = rsi_period
        self.rsi_entry_low = rsi_entry_low
        self.rsi_entry_high = rsi_entry_high
        self.atr_period = atr_period
        self.trail_atr_mult = trail_atr_mult
        self.confirm_days = confirm_days
        self.ladder = ladder

    def generate_signal(
        self, data, current_position=0, entry_price=None,
        equity=350_000.0, highest_high=None, contracts=0,
    ) -> Signal:
        min_bars = max(self.ema_trend, self.donchian_period, self.rsi_period) + 20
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
        don_upper = float(latest["don_upper"])
        trend_rising = float(latest["ema_trend_slope"]) > 0
        cur_ts = data.index[-1]

        if not (atr_v > 0 and ema_t > 0):
            return Signal("hold", 0, "indicators not ready")

        n = _anti_martingale(equity, self.ladder)

        # Settlement day
        if current_position > 0 and cur_ts.date() == _third_wednesday(cur_ts.date()):
            return Signal("close", contracts or current_position, "settlement-day force close")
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

            # Trend reversal: close below EMA trend
            if close < ema_t and ema_f < ema_t:
                return Signal("close", contracts or current_position,
                    f"trend reversal: close={close:.0f} < EMA{self.ema_trend}={ema_t:.0f}")

            # Pyramid: float profit > 1.5*ATR, add 0.5x (once)
            float_profit = close - entry_price
            if float_profit >= 1.5 * atr_v:
                add_n = max(1, round((contracts or current_position) * 0.5))
                total = (contracts or current_position) + add_n
                if total * _MTX_MARGIN <= equity:
                    return Signal("add", add_n,
                        f"pyramid: profit={float_profit:.0f} >= 1.5*ATR={1.5*atr_v:.0f}",
                        trail_stop)

            return Signal("hold", contracts or current_position, "holding", trail_stop)

        # ── Flat: check entry ──
        # Conditions: trend rising + price above EMA + Donchian breakout + RSI in range
        trend_ok = close > ema_t and trend_rising
        breakout = close > don_upper
        rsi_ok = self.rsi_entry_low <= rsi_v <= self.rsi_entry_high

        # Check confirmation: trend_ok for N consecutive days
        if "trend_ok" in ind.columns:
            streak = int(latest.get("trend_streak", 0))
        else:
            trend_bull = ((ind["close"] > ind["ema_trend"]) & (ind["ema_trend_slope"] > 0)).astype(int)
            s = 0
            for v in trend_bull:
                s = s + 1 if v else 0
            streak = s

        confirmed = streak >= self.confirm_days

        if trend_ok and breakout and rsi_ok and confirmed:
            trail_stop = close - self.trail_atr_mult * atr_v
            return Signal("buy", n,
                f"hybrid entry: Donchian breakout close={close:.0f} > upper={don_upper:.0f}, "
                f"EMA{self.ema_trend}={ema_t:.0f} rising, RSI={rsi_v:.0f}",
                trail_stop)

        parts = []
        if not trend_ok:
            parts.append(f"trend={'up' if close > ema_t else 'down'}")
        if not breakout:
            parts.append("no breakout")
        if not rsi_ok:
            parts.append(f"RSI={rsi_v:.0f}")
        if not confirmed:
            parts.append(f"streak={streak}/{self.confirm_days}")
        return Signal("hold", 0, f"no entry ({', '.join(parts)})")

    def _compute(self, df):
        ind = df.copy()
        ind["atr"] = calc_atr(df, self.atr_period)
        ind["ema_trend"] = calc_ema(df["close"], self.ema_trend)
        ind["ema_fast"] = calc_ema(df["close"], self.ema_fast)
        ind["ema_trend_slope"] = ind["ema_trend"].diff(5)  # 5-day slope

        # Donchian upper (shifted by 1 to avoid look-ahead)
        ind["don_upper"] = df["high"].rolling(self.donchian_period).max().shift(1)
        ind["don_lower"] = df["low"].rolling(self.donchian_period).min().shift(1)

        # RSI
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_gain = gain.ewm(alpha=1/self.rsi_period, min_periods=self.rsi_period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/self.rsi_period, min_periods=self.rsi_period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        ind["rsi"] = 100 - (100 / (1 + rs))

        return ind
