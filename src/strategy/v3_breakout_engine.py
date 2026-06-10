"""V3 Breakout Engine — Donchian Breakout + ADX Regime Filter.

Improvements over V2b
---------------------
* Long AND short: captures downtrends instead of sitting flat.
* Donchian channel breakout: faster entry than EMA crossover.
* ADX regime filter: avoids choppy/sideways markets (ADX < threshold).
* ATR-based trailing stop: same proven exit mechanism as V2b.
* Anti-martingale position sizing: same ladder approach.

Entry Rules
-----------
* LONG:  close > Donchian upper(N) AND ADX(14) > adx_threshold AND +DI > -DI
* SHORT: close < Donchian lower(N) AND ADX(14) > adx_threshold AND -DI > +DI

Exit Rules
----------
* Trailing stop: highest_high - trail_mult × ATR (long)
                  lowest_low + trail_mult × ATR (short)
* Donchian reverse: close < Donchian lower(exit_period) for long
                    close > Donchian upper(exit_period) for short
* Settlement day force-close.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from src.strategy.common.indicators import atr as calc_atr

logger = logging.getLogger(__name__)

_TICK_VALUE: dict[str, float] = {"MTX": 50.0, "MXF": 50.0, "TX": 200.0, "TXF": 200.0}
_MTX_MARGIN: float = 119_250.0


@dataclass
class Signal:
    action: str  # "buy" | "sell_short" | "close" | "hold"
    contracts: int
    reason: str
    stop_loss: float | None = None
    direction: int = 0  # +1 long, -1 short, 0 flat

    def __str__(self) -> str:
        return f"Signal(action={self.action!r}, contracts={self.contracts}, reason={self.reason!r})"


def _anti_martingale_contracts(
    equity: float,
    ladder: list[dict] | None = None,
) -> int:
    if not ladder:
        ladder = [
            {"equity": 350_000, "contracts": 2},
            {"equity": 480_000, "contracts": 3},
            {"equity": 600_000, "contracts": 4},
        ]
    n = 1
    for entry in sorted(ladder, key=lambda x: x["equity"]):
        if equity >= entry["equity"]:
            n = entry["contracts"]
    max_by_margin = math.floor(equity / _MTX_MARGIN)
    return min(n, max(1, max_by_margin))


def _third_wednesday(dt_date: date) -> date:
    import calendar

    y, m = dt_date.year, dt_date.month
    c = calendar.monthcalendar(y, m)
    wednesdays = [week[calendar.WEDNESDAY] for week in c if week[calendar.WEDNESDAY] != 0]
    return date(y, m, wednesdays[2])


def _is_settlement_day(ts: pd.Timestamp) -> bool:
    return ts.date() == _third_wednesday(ts.date())


class V3BreakoutEngine:
    """Donchian Breakout with ADX regime filter.

    Parameters
    ----------
    product : str
        "MTX", "MXF", or "TX".
    entry_period : int
        Donchian channel lookback for entry (default 20).
    exit_period : int
        Donchian channel lookback for exit (default 10).
    atr_period : int
        ATR period (default 14).
    adx_period : int
        ADX period (default 14).
    adx_threshold : float
        Minimum ADX to allow entry (default 20.0).
    trail_atr_mult : float
        Trailing stop multiplier (default 2.5).
    allow_short : bool
        Enable short selling (default True).
    ladder : list[dict] | None
        Anti-martingale equity thresholds.
    """

    def __init__(
        self,
        product: str = "MTX",
        entry_period: int = 20,
        exit_period: int = 10,
        atr_period: int = 14,
        adx_period: int = 14,
        adx_threshold: float = 20.0,
        trail_atr_mult: float = 2.5,
        allow_short: bool = True,
        ladder: list[dict] | None = None,
    ) -> None:
        product = product.upper()
        if product not in _TICK_VALUE:
            raise ValueError(f"product must be TX/MTX/MXF, got {product!r}")
        self.product = product
        self.entry_period = entry_period
        self.exit_period = exit_period
        self.atr_period = atr_period
        self.adx_period = adx_period
        self.adx_threshold = adx_threshold
        self.trail_atr_mult = trail_atr_mult
        self.allow_short = allow_short
        self.ladder = ladder

    def generate_signal(
        self,
        data: pd.DataFrame,
        current_position: int = 0,
        entry_price: float | None = None,
        equity: float = 350_000.0,
        highest_high: float | None = None,
        lowest_low: float | None = None,
        contracts: int = 0,
        direction: int = 0,  # +1 long, -1 short, 0 flat
    ) -> Signal:
        min_bars = max(self.entry_period, self.adx_period) + 20
        if len(data) < min_bars:
            return Signal("hold", 0, f"warmup: {len(data)} bars")

        ind = self._compute_indicators(data)
        latest = ind.iloc[-1]
        close = float(latest["close"])
        high = float(latest["high"])
        low = float(latest["low"])
        atr_v = float(latest["atr"])
        adx_v = float(latest["adx"])
        plus_di = float(latest["plus_di"])
        minus_di = float(latest["minus_di"])
        don_upper = float(latest["don_upper"])
        don_lower = float(latest["don_lower"])
        don_exit_upper = float(latest["don_exit_upper"])
        don_exit_lower = float(latest["don_exit_lower"])
        cur_ts = data.index[-1]

        if not (atr_v > 0 and adx_v >= 0):
            return Signal("hold", 0, "indicators not ready")

        n_contracts = _anti_martingale_contracts(equity, self.ladder)

        # ── Settlement day force-close ──
        if current_position != 0 and _is_settlement_day(cur_ts):
            return Signal(
                "close", abs(contracts or current_position),
                "settlement-day force close", direction=direction,
            )
        if current_position == 0 and _is_settlement_day(cur_ts):
            return Signal("hold", 0, "settlement day — no entry")

        # ── In LONG position ──
        if direction == 1 and current_position > 0 and entry_price is not None:
            hh = max(highest_high or high, high)

            # Trailing stop
            trail_stop = hh - self.trail_atr_mult * atr_v
            if close < trail_stop:
                return Signal(
                    "close", contracts or current_position,
                    f"long trailing stop: close={close:.0f} < stop={trail_stop:.0f}",
                    stop_loss=trail_stop, direction=1,
                )

            # Donchian exit: close below exit channel lower
            if close < don_exit_lower:
                return Signal(
                    "close", contracts or current_position,
                    f"long donchian exit: close={close:.0f} < don_lower({self.exit_period})={don_exit_lower:.0f}",
                    direction=1,
                )

            return Signal(
                "hold", contracts or current_position,
                "holding long", stop_loss=trail_stop, direction=1,
            )

        # ── In SHORT position ──
        if direction == -1 and current_position > 0 and entry_price is not None:
            ll = min(lowest_low or low, low)

            # Trailing stop (inverted)
            trail_stop = ll + self.trail_atr_mult * atr_v
            if close > trail_stop:
                return Signal(
                    "close", contracts or current_position,
                    f"short trailing stop: close={close:.0f} > stop={trail_stop:.0f}",
                    stop_loss=trail_stop, direction=-1,
                )

            # Donchian exit: close above exit channel upper
            if close > don_exit_upper:
                return Signal(
                    "close", contracts or current_position,
                    f"short donchian exit: close={close:.0f} > don_upper({self.exit_period})={don_exit_upper:.0f}",
                    direction=-1,
                )

            return Signal(
                "hold", contracts or current_position,
                "holding short", stop_loss=trail_stop, direction=-1,
            )

        # ── Flat: check entries ──
        trending = adx_v >= self.adx_threshold

        # Long entry: breakout above upper channel + ADX trending + DI+ > DI-
        if trending and close > don_upper and plus_di > minus_di:
            trail_stop = close - self.trail_atr_mult * atr_v
            return Signal(
                "buy", n_contracts,
                f"long breakout: close={close:.0f} > don_upper({self.entry_period})={don_upper:.0f}, "
                f"ADX={adx_v:.0f}, +DI={plus_di:.0f} > -DI={minus_di:.0f}",
                stop_loss=trail_stop, direction=1,
            )

        # Short entry: breakout below lower channel + ADX trending + DI- > DI+
        if self.allow_short and trending and close < don_lower and minus_di > plus_di:
            trail_stop = close + self.trail_atr_mult * atr_v
            return Signal(
                "sell_short", n_contracts,
                f"short breakout: close={close:.0f} < don_lower({self.entry_period})={don_lower:.0f}, "
                f"ADX={adx_v:.0f}, -DI={minus_di:.0f} > +DI={plus_di:.0f}",
                stop_loss=trail_stop, direction=-1,
            )

        return Signal("hold", 0, f"no signal (ADX={adx_v:.0f}, trend={'yes' if trending else 'no'})")

    def _compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        ind = df.copy()

        # ATR
        ind["atr"] = calc_atr(df, self.atr_period)

        # Donchian channels
        ind["don_upper"] = df["high"].rolling(self.entry_period).max().shift(1)
        ind["don_lower"] = df["low"].rolling(self.entry_period).min().shift(1)
        ind["don_exit_upper"] = df["high"].rolling(self.exit_period).max().shift(1)
        ind["don_exit_lower"] = df["low"].rolling(self.exit_period).min().shift(1)

        # ADX + DI
        high, low, close = df["high"], df["low"], df["close"]
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

        atr_val = ind["atr"]
        smooth_plus = plus_dm.ewm(span=self.adx_period, adjust=False).mean()
        smooth_minus = minus_dm.ewm(span=self.adx_period, adjust=False).mean()

        atr_safe = atr_val.replace(0, np.nan).astype(float)
        ind["plus_di"] = (100 * smooth_plus / atr_safe).astype(float)
        ind["minus_di"] = (100 * smooth_minus / atr_safe).astype(float)

        di_sum = (ind["plus_di"] + ind["minus_di"]).replace(0, np.nan).astype(float)
        dx = (100 * (ind["plus_di"] - ind["minus_di"]).abs() / di_sum).astype(float)
        ind["adx"] = dx.ewm(span=self.adx_period, adjust=False).mean()

        return ind
