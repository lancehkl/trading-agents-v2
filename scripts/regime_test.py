"""Test regime-switching and mean-reversion strategies on 16yr data."""
import sys, math
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.strategy.common.indicators import atr as calc_atr, ema as calc_ema

df = pd.read_parquet(Path(__file__).parent.parent / "data" / "MXF_Daily_2010_to_now.parquet")
df.index = pd.to_datetime(df.index)
if hasattr(df.index, "tz") and df.index.tz is not None:
    df.index = df.index.tz_localize(None)
df = df.sort_index()
print(f"Data: {len(df)} bars ({df.index[0].date()} -> {df.index[-1].date()})")

T, C, M = 50.0, 160.0, 119250.0
close = df["close"]
ema30 = calc_ema(close, 30)
ema100 = calc_ema(close, 100)
ema200 = calc_ema(close, 200)
atr14 = calc_atr(df, 14)

# RSI(5)
delta = close.diff()
gain = delta.where(delta > 0, 0.0)
loss = (-delta).where(delta < 0, 0.0)
ag = gain.ewm(alpha=1/5, min_periods=5, adjust=False).mean()
al = loss.ewm(alpha=1/5, min_periods=5, adjust=False).mean()
rsi5 = 100 - (100 / (1 + ag / al.replace(0, np.nan)))

# ADX
h, l = df["high"], df["low"]
pm = h.diff(); mm = -l.diff()
pm = pm.where((pm > mm) & (pm > 0), 0.0)
mm = mm.where((mm > pm) & (mm > 0), 0.0)
pdi = 100 * pm.ewm(span=14, adjust=False).mean() / atr14.replace(0, np.nan)
mdi = 100 * mm.ewm(span=14, adjust=False).mean() / atr14.replace(0, np.nan)
dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
adx = dx.ewm(span=14, adjust=False).mean()

# Bollinger
sma20 = close.rolling(20).mean()
std20 = close.rolling(20).std()
bb_lower = sma20 - 2 * std20
bb_upper = sma20 + 2 * std20

# Bull streak
bull = (ema30 > ema100).astype(int)
bstreak = []
s = 0
for v in bull:
    s = s + 1 if v else 0
    bstreak.append(s)
bstreak = pd.Series(bstreak, index=df.index)


def nc(eq):
    n = 1
    for e, c_ in [(350000, 2), (480000, 3), (600000, 4)]:
        if eq >= e:
            n = c_
    return min(n, max(1, math.floor(eq / M)))


def run_v2b_adx():
    eq = 350000.0; pos = 0; ep = None; hh = None; pyr = False; eqp = []; tr = []
    for i in range(201, len(df)):
        t = df.index[i]; c = float(close.iloc[i])
        av = float(atr14.iloc[i]); ef = float(ema30.iloc[i]); es = float(ema100.iloc[i])
        adx_v = float(adx.iloc[i]); bs = int(bstreak.iloc[i])
        if pos > 0 and ep is not None:
            if hh is None or c > hh: hh = c
            trail = hh - 2.0 * av
            if c < trail or ef < es:
                pnl = (c - ep) * pos * T - C * 2 * pos; eq += pnl; tr.append(pnl)
                pos = 0; ep = None; hh = None; pyr = False
                eqp.append((t, eq)); continue
            fp = c - ep
            if fp >= 1.0 * av and not pyr:
                an = max(1, round(pos * 0.5)); tot = pos + an
                if tot * M <= eq:
                    ep = (ep * pos + c * an) / tot; eq -= C * an; pos = tot; pyr = True
        elif pos == 0:
            if ef > es and bs >= 2 and adx_v >= 25:
                n = nc(eq)
                if n * M <= eq:
                    eq -= C * n; pos = n; ep = c; hh = c; pyr = False
        u = (c - ep) * pos * T if pos > 0 and ep else 0
        eqp.append((t, eq + u))
    if pos > 0 and ep:
        eq += (float(close.iloc[-1]) - ep) * pos * T - C * 2 * pos; tr.append(0)
    return eqp, tr


def run_mean_rev():
    eq = 350000.0; pos = 0; ep = None; hh = None; eqp = []; tr = []
    for i in range(201, len(df)):
        t = df.index[i]; c = float(close.iloc[i]); hi = float(h.iloc[i])
        r5 = float(rsi5.iloc[i]); bbl = float(bb_lower.iloc[i]); bbu = float(bb_upper.iloc[i])
        av = float(atr14.iloc[i]); e200 = float(ema200.iloc[i])
        if pos > 0 and ep is not None:
            if hh is None or hi > hh: hh = hi
            trail = hh - 2.0 * av
            if r5 > 75 or c > bbu or c < trail:
                pnl = (c - ep) * pos * T - C * 2 * pos; eq += pnl; tr.append(pnl)
                pos = 0; ep = None; hh = None
        elif pos == 0:
            if r5 < 25 and c < bbl * 1.02 and c > e200:
                n = nc(eq)
                if n * M <= eq:
                    eq -= C * n; pos = n; ep = c; hh = hi
        u = (c - ep) * pos * T if pos > 0 and ep else 0
        eqp.append((t, eq + u))
    if pos > 0 and ep:
        eq += (float(close.iloc[-1]) - ep) * pos * T - C * 2 * pos; tr.append(0)
    return eqp, tr


def run_regime_switch():
    eq = 350000.0; pos = 0; ep = None; hh = None; mode = None; eqp = []; tr = []
    for i in range(201, len(df)):
        t = df.index[i]; c = float(close.iloc[i]); hi = float(h.iloc[i])
        av = float(atr14.iloc[i]); adx_v = float(adx.iloc[i])
        r5 = float(rsi5.iloc[i]); bbl = float(bb_lower.iloc[i]); bbu = float(bb_upper.iloc[i])
        ef = float(ema30.iloc[i]); es = float(ema100.iloc[i]); e200 = float(ema200.iloc[i])
        bs = int(bstreak.iloc[i])
        if pos > 0 and ep is not None:
            if hh is None or hi > hh: hh = hi
            trail = hh - 2.0 * av
            if mode == "trend":
                if c < trail or ef < es:
                    pnl = (c - ep) * pos * T - C * 2 * pos; eq += pnl; tr.append(pnl)
                    pos = 0; ep = None; hh = None; mode = None
            elif mode == "meanrev":
                if r5 > 70 or c > bbu or c < trail:
                    pnl = (c - ep) * pos * T - C * 2 * pos; eq += pnl; tr.append(pnl)
                    pos = 0; ep = None; hh = None; mode = None
        elif pos == 0:
            if adx_v >= 25 and ef > es and bs >= 2:
                n = nc(eq)
                if n * M <= eq:
                    eq -= C * n; pos = n; ep = c; hh = hi; mode = "trend"
            elif adx_v < 20 and r5 < 30 and c < bbl * 1.03 and c > e200 * 0.95:
                n = nc(eq)
                if n * M <= eq:
                    eq -= C * n; pos = n; ep = c; hh = hi; mode = "meanrev"
        u = (c - ep) * pos * T if pos > 0 and ep else 0
        eqp.append((t, eq + u))
    if pos > 0 and ep:
        eq += (float(close.iloc[-1]) - ep) * pos * T - C * 2 * pos; tr.append(0)
    return eqp, tr


def metrics(eqp, tr, eq0=350000.0):
    ec = pd.Series([e for _, e in eqp], index=pd.DatetimeIndex([d for d, _ in eqp]))
    if ec.empty or not tr:
        return None
    y = (ec.index[-1] - ec.index[0]).days / 365.25
    f = float(ec.iloc[-1])
    cagr = ((f / eq0) ** (1 / y) - 1) * 100
    mdd = float(((ec - ec.cummax()) / ec.cummax()).min() * 100)
    dr = ec.pct_change().dropna()
    sh = float(dr.mean() / dr.std() * np.sqrt(252)) if dr.std() > 0 else 0
    cal = cagr / abs(mdd) if mdd != 0 else 0
    w = [t_ for t_ in tr if t_ > 0]
    gl = abs(sum(t_ for t_ in tr if t_ <= 0))
    pf = sum(t_ for t_ in tr if t_ > 0) / gl if gl > 0 else 0
    wr = len(w) / len(tr) * 100
    return cagr, mdd, sh, cal, pf, wr, len(tr), f


def period_cagr(eqp, start, end):
    ep = [(d, e) for d, e in eqp if start <= str(d.date()) < end]
    if len(ep) < 2:
        return "n/a"
    s = ep[0][1]; f = ep[-1][1]
    y = (ep[-1][0] - ep[0][0]).days / 365.25
    if y <= 0 or s <= 0:
        return "n/a"
    return f"{((f/s)**(1/y)-1)*100:.1f}%"


print(f"{'Strategy':<30} {'CAGR':>6} {'MDD':>7} {'Sh':>6} {'Cal':>6} {'PF':>6} {'WR':>5} {'Tr':>4} | {'10-19':>7} {'20-26':>7}")
print("-" * 100)

for lb, fn in [
    ("V2b+ADX (baseline)", run_v2b_adx),
    ("Mean Reversion (BB+RSI)", run_mean_rev),
    ("Regime Switch (trend+MR)", run_regime_switch),
]:
    eqp, tr = fn()
    r = metrics(eqp, tr)
    c1 = period_cagr(eqp, "2010", "2020")
    c2 = period_cagr(eqp, "2020", "2027")
    if r:
        print(f"{lb:<30} {r[0]:>5.1f}% {r[1]:>6.1f}% {r[2]:>6.3f} {r[3]:>6.3f} {r[4]:>6.3f} {r[5]:>4.0f}% {r[6]:>4} | {c1:>7} {c2:>7}")
