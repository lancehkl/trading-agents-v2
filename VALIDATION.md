# Out-of-Sample Validation Results (run 2026-06-10)

The project stalled on 2026-04-09, the evening these scripts were written.
They were finally run on 2026-06-10 (workspace audit). Scripts:
`scripts/walk_forward.py`, `scripts/regime_test.py` on
`data/MXF_Daily_2010_to_now.parquet`.

## Walk-forward (train 2020-2023, test 2024-2026)

| Config | IS Calmar | OOS Calmar | OOS CAGR | OOS MDD | OOS Sharpe | OOS PF | OOS trades |
|---|---|---|---|---|---|---|---|
| V2b Original (CD=3) | 2.817 | **2.197** | 45.9% | -20.9% | 1.393 | 2.267 | 40 |
| V2b CD=2 | 3.463 | 2.084 | 41.2% | -19.8% | 1.375 | 2.268 | 40 |
| V2b CD=2 + ADX>20 | 3.488 | 1.915 | 36.8% | -19.2% | 1.378 | 2.397 | 36 |
| V2b CD=2 + ADX>25 | 3.588 | 1.901 | 35.6% | -18.7% | 1.439 | 2.954 | 28 |
| V2b CD=3 + ADX>25 | 3.071 | 1.978 | 38.7% | -19.6% | 1.448 | 2.954 | 28 |

**Reading**: within the 2020-2026 era, the original V2b generalizes
(Calmar 2.82 → 2.20 is normal degradation, not collapse). The ADX-filtered
variants look better in-sample and degrade harder out-of-sample — they are
overfit; do not adopt them.

## Regime test (2010-2026, 3,983 bars)

| Strategy | CAGR | MDD | Sharpe | Calmar | CAGR 2010-19 | CAGR 2020-26 |
|---|---|---|---|---|---|---|
| V2b+ADX (baseline) | 19.4% | **-52.9%** | 0.705 | 0.367 | **2.1%** | 49.5% |
| Mean Reversion (BB+RSI) | 9.3% | -47.3% | 0.514 | 0.197 | 1.9% | 21.1% |
| Regime Switch (trend+MR) | 16.8% | -51.2% | 0.665 | 0.329 | 3.7% | 38.8% |

**Reading — this is the decisive table**: the edge is regime-dependent.
The strategy produced ~2% CAGR for the ENTIRE 2010-2019 decade and a
-52.9% full-period max drawdown (account-destroying at 350K NTD with
margin caps). All performance comes from the post-2020 high-volatility
regime. Going live is a bet that the 2020s regime persists.

## Verdict (2026-06-10)

- **Do NOT fund the 350K account.** Era-OOS passes, but the 16-year
  regime test shows the strategy spent a decade flat with a drawdown the
  account cannot survive.
- Project stays **GATED/paused**. If ever revived for live use, the 4
  known live-path bugs must be fixed first (NightGuard dead code,
  fictional fill prices, pyramiding backtest/live divergence, unbound
  closed_n) AND a regime detector / kill criterion must be added so the
  system stands down when the regime reverts to 2010-2019 conditions.
- The same_day_close execution assumption (signal price == fill price)
  remains unmodeled; real 15:05 night-open fills would degrade all
  numbers above by an unmeasured amount.
