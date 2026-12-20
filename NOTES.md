# Component VaR Decomposition: detailed notes

## What it is
A Python risk tool that takes a fixed-weight, $1,000,000 six-ETF portfolio (SPY 30%, QQQ 20%, TLT 20%, GLD 10%, IEF 10%, IWM 10%) and decomposes its 99% 1-day parametric (variance-covariance) VaR into Marginal, Component and Incremental VaR per asset. It checks numerically that component VaRs sum to total VaR, compares against historical-simulation VaR and 97.5% Expected Shortfall, and repeats the decomposition on a stress window (2020-02-19 to 2020-04-30) to show how risk contributions shift in a crisis.

## Results
- Full-sample parametric 99% 1-day VaR: **$20,646** (2.06% of portfolio; daily vol 0.887%).
- Historical-simulation 99% VaR: **$24,375**; 97.5% ES: **$26,304**. Historical VaR is about 18% above parametric, consistent with fat tails.
- Component VaR check: sum of components = $20,645.8179 = total VaR (difference 3.6e-12).
- Weight vs share of VaR: SPY 30% weight -> 40.8% of VaR; QQQ 20% -> 32.9%; IWM 10% -> 15.8%; TLT 20% -> 5.4%; GLD 10% -> 3.7%; IEF 10% -> 1.4%. Equities are 60% of capital but 89.5% of VaR.
- Incremental VaR (remove one asset, renormalise the rest): removing TLT would raise VaR by $4,522, removing IEF by $2,014, removing GLD by $1,580 (diversifiers). Removing QQQ would cut VaR by $2,916, SPY by $2,488.
- Stress window (51 days): parametric VaR rises to **$53,714** (2.6x full sample); daily vol 2.309%. Historical-sim VaR $58,196.
- Contribution shift in stress: SPY 40.8% -> 51.5%; TLT 5.4% -> **-6.0%** and IEF 1.4% -> -1.3% (negative component VaR: they hedged). SPY-TLT correlation moved from -0.12 to -0.50, SPY-IEF from -0.08 to -0.55, while SPY-IWM rose from 0.87 to 0.95.
- Caveat: in the 51-day stress window the 97.5% ES tail contains only one observation, so ES equals the 99% historical VaR ($58,196); it is not a meaningful tail average there.

## Tech
Python, pandas, NumPy, SciPy (normal quantile), matplotlib, yfinance. Variance-covariance VaR, Euler capital allocation, marginal/component/incremental VaR, historical simulation, Expected Shortfall, stress-period covariance analysis, reproducible research practice (fixed date window, cached price CSV, assertion check).

## Limitations

