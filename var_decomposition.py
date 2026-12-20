"""Component / Marginal / Incremental VaR decomposition for a 6-ETF portfolio.
Run: python3 var_decomposition.py
Fixed sample window (2019-12-31 to 2025-12-31) so results are reproducible.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
TICKERS = ["SPY", "QQQ", "TLT", "GLD", "IEF", "IWM"]
W = np.array([0.30, 0.20, 0.20, 0.10, 0.10, 0.10])   # fixed weights
V = 1_000_000            # portfolio value ($)
CL = 0.99                # VaR confidence
ES_CL = 0.975            # ES confidence
START, END = "2019-12-31", "2025-12-31"
STRESS = ("2020-02-19", "2020-04-30")  # COVID crash and rebound
CSV = os.path.join(HERE, "prices.csv")

def load_prices():
    if os.path.exists(CSV):
        return pd.read_csv(CSV, index_col=0, parse_dates=True)
    import yfinance as yf
    for attempt in range(2):  # retry once
        df = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)["Close"]
        if not df.empty and df[TICKERS].notna().any().all():
            df = df[TICKERS].dropna()
            df.to_csv(CSV)
            return df
    sys.exit("yfinance download failed twice; not fabricating data.")

def param_var(w, mu, cov, cl=CL):
    """Parametric VaR (zero-mean, as is standard for 1-day). Returns total VaR fraction."""
    z = norm.ppf(cl)
    return z * np.sqrt(w @ cov @ w)

def decompose(rets, label):
    cov = rets.cov().values
    z = norm.ppf(CL)
    sigma = np.sqrt(W @ cov @ W)
    var_tot = z * sigma * V
    marginal = z * (cov @ W) / sigma          # dVaR/dw_i, per $1 of portfolio (fraction)
    component = W * marginal * V              # Euler allocation, in $
    incremental = np.zeros(len(W))            # VaR(full) - VaR(without asset i), remaining weights renormalised
    for i in range(len(W)):
        keep = np.arange(len(W)) != i
        w2 = W[keep] / W[keep].sum()
        incremental[i] = var_tot - z * np.sqrt(w2 @ cov[np.ix_(keep, keep)] @ w2) * V
    df = pd.DataFrame({"Weight %": W * 100,
                       "Marginal VaR (per $1)": marginal,
                       "Component VaR $": component,
                       "VaR contrib %": component / var_tot * 100,
                       "Incremental VaR $": incremental}, index=TICKERS)
    print(f"\n=== {label}  (n={len(rets)} days) ===")
    print(f"Parametric 99% 1-day VaR: ${var_tot:,.0f}   (daily vol {sigma*100:.3f}%)")
    print(df.round(4).to_string())
    print(f"CHECK: sum(component VaR) = {component.sum():,.4f} vs total VaR = {var_tot:,.4f}  "
          f"-> diff {abs(component.sum()-var_tot):.2e}")
    assert np.isclose(component.sum(), var_tot)
    return var_tot, df

def hist_metrics(rets):
    pr = rets.values @ W
    var = -np.quantile(pr, 1 - CL) * V
    tail = pr[pr <= np.quantile(pr, 1 - ES_CL)]
    return var, -tail.mean() * V

if __name__ == "__main__":
    px = load_prices()[TICKERS]
    rets = px.pct_change().dropna()
    print(f"Prices {px.index[0].date()} to {px.index[-1].date()}, {len(rets)} return days")
    print("Weights:", dict(zip(TICKERS, W)))
    full_var, full = decompose(rets, "FULL SAMPLE")
    hvar, es = hist_metrics(rets)
    print(f"Historical-sim 99% VaR: ${hvar:,.0f} | 97.5% ES: ${es:,.0f}")
    s_rets = rets.loc[STRESS[0]:STRESS[1]]
    s_var, stress = decompose(s_rets, f"STRESS {STRESS[0]} to {STRESS[1]}")
    shvar, ses = hist_metrics(s_rets)
    print(f"Stress hist-sim 99% VaR: ${shvar:,.0f} | 97.5% ES: ${ses:,.0f}")
    print("\nCorrelations full:\n", rets.corr().round(2).to_string())
    print("\nCorrelations stress:\n", s_rets.corr().round(2).to_string())
    print("\nShift in VaR contrib % (stress - full):\n",
          (stress["VaR contrib %"] - full["VaR contrib %"]).round(2).to_string())
    # Chart: weight vs VaR contribution, full and stress
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    x = np.arange(len(TICKERS))
    for ax, d, t in zip(axes, [full, stress], ["Full sample (2020-2025)", "Stress (Feb 19 - Apr 30, 2020)"]):
        ax.bar(x - 0.2, d["Weight %"], 0.4, label="Weight %", color="#9aa5b1")
        ax.bar(x + 0.2, d["VaR contrib %"], 0.4, label="Share of VaR %", color="#1f5fbf")
        ax.set_xticks(x); ax.set_xticklabels(TICKERS); ax.set_title(t)
        ax.axhline(0, color="k", lw=0.6)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_ylabel("%"); axes[0].legend(frameon=False)
    fig.suptitle("Capital weight vs. contribution to 99% parametric VaR")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "weight_vs_var_contribution.png"), dpi=150)
    print("\nSaved chart.")
