"""End-to-end pipeline: parse -> score -> returns -> regressions -> outputs.

    python src/run_pipeline.py                 # lexicon engine (no API key needed)
    python src/run_pipeline.py --engine claude # Claude engine (needs ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).parent))
from parse import load_all  # noqa: E402
from returns import call_hour_gmt, event_returns, load_prices  # noqa: E402
from score_lexicon import score_call  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def ols(df: pd.DataFrame, y: str, xs: list[str], cluster: str | None = "ticker") -> dict:
    d = df.dropna(subset=[y, *xs])
    X = sm.add_constant(d[xs])
    if cluster:
        groups = pd.factorize(d[cluster])[0]
        m = sm.OLS(d[y], X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    else:
        m = sm.OLS(d[y], X).fit(cov_type="HC3")
    hc3 = sm.OLS(d[y], X).fit(cov_type="HC3")
    return {
        "p_hc3": {k: round(float(v), 4) for k, v in hc3.pvalues.items()},
        "y": y, "x": xs, "n": int(m.nobs), "r2": round(float(m.rsquared), 4),
        "adj_r2": round(float(m.rsquared_adj), 4),
        "coef": {k: round(float(v), 6) for k, v in m.params.items()},
        "t": {k: round(float(v), 3) for k, v in m.tvalues.items()},
        "p": {k: round(float(v), 4) for k, v in m.pvalues.items()},
        "se_type": "clustered by ticker" if cluster else "HC3",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["lexicon", "claude"], default="lexicon")
    args = ap.parse_args()

    calls = load_all(ROOT / "data" / "transcripts")
    prices = load_prices(ROOT / "data" / "stock_prices")
    bench = prices["NASDAQ"]

    if args.engine == "claude":
        from score_claude import score_call_claude as scorer  # noqa: E402
    else:
        scorer = score_call

    rows, per_call = [], []
    prev = None
    for c in calls:
        prior = prev if prev is not None and prev.ticker == c.ticker else None
        s = scorer(c, prior)
        prev = c
        path = ROOT / "data" / "transcripts" / c.ticker / f"{c.date.strftime('%Y-%b-%d')}-{c.ticker}.txt"
        hour = call_hour_gmt(path)
        ev = event_returns(prices[c.ticker], bench, pd.Timestamp(c.date), hour)
        dg = s.get("_diagnostics", {})
        fmt = "brief" if not any(t.section == "presentation" for t in c.turns) else "full"
        row = {
            "ticker": c.ticker, "call_date": str(c.date.date()), "call_hour_gmt": hour, "format": fmt,
            "sentiment": s["overall_sentiment_score"], "defensiveness": s["q_and_a_defensiveness_score"],
            "hedge_count": s["hedge_word_count"], "hedge_per_1k": dg.get("hedge_per_1k_words"),
            "pos_per_100": dg.get("positive_per_100"), "neg_per_100": dg.get("negative_per_100"),
            "unc_per_100": dg.get("uncertain_per_100"),
            "tone_pos": s["tone_breakdown"]["positive"], "tone_cautious": s["tone_breakdown"]["cautious"],
            "guidance": s["guidance_direction"], "capex": s["capex_tone"],
            "specificity": s["forward_looking_specificity"], **ev,
        }
        rows.append(row)
        per_call.append({"ticker": c.ticker, "call_date": row["call_date"], "title": c.title,
                         "analysis": {k: v for k, v in s.items() if not k.startswith("_")},
                         "diagnostics": dg, "returns": ev})

    df = pd.DataFrame(rows)
    # within-company change vs prior call: removes the fact that some CEOs always sound sunnier
    df = df.sort_values(["ticker", "call_date"])
    for col in ["sentiment", "hedge_per_1k", "defensiveness"]:
        df[f"d_{col}"] = df.groupby("ticker")[col].diff()
        df[f"z_{col}"] = df.groupby("ticker")[col].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    df["neg_drawdown"] = df["drawdown_5d"] * 100
    for c in ["abn_1d", "abn_5d", "abn_20d", "ret_1d", "ret_5d"]:
        df[c] = df[c] * 100

    core = df[df["call_date"].str[:4] == "2019"]  # 10 tickers x 4 quarters = 40 calls

    specs = [
        ("abn_5d", ["hedge_per_1k"]), ("drawdown_5d_pct", ["hedge_per_1k"]),
        ("abn_5d", ["sentiment"]), ("abn_1d", ["sentiment"]),
        ("abn_5d", ["z_hedge_per_1k"]), ("drawdown_5d_pct", ["z_hedge_per_1k"]),
        ("abn_5d", ["d_sentiment"]), ("abn_5d", ["d_hedge_per_1k"]),
        ("abn_5d", ["z_sentiment", "z_hedge_per_1k", "z_defensiveness"]),
        ("drawdown_5d_pct", ["z_sentiment", "z_hedge_per_1k", "z_defensiveness"]),
    ]
    df["drawdown_5d_pct"] = df["drawdown_5d"] * 100
    core = df[df["call_date"].str[:4] == "2019"]
    results = {"full_sample": [ols(df, y, x) for y, x in specs],
               "core_2019_40_calls": [ols(core, y, x) for y, x in specs]}

    # quintile sort: do the most hedged calls do worse?
    df["hedge_q"] = df.groupby("ticker")["hedge_per_1k"].rank(pct=True)
    top = df[df["hedge_q"] >= 0.8]
    bot = df[df["hedge_q"] <= 0.2]
    results["quintiles_within_ticker"] = {
        "most_hedged_n": int(len(top)), "least_hedged_n": int(len(bot)),
        "most_hedged_mean_abn_5d": round(float(top["abn_5d"].mean()), 3),
        "least_hedged_mean_abn_5d": round(float(bot["abn_5d"].mean()), 3),
        "most_hedged_mean_drawdown_5d": round(float(top["drawdown_5d_pct"].mean()), 3),
        "least_hedged_mean_drawdown_5d": round(float(bot["drawdown_5d_pct"].mean()), 3),
    }
    results["sample"] = {"calls": int(len(df)), "tickers": sorted(df["ticker"].unique().tolist()),
                         "first": df["call_date"].min(), "last": df["call_date"].max(),
                         "engine": args.engine, "brief_format_calls": int((df["format"] == "brief").sum())}

    OUT.mkdir(exist_ok=True)
    df.drop(columns=["neg_drawdown", "hedge_q"]).to_csv(OUT / "call_scores.csv", index=False)
    (OUT / "call_analyses.json").write_text(json.dumps(per_call, indent=1, default=str))
    (OUT / "regressions.json").write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps(results["sample"], indent=1))
    for name in ["full_sample", "core_2019_40_calls"]:
        print(f"\n== {name}")
        for r in results[name]:
            ps = ", ".join(f"{k}: b={r['coef'][k]:+.3f} p={r['p'][k]:.3f} pHC3={r['p_hc3'][k]:.3f}" for k in r["x"])
            print(f"{r['y']:>16} ~ {' + '.join(r['x']):<45} n={r['n']:<3} R2={r['r2']:.3f}  {ps}")
    print("\n", json.dumps(results["quintiles_within_ticker"], indent=1))


if __name__ == "__main__":
    main()
