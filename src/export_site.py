"""Write the compact data files the website reads (docs/data.json, docs/lexicon.json)."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import score_lexicon as s  # noqa: E402

df = pd.read_csv(ROOT / "outputs/call_scores.csv").sort_values(["ticker", "call_date"])
an = json.loads((ROOT / "outputs/call_analyses.json").read_text())
reg = json.loads((ROOT / "outputs/regressions.json").read_text())
calls = []
for a, (_, r) in zip(an, df.iterrows()):
    assert a["ticker"] == r.ticker and a["call_date"] == r.call_date
    calls.append({"t": r.ticker, "d": r.call_date, "title": a["title"], "fmt": r.format, "a": a["analysis"],
                  "h1k": r.hedge_per_1k, "abn1": round(r.abn_1d, 3), "abn5": round(r.abn_5d, 3),
                  "dd5": round(r.drawdown_5d_pct, 3), "hw": a["diagnostics"]["hedge_by_word"]})
(ROOT / "docs/data.json").write_text(json.dumps({"calls": calls, "reg": reg}, separators=(",", ":")))
(ROOT / "docs/lexicon.json").write_text(json.dumps({"pos": sorted(s.POSITIVE), "neg": sorted(s.NEGATIVE), "unc": sorted(s.UNCERTAIN)}))
print("wrote", len(calls), "calls")
