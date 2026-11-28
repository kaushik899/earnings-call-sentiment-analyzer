"""Post-earnings returns, measured against the NASDAQ Composite.

Timing rule (calls are stamped in GMT in each transcript header):
  * call starts at or after 20:00 GMT  -> after the US close: base = close on the
    call date, reaction day = next trading day
  * call starts before 14:00 GMT       -> before the US open: base = previous
    close, reaction day = call date
  * otherwise (during US hours)        -> base = previous close, reaction day =
    call date
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

TIME_RE = re.compile(r"/\s*(\d{1,2}):(\d{2})\s*(AM|PM)\s*GMT", re.I)


def call_hour_gmt(path: Path) -> float | None:
    head = path.read_text(encoding="utf-8", errors="ignore")[:800]
    m = TIME_RE.search(head)
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2)), m.group(3).upper()
    h = h % 12 + (12 if ap == "PM" else 0)
    return h + mi / 60


def load_prices(root: Path) -> dict[str, pd.Series]:
    out = {}
    for p in root.glob("*.csv"):
        df = pd.read_csv(p, parse_dates=["Date"]).set_index("Date").sort_index()
        out[p.stem] = df["Adj Close"].astype(float)
    return out


def event_returns(px: pd.Series, bench: pd.Series, call_date: pd.Timestamp, hour: float | None) -> dict:
    idx = px.index
    after_close = hour is not None and hour >= 20
    if after_close:
        base_i = idx.searchsorted(call_date, side="right") - 1      # close on/before call date
    else:
        base_i = idx.searchsorted(call_date, side="left") - 1       # previous close
    if base_i < 0 or base_i + 21 >= len(idx):
        return {}
    base_d = idx[base_i]
    win = lambda k: (px.iloc[base_i + k] / px.iloc[base_i] - 1) - (bench.loc[idx[base_i + k]] / bench.loc[base_d] - 1)
    raw = lambda k: px.iloc[base_i + k] / px.iloc[base_i] - 1
    path5 = [win(k) for k in range(1, 6)]
    return {
        "base_date": str(base_d.date()),
        "reaction_date": str(idx[base_i + 1].date()),
        "ret_1d": raw(1), "abn_1d": win(1),
        "ret_5d": raw(5), "abn_5d": win(5),
        "abn_20d": win(20),
        "drawdown_5d": min(0.0, min(path5)),   # worst cumulative abnormal return inside the 5-day window
    }
