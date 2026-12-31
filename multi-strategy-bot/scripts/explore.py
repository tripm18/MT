"""Xem kết quả CHỈ trên giai đoạn phát triển (trước 2026)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd, numpy as np
from mbot.config import DATA
d = pd.read_parquet(DATA / "trades.parquet"); d = d[(d.tx < "2026-01-01") & (d.t >= "2021-01-01")]
pd.set_option("display.width", 200); d["y"] = d.t.dt.year
R = d[d.strat == "random"]; S = d[d.strat != "random"]
g = lambda x: x.groupby(["tf", "side"], observed=True).agg(n=("R", "size"), R=("R", "mean"), Rg=("Rg", "mean"), bps=("ret", lambda v: v.mean()*1e4))
print(g(S).join(g(R), rsuffix="_rand").round(3))
print(S.pivot_table(index=["tf", "side"], columns="y", values="R", observed=True).round(3))
print(S.pivot_table(index=["tf", "side"], columns="candle", values="R", observed=True).round(3))
print(S[S.tf >= 60].pivot_table(index="strat", columns=["side", "tf"], values="R", observed=True).round(2))
