import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd, numpy as np
from mbot.config import DATA
d = pd.read_parquet(DATA / "scored.parquet"); d["y"] = d.t.dt.year
print("corr dự đoán/thực tế:", d.groupby("tf")[["p", "R"]].corr().iloc[0::2, 1].round(3).droplevel(1).to_dict())
d["b"] = pd.cut(d.p, [-9, -.05, 0, .05, .1, .15, .2, 9])
for s, g in d.groupby("side"):
    print("side", s); print(g.pivot_table(index="b", columns="tf", values="R", observed=True).round(3)); print(g.pivot_table(index="b", columns="tf", values="R", aggfunc="size", observed=True))
h = d[d.p > .1]; print(h.pivot_table(index=["tf", "side"], columns="y", values="R", aggfunc=["mean", "size"], observed=True).round(2))
