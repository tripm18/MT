"""Chất lượng dự đoán từng nến, 2022-2025."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from mbot.config import DATA
d = pd.read_parquet(DATA / ("cscored_final.parquet" if "--final" in sys.argv else "cscored.parquet")); pd.set_option("display.width", 200); r = []
for tf, g in d.groupby("tf"):
    u = g[g.up.notna()]; s = (u.pUp - .5).abs(); top = u[s >= s.quantile(.9)]; hit = lambda x: ((x.pUp > .5) == (x.up > .5)).mean() * 100
    row = dict(tf=tf, n=len(g), next_acc=hit(u), next_acc_top10=hit(top))
    for x in "LS":
        p, h = g["p" + x], g["h_long" if x == "L" else "h_short"]; R = g["R" + x]
        row |= {f"R{x}": R.mean(), f"cor{x}": p.corr(R), f"hcor{x}": h.corr(R), f"{x}_top10": R[p >= p.quantile(.9)].mean(), f"h{x}_top10": R[h >= h.quantile(.9)].mean(), f"{x}>.1": R[p > .1].mean(), f"n{x}": (p > .1).sum()}
    r.append(row)
print(pd.DataFrame(r).set_index("tf").round(3).T.to_string())
