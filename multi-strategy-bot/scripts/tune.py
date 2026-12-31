"""So bộ lọc CHỈ trên 2022-2025."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from mbot.config import DATA
from mbot.portfolio import simulate, stats
d = pd.read_parquet(DATA / "scored.parquet"); assert d.t.max() < pd.Timestamp("2026-01-01")
rows = []
def go(name, c):
    eq, T = simulate(c, "2022-01-01", "2026-01-01"); y = eq.resample("YE").last(); y = (y / np.r_[1000, y[:-1]] - 1) * 100
    rows.append({"cfg": name, **stats(eq, T), **{str(k.year)[2:]: v for k, v in y.items()}, "L": (T.side > 0).mean() * 100})
rng = np.random.default_rng(1)
for tn, tfs in {"60-480": (60,120,240,480), "120-480": (120,240,480), "240-480": (240,480), "240": (240,)}.items():
    b = d[d.tf.isin(tfs)]
    go(f"{tn} không AI", b.assign(p=rng.random(len(b))))
    for sn, sides in {"L+S": (1,-1), "S": (-1,), "L": (1,)}.items():
        for th in (.05, .1, .15, .2): go(f"{tn} {sn} p>{th}", b[b.side.isin(sides) & (b.p > th)])
pd.set_option("display.width", 220); print(pd.DataFrame(rows).round(2).to_string()); print(len(rows), "cấu hình")
