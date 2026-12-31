"""So cách vào/thoát lệnh CHỈ trên 2022-2024."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from mbot.config import DATA
from mbot.fast import pick, run
EXITS = (0, 60, 240)
from mbot.portfolio import stats
st = sys.argv[1] if len(sys.argv) > 1 else "all"; pd.set_option("display.width", 220); rows = []; q = []
for tf in (15, 30):
    d = pd.concat([pd.read_parquet(DATA / f"fs_{tf}_{st}_{y}.parquet") for y in (2022, 2023, 2024)], ignore_index=True)
    for x in EXITS:
        for m in "TM":
            r = dict(tf=tf, giữ=x or tf, vào=m)
            for s in "LS":
                p, R = d[f"p{s}{m}{x}"], d[f"R{s}{m}{x}"]; r |= {f"{s} tất cả": R.mean(), f"{s} cor": p.corr(R), f"{s} top10%": R[p >= p.quantile(.9)].mean(), f"{s} top2%": R[p >= p.quantile(.98)].mean()}
            q.append(r)
            for tr in (None, "d50_240", "d50_1440"):
                for th in (.05, .1, .15):
                    o = pick(d, tf, m, x, th, trend=tr)
                    if len(o) < 30: continue
                    eq, T = run(o, "2022-01-01", "2025-01-01"); y = eq.resample("YE").last(); y = (y / np.r_[1000, y[:-1]] - 1) * 100
                    rows.append({"tf": tf, "giữ": x or tf, "vào": m, "trend": tr or "-", "th": th, **stats(eq, T), **{str(k.year)[2:]: v for k, v in y.items()}, "lãiL": T.pnl[T.side > 0].sum() / 10, "lãiS": T.pnl[T.side < 0].sum() / 10})
print(pd.DataFrame(q).round(3).to_string()); r = pd.DataFrame(rows); print(r.round(2).to_string()); print(len(r), "cấu hình")
