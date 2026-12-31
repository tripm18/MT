import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from mbot.config import DATA
from mbot.portfolio import simulate, stats
from mbot.candle import picks
d = pd.read_parquet(DATA / "cscored.parquet"); assert d.t.max() < pd.Timestamp("2026-01-01"); rows = []
for tn, tfs in {"60-480": (60,120,240,480), "120-480": (120,240,480), "240-480": (240,480), "240": (240,), "240-1440": (240,480,1440)}.items():
    for sn, sides in {"L+S": (1,-1), "S": (-1,), "L": (1,)}.items():
        for th in (.05, .1, .15, .2):
            eq, T = simulate(picks(d, tfs, sides, th), "2022-01-01", "2026-01-01"); y = eq.resample("YE").last(); y = (y / np.r_[1000, y[:-1]] - 1) * 100
            rows.append({"cfg": f"{tn} {sn} p>{th}", **stats(eq, T), **{str(k.year)[2:]: v for k, v in y.items()}, "L%": (T.side > 0).mean() * 100})
    eq, T = simulate(picks(d.assign(pL=d.h_long, pS=d.h_short), tfs, (1,-1), .1), "2022-01-01", "2026-01-01"); rows.append({"cfg": f"{tn} chỉ lịch sử p>.1", **stats(eq, T)})
pd.set_option("display.width", 220); print(pd.DataFrame(rows).round(2).to_string()); print(len(rows), "cấu hình")
