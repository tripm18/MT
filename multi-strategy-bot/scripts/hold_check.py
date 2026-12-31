"""Vào 30p cùng hướng 4h, chỉ dùng giá/khối lượng: so các mức giữ lệnh, từng năm."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from mbot.config import CFG, DATA, ROOT
from mbot.fast import pick, run
from mbot.portfolio import stats
pd.set_option("display.width", 220); out = []; hi = {**CFG["cost"], "slippage": .0007}
for a, b in ((2022, 2024), (2025, 2026)):
    d = pd.concat([pd.read_parquet(DATA / f"fs_30_price_{y}.parquet") for y in range(a, b + 1)], ignore_index=True); s, e = f"{a}-01-01", min(f"{b + 1}-01-01", "2026-12-31")
    for x in (60, 120, 240):
        for th in (.10, .15):
            o = pick(d, 30, "M", x, th, trend="d50_240"); eq, T = run(o, s, e); y = eq.resample("YE").last(); y = (y / np.r_[1000, y[:-1]] - 1) * 100
            h = (T.exit - T.ti).dt.total_seconds() / 3600
            out.append({"kỳ": f"{a}-{b}", "giữ": x, "th": th, **stats(eq, T), "slip7": stats(*run(o, s, e, hi))["ret"], "giờ": h.median(), "lãiL": T.pnl[T.side > 0].sum() / 10, "lãiS": T.pnl[T.side < 0].sum() / 10, "năm": y.round(1).tolist()})
r = pd.DataFrame(out); print(r.round(2).to_string()); r.to_json(ROOT / "results/hold.json", orient="records")
