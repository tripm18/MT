"""python scripts/fast_check.py BỘ NĂM... : chấm 4 cấu hình đã chốt (lệnh chờ, cùng hướng khung 4h)."""
import sys, json; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from mbot.config import CFG, DATA, ROOT
from mbot.fast import pick, run
from mbot.portfolio import stats
FROZEN = [(15, 60, .15), (30, 60, .15), (15, 240, .10), (30, 240, .10)]
if __name__ == "__main__":
    st, ys = sys.argv[1], sys.argv[2:]; hi = {**CFG["cost"], "slippage": .0007}; rng = np.random.default_rng(0); out = []; pd.set_option("display.width", 220)
    for tf, x, th in FROZEN:
        d = pd.concat([pd.read_parquet(DATA / f"fs_{tf}_{st}_{y}.parquet") for y in ys], ignore_index=True); a, b = f"{ys[0]}-01-01", min(f"{int(ys[-1]) + 1}-01-01", "2026-12-31")
        o = pick(d, tf, "M", x, th, trend="d50_240"); eq, T = run(o, a, b); y = eq.resample("YE").last(); y = (y / np.r_[1000, y[:-1]] - 1) * 100
        w = eq.resample("7D").last(); w = np.log(w / np.r_[1000, w[:-1]]).to_numpy(); z = np.exp(rng.choice(w, (20000, len(w))).sum(1)) - 1
        r = {"tf": tf, "giữ": x, "th": th, **stats(eq, T), "slip7": stats(*run(o, a, b, hi))["ret"], "lãiL": T.pnl[T.side > 0].sum() / 10, "lãiS": T.pnl[T.side < 0].sum() / 10, "R/tín hiệu": o.R.mean(), "p5": np.percentile(z, 5) * 100, "%lỗ": (z < 0).mean() * 100, **{str(k.year)[2:]: v for k, v in y.items()}}
        if "T" + str(x) and f"pLT{x}" in d:
            r["thị trường"] = stats(*run(pick(d, tf, "T", x, th, trend="d50_240"), a, b))["ret"]
        # lệnh chờ khó khớp hơn: đòi giá đi qua thêm 0.05%
        out.append(r); eq.resample("1D").last().to_frame("eq").to_csv(ROOT / f"results/fast_eq_{tf}_{x}_{ys[0]}.csv"); T.to_csv(ROOT / f"results/fast_trades_{tf}_{x}_{ys[0]}.csv", index=False)
    r = pd.DataFrame(out); print(st, ys); print(r.round(2).to_string()); r.to_json(ROOT / f"results/fast_{st}_{ys[0]}.json", orient="records")
