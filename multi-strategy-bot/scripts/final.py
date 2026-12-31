"""Chấm năm 2026. Ba cấu hình ghi sẵn trước khi mở dữ liệu; cấu hình chính lấy từ config.yaml."""
import sys, json; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from mbot.config import CFG, DATA, ROOT
from mbot.portfolio import simulate, stats
g = CFG["signal"]; dev = pd.read_parquet(DATA / "scored.parquet"); fin = pd.read_parquet(DATA / "scored_final.parquet")
def pick(d, name):
    if name == "chính": return d[d.tf.isin(g["timeframes"]) & d.side.isin(g["sides"]) & (d.p > g["min_expected_r"])]
    if name == "nhiều lệnh": return d[d.tf.isin([60, 120, 240, 480]) & (d.p > .05)]
    b = d[d.tf.isin(g["timeframes"])]; return b.assign(p=np.random.default_rng(1).random(len(b)))
free = dict(taker=0., maker=0., slippage=0.); hi = {**CFG["cost"], "slippage": .0007}; out = {}
for name in ("chính", "nhiều lệnh", "không AI"):
    for per, d, a, b in (("2022-2025", dev, "2022-01-01", "2026-01-01"), ("2026", fin, "2026-01-01", "2026-12-31")):
        c = pick(d, name); eq, T = simulate(c, a, b); r = stats(eq, T)
        r["ret_free"] = stats(*simulate(c, a, b, cost=free))["ret"]; r["ret_slip"] = stats(*simulate(c, a, b, cost=hi))["ret"]
        for s, n in ((1, "long"), (-1, "short")): r[n] = [int((T.side == s).sum()), float(T.pnl[T.side == s].sum()/10)]
        for t in sorted(T.tf.unique()): r[f"tf{t}"] = [int((T.tf == t).sum()), float(T.pnl[T.tf == t].sum()/10)]
        r["month"] = {str(k)[:7]: round(float(v), 2) for k, v in (eq.resample("ME").last().pipe(lambda x: x / np.r_[1000, x[:-1]] - 1) * 100).items()}
        out[f"{name} {per}"] = r; eq.resample("1D").last().to_frame("eq").to_csv(ROOT / f"results/equity_{['chính','nhiều lệnh','không AI'].index(name)}_{per}.csv"); T.to_csv(ROOT / f"results/trades_{['chính','nhiều lệnh','không AI'].index(name)}_{per}.csv", index=False)
json.dump(out, open(ROOT / "results/summary.json", "w"), ensure_ascii=False, indent=1, default=float)
for k, v in out.items(): print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items() if a != "month" or "2026" in k})
f = lambda d: d.pivot_table(index="tf", columns="side", values="R", aggfunc=["mean", "size"], observed=True).round(3)
print("2026 mọi tín hiệu\n", f(fin)); print("2026 p>0.15\n", f(fin[fin.p > .15])); print("2026 p>0.05\n", f(fin[fin.p > .05]))
