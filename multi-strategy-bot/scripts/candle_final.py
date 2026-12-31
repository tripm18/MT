"""Chấm bản dự đoán từng nến theo cấu hình đã chốt, cả 2022-2025 và 2026 -> results/candle_*"""
import sys, json; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from mbot.config import CFG, DATA, ROOT
from mbot.portfolio import simulate, stats
from mbot.candle import picks
g = CFG["candle"]; out = {}; hi = {**CFG["cost"], "slippage": .0007}; rng = np.random.default_rng(0)
for name, tfs in {"chính": g["timeframes"], "nhiều lệnh": [120, 240, 480]}.items():
    for per, f, a, b in (("2022-2025", "cscored", "2022-01-01", "2026-01-01"), ("2026", "cscored_final", "2026-01-01", "2026-12-31")):
        c = picks(pd.read_parquet(DATA / f"{f}.parquet"), tfs, g["sides"], g["min_expected_r"]); eq, T = simulate(c, a, b)
        r = {k: round(float(v), 2) for k, v in stats(eq, T).items()}; r["ret_slip"] = round(float(stats(*simulate(c, a, b, cost=hi))["ret"]), 2)
        r["by"] = {f"{t}_{'L' if s > 0 else 'S'}": [len(x), round(x.pnl.sum() / 10, 1)] for (t, s), x in T.groupby(["tf", "side"])}
        w = eq.resample("7D").last(); w = np.log(w / np.r_[1000, w[:-1]]).to_numpy(); z = np.exp(rng.choice(w, (20000, len(w))).sum(1)) - 1
        r["boot"] = (np.percentile(z, [5, 50, 95]) * 100).round(1).tolist(); r["boot_loss"] = round(float((z < 0).mean() * 100), 1); out[f"{name} {per}"] = r; print(name, per, r)
        if name == "chính": eq.resample("1D").last().to_frame("eq").to_csv(ROOT / f"results/candle_equity_{per}.csv"); T.to_csv(ROOT / f"results/candle_trades_{per}.csv", index=False)
json.dump(out, open(ROOT / "results/candle_summary.json", "w"), ensure_ascii=False, indent=1)
