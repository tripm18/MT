"""Kết quả 2026 có phải may mắn? Bỏ ngẫu nhiên 20% tín hiệu 200 lần, và bốc lại lãi theo tuần."""
import sys, json; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from mbot.config import CFG, DATA, ROOT
from mbot.portfolio import simulate, stats, market
fin = pd.read_parquet(DATA / "scored_final.parquet"); rng = np.random.default_rng(0); out = {}
for n, c in {"chính": fin[fin.tf.isin([240, 480]) & (fin.p > .15)], "nhiều lệnh": fin[fin.tf.isin([60, 120, 240, 480]) & (fin.p > .05)]}.items():
    r = np.array([stats(*simulate(c[rng.random(len(c)) > .2], "2026-01-01", "2026-12-31"))["ret"] for _ in range(200)])
    eq, _ = simulate(c, "2026-01-01", "2026-12-31"); w = eq.resample("7D").last(); w = np.log(w / np.r_[1000, w[:-1]]).to_numpy()
    b = np.exp(rng.choice(w, (20000, len(w))).sum(1)) - 1
    out[n] = dict(drop20=np.percentile(r, [5, 50, 95]).round(1).tolist(), drop20_loss_pct=float((r < 0).mean()*100), boot=(np.percentile(b, [5, 50, 95])*100).round(1).tolist(), boot_loss_pct=round(float((b < 0).mean()*100), 1))
M = market(); a, z = M["ix"].searchsorted(pd.Timestamp("2026-01-01")), len(M["ix"]) - 1
out["giữ 10 coin 2026"] = round(float((M["c"][z] / M["o"][a] - 1).mean() * 100), 1); out["từng coin"] = dict(zip(CFG["symbols"], ((M["c"][z] / M["o"][a] - 1) * 100).round(0).tolist()))
json.dump(out, open(ROOT / "results/robust.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False, indent=1))
