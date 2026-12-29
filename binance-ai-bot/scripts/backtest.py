"""Backtest trên dự đoán cuốn chiếu. --final chấm giai đoạn kiểm tra cuối 06-11/2026 (không dùng để chọn tham số)."""
import argparse, copy, json, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from aibot.config import load_config
from aibot.backtest import load_funding, ms, simulate, stats

a = argparse.ArgumentParser(); a.add_argument("--final", action="store_true"); a = a.parse_args()
cfg = load_config()
cfg["risk"]["max_drawdown_stop"] = 9.0     # tắt cầu dao để thấy kết quả trọn giai đoạn
data, preds = pickle.load(open(Path(cfg["data_dir"]) / "wf.pkl", "rb"))
funding = load_funding(cfg)
free = copy.deepcopy(cfg); free["cost"].update(taker=0, maker=0, slippage=0)
free["signal"]["min_atr_cost"] = 0


def ta_only(f):
    """Đối chứng không AI: thuận xu hướng 60p, vào khi RSI 15p hồi về."""
    up = (f.regime == 1) & (f.rsi_14 < 40); dn = (f.regime == -1) & (f.rsi_14 > 60)
    return pd.Series(np.where(up, 1, np.where(dn, -1, 0)), f.index)


ta = {s: ta_only(f) for s, f in data.items()}
periods = [("Phát triển 06/2025-05/2026", "2025-06-01", "2026-06-01")]
if a.final:
    periods.append(("Kiểm tra cuối 06-11/2026", "2026-06-01", "2026-12-01"))
res = {}
fig, axs = plt.subplots(1, len(periods), figsize=(6 * len(periods), 4), squeeze=False)
for ax, (name, s, e) in zip(axs[0], periods):
    s, e = ms(s), ms(e)
    runs = {"AI, đủ chi phí": simulate(cfg, data, preds, funding, s, e),
            "AI, chi phí = 0": simulate(free, data, preds, {}, s, e),
            "Chỉ báo, không AI": simulate(cfg, data, preds, funding, s, e, ta)}
    res[name] = {k: stats(c, t, cfg) for k, (c, t) in runs.items()}
    acc = {}
    for tag in ("30", "60"):
        y, p, z = [], [], []
        for sym, f in data.items():
            g = f.loc[preds[sym].index]; k = (g.open_time >= s) & (g.open_time < e) & g[f"y_{tag}"].notna()
            y.append(g[f"y_{tag}"][k]); p.append(preds[sym][f"p{tag}"][k]); z.append(preds[sym][f"s{tag}"][k].abs())
        y, p, z = pd.concat(y).astype(int), pd.concat(p), pd.concat(z); ok = (p > .5) == y
        acc[tag + "p"] = {"AUC": round(roc_auc_score(y, p), 4), "dung_huong_%": round(100 * ok.mean(), 2),
                          "dung_huong_top_%": round(100 * ok[z >= .998].mean(), 2), "n_top": int((z >= .998).sum())}
    res[name]["độ chính xác"] = acc
    for (k, (c, t)), col in zip(runs.items(), ("#2563eb", "#9ca3af", "#d97706")):
        ax.plot(pd.to_datetime(c.index, unit="ms"), c.values, label=k, color=col, lw=1.4)
    ax.axhline(cfg["paper_equity"], color="#444", lw=.6); ax.set_title(name); ax.set_ylabel("Vốn (USDT)")
    ax.tick_params(axis="x", rotation=30); ax.legend(frameon=False, fontsize=8)
    t = runs["AI, đủ chi phí"][1]
    if len(t):
        print(name); print(t.groupby("exit").pnl.agg(["count", "mean", "sum"]).round(2)); print(t.groupby("tp_hit").pnl.agg(["count", "mean"]).round(2))
fig.tight_layout()
out = Path(cfg["data_dir"]).parent / "results"; out.mkdir(exist_ok=True)
fig.savefig(out / "backtest.png", dpi=130)
json.dump(res, open(out / "backtest.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
