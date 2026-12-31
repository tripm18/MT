"""results/khung_nho.png"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mbot.config import ROOT
plt.rcParams.update({"font.size": 10, "text.color": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.edgecolor": "#dddddd"})
fig, a = plt.subplots(figsize=(10, 5.2)); e = lambda f: pd.read_csv(ROOT / f"results/{f}.csv", index_col=0, parse_dates=True)["eq"]
for c, n, p in (("#257de0", "Vào 30p, giữ dài", ("fast_eq_30_240_2022", "fast_eq_30_240_2025")), ("#f47230", "Vào 15p, giữ dài", ("fast_eq_15_240_2022", "fast_eq_15_240_2025")), ("#00b894", "Vào 30p, giữ vừa", ("fast_eq_30_60_2022", "fast_eq_30_60_2025"))):
    x, z = map(e, p); y = pd.concat([x, z * x.iloc[-1] / 1000]) / 10 - 100; a.plot(y, color=c, lw=1.8, label=n); a.annotate(f"{y.iloc[-1]:+.0f}%", (y.index[-1], y.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center"); print(n, y.iloc[-1])
a.axvspan(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-12-31"), color="#efefef", zorder=0); a.text(pd.Timestamp("2025-01-12"), a.get_ylim()[0] + 4, "2025-2026: kiểm tra", color="#666666")
a.set_title("Lãi/lỗ cộng dồn sau phí (%), chỉ đánh cùng hướng xu hướng 4h", loc="left", weight="bold"); a.legend(frameon=False, loc="upper left"); a.set_xlim(pd.Timestamp("2022-01-01"), pd.Timestamp("2027-04-15"))
a.spines[["top", "right", "left"]].set_visible(False); a.grid(axis="y", color="#eeeeee"); a.set_axisbelow(True); a.tick_params(length=0); fig.savefig(ROOT / "results/khung_nho.png", dpi=170, bbox_inches="tight")
