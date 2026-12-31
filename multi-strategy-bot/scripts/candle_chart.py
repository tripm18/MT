"""results/tung_nen.png"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mbot.config import DATA, ROOT
plt.rcParams.update({"font.size": 10, "text.color": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.edgecolor": "#dddddd"})
B, O = "#257de0", "#f47230"; fig, (a, b) = plt.subplots(2, 1, figsize=(10, 9), gridspec_kw=dict(hspace=.38))
for f, c, n in (("candle_equity", B, "AI từng nến"), ("equity_0", O, "Bản trước")):
    x = [pd.read_csv(ROOT / f"results/{f}_{p}.csv", index_col=0, parse_dates=True)["eq"] for p in ("2022-2025", "2026")]
    y = pd.concat([x[0], x[1] * x[0].iloc[-1] / 1000]) / 10 - 100; a.plot(y, color=c, lw=2, label=n); a.annotate(f"{n} {y.iloc[-1]:+.0f}%", (y.index[-1], y.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center")
a.axvspan(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-31"), color="#efefef", zorder=0); a.text(pd.Timestamp("2026-01-10"), a.get_ylim()[0] + 4, "2026", color="#666666")
a.set_title("Lãi/lỗ cộng dồn sau phí (%), vào lệnh khung 4h và 8h", loc="left", weight="bold"); a.legend(frameon=False, loc="upper left"); a.set_xlim(pd.Timestamp("2022-01-01"), pd.Timestamp("2027-08-15"))
d = pd.concat([pd.read_parquet(DATA / f"{f}.parquet") for f in ("cscored", "cscored_final")]); d["y"] = d.t.dt.year
top = lambda s: d[d["p" + s] >= d.groupby(["tf", "y"], observed=True)["p" + s].transform(lambda v: v.quantile(.9))]
r = pd.DataFrame({s: top(s).groupby("tf")["R" + s].mean() for s in "LS"}); allr = d.groupby("tf")[["RL", "RS"]].mean(); x = np.arange(len(r))
for s, c, n, o in (("L", B, "Long", -.2), ("S", O, "Short", .2)):
    b.bar(x + o, r[s], .37, color=c, label=n)
    for i, v in enumerate(r[s]): b.annotate(f"{v:+.2f}", (i + o, v), xytext=(0, 3 if v >= 0 else -3), textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
b.axhline(0, color="#999999", lw=1); b.set_xticks(x, ["15p", "30p", "1h", "2h", "4h", "8h", "1 ngày"]); b.margins(y=.15); b.legend(frameon=False, loc="upper left")
b.set_title("Lãi trung bình sau phí của 10% nến AI tin nhất (R = số tiền rủi ro), 2022-2026", loc="left", weight="bold")
for z in (a, b): z.spines[["top", "right", "left"]].set_visible(False); z.grid(axis="y", color="#eeeeee"); z.set_axisbelow(True); z.tick_params(length=0)
fig.savefig(ROOT / "results/tung_nen.png", dpi=170, bbox_inches="tight"); print(pd.concat([r, allr], axis=1).round(3))
for s in "LS": print(s, top(s).pivot_table(index="tf", columns="y", values="R" + s).round(2))
u = d[d.up.notna()]; print("đúng màu nến kế tiếp", ((u.pUp > .5) == (u.up > .5)).groupby(u.tf).mean().round(3).to_dict())
