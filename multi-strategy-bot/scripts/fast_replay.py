"""Chạy mã bot 30p trên dữ liệu cũ, so với backtest: python scripts/fast_replay.py START END THƯ_MỤC_MÔ_HÌNH
THƯ_MỤC = "scored": dùng dự đoán đã lưu thay vì tính lại (nhanh, để kiểm tra phần khớp lệnh và quản lý vốn cả năm)."""
import sys, tempfile; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd
from mbot.config import CFG, DATA
from mbot.data import load15, funding15, resample
from mbot.fast import pick, run
from mbot.live_fast import FastBot, load_fast
from replay import Past
class Past30(Past):
    def __init__(self):
        self.k = {(s, 15): load15(s) for s in CFG["symbols"]}; self.f = {s: funding15(s, self.k[s, 15].index) for s in CFG["symbols"]}
        for s in CFG["symbols"]:
            for tf in (30, 60, 240, 1440): self.k[s, tf] = resample(self.k[s, 15], tf)
class Scored(FastBot):
    def predict(self, now):
        q = self.q.get(now); n = {f"{s}_{a}": f"p{s}M{g['hold_atr']}" for a, g in CFG["fast"]["accounts"].items() for s in "LS"}
        return None if q is None else q.rename(columns={v: k for k, v in n.items()})
if __name__ == "__main__":
    a, b, mf = sys.argv[1:4]; tmp = tempfile.mkdtemp(); CFG["risk"]["max_drawdown_stop"] = 9      # backtest không có cầu dao này
    if mf == "scored":
        bot = Scored(Past30(), None, tmp, lambda *_: None); q = pd.read_parquet(DATA / f"fs_30_price_{a[:4]}.parquet"); bot.q = dict(tuple(q[(q.t >= a) & (q.t <= b)].groupby("t"))); bot.orders_log = False
    else: bot = FastBot(Past30(), load_fast(mf), tmp, lambda *_: None)
    for t in pd.date_range(a, b, freq="15min"): bot.tick(t + pd.Timedelta("3s"))
    d = pd.read_parquet(DATA / f"fs_30_price_{a[:4]}.parquet"); f = Path(tmp) / "trades_fast.csv"; L = pd.read_csv(f, parse_dates=["vào", "ra"]) if f.exists() else pd.DataFrame(columns=["tài khoản", "vào", "coin", "lãi_USDT"])
    for n, g in CFG["fast"]["accounts"].items():
        o = pick(d, 30, "M", g["hold_atr"], g["min_expected_r"], trend="d50_240"); o = o[o.t >= a]; eq, T = run(o, a, b); x = T.merge(L[L["tài khoản"] == n].astype({"vào": T.ti.dtype}), left_on=["ti", "sym"], right_on=["vào", "coin"], how="outer", indicator=True); m = x[x._merge == "both"]
        print(a, n, "| backtest", len(T), "bot", int((L["tài khoản"] == n).sum()), "trùng", len(m), "| lệch lãi tối đa", round(float((m.pnl - m["lãi_USDT"]).abs().max()), 4), "| vốn", round(eq.iloc[-1], 2), round(bot.s["acc"][n]["eq"], 2))
        if len(m) != len(x): print(x[x._merge != "both"][["ti", "vào", "sym", "coin", "side", "hướng", "pnl", "lãi_USDT"]].head(12).to_string())
