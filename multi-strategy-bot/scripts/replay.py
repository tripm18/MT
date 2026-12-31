"""Chạy chính mã bot tiền giả trên dữ liệu cũ rồi so với backtest: python scripts/replay.py START END MODEL (tệp model.txt, hoặc thư mục mô hình từng nến)"""
import sys, tempfile; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lightgbm as lgb, numpy as np, pandas as pd
from mbot.config import CFG, DATA
from mbot.data import load15, funding15, resample
from mbot.candle import picks
from mbot.live import Bot, CandleBot, load_models
from mbot.portfolio import simulate
class Past:
    def __init__(self):
        self.k = {(s, 15): load15(s) for s in CFG["symbols"]}; self.f = {s: funding15(s, self.k[s, 15].index) for s in CFG["symbols"]}
        for s in CFG["symbols"]:
            for tf in CFG["signal"]["timeframes"]: self.k[s, tf] = resample(self.k[s, 15], tf)
    def bars(self, s, tf, n, before): k = self.k[s, tf]; e = k.index.searchsorted(before - pd.Timedelta(minutes=tf), "right"); return k.iloc[max(0, e - n):e]
    def open_price(self, s, t): return self.k[s, 15].o[t]
    def funding(self, t): return {s: self.f[s][self.k[s, 15].index.get_loc(t)] for s in CFG["symbols"]}
if __name__ == "__main__":
    a, b, mf = sys.argv[1:4]; logs = []; tmp = tempfile.mkdtemp(); cd = Path(mf).is_dir(); bot = CandleBot(Past(), load_models(mf), tmp, logs.append) if cd else Bot(Past(), lgb.Booster(model_file=mf), tmp, logs.append)
    for t in pd.date_range(a, b, freq="15min", inclusive="left"): bot.tick(t + pd.Timedelta("3s"))
    g = CFG["candle" if cd else "signal"]; d = pd.read_parquet(DATA / ("cscored_final.parquet" if cd else "scored_final.parquet"))
    if cd: d = picks(d, g["timeframes"], g["sides"], g["min_expected_r"])
    else: d = d[d.tf.isin(g["timeframes"]) & (d.p > g["min_expected_r"])]
    if cd: print(*logs[:3], sep="\n")
    eq, T = simulate(d, a, b); L = pd.read_csv(Path(tmp) / "trades.csv", parse_dates=["vào", "ra"])
    x = T.merge(L, left_on=["t", "sym"], right_on=["vào", "coin"], how="outer", indicator=True)
    print("backtest:", len(T), "lệnh | bot:", len(L), "| trùng:", (x._merge == "both").sum()); m = x[x._merge == "both"]
    print("lệch lãi lớn nhất của lệnh trùng (USDT):", (m.pnl - m["lãi_USDT"]).abs().max().round(4)); print("vốn trước nến 15p cuối: backtest", round(eq.iloc[-2], 2), "bot", round(bot.s["eq"], 2)); print(x[x._merge != "both"][["t", "vào", "sym", "coin", "tf", "p", "AI_R", "_merge"]].to_string())
