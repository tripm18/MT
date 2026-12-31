"""Đặc trưng cho AI. Tính từ nến đã đóng; dùng chung cho backtest và bot chạy thật."""
import numpy as np, pandas as pd
from .indicators import ema, atr, rsi, adx
from .strategies import STRATS
CANDLE_ID = {"raw": 0, "ha": 1, "smooth": 2}; STRAT_ID = {s: i for i, s in enumerate(STRATS)}
SIGNED = ["r1", "r3", "r6", "r12", "r24", "r60", "d20", "d50", "d200", "slope50", "rsi", "tb", "tb12", "rng",
          "c_r1d", "c_r7d", "c_r30d", "c_d50d", "b_r1d", "b_r7d", "b_r30d", "b_d50d", "breadth7"]
PLAIN = ["atrp", "atrz", "adx", "volz", "c_vol30", "b_vol30"]
COLS = SIGNED + PLAIN + ["side", "ltf", "strat_id", "candle_id", "same", "opp"]

def frame_features(k):
    """Đặc trưng của khung vào lệnh, theo từng nến của khung đó."""
    a = atr(k); f = pd.DataFrame(index=k.index)
    for n in (1, 3, 6, 12, 24, 60): f[f"r{n}"] = (k.c - k.c.shift(n)) / a / np.sqrt(n)
    for n in (20, 50, 200): f[f"d{n}"] = (k.c - ema(k.c, n)) / a
    e = ema(k.c, 50); f["slope50"] = (e - e.shift(10)) / a
    f["rsi"] = rsi(k.c) - 50
    tb = 2 * k.tbq.rolling(3).sum() / k.qv.rolling(3).sum().clip(lower=1) - 1; f["tb"] = tb
    f["tb12"] = 2 * k.tbq.rolling(12).sum() / k.qv.rolling(12).sum().clip(lower=1) - 1
    hi, lo = k.h.rolling(50).max(), k.l.rolling(50).min(); f["rng"] = (k.c - lo) / (hi - lo).clip(lower=1e-12) - .5
    f["atrp"] = a / k.c; f["atrz"] = f.atrp / f.atrp.rolling(100).mean(); f["adx"] = adx(k)
    f["volz"] = k.qv / k.qv.rolling(50).mean().clip(lower=1)
    return f.astype("float32")

def context(h4):
    """h4: {coin: nến 4 giờ}. Bối cảnh lớn của coin, của BTC và độ rộng thị trường, chỉ số = giờ ĐÓNG nến 4h."""
    one = {}
    for s, k in h4.items():
        c = k.c; f = pd.DataFrame(index=k.index + pd.Timedelta("4h")); f.index.name = "t"
        for n, x in ((6, "r1d"), (42, "r7d"), (180, "r30d")): f[x] = (c / c.shift(n) - 1).to_numpy()
        f["d50d"] = (c / ema(c, 300) - 1).to_numpy(); f["vol30"] = c.pct_change().rolling(180).std().to_numpy(); one[s] = f
    br = pd.DataFrame({s: np.sign(f.r7d) for s, f in one.items()}).mean(axis=1)
    b = one["BTCUSDT"].add_prefix("b_")
    return {s: f.add_prefix("c_").join(b).assign(breadth7=br.reindex(f.index)).astype("float32") for s, f in one.items()}

def votes(sig, n):
    """Số tín hiệu mỗi hướng trong 3 nến gần nhất của cùng coin và khung (mức đồng thuận)."""
    z = {1: np.zeros(n), -1: np.zeros(n)}
    for (cn, sn, side), s in sig.items():
        if sn != "random": z[side] += s
    r = lambda x: pd.Series(x).rolling(3, min_periods=1).sum().to_numpy(np.float32)
    return r(z[1]), r(z[-1])

def finish(d):
    """d: bảng tín hiệu đã có cột đặc trưng + side, tf, strat, candle, vl, vs -> ma trận cho mô hình."""
    s = d.side.to_numpy(np.float32); X = {c: d[c].to_numpy(np.float32) * s for c in SIGNED}
    X |= {c: d[c].to_numpy(np.float32) for c in PLAIN}
    X |= {"side": s, "ltf": np.log2(d.tf.to_numpy(np.float32)), "strat_id": d.strat.astype(str).map(STRAT_ID).to_numpy(np.int32),
          "candle_id": d.candle.astype(str).map(CANDLE_ID).to_numpy(np.int32), "same": np.where(s > 0, d.vl, d.vs), "opp": np.where(s > 0, d.vs, d.vl)}
    return pd.DataFrame(X, index=d.index)[COLS]
