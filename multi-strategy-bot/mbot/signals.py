"""Ghép: coin x khung x loại nến x chiến lược x hướng -> bảng tín hiệu và kết quả từng lệnh."""
import numpy as np, pandas as pd
from .config import CFG
from .data import load15, funding15, resample
from .indicators import CANDLES, atr
from .strategies import STRATS, REVERT, WARMUP
from .engine import PROFILES, run_trades
from .features import frame_features, votes

MIN_ATR = 5e-4     # ATR dưới 0.05% giá: thị trường đứng im, bỏ qua

def frame_signals(k, only=None):
    """k: nến THẬT của một khung. Trả về {(candle, strat, side): mảng bool}."""
    out = {}
    for cn, cf in CANDLES.items():
        kk = cf(k)
        for sn, f in STRATS.items():
            if only and (cn, sn) not in only: continue
            for side, s in zip((1, -1), f(kk)):
                s = s.to_numpy(bool).copy(); s[:WARMUP] = False; out[cn, sn, side] = s
    return out

KEEP = {15: .2, 30: .4}     # khung nhỏ có quá nhiều lệnh: giữ mẫu ngẫu nhiên cho AI và thống kê

def coin_trades(sym, ctx=None):
    k15 = load15(sym); O, H, L, C = (k15[x].to_numpy() for x in "ohlc"); F = funding15(sym, k15.index)
    cost = CFG["cost"]; rows = []; rng = np.random.default_rng(0)
    for tf in CFG["timeframes"]:
        k = resample(k15, tf); a = atr(k).to_numpy()
        # nến khung tf mở lúc t đóng lúc t+tf: vào ở nến 15p mở đúng lúc đó
        ent = ((k.index - k15.index[0]) // pd.Timedelta("15min")).to_numpy() + tf // 15
        sig = frame_signals(k)
        vl, vs = votes(sig, len(k)); ok = a / k.c.to_numpy() > MIN_ATR; ff = frame_features(k)
        for side in (1, -1):                          # mốc so sánh: vào lệnh ngẫu nhiên, cùng cách thoát
            s = rng.random(len(k)) < .04; s[:WARMUP] = False; sig["raw", "random", side] = s
        for (cn, sn, side), s in sig.items():
            j = np.flatnonzero(s & ok)
            t = run_trades(ent[j], np.full(len(j), float(side)), a[j], int(sn in REVERT), tf // 15, O, H, L, C, F,
                           PROFILES, cost["taker"], cost["maker"], cost["slippage"])
            if len(t):
                q = j[t[:, 0].astype(int)]
                m = rng.random(len(q)) < KEEP.get(tf, 1); q, t = q[m], t[m]
                rows.append(pd.DataFrame({"bar": q, "ei": ent[q], "xi": t[:, 1].astype(int), "atr": a[q], "ret": t[:, 2], "R": t[:, 3],
                                          "Rg": t[:, 4], "candle": cn, "strat": sn, "side": side, "tf": tf, "vl": vl[q], "vs": vs[q]}).join(ff.iloc[q].reset_index(drop=True)))
    d = pd.concat(rows, ignore_index=True)
    d["t"] = k15.index[0] + pd.to_timedelta(d.ei * 15, unit="min"); d["tx"] = k15.index[0] + pd.to_timedelta((d.xi + 1) * 15, unit="min")
    d["sym"] = sym
    if ctx is not None: d["t"] = d.t.astype("datetime64[ns]"); ctx.index = ctx.index.astype("datetime64[ns]"); d = pd.merge_asof(d.sort_values("t"), ctx, left_on="t", right_index=True)
    for x in ("candle", "strat", "sym"): d[x] = d[x].astype("category")
    return d
