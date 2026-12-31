"""Dự đoán trên TỪNG nến: mỗi nến là một bộ tiêu chí; lịch sử của các nến cùng bộ tiêu chí + AI -> Long / Short / đứng ngoài."""
import numpy as np, pandas as pd, lightgbm as lgb
from numba import njit
from .config import CFG
from .data import load15, funding15, resample
from .engine import PROFILES, open_pos, step, REM
from .features import frame_features, votes, SIGNED, PLAIN
from .indicators import atr, heikin, smooth
from .signals import frame_signals, MIN_ATR
from .strategies import STRATS, WARMUP
KEEP = {15: .2, 30: .4}                         # khung nhỏ: lấy mẫu ngẫu nhiên số nến khi học và chấm
SHAPE = ["body", "wick_up", "wick_dn", "ha_body", "sm_body", "run", "ha_run"]
STATE = [f"s_{s}" for s in STRATS]
HIST = ["h_long", "h_short", "h_n"]
BASE = SIGNED + PLAIN + SHAPE + STATE + ["vl", "vs", "ltf"]
COLS = BASE + HIST

def _run(up):
    """Số nến liên tiếp cùng màu, dương = xanh, âm = đỏ."""
    g = (up != up.shift()).cumsum(); return (up.groupby(g).cumcount() + 1) * np.where(up, 1, -1)

def criteria(k, sig=None):
    """Bộ tiêu chí của mọi nến trong một khung (chưa gồm bối cảnh 4h/BTC)."""
    sig = sig or frame_signals(k); f = frame_features(k); a = atr(k); h, m = heikin(k), smooth(k)
    f["body"] = (k.c - k.o) / a; f["wick_up"] = (k.h - np.maximum(k.o, k.c)) / a; f["wick_dn"] = (np.minimum(k.o, k.c) - k.l) / a
    f["ha_body"] = (h.c - h.o) / a; f["sm_body"] = (m.c - m.o) / a; f["run"] = _run(k.c > k.o); f["ha_run"] = _run(h.c > h.o)
    for s in STRATS:      # trạng thái chiến lược: tổng tín hiệu long trừ short trong 3 nến gần nhất, trên 3 loại nến
        x = sum(sig[c, s, 1].astype(np.int8) - sig[c, s, -1].astype(np.int8) for c in ("raw", "ha", "smooth"))
        f[f"s_{s}"] = pd.Series(x, k.index).rolling(3, min_periods=1).sum()
    f["vl"], f["vs"] = votes(sig, len(k)); return f.astype("float32")

def pattern(d):
    """Rút bộ tiêu chí thành một mã: các nến cùng mã được coi là giống nhau."""
    b = lambda x, *c: np.digitize(np.nan_to_num(x), c)
    parts = [(b(d.d50, -1, 1), 3), (b(d.rsi, -12, 12), 3), (b(d.slope50, 0), 2), (b(d.c_d50d, 0), 2), (b(d.b_d50d, 0), 2),
             (b(d.volz, 1.5), 2), (b(d.atrz, 1), 2), (b(d.sm_body, 0), 2), (b(d.rng, -.25, .25), 3), (b(d.body, -.5, .5), 3)]
    code = np.zeros(len(d), np.int64)
    for v, n in parts: code = code * n + v
    return code * 2000 + d.tf.to_numpy(np.int64)

class History:
    """Kết quả trung bình (R sau phí) của các nến cùng mã trong quá khứ, kéo về trung bình khung khi ít mẫu."""
    K = 200
    def __init__(self, d):
        t = pd.DataFrame({"k": pattern(d), "tf": d.tf.to_numpy(), "L": d.RL.clip(-1.5, 4).to_numpy(), "S": d.RS.clip(-1.5, 4).to_numpy()})
        self.m = t.groupby("tf")[["L", "S"]].mean(); g = t.groupby("k").agg(L=("L", "sum"), S=("S", "sum"), n=("L", "size"), tf=("tf", "first"))
        for x in "LS": g[x] = (g[x] + self.K * g.tf.map(self.m[x])) / (g.n + self.K)
        self.g = g
    def __call__(self, d):
        r = self.g.reindex(pattern(d)); tf = pd.Series(d.tf.to_numpy())
        return pd.DataFrame({"h_long": r.L.fillna(pd.Series(tf.map(self.m.L).to_numpy(), r.index)).to_numpy(np.float32),
                             "h_short": r.S.fillna(pd.Series(tf.map(self.m.S).to_numpy(), r.index)).to_numpy(np.float32), "h_n": r.n.fillna(0).to_numpy(np.float32)}, index=d.index)
    def save(self, p): self.g.assign(kind="g").reset_index().to_parquet(p); self.m.to_parquet(str(p) + ".tf")
    @classmethod
    def load(cls, p): h = cls.__new__(cls); h.g = pd.read_parquet(p).set_index("k"); h.m = pd.read_parquet(str(p) + ".tf"); return h

@njit(cache=True)
def outcomes(idx, atr, side, tfbars, O, H, L, C, F, P, taker, maker, slip):
    """Nếu vào lệnh sau MỖI nến: (nến thoát, R sau phí). -1 = chưa đóng khi hết dữ liệu."""
    n = len(O); xi = np.full(len(idx), -1); R = np.full(len(idx), np.nan)
    for j in range(len(idx)):
        k = idx[j]
        if k >= n: continue
        p = open_pos(side, O[k], atr[j], 0, tfbars, P, slip); r = -taker; risk = P[0, 0] * atr[j] / O[k]
        while k < n and p[REM] > 0: r += step(p, O[k], H[k], L[k], C[k], F[k], P, taker, maker, slip); k += 1
        if p[REM] == 0: xi[j] = k - 1; R[j] = r / risk
    return xi, R

def coin_candles(sym, ctx):
    k15 = load15(sym); A = [k15[x].to_numpy() for x in "ohlc"]; F = funding15(sym, k15.index); c = CFG["cost"]; out = []; rng = np.random.default_rng(0)
    for tf in CFG["timeframes"]:
        k = resample(k15, tf); a = atr(k).to_numpy(); ent = ((k.index - k15.index[0]) // pd.Timedelta("15min")).to_numpy() + tf // 15
        ok = (a / k.c.to_numpy() > MIN_ATR) & (np.arange(len(k)) >= WARMUP) & (rng.random(len(k)) < KEEP.get(tf, 1)); j = np.flatnonzero(ok)
        f = criteria(k).iloc[j].reset_index(drop=True); f["tf"] = tf; f["atr"] = a[j]; f["ei"] = ent[j]
        nx = np.sign((k.c.shift(-1) - k.o.shift(-1)).to_numpy())[j]; f["up"] = np.where(nx == 0, np.nan, nx > 0)
        for s, n in ((1., "L"), (-1., "S")): f["x" + n], f["R" + n] = outcomes(ent[j], a[j], s, tf // 15, *A, F, PROFILES, c["taker"], c["maker"], c["slippage"])
        out.append(f)
    d = pd.concat(out, ignore_index=True); d = d[(d.xL >= 0) & (d.xS >= 0)]
    d["t"] = (k15.index[0] + pd.to_timedelta(d.ei * 15, unit="min")).astype("datetime64[ns]")
    d["tx"] = (k15.index[0] + pd.to_timedelta((np.maximum(d.xL, d.xS) + 1) * 15, unit="min")).astype("datetime64[ns]")
    ctx = ctx.copy(); ctx.index = ctx.index.astype("datetime64[ns]")
    d = pd.merge_asof(d.sort_values("t"), ctx, left_on="t", right_index=True); d["ltf"] = np.log2(d.tf).astype("float32"); d["sym"] = sym
    return d.drop(columns=["xL", "xS", "ei"]).astype({"RL": "float32", "RS": "float32"})

PAR = dict(learning_rate=.03, num_leaves=15, min_data_in_leaf=3000, feature_fraction=.4, bagging_fraction=.4, bagging_freq=1, lambda_l2=50, max_bin=63, seed=7, num_threads=1, verbose=-1)
def fit(d, cols, target, rounds=150):
    """target: RL, RS (lãi kỳ vọng) hoặc up (nến kế tiếp xanh). Khung lớn có trọng số cao hơn vì ít nến."""
    y = d[target].to_numpy(); m = ~np.isnan(y); w = np.sqrt(d.tf.to_numpy()[m] / 60.)
    return lgb.train(PAR | {"objective": "binary" if target == "up" else "regression"}, lgb.Dataset(d.loc[m, cols], y[m] if target == "up" else y[m].clip(-1.5, 4), weight=w), rounds)

def picks(d, tfs, sides, th):
    """Mỗi nến: chọn hướng có lãi kỳ vọng cao hơn; không hướng nào vượt ngưỡng thì đứng ngoài."""
    d = d[d.tf.isin(tfs)]; L = d.pL if 1 in sides else d.pL * 0 - 9; S = d.pS if -1 in sides else d.pS * 0 - 9
    o = d[["t", "sym", "tf", "atr"]].assign(side=np.where(L >= S, 1, -1), p=np.maximum(L, S), strat="candle_ai", candle="raw"); return o[o.p > th]
