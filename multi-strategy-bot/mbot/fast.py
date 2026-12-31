"""Nghiên cứu vào lệnh 15p/30p: khung lớn cho xu hướng, thêm dữ liệu dòng tiền, thử độ dài giữ lệnh và lệnh chờ."""
import numpy as np, pandas as pd
from numba import njit
from .config import CFG, DATA
from .data import load15, funding15, resample
from .indicators import atr
from .signals import MIN_ATR
from .strategies import WARMUP
from .candle import criteria, SHAPE, STATE
from .features import SIGNED, PLAIN
from .engine import PROFILES, open_pos, step, SIDE, ENTRY, REM
from .portfolio import size
HT = ["d20", "d50", "slope50", "rsi", "adx", "r6", "r24", "rng", "atrz", "sm_body"]
HTF = [f"{x}_{t}" for t in (60, 240, 1440) for x in HT]
FLOW = ["oi4", "oi16", "oi96", "oi_z", "top_n", "top_v", "all_n", "top_n_z", "all_n_z", "all_d16", "topv_d16", "tk4", "tk16", "prem", "prem32", "prem_z"]
MKT = ["btc1", "btc4", "btc16", "rel4", "rel16", "br4", "hour", "dow"]
PRICE = SIGNED + PLAIN + SHAPE + STATE + ["vl", "vs"] + HTF + MKT
ALL = PRICE + FLOW
EXITS = (0, 60, 120, 240)     # ATR và thời gian giữ theo: khung vào lệnh / 1h / 2h / 4h
THRU, WAIT = 1e-4, 2          # lệnh chờ khớp khi giá đi QUA mức đặt 0.01%, chờ tối đa 2 nến 15p

def flow_feats(sym, ix):
    f = pd.read_parquet(DATA / f"{sym}_flow.parquet"); f.index = f.index.astype(ix.dtype); f = f.reindex(ix).ffill(limit=8); o = pd.DataFrame(index=ix)
    z = lambda x: (x - x.rolling(672, 200).mean()) / x.rolling(672, 200).std().clip(lower=1e-9)
    l = np.log(f.oi.where(f.oi > 0))
    for n in (4, 16, 96): o[f"oi{n}"] = l.diff(n)
    o["oi_z"] = z(l)
    for x in ("top_n", "top_v", "all_n"): f[x] = np.log(f[x].where(f[x] > 0)); o[x] = f[x]
    o["top_n_z"], o["all_n_z"] = z(f.top_n), z(f.all_n); o["all_d16"], o["topv_d16"] = f.all_n.diff(16), f.top_v.diff(16)
    t = np.log(f.tk.where(f.tk > 0)); o["tk4"], o["tk16"] = t.rolling(4, 2).mean(), t.rolling(16, 8).mean()
    o["prem"], o["prem32"], o["prem_z"] = f.prem * 1e4, f.prem.rolling(32, 16).mean() * 1e4, z(f.prem); return o.astype("float32")

@njit(cache=True)
def fills(idx, px, side, H, L, wait, thru):
    n = len(H); out = np.full(len(idx), -1)
    for j in range(len(idx)):
        for k in range(idx[j], min(n, idx[j] + wait)):
            if (side > 0 and L[k] < px[j] * (1 - thru)) or (side < 0 and H[k] > px[j] * (1 + thru)): out[j] = k; break
    return out

@njit(cache=True)
def first_bar(side, px, o, h, l, c):
    """Nến khớp lệnh chờ: phần giá có lợi có thể xảy ra TRƯỚC khi khớp nên chỉ tính từ giá vào tới giá đóng."""
    return (px, max(c, px), l, c) if side > 0 else (px, h, min(c, px), c)

@njit(cache=True)
def label(ei, px, atr, side, xb, maker_in, O, H, L, C, F, P, taker, maker, slip):
    n = len(O); xi = np.full(len(ei), -1); R = np.full(len(ei), np.nan, np.float32)
    for j in range(len(ei)):
        k = ei[j]
        if k < 0 or k >= n or not atr[j] > 0: continue
        e = px[j] if maker_in else O[k]; p = open_pos(side, e, atr[j], 0, xb, P, 0.0 if maker_in else slip); r = -(maker if maker_in else taker); risk = P[0, 0] * atr[j] / e; b0 = k
        while k < n and p[REM] > 0:
            if maker_in and k == b0: o, h, l, c = first_bar(side, e, O[k], H[k], L[k], C[k]); r += step(p, o, h, l, c, 0.0, P, taker, maker, slip)
            else: r += step(p, O[k], H[k], L[k], C[k], F[k], P, taker, maker, slip)
            k += 1
        if p[REM] == 0: xi[j] = k - 1; R[j] = r / risk
    return xi, R

def big_block(h, K):
    """Tiêu chí của khung lớn h, chỉ số = giờ đóng nến."""
    g = criteria(K)[HT].add_suffix(f"_{h}"); g[f"atr{h}"] = atr(K); g.iloc[:WARMUP if h < 1440 else 60] = np.nan
    g.index = (K.index + pd.Timedelta(minutes=h)).astype("datetime64[ns]"); return g

def assemble(k, tf, big, extra, c15):
    """Bộ tiêu chí của mọi nến tf, trừ dữ liệu dòng tiền. big: khung lớn; extra: bối cảnh 4h, thị trường...; c15: giá đóng 15p.
    Dùng chung cho nghiên cứu và bot. Mọi thứ ghép theo giờ ĐÓNG nến, không muộn hơn lúc quyết định."""
    f = criteria(k).reset_index(drop=True); f["t"] = (k.index + pd.Timedelta(minutes=tf)).astype("datetime64[ns]")
    for g in big: f = pd.merge_asof(f, g, left_on="t", right_index=True)
    cl = np.log(c15); own = pd.DataFrame({"own4": cl.diff(4), "own16": cl.diff(16)}); own.index = c15.index + pd.Timedelta("15min")
    for x in (*extra, own):
        x = x.copy(); x.index = x.index.astype("datetime64[ns]"); f = pd.merge_asof(f, x, left_on="t", right_index=True, tolerance=pd.Timedelta("4h"))
    f["rel4"], f["rel16"] = f.own4 - f.btc4, f.own16 - f.btc16; f["hour"], f["dow"] = f.t.dt.hour + f.t.dt.minute / 60, f.t.dt.dayofweek; return f

def market_block(C):
    """C: giá đóng 15p của mọi coin (cột)."""
    L = np.log(C); b = L.BTCUSDT; m = pd.DataFrame({"btc1": b.diff(), "btc4": b.diff(4), "btc16": b.diff(16), "br4": np.sign(L.diff(4)).mean(axis=1)}); m.index = m.index + pd.Timedelta("15min"); return m

def coin_fast(a):
    sym, tf, ctx, mk = a; k15 = load15(sym); ix = k15.index; A = [k15[x].to_numpy() for x in "ohlc"]; F = funding15(sym, ix); c = CFG["cost"]; m15 = pd.Timedelta("15min"); k = resample(k15, tf); at = {0: atr(k).to_numpy()}
    K = resample(k15, 120); g2 = atr(K).rename("atr120").to_frame(); g2.index = (K.index + pd.Timedelta("2h")).astype("datetime64[ns]")
    f = assemble(k, tf, [big_block(h, resample(k15, h)) for h in (60, 240, 1440)] + [g2], (ctx, flow_feats(sym, ix), mk), k15.c)
    at |= {60: f.atr60.to_numpy(), 120: f.atr120.to_numpy(), 240: f.atr240.to_numpy()}; idx = ((f.t - ix[0]) // m15).to_numpy(); px = k.c.to_numpy(); o = {}
    fl = {s: fills(idx, px, float(s), A[1], A[2], WAIT, THRU) for s in (1, -1)}; last = np.zeros(len(f), np.int64)
    for x in EXITS:
        for s, sn in ((1, "L"), (-1, "S")):
            for mk, mn in ((False, "T"), (True, "M")):
                xi, R = label(fl[s] if mk else idx, px, at[x], float(s), (x or tf) // 15, mk, *A, F, PROFILES, c["taker"], c["maker"], c["slippage"]); o[f"R{sn}{mn}{x}"] = R; last = np.maximum(last, xi)
    f = f.copy().assign(**o, atr0=at[0], px=px, fL=np.where(fl[1] < 0, -1, fl[1] - idx), fS=np.where(fl[-1] < 0, -1, fl[-1] - idx), sym=sym); f["tx"] = (ix[0] + pd.to_timedelta((last + 1) * 15, unit="min")).astype("datetime64[ns]")
    f = f[(np.arange(len(f)) >= WARMUP) & (f.atr0 / f.px > MIN_ATR) & f.atr240.notna()]; f8 = f.select_dtypes("float64").columns.difference(["px", "atr0", "atr60", "atr120", "atr240"])
    f = f.astype({x: "float32" for x in f8} | {"fL": "int8", "fS": "int8"}, errors="ignore").drop(columns=["own4", "own16", "atr1440"]); f.to_parquet(DATA / f"fast_{tf}_{sym}.parquet"); return len(f)

@njit(cache=True)
def _sim(O, H, L, C, F, i0, i1, ci, cs, cside, catr, cxb, cpx, cmk, P, taker, maker, slip, risk, max_pos, max_side, max_x, max_gross, day_stop, eq0):
    """Như portfolio._sim, thêm lệnh chờ: vào ở giá đặt, phí maker, không trượt giá."""
    nc = O.shape[1]; pos = np.zeros((nc, 9)); ntl = np.zeros(nc); cid = np.full(nc, -1); acc = np.zeros(nc); new = np.zeros(nc, np.bool_)
    cash = eq0; curve = np.empty(i1 - i0); j = 0; tr = np.empty((len(ci), 5)); m = 0; eq = eq0; day_eq = eq0
    for i in range(i0, i1):
        if i % 96 == 0: day_eq = eq
        while j < len(ci) and ci[j] < i: j += 1
        while j < len(ci) and ci[j] == i:
            s = cs[j]; sd = cside[j]
            if pos[s, REM] == 0 and eq > day_eq * (1 - day_stop) and O[i, s] > 0:
                n = 0; ns = 0; gross = 0.0
                for k in range(nc):
                    if pos[k, REM] > 0: n += 1; ns += pos[k, SIDE] == sd; gross += ntl[k] * pos[k, REM]
                e = cpx[j] if cmk[j] else O[i, s]
                if n < max_pos and ns < max_side:
                    v = size(eq, e, P[0, 0] * catr[j], gross, risk, max_x, max_gross)
                    if v >= 0.01 * eq:
                        pos[s] = open_pos(sd, e, catr[j], 0, cxb[j], P, 0.0 if cmk[j] else slip); f = maker if cmk[j] else taker
                        ntl[s] = v; cash -= f * v; acc[s] = -f * v; cid[s] = j; new[s] = cmk[j]
            j += 1
        mtm = 0.0
        for s in range(nc):
            if pos[s, REM] > 0:
                if new[s]:
                    o, h, l, c = first_bar(pos[s, SIDE], pos[s, ENTRY], O[i, s], H[i, s], L[i, s], C[i, s]); g = step(pos[s], o, h, l, c, 0.0, P, taker, maker, slip) * ntl[s]; new[s] = False
                else: g = step(pos[s], O[i, s], H[i, s], L[i, s], C[i, s], F[i, s], P, taker, maker, slip) * ntl[s]
                cash += g; acc[s] += g
                if pos[s, REM] == 0: tr[m, 0] = cid[s]; tr[m, 1] = i; tr[m, 2] = acc[s]; tr[m, 3] = ntl[s]; tr[m, 4] = eq; m += 1
                else: mtm += ntl[s] * pos[s, REM] * pos[s, SIDE] * (C[i, s] / pos[s, ENTRY] - 1)
        eq = cash + mtm; curve[i - i0] = eq
    return curve, tr[:m]

def pick(d, tf, m, x, th, sides=(1, -1), trend=None):
    """Mỗi nến: hướng có lãi kỳ vọng cao hơn, trên ngưỡng. trend: chỉ đánh cùng hướng khung lớn ('d50_240', 'd50_1440')."""
    L, S = (d[f"p{s}{m}{x}"].to_numpy() if k in sides else np.full(len(d), -9.0) for s, k in (("L", 1), ("S", -1))); side = np.where(L >= S, 1, -1); p = np.maximum(L, S); ok = p > th
    if trend: ok &= np.sign(d[trend].to_numpy()) == side
    w = np.where(side > 0, d.fL, d.fS).astype(int) if m == "M" else np.zeros(len(d), int); ok &= w >= 0
    o = d.loc[ok, ["t", "sym", "px"]].copy(); o["ti"] = o.t + pd.to_timedelta(w[ok] * 15, unit="min"); o["side"], o["p"], o["atr"] = side[ok], p[ok], d[f"atr{x}"].to_numpy()[ok]
    o["R"] = np.where(side[ok] > 0, d[f"RL{m}{x}"].to_numpy()[ok], d[f"RS{m}{x}"].to_numpy()[ok]); o["xb"], o["mk"] = (x or tf) // 15, m == "M"; return o

def run(o, start, end, cost=None):
    from .portfolio import market
    M = market(); r = CFG["risk"]; c = cost or CFG["cost"]; ix = M["ix"]; o = o[(o.ti >= start) & (o.ti < end)].sort_values(["ti", "p"], ascending=[True, False], kind="stable")
    sy = {s: i for i, s in enumerate(CFG["symbols"])}; i0, i1 = ix.searchsorted(pd.Timestamp(start)), ix.searchsorted(pd.Timestamp(end))
    cv, tr = _sim(M["o"], M["h"], M["l"], M["c"], M["f"], i0, i1, ix.searchsorted(o.ti), o.sym.astype(str).map(sy).to_numpy(np.int64), o.side.to_numpy(float), o.atr.to_numpy(float), o.xb.to_numpy(np.int64), o.px.to_numpy(float), o.mk.to_numpy(bool),
        PROFILES, c["taker"], c["maker"], c["slippage"], r["risk_per_trade"], r["max_positions"], r["max_same_side"], r["max_notional_per_pos"], r["max_gross"], r["daily_loss_limit"], float(CFG["paper_equity"]))
    T = o.iloc[tr[:, 0].astype(int)].reset_index(drop=True); T["exit"] = ix[tr[:, 1].astype(int)]; T["pnl"] = tr[:, 2]; return pd.Series(cv, ix[i0:i1]), T
