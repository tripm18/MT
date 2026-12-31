"""Backtest cả danh mục trên nến 15p: vốn chung, giới hạn vị thế, đánh giá lãi/lỗ từng nến."""
import numpy as np, pandas as pd
from numba import njit
from .config import CFG
from .data import load15, funding15
from .engine import PROFILES, open_pos, step, SIDE, ENTRY, REM
from .strategies import REVERT

@njit(cache=True)
def size(eq, price, sl_dist, gross, risk, max_pos_x, max_gross):
    """Giá trị vị thế (USDT): lỗ đúng `risk` vốn nếu dính SL ban đầu, không vượt các trần."""
    return max(0.0, min(eq * risk / (sl_dist / price), eq * max_pos_x, eq * max_gross - gross))

@njit(cache=True)
def _sim(O, H, L, C, F, i0, i1, ci, cs, cside, catr, cprof, ctf, P, taker, maker, slip, risk, max_pos, max_side, max_x, max_gross, day_stop, eq0):
    nc = O.shape[1]; pos = np.zeros((nc, 9)); ntl = np.zeros(nc); cid = np.full(nc, -1); acc = np.zeros(nc)
    cash = eq0; curve = np.empty(i1 - i0); j = 0; tr = np.empty((len(ci), 5)); m = 0; eq = eq0; day_eq = eq0
    while j < len(ci) and ci[j] < i0: j += 1
    for i in range(i0, i1):
        if i % 96 == 0: day_eq = eq                 # chỉ số 0 là 00:00 UTC
        while j < len(ci) and ci[j] == i:
            s = cs[j]; sd = cside[j]
            if pos[s, REM] == 0 and eq > day_eq * (1 - day_stop) and O[i, s] > 0:
                n = 0; ns = 0; gross = 0.0
                for k in range(nc):
                    if pos[k, REM] > 0: n += 1; ns += pos[k, SIDE] == sd; gross += ntl[k] * pos[k, REM]
                if n < max_pos and ns < max_side:
                    v = size(eq, O[i, s], P[cprof[j], 0] * catr[j], gross, risk, max_x, max_gross)
                    if v >= 0.01 * eq:
                        pos[s] = open_pos(sd, O[i, s], catr[j], cprof[j], ctf[j] // 15, P, slip)
                        ntl[s] = v; cash -= taker * v; acc[s] = -taker * v; cid[s] = j; tr[m, 3] = 0
            j += 1
        mtm = 0.0
        for s in range(nc):
            if pos[s, REM] > 0:
                g = step(pos[s], O[i, s], H[i, s], L[i, s], C[i, s], F[i, s], P, taker, maker, slip) * ntl[s]
                cash += g; acc[s] += g
                if pos[s, REM] == 0:
                    tr[m, 0] = cid[s]; tr[m, 1] = i; tr[m, 2] = acc[s]; tr[m, 3] = ntl[s]; tr[m, 4] = eq; m += 1
                else: mtm += ntl[s] * pos[s, REM] * pos[s, SIDE] * (C[i, s] / pos[s, ENTRY] - 1)
        eq = cash + mtm; curve[i - i0] = eq
    return curve, tr[:m]

_cache = {}
def market():
    if not _cache:
        ks = {s: load15(s) for s in CFG["symbols"]}; ix = pd.date_range("2020-01-01", max(k.index[-1] for k in ks.values()), freq="15min")
        _cache["ix"] = ix
        for x in "ohlc": _cache[x] = np.column_stack([k[x].reindex(ix).fillna(0).to_numpy() for k in ks.values()])
        _cache["f"] = np.column_stack([funding15(s, k.index) if len(k) == len(ix) else pd.Series(funding15(s, k.index), k.index).reindex(ix).fillna(0).to_numpy() for s, k in ks.items()])
    return _cache

def simulate(cand, start, end, risk=None, cost=None):
    """cand: tín hiệu đã lọc, cột t, sym, side, tf, strat, atr, p. Cùng lúc nhiều tín hiệu: ưu tiên p cao."""
    M = market(); r = CFG["risk"]; c = cost or CFG["cost"]; ix = M["ix"]
    cand = cand[(cand.t >= start) & (cand.t < end)].sort_values(["t", "p"], ascending=[True, False], kind="stable")
    i0, i1 = ix.searchsorted(pd.Timestamp(start)), ix.searchsorted(pd.Timestamp(end))
    symi = {s: i for i, s in enumerate(CFG["symbols"])}
    curve, tr = _sim(M["o"], M["h"], M["l"], M["c"], M["f"], i0, i1, ix.searchsorted(cand.t), cand.sym.astype(str).map(symi).to_numpy(np.int64),
        cand.side.to_numpy(float), cand.atr.to_numpy(float), cand.strat.astype(str).isin(REVERT).to_numpy(np.int64), cand.tf.to_numpy(np.int64),
        PROFILES, c["taker"], c["maker"], c["slippage"], risk or r["risk_per_trade"], r["max_positions"], r["max_same_side"],
        r["max_notional_per_pos"], r["max_gross"], r["daily_loss_limit"], float(CFG["paper_equity"]))
    T = cand.iloc[tr[:, 0].astype(int)][["t", "sym", "side", "tf", "strat", "candle", "p"]].reset_index(drop=True)
    T["exit"] = ix[tr[:, 1].astype(int)]; T["pnl"] = tr[:, 2]; T["ret_eq"] = tr[:, 2] / tr[:, 4]
    return pd.Series(curve, ix[i0:i1]), T

def stats(eq, T):
    d = eq.resample("1D").last(); e = np.r_[CFG["paper_equity"], d.to_numpy()]; r = np.diff(e) / e[:-1]
    yrs = len(d) / 365; w = T.pnl > 0; tot = e[-1] / e[0] - 1
    full = np.r_[CFG["paper_equity"], eq.to_numpy()]
    return dict(ret=tot * 100, cagr=((1 + tot) ** (1 / yrs) - 1) * 100, dd=(full / np.maximum.accumulate(full) - 1).min() * 100,
                sharpe=r.mean() / max(r.std(), 1e-12) * 365 ** .5, n=len(T), per_day=len(T) / len(d), win=w.mean() * 100,
                pf=T.pnl[w].sum() / max(-T.pnl[~w].sum(), 1e-9))
