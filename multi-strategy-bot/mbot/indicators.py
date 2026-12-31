import numpy as np, pandas as pd
from numba import njit

def ema(x, n): return x.ewm(span=n, adjust=False).mean()
def rma(x, n): return x.ewm(alpha=1 / n, adjust=False).mean()

def atr(k, n=14):
    p = k.c.shift().fillna(k.o)
    return rma(np.maximum(k.h, p) - np.minimum(k.l, p), n)

def rsi(c, n=14):
    d = c.diff().fillna(0)
    return 100 * rma(d.clip(lower=0), n) / rma(d.abs(), n).clip(lower=1e-12)

def adx(k, n=14):
    up, dn = k.h.diff(), -k.l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0); mdm = dn.where((dn > up) & (dn > 0), 0.0)
    p, m = rma(pdm, n), rma(mdm, n)
    return rma(100 * (p - m).abs() / (p + m).clip(lower=1e-12), n)

@njit(cache=True)
def _ha_open(o, c, hc):
    r = np.empty_like(o); r[0] = (o[0] + c[0]) / 2
    for i in range(1, len(o)): r[i] = (r[i-1] + hc[i-1]) / 2
    return r

def heikin(k):
    r = k.copy()
    r["c"] = (k.o + k.h + k.l + k.c) / 4
    r["o"] = _ha_open(k.o.to_numpy(), k.c.to_numpy(), r.c.to_numpy())
    r["h"] = np.maximum(k.h, np.maximum(r.o, r.c)); r["l"] = np.minimum(k.l, np.minimum(r.o, r.c))
    return r

def smooth(k, n=6):
    """Nến làm mịn: EMA từng giá O/H/L/C rồi đổi sang Heikin-Ashi."""
    r = k.copy()
    for x in "ohlc": r[x] = ema(k[x], n)
    return heikin(r)

CANDLES = {"raw": lambda k: k, "ha": heikin, "smooth": smooth}

@njit(cache=True)
def supertrend_dir(h, l, c, a, m):
    n = len(c); d = np.ones(n, np.int8); ub = lb = 0.0
    for i in range(n):
        mid = (h[i] + l[i]) / 2; u, b = mid + m * a[i], mid - m * a[i]
        if i == 0: ub, lb = u, b; continue
        nu = u if (u < ub or c[i-1] > ub) else ub
        nb = b if (b > lb or c[i-1] < lb) else lb
        d[i] = 1 if c[i] > ub else (-1 if c[i] < lb else d[i-1])
        ub, lb = nu, nb
    return d
