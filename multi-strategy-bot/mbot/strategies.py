"""12 chiến lược. Mỗi hàm nhận nến k (nến thường / Heikin-Ashi / làm mịn) và trả về
(long, short): tín hiệu vào lệnh biết được khi nến ĐÓNG. Không hàm nào nhìn nến sau."""
import numpy as np, pandas as pd
from .indicators import ema, atr, rsi, supertrend_dir

def up(a, b):
    """a vừa cắt lên b ở nến này."""
    s = a > b; return s & ~s.shift(fill_value=True)

def color_flip(k):
    g = k.c > k.o; e = ema(k.c, 50); f = g != g.shift(fill_value=False)
    return f & g & (k.c > e), f & ~g & (k.c < e)
def ema_cross(k):
    a, b = ema(k.c, 20), ema(k.c, 50); return up(a, b), up(b, a)
def donchian(k):
    return up(k.c, k.h.rolling(20).max().shift()), up(k.l.rolling(20).min().shift(), k.c)
def supertrend(k):
    d = pd.Series(supertrend_dir(*(k[x].to_numpy() for x in "hlc"), atr(k, 10).to_numpy(), 3.0), k.index)
    p = d.shift(fill_value=0); return (d == 1) & (p == -1), (d == -1) & (p == 1)
def macd(k):
    m = ema(k.c, 12) - ema(k.c, 26); s = ema(m, 9); e = ema(k.c, 200)
    return up(m, s) & (k.c > e), up(s, m) & (k.c < e)
def boll_revert(k):
    m, s = k.c.rolling(20).mean(), k.c.rolling(20).std(); return up(k.c, m - 2*s), up(m + 2*s, k.c)
def rsi_pullback(k):
    r = rsi(k.c); t = ema(k.c, 50) > ema(k.c, 200); lo = pd.Series(40.0, k.index); hi = lo + 20
    return up(r, lo) & t, up(hi, r) & ~t
def engulfing(k):
    o, c = k.o.shift(), k.c.shift(); e = ema(k.c, 50); big = (k.c - k.o).abs() > 0.5 * atr(k)
    return (c < o) & (k.c > o) & (k.o <= c) & big & (k.c > e), (c > o) & (k.c < o) & (k.o >= c) & big & (k.c < e)
def pinbar(k):
    r = (k.h - k.l).clip(lower=1e-12); lo = np.minimum(k.o, k.c) - k.l; hi = k.h - np.maximum(k.o, k.c)
    return (lo > .6*r) & (k.l <= k.l.rolling(20).min()) & (r > atr(k)), (hi > .6*r) & (k.h >= k.h.rolling(20).max()) & (r > atr(k))
def squeeze(k):
    m, s = k.c.rolling(20).mean(), k.c.rolling(20).std(); w = s / m
    q = (w <= w.rolling(120).quantile(.2)).shift(fill_value=False)
    return q & up(k.c, m + 2*s), q & up(m - 2*s, k.c)
def momentum(k):
    p = k.c.shift(30); return up(k.c, p) & (ema(k.c, 20) > ema(k.c, 50)), up(p, k.c) & (ema(k.c, 20) < ema(k.c, 50))
def three_candles(k):
    b = k.c - k.o; a = atr(k); g = (b > .3*a) & (k.c > k.c.shift()); r = (b < -.3*a) & (k.c < k.c.shift())
    f = lambda x: x & x.shift(fill_value=False) & x.shift(2, fill_value=False) & ~x.shift(3, fill_value=False)
    return f(g), f(r)

STRATS = {f.__name__: f for f in (color_flip, ema_cross, donchian, supertrend, macd, boll_revert, rsi_pullback,
                                  engulfing, pinbar, squeeze, momentum, three_candles)}
REVERT = {"boll_revert", "pinbar"}      # đánh đảo chiều: chốt nhanh; còn lại là theo xu hướng
WARMUP = 250                            # số nến tối thiểu trước tín hiệu đầu tiên
