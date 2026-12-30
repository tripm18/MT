"""Đặc trưng mỗi giây. Mọi cửa sổ đều hữu hạn (<= WARMUP giây) nên tính trên đoạn đuôi
khi chạy trực tiếp cho cùng kết quả với tính trên toàn bộ lịch sử khi backtest."""
import numpy as np

WARMUP = 7200
RETS = [1, 3, 10, 30, 60, 180, 600, 1800, 3600]
FLOWS = [1, 3, 10, 30, 60, 300, 900]


def rsum(x, w):
    c = np.concatenate([[0.], np.cumsum(x, dtype=np.float64)])
    out = np.empty(len(x))
    out[w:] = c[w + 1:] - c[1:-w]
    out[:w] = c[1:w + 1]
    return out


def lag(x, w):
    out = np.empty_like(x)
    out[w:] = x[:-w]
    out[:w] = x[0]
    return out


def rmax(x, w):
    """Cực đại trượt O(n) theo khối (van Herk)."""
    n = len(x)
    m = -(-n // w) * w
    p = np.full(m, -np.inf)
    p[:n] = x
    b = p.reshape(-1, w)
    left = np.maximum.accumulate(b, 1).ravel()
    right = np.maximum.accumulate(b[:, ::-1], 1)[:, ::-1].ravel()
    out = left[:n].copy()
    out[w - 1:] = np.maximum(right[:n - w + 1], left[w - 1:n])
    return out


def base(g):
    """Phần chỉ phụ thuộc một coin."""
    mid = np.log((g["bid"] + g["ask"]) / 2)
    r = np.diff(mid, prepend=mid[0]) * 1e4                       # bp
    r2 = r * r
    tick = (g["ask"] - g["bid"]) / g["close"] * 1e4
    sig = np.sqrt(np.maximum(rsum(r2, 1800) / 1800, 1e-4))       # bp trên căn giây
    f, names = [], []

    def add(n, v):
        names.append(n)
        f.append(v)

    for w in RETS:
        add(f"ret{w}", (mid - lag(mid, w)) * 1e4 / (sig * np.sqrt(w)))
    sd = 2 * g["buy"] - g["vol"]
    for w in FLOWS:
        add(f"flow{w}", rsum(sd, w) / (rsum(g["vol"], w) + 1.))
    sn = 2 * g["nbuy"] - g["n"]
    for w in (10, 60):
        add(f"cnt{w}", rsum(sn, w) / (rsum(g["n"], w) + 1.))
    v3600 = rsum(g["vol"], 3600) / 3600 + 1.
    for w in (5, 30, 300):
        add(f"vr{w}", np.log1p(rsum(g["vol"], w) / w / v3600))
        add(f"push{w}", rsum(sd, w) / w / v3600)                 # dòng tiền ròng so với bình thường
    for w in (60, 300):
        add(f"sr{w}", np.sqrt(rsum(r2, w) / w) / sig)
    for w in (300, 1800):
        vw = rsum(g["vol"], w)
        vwap = rsum(g["vol"] * mid, w) / np.maximum(vw, 1e-9)
        add(f"vwap{w}", np.where(vw > 0, (mid - vwap) * 1e4, 0) / (sig * np.sqrt(w)))
        hi, lo = rmax(mid, w), -rmax(-mid, w)
        add(f"rng{w}", np.where(hi > lo, (mid - lo) / np.maximum(hi - lo, 1e-12), .5))
    add("big30", rmax(g["big"], 30) / (rsum(g["vol"], 30) + 1.))
    add("side", (g["close"] == g["ask"]).astype(float))
    add("tick", tick)
    add("ticksig", tick / sig)
    add("sig", sig)
    add("stale", np.minimum(g["stale"], 60.))
    return names, np.column_stack(f).astype(np.float32), mid, sig


LEAD = ["ret1", "ret3", "ret10", "ret30", "ret60", "ret600", "flow3", "flow10", "flow60", "push5", "sr60"]
PEER = ["ret3", "ret10", "ret60", "ret600", "flow10", "flow60"]


def build(grids, sec0):
    """grids: {coin: lưới} -> {coin: (X, mid, sig)}, thêm BTC dẫn dắt và trung bình các coin."""
    b = {s: base(g) for s, g in grids.items()}
    names = b[next(iter(b))][0]
    ix = {n: i for i, n in enumerate(names)}
    btc = b["BTCUSDT"][1][:, [ix[n] for n in LEAD]]
    peer = np.mean([v[1][:, [ix[n] for n in PEER]] for v in b.values()], axis=0)
    hour = (((sec0 + np.arange(len(btc))) % 86400) / 3600).astype(np.float32)[:, None]
    allnames = names + [f"btc_{n}" for n in LEAD] + [f"mkt_{n}" for n in PEER] + ["hour"]
    return allnames, {s: (np.hstack([v[1], btc, peer, hour]).astype(np.float32), v[2], v[3])
                      for s, v in b.items()}


def target(mid, sig, h, delay=1):
    """Lợi suất log từ t+delay tới t+delay+h, chia biến động kỳ vọng. NaN ở đuôi."""
    y = np.full(len(mid), np.nan)
    e = len(mid) - h - delay
    y[:e] = (mid[delay + h:] - mid[delay:delay + e]) * 1e4 / (sig[:e] * np.sqrt(h))
    return y
