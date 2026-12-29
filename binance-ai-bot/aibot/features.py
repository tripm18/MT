"""Chỉ báo kỹ thuật và phân loại xu hướng.

Quy tắc: hàng ứng với nến mở lúc t chỉ dùng dữ liệu có sẵn khi nến đó ĐÓNG.
Khung 30p/60p được ghép từ nến 15p và chỉ dùng nến lớn đã đóng.
"""
import numpy as np
import pandas as pd

BAR_MS = 900_000
UP, DOWN, RANGE, VOLATILE = 1, -1, 0, 2
REGIME_NAME = {UP: "TĂNG", DOWN: "GIẢM", RANGE: "ĐI NGANG", VOLATILE: "BIẾN ĐỘNG MẠNH"}
ATR_RANK_WINDOW = 1440   # 15 ngày
WARMUP = 2000            # số nến bỏ đi đầu chuỗi để chỉ báo ổn định


def _ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def _rma(s, n):
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return _rma(tr, n)


def adx(df, n=14):
    up, dn = df.high.diff(), -df.low.diff()
    a = atr(df, n)
    pdi = 100 * _rma(pd.Series(np.where((up > dn) & (up > 0), up, 0.0), df.index), n) / a
    mdi = 100 * _rma(pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), df.index), n) / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return _rma(dx, n), pdi, mdi


def rsi(c, n=14):
    d = c.diff()
    return 100 - 100 / (1 + _rma(d.clip(lower=0), n) / _rma(-d.clip(upper=0), n).replace(0, np.nan))


def _resample(df, k):
    """Gộp k nến 15p; cột 'done' là thời điểm nến lớn đóng."""
    grp = df.open_time // (k * BAR_MS)
    g = df.groupby(grp)
    out = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                volume=("volume", "sum"), n=("open", "size"))
    out["done"] = (out.index + 1) * k * BAR_MS
    return out[out.n == k].reset_index(drop=True)


def _tf_block(df, k, tag):
    r = _resample(df, k)
    a = atr(r)
    ad, pdi, mdi = adx(r)
    e20, e50 = _ema(r.close, 20), _ema(r.close, 50)
    out = pd.DataFrame({
        "done": r.done,
        f"adx_{tag}": ad, f"di_{tag}": pdi - mdi, f"rsi_{tag}": rsi(r.close),
        f"ema_gap_{tag}": (e20 - e50) / a, f"px_ema_{tag}": (r.close - e50) / a,
        f"slope_{tag}": e20.diff(3) / a,
    })
    return out


def build_features(df, btc=None):
    """df, btc: nến 15p sắp theo open_time. Trả về bảng đặc trưng + atr, regime (cùng số hàng với df)."""
    df = df.reset_index(drop=True)
    c, a = df.close, atr(df)
    f = pd.DataFrame({"open_time": df.open_time})
    lr = np.log(c).diff()
    vol = lr.rolling(96).std()
    for n in (1, 2, 4, 8, 16, 48, 96):
        f[f"ret_{n}"] = np.log(c / c.shift(n)) / (vol * np.sqrt(n))
    f["rsi_14"], f["rsi_6"] = rsi(c), rsi(c, 6)
    e9, e21, e55, e200 = (_ema(c, n) for n in (9, 21, 55, 200))
    f["ema_9_21"], f["ema_21_55"], f["px_ema200"] = (e9 - e21) / a, (e21 - e55) / a, (c - e200) / a
    macd = _ema(c, 12) - _ema(c, 26)
    f["macd_hist"] = (macd - _ema(macd, 9)) / a
    ad, pdi, mdi = adx(df)
    f["adx_15"], f["di_15"] = ad, pdi - mdi
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pos"], f["bb_width"] = (c - mid) / (2 * sd), 4 * sd / mid / vol
    f["don_pos"] = (c - df.low.rolling(48).min()) / (df.high.rolling(48).max() - df.low.rolling(48).min())
    rng = (df.high - df.low).replace(0, np.nan)
    f["body"], f["wick"] = (c - df.open) / rng, (df.high + df.low - df.open - c) / rng
    f["range_atr"] = rng / a
    vwap = df.quote_volume.rolling(96).sum() / df.volume.rolling(96).sum()
    f["vwap_gap"] = (c - vwap) / a
    lv = np.log(df.quote_volume.replace(0, np.nan))
    f["vol_z"] = (lv - lv.rolling(96).mean()) / lv.rolling(96).std()
    imb = 2 * df.taker_buy_base / df.volume.replace(0, np.nan) - 1
    f["taker_1"], f["taker_4"], f["taker_16"] = imb, imb.rolling(4).mean(), imb.rolling(16).mean()
    f["atr_pct"] = a / c
    f["atr_rank"] = f.atr_pct.rolling(ATR_RANK_WINDOW).rank(pct=True)
    f["vol_ratio"] = lr.rolling(16).std() / vol
    h = (df.open_time // 3_600_000) % 24
    f["hour_sin"], f["hour_cos"] = np.sin(h * np.pi / 12), np.cos(h * np.pi / 12)

    f["done"] = df.open_time + BAR_MS
    for k, tag in ((2, "30"), (4, "60")):
        f = pd.merge_asof(f, _tf_block(df, k, tag), on="done", direction="backward")
    f = f.drop(columns="done")

    b = df if btc is None else btc
    bl = np.log(b.close)
    bv = bl.diff().rolling(96).std()
    bf = pd.DataFrame({"open_time": b.open_time})
    for n in (1, 4, 16):
        bf[f"btc_ret_{n}"] = (bl - bl.shift(n)) / (bv * np.sqrt(n))
    f = f.merge(bf, on="open_time", how="left")
    f["rel_4"], f["rel_16"] = f.ret_4 - f.btc_ret_4, f.ret_16 - f.btc_ret_16

    f["atr"] = a
    f["regime"] = classify_regime(f)
    return f.replace([np.inf, -np.inf], np.nan)


def classify_regime(f):
    """Phân loại theo khung 60p: ADX đo độ mạnh, EMA20/EMA50 và vị trí giá đo hướng."""
    strong = f.adx_60 > 20
    r = np.where(strong & (f.ema_gap_60 > 0) & (f.px_ema_60 > 0), UP,
                 np.where(strong & (f.ema_gap_60 < 0) & (f.px_ema_60 < 0), DOWN, RANGE))
    return np.where(f.atr_rank > 0.98, VOLATILE, r)


NON_FEATURES = {"open_time", "atr", "regime", "atr_pct"}


def feature_cols(f):
    return [c for c in f.columns if c not in NON_FEATURES]
