"""Đọc thanh 1 giây và đặt lên lưới thời gian liên tục (giây không có giao dịch = khối lượng 0)."""
from pathlib import Path
import numpy as np
import polars as pl

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"]
TICK = {"BTCUSDT": .1, "ETHUSDT": .01, "SOLUSDT": .01, "BNBUSDT": .01, "XRPUSDT": .0001, "DOGEUSDT": .00001}
DAY = 86400
RAW = ["close", "high", "low", "vol", "buy", "n", "nbuy", "big", "bid", "ask", "stale"]


def day_sec(day):
    return int(np.datetime64(day, "s").astype(np.int64))


def day_str(sec):
    return str(np.datetime64(int(sec), "s").astype("datetime64[D]"))


def to_grid(df, t0, t1, tick):
    """df: các giây có giao dịch -> dict mảng dài t1-t0. Giá được kéo tới từ giây trước."""
    n = t1 - t0
    i = df["sec"].to_numpy() - t0
    ok = (i >= 0) & (i < n)
    i = i[ok]
    g = {}
    for c in ("vol", "buy", "n", "nbuy", "big"):
        a = np.zeros(n)
        a[i] = df[c].to_numpy()[ok]
        g[c] = a
    last = np.full(n, -1, np.int64)
    last[i] = np.arange(len(i))
    last = np.maximum.accumulate(last)
    first = i[0]
    last[:first] = 0
    close = df["close"].to_numpy()[ok]
    g["close"] = close[last]
    traded = np.zeros(n, bool)
    traded[i] = True
    for c in ("high", "low"):
        g[c] = np.where(traded, df[c].to_numpy()[ok][last], g["close"])
    # Báo giá suy từ lệnh khớp cuối: mua chủ động khớp ở ask, bán chủ động khớp ở bid.
    is_buy = (df["ask"].fill_null(-1.).to_numpy()[ok] == close)[last]
    g["ask"] = np.where(is_buy, g["close"], g["close"] + tick)
    g["bid"] = g["ask"] - tick
    pos = np.arange(n)
    g["stale"] = pos - np.maximum.accumulate(np.where(traded, pos, 0))
    return g


def load(root, sym, t0, t1):
    fs = [Path(root) / sym / f"{day_str(t)}.parquet" for t in range(t0 - t0 % DAY, t1, DAY)]
    df = pl.concat([pl.read_parquet(f) for f in fs if f.exists()])
    return to_grid(df, t0, t1, TICK[sym])
