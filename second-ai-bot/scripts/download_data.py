"""Tải lệnh khớp (aggTrades) từ kho lịch sử của Binance và gộp thành thanh 1 giây.

Mỗi file ngày được gộp ngay trong bộ nhớ rồi bỏ đi, nên chỉ tốn vài GB ổ đĩa.
Chạy lại sẽ bỏ qua các ngày đã có.
"""
import argparse, hashlib, io, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import requests

HOSTS = ["https://s3-ap-northeast-1.amazonaws.com/data.binance.vision",
         "https://data.binance.vision"]
COLS = ["id", "price", "qty", "first", "last_id", "ts", "maker"]


def fetch(path):
    err = None
    for _ in range(4):
        for h in HOSTS:
            try:
                r = requests.get(f"{h}/{path}", timeout=120)
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                return r.content
            except requests.RequestException as e:
                err = e
    raise RuntimeError(f"{path}: {err}")


def to_seconds(raw):
    """CSV aggTrades của một ngày -> một dòng cho mỗi giây CÓ giao dịch."""
    df = pl.read_csv(raw, has_header=raw[:3] == b"agg", new_columns=COLS,
                     schema_overrides=[pl.Int64, pl.Float64, pl.Float64, pl.Int64,
                                       pl.Int64, pl.Int64, pl.String])
    us = df["ts"][0] > 10**14                     # đề phòng Binance đổi sang micro giây
    df = df.with_columns(sec=pl.col("ts") // (1_000_000 if us else 1000),
                         q=pl.col("price") * pl.col("qty"),
                         # buyer là maker => người chủ động là bên BÁN
                         buy=pl.col("maker").str.to_lowercase() == "false")
    return (df.group_by("sec", maintain_order=True).agg(
        close=pl.col("price").last(), high=pl.col("price").max(), low=pl.col("price").min(),
        vol=pl.col("q").sum(), buy=pl.col("q").filter(pl.col("buy")).sum(),
        n=(pl.col("last_id") - pl.col("first") + 1).sum(),
        nbuy=(pl.col("last_id") - pl.col("first") + 1).filter(pl.col("buy")).sum(),
        big=pl.col("q").max(),
        ask=pl.col("price").filter(pl.col("buy")).last(),     # giá mua chủ động gần nhất
        bid=pl.col("price").filter(~pl.col("buy")).last(),    # giá bán chủ động gần nhất
    ).sort("sec"))


def job(a):
    sym, day, out = a
    f = Path(out) / sym / f"{day}.parquet"
    if f.exists():
        return None
    p = f"data/futures/um/daily/aggTrades/{sym}/{sym}-aggTrades-{day}.zip"
    z, c = fetch(p), fetch(p + ".CHECKSUM")
    if z is None:
        return f"thiếu {sym} {day}"
    if c and hashlib.sha256(z).hexdigest() != c.split()[0].decode():
        return f"sai checksum {sym} {day}"
    zf = zipfile.ZipFile(io.BytesIO(z))
    df = to_seconds(zf.read(zf.namelist()[0]))
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.rename(f)
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"])
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    d0, d1 = date.fromisoformat(a.start), date.fromisoformat(a.end)
    jobs = [(s, str(d0 + timedelta(i)), a.out) for i in range((d1 - d0).days + 1) for s in a.symbols]
    bad = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs), 1):
            if r:
                bad.append(r)
            if i % 60 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print("xong;", len(bad), "lỗi", *bad[:20], sep="\n")
    sys.exit(bool(bad))
