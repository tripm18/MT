"""Tải nến 15m + funding USDⓈ-M Futures từ kho dữ liệu công khai của Binance (không cần API key).

python scripts/download_data.py --start 2024-06 --end 2026-11
"""
import argparse, hashlib, io, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aibot.config import load_config

# Cùng một kho dữ liệu; tên miền thứ hai là bucket S3 gốc, dùng khi tên miền đầu bị chặn.
MIRRORS = ["https://data.binance.vision", "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"]
KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
         "trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def fetch(path):
    err = None
    for base in MIRRORS:
        try:
            r = requests.get(f"{base}/{path}", timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            chk = requests.get(f"{base}/{path}.CHECKSUM", timeout=60)
            if chk.ok and hashlib.sha256(r.content).hexdigest() != chk.text.split()[0]:
                raise IOError(f"sai checksum: {path}")
            z = zipfile.ZipFile(io.BytesIO(r.content))
            return z.read(z.namelist()[0])
        except requests.RequestException as e:
            err = e
    raise err


def month_klines(sym, m):
    raw = fetch(f"data/futures/um/monthly/klines/{sym}/15m/{sym}-15m-{m}.zip")
    if raw is None:
        return None
    header = 0 if raw[:4] == b"open" else None
    return pd.read_csv(io.BytesIO(raw), header=header, names=KCOLS)


def month_funding(sym, m):
    raw = fetch(f"data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{m}.zip")
    return None if raw is None else pd.read_csv(io.BytesIO(raw))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--start", default="2024-06"); a.add_argument("--end", default="2026-11")
    a.add_argument("--symbols", nargs="*")
    a = a.parse_args()
    cfg = load_config()
    out = Path(cfg["data_dir"]); out.mkdir(parents=True, exist_ok=True)
    months = [str(p) for p in pd.period_range(a.start, a.end, freq="M")]
    for sym in a.symbols or cfg["symbols"]:
        with ThreadPoolExecutor(8) as ex:
            ks = [d for d in ex.map(lambda m: month_klines(sym, m), months) if d is not None]
            fs = [d for d in ex.map(lambda m: month_funding(sym, m), months) if d is not None]
        if not ks:
            print(sym, "không có dữ liệu"); continue
        k = pd.concat(ks).drop(columns="ignore").drop_duplicates("open_time").sort_values("open_time")
        k.to_parquet(out / f"{sym}_15m.parquet", index=False)
        if fs:
            f = pd.concat(fs).sort_values("calc_time")[["calc_time", "last_funding_rate"]]
            f.to_parquet(out / f"{sym}_funding.parquet", index=False)
        gaps = int((k.open_time.diff().dropna() != 900_000).sum())
        print(f"{sym}: {len(k)} nến, {len(ks)}/{len(months)} tháng, {gaps} khoảng trống")


if __name__ == "__main__":
    main()
