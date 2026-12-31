"""Tải nến 15p và funding từ kho dữ liệu công khai của Binance vào data/*.parquet"""
import argparse, io, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbot.config import CFG, DATA

BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um"
COLS = "t o h l c v ct qv n tbv tbq x".split()

def get(url):
    for i in range(4):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404: return None
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            raw = z.read(z.namelist()[0])
            head = not raw[:1].isdigit()
            return pd.read_csv(io.BytesIO(raw), header=0 if head else None)
        except requests.RequestException:
            if i == 3: raise

def one(sym, months, days):
    f = [f"{BASE}/monthly/klines/{sym}/15m/{sym}-15m-{m}.zip" for m in months]
    f += [f"{BASE}/daily/klines/{sym}/15m/{sym}-15m-{d}.zip" for d in days]
    parts = [d for d in map(get, f) if d is not None]
    for p in parts: p.columns = COLS
    k = pd.concat(parts)[["t","o","h","l","c","qv","tbq"]].astype(float)
    k["t"] = pd.to_datetime(k.t.astype("int64"), unit="ms")
    k = k.drop_duplicates("t").set_index("t").sort_index()
    k.to_parquet(DATA / f"{sym}.parquet")
    fr = [d.iloc[:, [0, 2]].set_axis(["t","r"], axis=1) for m in months
          if (d := get(f"{BASE}/monthly/fundingRate/{sym}/{sym}-fundingRate-{m}.zip")) is not None]
    fr = pd.concat(fr); fr["t"] = pd.to_datetime(fr.t.astype("int64"), unit="ms").dt.round("15min")
    fr.drop_duplicates("t").set_index("t").sort_index().to_parquet(DATA / f"{sym}_fund.parquet")
    gaps = (k.index.to_series().diff().dropna() != pd.Timedelta("15min")).sum()
    return f"{sym} {len(k)} nến {k.index[0]} -> {k.index[-1]}, khoảng trống: {gaps}"

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--start", default="2020-01"); a.add_argument("--end", required=True, help="tháng đầy đủ cuối, YYYY-MM")
    a.add_argument("--end-day", help="tải thêm dữ liệu ngày tới YYYY-MM-DD")
    a = a.parse_args(); DATA.mkdir(exist_ok=True)
    months = pd.period_range(a.start, a.end, freq="M").astype(str)
    days = [str(d.date()) for d in pd.date_range(pd.Period(a.end, "M").end_time.normalize() + pd.Timedelta("1D"), a.end_day)] if a.end_day else []
    with ThreadPoolExecutor(10) as ex:
        for s in ex.map(lambda s: one(s, months, days), CFG["symbols"]): print(s, flush=True)
