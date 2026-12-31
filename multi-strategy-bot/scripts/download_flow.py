"""Open interest, tỉ lệ long/short (5 phút) và premium index 15p -> data/{coin}_flow.parquet, mốc 15p"""
import io, sys, zipfile, threading; from concurrent.futures import ThreadPoolExecutor; from pathlib import Path
import pandas as pd, requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbot.config import CFG, DATA
B = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um"; L = threading.local()
def get(u):
    if not hasattr(L, "s"): L.s = requests.Session()
    for i in range(5):
        try:
            r = L.s.get(u, timeout=30)
            if r.status_code == 404: return None
            r.raise_for_status(); z = zipfile.ZipFile(io.BytesIO(r.content)); return z.read(z.namelist()[0])
        except requests.RequestException:
            if i == 4: raise
def met(a):
    x = get(f"{B}/daily/metrics/{a[0]}/{a[0]}-metrics-{a[1]}.zip")
    if x is None: return None
    d = pd.read_csv(io.BytesIO(x)); d["t"] = pd.to_datetime(d.create_time)
    # số liệu lúc t chỉ dùng được sau t + 5 phút: gán cho mốc 15p kế tiếp cách ít nhất 5 phút
    d["t"] = (d.t + pd.Timedelta("5min")).dt.ceil("15min"); d = d.sort_values("create_time").groupby("t").last()
    return d[["sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]].astype(float).set_axis(["oi", "oiv", "top_n", "top_v", "all_n", "tk"], axis=1)
def prem(a):
    x = get(f"{B}/monthly/premiumIndexKlines/{a[0]}/15m/{a[0]}-15m-{a[1]}.zip")
    if x is None: return None
    d = pd.read_csv(io.BytesIO(x), header=None if x[:1].isdigit() else 0); t = pd.to_datetime(d.iloc[:, 0].astype("int64"), unit="ms") + pd.Timedelta("15min")
    return pd.Series(d.iloc[:, 4].astype(float).to_numpy(), t, name="prem")
if __name__ == "__main__":
    end = sys.argv[1]; days = [str(x.date()) for x in pd.date_range("2020-09-01", end)]; ms = pd.period_range("2020-01", end, freq="M").astype(str)
    with ThreadPoolExecutor(48) as ex:
        for s in CFG["symbols"]:
            m = [x for x in ex.map(met, [(s, d) for d in days]) if x is not None]; p = [x for x in ex.map(prem, [(s, d) for d in ms]) if x is not None]
            m = pd.concat(m); m = m[~m.index.duplicated(keep="last")].sort_index(); p = pd.concat(p); p = p[~p.index.duplicated()].sort_index()
            d = m.join(p, how="outer"); d.to_parquet(DATA / f"{s}_flow.parquet"); print(s, len(d), d.notna().mean().round(2).to_dict(), flush=True)
