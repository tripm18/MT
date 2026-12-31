import numpy as np, pandas as pd
from .config import DATA

def load15(sym):
    """Nến 15p liền mạch. Khoảng trống được lấp bằng giá đóng cửa trước đó, khối lượng 0."""
    k = pd.read_parquet(DATA / f"{sym}.parquet")
    k = k.reindex(pd.date_range(k.index[0], k.index[-1], freq="15min"))
    k["c"] = k.c.ffill()
    for x in "ohl": k[x] = k[x].fillna(k.c)
    return k.fillna({"qv": 0, "tbq": 0})

def funding15(sym, index):
    """Funding tại các mốc trả phí. Tháng chưa có dữ liệu dùng mức mặc định 0.01% mỗi 8 giờ."""
    f = pd.read_parquet(DATA / f"{sym}_fund.parquet").r
    out = f.reindex(index).fillna(0.0)
    late = (index > f.index[-1] + pd.Timedelta("1h")) & (index.hour % 8 == 0) & (index.minute == 0)
    out[late] = 1e-4
    return out.to_numpy()

def resample(k, tf):
    """Gộp nến 15p thành khung tf phút, bỏ nến chưa đủ. Chỉ số = giờ MỞ nến (UTC, giống Binance)."""
    if tf == 15: return k
    g = k.resample(f"{tf}min", origin="epoch")
    r = g.agg({"o": "first", "h": "max", "l": "min", "c": "last", "qv": "sum", "tbq": "sum"})
    return r[g.o.count() == tf // 15]
