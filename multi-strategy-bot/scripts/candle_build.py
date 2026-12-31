"""Bộ tiêu chí và kết quả của mọi nến -> data/candles.parquet"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from mbot.config import CFG, DATA
from mbot.data import load15, resample
from mbot.features import context
from mbot.candle import coin_candles, History, HIST
if __name__ == "__main__":
    S = CFG["symbols"]; ctx = context({s: resample(load15(s), 240) for s in S})
    with ProcessPoolExecutor(4) as ex: d = pd.concat(ex.map(coin_candles, S, [ctx[s] for s in S]), ignore_index=True)
    d["sym"] = d.sym.astype("category"); parts = []          # thống kê lịch sử: mỗi nửa năm chỉ dùng nến có kết quả TRƯỚC đó
    for q in pd.date_range("2020-07-01", d.t.max(), freq="6MS"):
        z = d[(d.t >= q) & (d.t < q + pd.DateOffset(months=6))]; tr = d[d.tx < q]
        if len(tr) and len(z): parts.append(History(tr)(z))
    d = d.join(pd.concat(parts)); d.to_parquet(DATA / "candles.parquet"); print(len(d), "nến,", d.groupby("tf").size().to_dict())
