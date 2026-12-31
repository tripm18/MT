"""Giả lập mọi chiến lược trên mọi coin và khung -> data/trades.parquet"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from mbot.config import CFG, DATA
from mbot.data import load15, resample
from mbot.features import context
from mbot.signals import coin_trades
if __name__ == "__main__":
    ctx = context({s: resample(load15(s), 240) for s in CFG["symbols"]})
    with ProcessPoolExecutor(4) as ex: d = pd.concat(ex.map(coin_trades, CFG["symbols"], [ctx[s] for s in CFG["symbols"]]), ignore_index=True)
    for x in ("candle", "strat", "sym"): d[x] = d[x].astype("category")
    d.to_parquet(DATA / "trades.parquet"); print(len(d), "lệnh")
