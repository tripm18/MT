"""Mô hình để chạy bot: python scripts/candle_train.py [học tới ngày] [thư mục]"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp, pandas as pd
from mbot.config import DATA, ROOT
from mbot.candle import fit, History, COLS
def job(n): fit(d, COLS, n).save_model(str(out / f"candle_{n}.txt"))
if __name__ == "__main__":
    end = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp("2100-01-01"); out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "models"
    out.mkdir(exist_ok=True, parents=True); d = pd.read_parquet(DATA / "candles.parquet"); d = d[d.tx < end]
    with ProcessPoolExecutor(3, mp_context=mp.get_context("fork")) as ex: list(ex.map(job, ("RL", "RS", "up")))
    History(d).save(out / "candle_hist.parquet"); print("đã học", len(d), "nến tới", d.tx.max())
