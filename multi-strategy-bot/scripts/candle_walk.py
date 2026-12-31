"""AI cuốn chiếu nửa năm một lần trên từng nến. Mặc định 2022-2025; --final chấm 2026."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp, numpy as np, pandas as pd
from mbot.config import DATA
from mbot.candle import fit, BASE, COLS
final = "--final" in sys.argv; end = "2027-01-01" if final else "2026-01-01"
JOBS = {"pL": ("RL", COLS), "pS": ("RS", COLS), "pUp": ("up", COLS)}
def job(a):
    q, n = a; tr = d[d.tx < q]; te = np.flatnonzero((d.t >= q) & (d.t < q + pd.DateOffset(months=6))); y, c = JOBS[n]
    return te, n, fit(tr, c, y).predict(d.iloc[te][c])
if __name__ == "__main__":
    d = pd.read_parquet(DATA / "candles.parquet"); d = d[d.t < end].reset_index(drop=True); P = {n: np.full(len(d), np.nan, np.float32) for n in JOBS}
    qs = pd.date_range("2026-01-01" if final else "2022-01-01", end, freq="6MS", inclusive="left")
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as ex:
        for te, n, v in ex.map(job, [(q, n) for q in reversed(qs) for n in JOBS]): P[n][te] = v
    d = d.assign(**P); d = d[d.pL.notna()]
    d[["t", "tx", "sym", "tf", "atr", "RL", "RS", "up", "h_long", "h_short", "h_n", *JOBS]].to_parquet(DATA / ("cscored_final.parquet" if final else "cscored.parquet"))
