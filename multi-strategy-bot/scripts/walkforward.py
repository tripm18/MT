"""AI cuốn chiếu: mỗi quý huấn luyện lại, chỉ học lệnh đã ĐÓNG trước quý đó -> data/scored.parquet
Mặc định dừng ở hết 2025. --final chấm cả 2026."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import pandas as pd, numpy as np
from mbot.config import DATA
from mbot.features import finish
from mbot.ai import train
final = "--final" in sys.argv; end = "2027-01-01" if final else "2026-01-01"

def quarter(q):
    tr = (d.tx < q).to_numpy(); te = np.flatnonzero((d.t >= q) & (d.t < q + pd.DateOffset(months=3)))
    return q, tr.sum(), te, train(X[tr], d.R[tr].to_numpy()).predict(X.iloc[te])

if __name__ == "__main__":
    d = pd.read_parquet(DATA / "trades.parquet"); d = d[(d.strat != "random") & (d.t < end)].reset_index(drop=True)
    X = finish(d); p = np.full(len(d), np.nan, np.float32)
    qs = pd.date_range("2026-01-01" if final else "2022-01-01", end, freq="QS", inclusive="left")
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as ex:      # tiến trình con dùng chung d và X
        for q, n, te, v in ex.map(quarter, qs): p[te] = v; print(q.date(), "học", n, "chấm", len(te), flush=True)
    d["p"] = p; d = d[d.p.notna()]
    d[["ei", "xi", "t", "tx", "sym", "tf", "side", "strat", "candle", "atr", "ret", "R", "Rg", "p"]].to_parquet(
        DATA / ("scored_final.parquet" if final else "scored.parquet"))
