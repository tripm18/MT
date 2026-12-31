"""Mô hình cho bot vào lệnh 30p: python scripts/fast_train.py [học tới năm, bỏ trống = tất cả] [thư mục]"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).parent))
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp, numpy as np, pandas as pd, lightgbm as lgb
from mbot.config import CFG, DATA, ROOT
from mbot.fast import PRICE
from fast_walk import PAR
def job(n):
    r = d[n].to_numpy(); tr = np.flatnonzero((d.tx.to_numpy() < end) & ~np.isnan(r)); tr = np.sort(np.random.default_rng(5).choice(tr, min(len(tr), 350000), replace=False))
    lgb.train(PAR, lgb.Dataset(X[tr], r[tr].clip(-1.5, 4)), 120).save_model(str(out / f"fast_{n}.txt"))
if __name__ == "__main__":
    end = np.datetime64(f"{sys.argv[1]}-01-01" if len(sys.argv) > 1 else "2100-01-01"); out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "models"; out.mkdir(exist_ok=True, parents=True)
    N = [f"R{s}M{a['hold_atr']}" for a in CFG["fast"]["accounts"].values() for s in "LS"]
    d = pd.concat([pd.read_parquet(DATA / f"fast_30_{s}.parquet", columns=PRICE + ["tx"] + N) for s in CFG["symbols"]], ignore_index=True); X = d[PRICE].to_numpy(np.float32)
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as ex: list(ex.map(job, N))
    print("đã học tới", d.tx[d.tx < end].max(), N)
