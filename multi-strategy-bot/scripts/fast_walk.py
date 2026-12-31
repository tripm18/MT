"""python scripts/fast_walk.py TF NĂM,NĂM... [all|price] [đích,...]: mỗi năm học lại, chỉ từ nến có kết quả trước năm đó -> data/fs_{tf}_{bộ}_{năm}.parquet"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp, numpy as np, pandas as pd, lightgbm as lgb
from mbot.config import CFG, DATA
from mbot.fast import ALL, PRICE, EXITS
PAR = dict(objective="regression", learning_rate=.04, num_leaves=15, min_data_in_leaf=1500, feature_fraction=.4, bagging_fraction=.5, bagging_freq=1, lambda_l2=50, max_bin=63, seed=7, num_threads=1, verbose=-1)
def job(a):
    y, n = a; r = d[n].to_numpy(); tr = np.flatnonzero((tx < np.datetime64(f"{y}-01-01")) & ~np.isnan(r)); g = np.random.default_rng(5); tr = np.sort(g.choice(tr, min(len(tr), 350000), replace=False))
    te = np.flatnonzero(yr == y); m = lgb.train(PAR, lgb.Dataset(X[tr], r[tr].clip(-1.5, 4)), 120); return y, n, m.predict(X[te]).astype(np.float32), dict(zip(cols, m.feature_importance("gain")))
if __name__ == "__main__":
    tf, ys = int(sys.argv[1]), [int(x) for x in sys.argv[2].split(",")]; st = sys.argv[3] if len(sys.argv) > 3 else "all"; cols = ALL if st == "all" else PRICE
    T = sys.argv[4].split(",") if len(sys.argv) > 4 else [f"R{s}{m}{x}" for x in EXITS for s in "LS" for m in "TM"]
    meta = ["t", "tx", "sym", "px", "atr0", "atr60", "atr120", "atr240", "fL", "fS", "d50_240", "d50_1440", "c_d50d"]
    d = pd.concat([pd.read_parquet(DATA / f"fast_{tf}_{s}.parquet", columns=list(dict.fromkeys(cols + meta + T))) for s in CFG["symbols"]], ignore_index=True)
    X = d[cols].to_numpy(np.float32); d = d[list(dict.fromkeys(meta + T))]; tx = d.tx.to_numpy(); yr = d.t.dt.year.to_numpy(); P = {y: {} for y in ys}; I = []
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as ex:
        for y, n, p, i in ex.map(job, [(y, n) for y in ys for n in T]): P[y]["p" + n[1:]] = p; I.append(i)
    for y in ys: d[yr == y].assign(**P[y]).to_parquet(DATA / f"fs_{tf}_{st}_{y}.parquet")
    s = pd.DataFrame(I).mean(); print(tf, st, "quan trọng nhất:", (s / s.sum() * 100).nlargest(18).round(1).to_dict())
