"""Huấn luyện cuốn chiếu rồi dự đoán cho MỌI giây ngoài mẫu.

Mỗi đợt: học TRAIN_DAYS ngày trước ngày bắt đầu, bỏ CAL_DAYS ngày cuối để hiệu chỉnh độ lớn dự
đoán, rồi dự đoán tới đợt kế tiếp. Không dòng nào có nhãn chạm vào đoạn dự đoán.
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbot.data import DAY, SYMBOLS, day_sec, day_str, load
from sbot.features import WARMUP, build, target

HORIZONS = [10, 60, 300, 900]
TRAIN_DAYS, CAL_DAYS, STEP = 50, 10, 30
FOLDS = ["2026-09-01", "2026-09-16", "2026-10-01", "2026-10-16", "2026-11-01", "2026-11-16", "2026-12-01", "2026-12-16"]
PARAMS = dict(objective="huber", alpha=1.5, learning_rate=.04, num_leaves=31, min_data_in_leaf=2000,
              feature_fraction=.6, bagging_fraction=.6, bagging_freq=1, lambda_l2=20, max_bin=63,
              verbose=-1, seed=7)
ROUNDS = 150
W = Path("work")


def day_features(day, tail=0):
    t0 = day_sec(day)
    grids = {s: load("data", s, t0 - WARMUP, t0 + DAY + tail) for s in SYMBOLS}
    names, f = build(grids, t0 - WARMUP)
    return names, grids, f


def sample(day):
    """Mẫu huấn luyện của một ngày: một dòng mỗi STEP giây, pha ngẫu nhiên theo ngày và coin."""
    out = W / "samples" / f"{day}.npz"
    if out.exists():
        return
    tail = max(HORIZONS) + 2
    last = not (Path("data/BTCUSDT") / f"{day_str(day_sec(day) + DAY)}.parquet").exists()
    names, _, f = day_features(day, 0 if last else tail)
    rng = np.random.default_rng(day_sec(day))
    X, Y = [], []
    for s in SYMBOLS:
        x, mid, sig = f[s]
        i = WARMUP + rng.integers(STEP) + np.arange(DAY // STEP - 1) * STEP
        X.append(x[i])
        Y.append(np.column_stack([np.clip(target(mid, sig, h)[i], -5, 5) for h in HORIZONS]))
    np.savez(out, X=np.vstack(X), Y=np.vstack(Y).astype(np.float32))
    (W / "names.json").write_text(json.dumps(names))


def train(start):
    t = day_sec(start)
    days = [day_str(t - DAY * k) for k in range(TRAIN_DAYS, 0, -1)]
    z = [np.load(W / "samples" / f"{d}.npz") for d in days]
    # nhãn dài nhất 15 phút: ngày cuối trước điểm cắt bỏ các dòng có nhãn vượt nửa đêm
    keep = DAY // STEP - 1
    cut = keep - (max(HORIZONS) + 2) // STEP - 2
    mask = np.tile(np.arange(keep) < cut, len(SYMBOLS))
    X, Y = [a["X"] for a in z], [a["Y"] for a in z]
    for i in (TRAIN_DAYS - 1, TRAIN_DAYS - CAL_DAYS - 1):
        X[i], Y[i] = X[i][mask], Y[i][mask]
    k = TRAIN_DAYS - CAL_DAYS
    Xt, Yt, Xc, Yc = np.vstack(X[:k]), np.vstack(Y[:k]), np.vstack(X[k:]), np.vstack(Y[k:])
    names = json.loads((W / "names.json").read_text())
    cal, info = {}, {}
    for j, h in enumerate(HORIZONS):
        ok = np.isfinite(Yt[:, j])
        if h >= 300:                                       # nhãn chồng lấn nhiều: lấy thưa gấp đôi, không mất thông tin
            ok &= np.arange(len(ok)) % 2 == 0
        m = lgb.train(PARAMS | {"num_threads": 4}, lgb.Dataset(Xt[ok], Yt[ok, j], feature_name=names), ROUNDS)
        m.save_model(W / "models" / f"{start}_{h}.txt")
        p, y = m.predict(Xc), Yc[:, j]
        ok = np.isfinite(y)
        cal[h] = float(np.clip((p[ok] * y[ok]).sum() / (p[ok] ** 2).sum(), 0, 1.5))   # hệ số co, qua gốc
        info[h] = round(float(np.corrcoef(p[ok], y[ok])[0, 1]), 4)
        g = m.feature_importance("gain")
        info[f"top{h}"] = [names[i] for i in np.argsort(-g)[:8]]
    (W / "models" / f"{start}.json").write_text(json.dumps(cal))
    print(start, "hiệu chỉnh", {k: round(v, 2) for k, v in cal.items()}, "tương quan", info, flush=True)


_m = {}


def predict(a):
    """Dự đoán kỳ vọng lợi suất (bp) cho từng giây của một ngày, lưu kèm giá để backtest."""
    day, start = a
    out = W / "pred" / f"{day}.npz"
    if out.exists():
        return
    if start not in _m:
        _m.clear()
        _m[start] = ([lgb.Booster(model_file=W / "models" / f"{start}_{h}.txt") for h in HORIZONS],
                     json.loads((W / "models" / f"{start}.json").read_text()))
    ms, cal = _m[start]
    _, grids, f = day_features(day)
    P = np.empty((DAY, len(SYMBOLS), len(HORIZONS)), np.float32)
    B = np.empty((DAY, len(SYMBOLS), 7))
    for i, s in enumerate(SYMBOLS):
        x, mid, sig = f[s]
        x, sg = x[WARMUP:], sig[WARMUP:]
        for j, h in enumerate(HORIZONS):
            P[:, i, j] = ms[j].predict(x, num_threads=1) * cal[str(h)] * sg * np.sqrt(h)
        g = grids[s]
        r60 = f[s][0][WARMUP:, NAMES.index("sr60")]
        B[:, i] = np.column_stack([g[c][WARMUP:] for c in ("bid", "ask", "high", "low", "stale")] + [sg, r60])
    np.savez(out, P=P, B=B)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sample", "train", "predict", "all"], default="all")
    ap.add_argument("--end", default="2026-12-28")
    a = ap.parse_args()
    for d in ("samples", "models", "pred"):
        (W / d).mkdir(parents=True, exist_ok=True)
    end, first = day_sec(a.end), day_sec(FOLDS[0]) - TRAIN_DAYS * DAY
    t = time.time()
    if a.stage in ("sample", "all"):
        with ProcessPoolExecutor(4) as ex:
            list(ex.map(sample, [day_str(x) for x in range(first, end + 1, DAY)]))
        print("mẫu xong", round(time.time() - t), "s", flush=True)
    if a.stage in ("train", "all"):
        for s in FOLDS:
            train(s)
        print("huấn luyện xong", round(time.time() - t), "s", flush=True)
    if a.stage in ("predict", "all"):
        NAMES = json.loads((W / "names.json").read_text())
        starts = [day_sec(s) for s in FOLDS]
        jobs = [(day_str(x), day_str(max(s for s in starts if s <= x))) for x in range(starts[0], end + 1, DAY)]
        with ProcessPoolExecutor(4) as ex:                  # fork: tiến trình con thấy NAMES
            list(ex.map(predict, jobs))
        print("dự đoán xong", round(time.time() - t), "s", flush=True)
