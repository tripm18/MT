"""AI dự đoán: hai mô hình LightGBM, xác suất giá TĂNG sau 30 phút và sau 60 phút."""
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from .features import WARMUP, build_features, feature_cols

HORIZONS = {"30": 2, "60": 4}   # số nến 15p
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=2000,
              feature_fraction=0.6, bagging_fraction=0.7, bagging_freq=1, lambda_l2=20.0,
              verbosity=-1, seed=7, deterministic=True, force_row_wise=True)


def load_dataset(cfg):
    """{symbol: bảng nến + đặc trưng + nhãn}. Nhãn nhìn về tương lai và chỉ dùng để huấn luyện/chấm điểm."""
    d = Path(cfg["data_dir"])
    raw = {s: pd.read_parquet(d / f"{s}_15m.parquet") for s in cfg["symbols"]}
    out = {}
    for s, k in raw.items():
        k = k.reset_index(drop=True)
        f = build_features(k, raw["BTCUSDT"])
        f[["o", "h", "l", "c"]] = k[["open", "high", "low", "close"]]
        for tag, n in HORIZONS.items():
            fut = k.close.shift(-n) / k.close - 1
            f[f"y_{tag}"] = np.where(fut.isna() | (fut == 0), np.nan, fut > 0)
        out[s] = f.iloc[WARMUP:].reset_index(drop=True)
    return out


OHLC = {"o", "h", "l", "c"}


def columns(f):
    return [c for c in feature_cols(f) if c not in OHLC and not c.startswith("y_")]


class Predictor:
    def __init__(self, boosters, cols, ranks, meta):
        self.boosters, self.cols, self.ranks, self.meta = boosters, cols, ranks, meta

    @classmethod
    def train(cls, data, start_ms, end_ms):
        """Huấn luyện trên [start, end). Bỏ 4 nến cuối vì nhãn của chúng nhìn qua mốc end."""
        purge = max(HORIZONS.values()) * 900_000
        df = pd.concat([f[(f.open_time >= start_ms) & (f.open_time < end_ms - purge)] for f in data.values()])
        cols = columns(df)
        cut = end_ms - int((end_ms - start_ms) * 0.15)
        boosters, ranks = {}, {}
        for tag in HORIZONS:
            d = df[df[f"y_{tag}"].notna()]
            tr, va = d[d.open_time < cut - purge], d[d.open_time >= cut]
            dtr = lgb.Dataset(tr[cols], tr[f"y_{tag}"])
            b = lgb.train(PARAMS, dtr, 600, valid_sets=[lgb.Dataset(va[cols], va[f"y_{tag}"], reference=dtr)],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
            boosters[tag] = b
            # thang đo độ mạnh: phân vị của |p - 0.5| trên tập kiểm định
            ranks[tag] = np.quantile(np.abs(b.predict(va[cols]) - 0.5), np.linspace(0, 1, 1001)).tolist()
        return cls(boosters, cols, ranks, {"train_start": int(start_ms), "train_end": int(end_ms),
                                           "trees": {k: b.best_iteration for k, b in boosters.items()}})

    def predict(self, f):
        """Trả về p30, p60 và độ mạnh có dấu s30, s60 trong [-1, 1] (dương = tăng)."""
        out = pd.DataFrame(index=f.index)
        for tag, b in self.boosters.items():
            p = b.predict(f[self.cols])
            rank = np.interp(np.abs(p - 0.5), self.ranks[tag], np.linspace(0, 1, 1001))
            out[f"p{tag}"], out[f"s{tag}"] = p, np.sign(p - 0.5) * rank
        return out

    def save(self, folder):
        d = Path(folder); d.mkdir(parents=True, exist_ok=True)
        for tag, b in self.boosters.items():
            b.save_model(str(d / f"model_{tag}m.txt"), num_iteration=b.best_iteration)
        (d / "meta.json").write_text(json.dumps({"cols": self.cols, "ranks": self.ranks, "meta": self.meta}))

    @classmethod
    def load(cls, folder):
        d = Path(folder)
        m = json.loads((d / "meta.json").read_text())
        return cls({t: lgb.Booster(model_file=str(d / f"model_{t}m.txt")) for t in HORIZONS},
                   m["cols"], m["ranks"], m["meta"])
