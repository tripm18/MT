"""Tạo dự đoán cuốn chiếu và lưu lại (chạy một lần, backtest đọc lại)."""
import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.metrics import roc_auc_score
import numpy as np, pandas as pd
from aibot.config import load_config
from aibot.model import load_dataset
from aibot.backtest import walk_forward_predictions, ms

cfg = load_config()
data = load_dataset(cfg)
preds = walk_forward_predictions(data, "2025-06-01", "2026-12-01")
pickle.dump((data, preds), open(Path(cfg["data_dir"]) / "wf.pkl", "wb"))
# Chỉ in điểm của giai đoạn phát triển; giai đoạn kiểm tra cuối để dành cho scripts/backtest.py --final
for tag in ("30", "60"):
    y, p = [], []
    for s, f in data.items():
        g = f.loc[preds[s].index]; k = (g.open_time < ms("2026-06-01")) & g[f"y_{tag}"].notna()
        y.append(g[f"y_{tag}"][k]); p.append(preds[s][f"p{tag}"][k])
    y, p = pd.concat(y).astype(int), pd.concat(p)
    top = np.abs(p - .5) >= np.quantile(np.abs(p - .5), .9)
    print(f"{tag}p: AUC {roc_auc_score(y, p):.4f}  đúng hướng {((p > .5) == y).mean():.4f}  "
          f"10% mạnh nhất {((p > .5) == y)[top].mean():.4f}")
