"""Huấn luyện mô hình dùng để chạy bot, trên 12 tháng dữ liệu gần nhất."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from aibot.config import load_config
from aibot.model import Predictor, load_dataset

cfg = load_config()
data = load_dataset(cfg)
end = max(int(f.open_time.max()) for f in data.values()) + 900_000
m = Predictor.train(data, end - 365 * 86_400_000, end)
m.save(cfg["model_dir"])
print("Đã lưu mô hình, học tới", pd.Timestamp(end, unit="ms"), m.meta["trees"])
