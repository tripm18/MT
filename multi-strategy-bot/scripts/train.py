"""Huấn luyện mô hình để chạy bot: học mọi lệnh trong data/trades.parquet -> models/model.txt"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from mbot.config import DATA, ROOT
from mbot.features import finish
from mbot.ai import train
end = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.max; out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "models/model.txt"
d = pd.read_parquet(DATA / "trades.parquet"); d = d[(d.strat != "random") & (d.tx < end)].reset_index(drop=True)
m = train(finish(d), d.R.to_numpy()); out.parent.mkdir(exist_ok=True); m.save_model(str(out)); print("đã học", len(d), "lệnh tới", d.tx.max())
