"""Chọn tham số CHỈ trên giai đoạn phát triển (06/2025 đến 05/2026)."""
import copy, itertools, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from aibot.config import load_config
from aibot.backtest import load_funding, ms, simulate, stats

cfg = load_config()
cfg["risk"]["max_drawdown_stop"] = 9.0      # tắt cầu dao để so sánh trọn giai đoạn
data, preds = pickle.load(open(Path(cfg["data_dir"]) / "wf.pkl", "rb"))
funding = load_funding(cfg)
EXITS = {"2h": (3.0, [1.5, 3.0, 5.0], 8), "4h": (3.0, [2.0, 4.0, 7.0], 16), "8h": (4.0, [3.0, 6.0, 10.0], 32)}
# ngưỡng (thuận, ngang, ngược, biến động mạnh)
GATES = {"tat_ca": (0, 0, 0, 0), "cam_nguoc": (0, 0, 9, 9), "cam_bien_dong": (0, 0, 0, 9)}


def run(a):
    q, name, gate = a
    c = copy.deepcopy(cfg)
    for k, g in zip(("need_with_trend", "need_range", "need_against_trend", "need_volatile"), GATES[gate]):
        c["signal"][k] = max(q, g)
    c["exit"]["sl_atr"], c["exit"]["tp_atr"], c["exit"]["max_hold_bars"] = EXITS[name]
    cv, tr = simulate(c, data, preds, funding, ms("2025-06-01"), ms("2026-06-01"))
    half = cv[cv.index < ms("2025-12-01")].iloc[-1] / c["paper_equity"] - 1
    return {"q": q, "thoat": name, "loc": gate, **stats(cv, tr, c), "nua_dau_%": round(100 * half, 2)}


if __name__ == "__main__":
    g = list(itertools.product([0.98, 0.99, 0.995, 0.998], EXITS, GATES))
    with ProcessPoolExecutor(4) as ex:
        print(pd.DataFrame(ex.map(run, g)).drop(columns=["long", "short", "sharpe"]).to_string())
