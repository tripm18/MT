"""Chấm bộ tham số đã chốt. Giai đoạn kiểm tra chỉ dùng để chấm, không quay lại chỉnh."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbot.bt import load_range, simulate, stats
from sbot.engine import Params

DEV, TEST = ("2026-09-01", "2026-11-15"), ("2026-11-16", "2026-12-28")
KEYS = ("h_trade", "edge", "maker_entry", "sl", "tp", "be_at", "trail")


def variants(sets):
    free = dict(taker=0, maker=0, slip=0, stop_slip=0)
    for name, p in sets.items():
        yield name, p
        yield name + "_khong_phi", p | free              # vẫn trả chênh lệch mua/bán
        yield name + "_co_khoa_10", p | dict(max_dd=.10)


def one(a):
    name, kw = a
    tr, eq, ac = simulate(*D, Params(**(dict(max_dd=9) | kw)))
    return name, stats(tr, eq, ac), eq[1439::1440].tolist()


if __name__ == "__main__":
    grid = json.loads(Path("results/dev_grid.json").read_text())
    # lưới đã xếp theo lợi nhuận giảm dần trên giai đoạn phát triển; lấy bộ đứng đầu theo từng mức số lệnh
    sets = {name: next(g for g in grid if g["per_day"] >= k)["params"]
            for name, k in (("kho_tinh", 0), ("hang_ngay", 1), ("lien_tuc", 20))}
    print(sets)
    res = dict(sets=sets)
    for label, rng in (("dev", DEV), ("test", TEST)):
        D = load_range(*rng)
        with ProcessPoolExecutor(4) as ex:
            for name, s, daily in ex.map(one, variants(sets)):
                res[f"{label}_{name}"] = dict(s, daily=daily)
                print(label, name, {k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()}, flush=True)
        del D
    Path("results/final.json").write_text(json.dumps(res, indent=1))
