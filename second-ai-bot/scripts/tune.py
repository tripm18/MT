"""So tham số CHỈ trên giai đoạn phát triển. Kết quả ghi ra results/dev_grid.json."""
import itertools, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbot.bt import load_range, simulate, stats
from sbot.engine import Params

DEV = ("2026-09-01", "2026-11-15")
EDGES = {0: (.5, 1, 2, 4), 1: (.5, 1, 2, 4), 2: (1, 2, 4, 8), 3: (1, 2, 4, 8)}
EXITS = [dict(sl=1.5, tp=2., be_at=1., trail=1.), dict(sl=2.5, tp=4., be_at=1.5, trail=1.5),
         dict(sl=3., tp=1.5, be_at=9., trail=9.)]


def grid():
    for h, mk, x in itertools.product(EDGES, (0, 1), range(len(EXITS))):
        for e in EDGES[h]:
            yield dict(h_trade=h, edge=e, maker_entry=mk) | EXITS[x]


def one(kw):
    # tắt khoá 10% để so trọn giai đoạn; mọi luật rủi ro khác vẫn bật
    s = stats(*simulate(*D, Params(max_dd=9, **kw)))
    z = stats(*simulate(*D, Params(max_dd=9, **kw, taker=0, maker=0, slip=0, stop_slip=0)))
    return dict(params=kw, **s, ret_free=z["ret"])


if __name__ == "__main__":
    D = load_range(*DEV)
    with ProcessPoolExecutor(4) as ex:
        r = list(ex.map(one, grid()))
    r.sort(key=lambda x: -x["ret"])
    Path("results/dev_grid.json").write_text(json.dumps(r, indent=1))
    print(len(r), "bộ;", sum(x["ret"] > 0 and x["per_day"] >= 1 for x in r), "bộ có lãi với >= 1 lệnh/ngày")
    for x in r[:12] + r[-6:]:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in x.items() if k not in ("reasons", "sharpe", "halted")})
