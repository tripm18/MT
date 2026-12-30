"""Tiện ích backtest: nạp dự đoán, chạy bộ máy, tính số liệu."""
from pathlib import Path
import numpy as np
from . import engine as E
from .data import DAY, day_sec, day_str

CAPITAL = 1000.


def load_range(start, end, root="work/pred"):
    days = [day_str(t) for t in range(day_sec(start), day_sec(end) + 1, DAY)]
    z0 = np.load(Path(root) / f"{days[0]}.npz")
    B = np.empty((len(days) * DAY,) + z0["B"].shape[1:])
    P = np.empty((len(days) * DAY,) + z0["P"].shape[1:], np.float64)
    for k, d in enumerate(days):
        z = np.load(Path(root) / f"{d}.npz")
        B[k * DAY:(k + 1) * DAY], P[k * DAY:(k + 1) * DAY] = z["B"], z["P"]
    return day_sec(start), B, P


def simulate(t0, B, P, params):
    st, ac = E.new_state(B.shape[1], CAPITAL)
    out, eq = np.zeros((2_000_000, 12)), np.zeros(len(B) // 60)
    no = E.run(st, ac, t0, B, P, params.array(), out, 0, eq)
    assert no < len(out)
    return out[:no], eq, ac


def stats(tr, eq, ac):
    days = len(eq) / 1440
    d = np.concatenate([[CAPITAL], eq[1439::1440]])
    r = np.diff(d) / d[:-1]
    peak = np.maximum.accumulate(np.maximum(eq, CAPITAL))
    s = dict(ret=eq[-1] / CAPITAL - 1, dd=float((eq / peak - 1).min()), trades=len(tr),
             per_day=len(tr) / days, sharpe=float(r.mean() / r.std() * 365 ** .5) if r.std() > 0 else 0.,
             halted=bool(ac[E.HALTED]))
    if len(tr):
        n, g, f, net = tr[:, 6], tr[:, 7], tr[:, 8], tr[:, 9]
        s |= dict(win=float((net > 0).mean()), gross_bp=float(g.sum() / n.sum() * 1e4),
                  fee_bp=float(f.sum() / n.sum() * 1e4), net_bp=float(net.sum() / n.sum() * 1e4),
                  pf=float(net[net > 0].sum() / max(-net[net < 0].sum(), 1e-9)),
                  hold_s=float(np.median(tr[:, 3] - tr[:, 2])),
                  reasons={k: int((tr[:, 10] == v).sum()) for k, v in
                           dict(sl=1, tp=2, het_gio=3, dao_chieu=4, cau_dao=5).items()})
    return s
