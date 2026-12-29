"""Backtest cuốn chiếu: mô hình chỉ học quá khứ rồi giao dịch đoạn kế tiếp chưa từng thấy."""
from pathlib import Path
import numpy as np
import pandas as pd
from .engine import Engine, SimBroker
from .model import Predictor
from .strategy import make_signals

DAY = 86_400_000


def ms(s):
    return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


def walk_forward_predictions(data, start, end, step_months=2, train_days=365, log=print):
    edges = [ms(x) for x in pd.date_range(start, end, freq=f"{step_months}MS")]
    parts = {s: [] for s in data}
    for a, b in zip(edges[:-1], edges[1:]):
        m = Predictor.train(data, a - train_days * DAY, a)
        log(pd.Timestamp(a, unit="ms").date(), "số cây:", m.meta["trees"], flush=True)
        for s, f in data.items():
            x = f[(f.open_time >= a) & (f.open_time < b)]
            parts[s].append(m.predict(x))
    return {s: pd.concat(p) for s, p in parts.items()}


def load_funding(cfg):
    out = {}
    for s in cfg["symbols"]:
        p = Path(cfg["data_dir"]) / f"{s}_funding.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            out[s] = dict(zip((d.calc_time // 900_000) * 900_000, d.last_funding_rate))
    return out


def simulate(cfg, data, preds, funding, start=None, end=None, signals=None):
    """signals: thay tín hiệu AI bằng tín hiệu khác (để so sánh)."""
    rows, times = {}, set()
    for s, f in data.items():
        f = f.loc[preds[s].index]
        p = preds[s]
        if start is not None:
            k = (f.open_time >= start) & (f.open_time < end)
            f, p = f[k], p[k]
        sig = make_signals(f, p, cfg) if signals is None else signals[s].loc[f.index].to_numpy()
        ok = f.atr.notna().to_numpy()
        rows[s] = {t: r for t, r, g in zip(f.open_time.to_numpy().tolist(), zip(
            f.o.tolist(), f.h.tolist(), f.l.tolist(), f.c.tolist(), f.atr.tolist(), f.regime.tolist(),
            sig.tolist(), p.s60.abs().tolist()), ok) if g}
        times |= rows[s].keys()
    eng = Engine(cfg, SimBroker(cfg))
    curve = []
    for t in sorted(times):
        bars, sg, st, fd = {}, {}, {}, {}
        for s, r in rows.items():
            x = r.get(t)
            if x is None:
                continue
            bars[s] = dict(o=x[0], h=x[1], l=x[2], c=x[3], atr=x[4], regime=x[5])
            sg[s], st[s] = x[6], x[7]
            fr = funding.get(s, {}).get(t)
            if fr is not None:
                fd[s] = fr
        eq = eng.step(t, bars, sg, st, fd)
        if eq is not None:
            curve.append((t, eq))
    for s, pos in list(eng.positions.items()):               # đóng hết khi kết thúc để tính đủ phí
        eng.broker.close(pos, bars[s]["c"], "KẾT THÚC")
        eng._finish(pos, t, "KẾT THÚC")
    curve.append((t + 900_000, eng.broker.cash))
    return pd.Series(dict(curve)), pd.DataFrame(eng.trades)


def stats(curve, trades, cfg):
    e0 = cfg["paper_equity"]
    daily = curve.groupby(curve.index // DAY).last()
    r = daily.pct_change().fillna(daily.iloc[0] / e0 - 1)
    dd = (curve / curve.cummax().clip(lower=e0) - 1).min()
    n = len(trades)
    d = {"loi_nhuan_%": 100 * (curve.iloc[-1] / e0 - 1), "sut_giam_max_%": 100 * dd,
         "sharpe": float(r.mean() / r.std() * np.sqrt(365)) if r.std() > 0 else 0.0, "so_lenh": n}
    if n:
        w = trades.pnl > 0
        d |= {"ti_le_thang_%": 100 * w.mean(),
              "profit_factor": trades.pnl[w].sum() / max(1e-9, -trades.pnl[~w].sum()),
              "lenh_moi_ngay": n / max(1, len(daily)), "long": int((trades.side > 0).sum()),
              "short": int((trades.side < 0).sum())}
    return {k: round(float(v), 2) for k, v in d.items()}
