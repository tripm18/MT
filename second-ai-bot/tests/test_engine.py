import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbot import engine as E
from sbot.data import DAY, to_grid
from sbot.features import WARMUP, build, rmax, target
import polars as pl


def sim(prices, pred, n=1, **kw):
    """prices: list (bid, high, low); ask = bid + 0.1"""
    kw = dict(h_trade=1, edge=5, confirm=0, maker_entry=0, slip=0, stop_slip=0, taker=0, maker=0,
              sl=1, tp=2, risk=.0025, cooldown=0, max_lev=10, max_gross=100, max_same=9) | kw
    P = E.Params(**kw).array()
    T = len(prices)
    bars, pr = np.zeros((T, n, 7)), np.zeros((T, n, 4))
    for k, (b, h, l) in enumerate(prices):
        bars[k, :] = [b, b + .1, h, l, 0, 10 / np.sqrt(60), 1]         # D = 10bp
        pr[k, :, 1] = pred[k]
    st, ac = E.new_state(n, 1000.)
    out, eqs = np.zeros((5000, 12)), np.zeros(T // 60 + 1)
    no = E.run(st, ac, 0, bars, pr, P, out, 0, eqs)
    return st, ac, out[:no]


flat = (1000., 1000.1, 1000.)


def test_taker_fills_next_second_not_same():
    px = [flat, (1001., 1001.1, 1001.), flat]
    st, *_ = sim(px, [9, 9, 9])
    assert st[0, E.ENTRY] == pytest.approx(1001.1) and st[0, E.OPENED] == 1


def test_stop_loss_costs_risk_budget():
    px = [flat, flat, flat, (998., 1000., 998.), flat]
    _, ac, tr = sim(px, [9, 9, 9, 0, 0])
    assert tr[0, 10] == E.R_STOP
    # thiết kế mất 2.5; giá nhảy qua SL nên mất nhiều hơn một chút, khớp ở bid thật
    assert tr[0, 5] == 998. and -6 < ac[E.CASH] - 1000 < -2.5


def test_stop_checked_before_tp():
    _, _, tr = sim([flat, flat, (1000., 1010., 990.), flat], [9, 9, 9, 9])
    assert tr[0, 10] == E.R_STOP


def test_maker_needs_trade_through():
    touch, thru = (1000., 1000.1, 1000.), (999.9, 1000.1, 999.9)
    st, *_ = sim([flat] + [touch] * 5, [9] * 6, maker_entry=1)
    assert st[0, E.QTY] == 0
    st, *_ = sim([flat, touch, touch, thru], [9] * 4, maker_entry=1)
    assert st[0, E.QTY] > 0 and st[0, E.ENTRY] == 1000.


def test_post_only_rejected_when_crossing():
    st, *_ = sim([flat, (999., 999.1, 999.), (998., 999., 998.)], [9, 9, 0], maker_entry=1)
    assert st[0, E.QTY] == 0


def test_dynamic_stop_only_tightens():
    up = [flat, flat] + [(1000. + .2 * k,) * 3 for k in range(1, 9)]
    st, *_ = sim(up, [9] * len(up), tp=50)
    s1 = st[0, E.STOP]
    assert s1 > st[0, E.ENTRY]
    st, *_ = sim(up + [(1001.2,) * 3], [9] * (len(up) + 1), tp=50)
    assert st[0, E.STOP] == s1


def test_daily_loss_stops_trading_until_next_day():
    crash = [flat, flat] + [(900., 900.1, 900.)] * 300
    _, ac, tr = sim(crash, [9] * len(crash), risk=.02)
    assert len(tr) == 1 and ac[E.HALT_DAY] == 0


def test_drawdown_halts_for_good():
    crash = [flat, flat] + [(900., 900.1, 900.)] * 10
    st, ac, tr = sim(crash, [9] * len(crash), risk=.05, day_loss=.9)
    assert ac[E.HALTED] == 1 and st[0, E.PSIDE] == 0


def test_same_direction_and_leverage_caps():
    st, *_ = sim([flat] * 4, [9] * 4, n=6, max_same=3, max_lev=.5)
    assert (st[:, E.QTY] != 0).sum() == 3
    assert (np.abs(st[:, E.QTY]) * 1000.1 <= 500.1).all()


def test_fees_and_equity_reconcile():
    rng = np.random.default_rng(1)
    b = 1000 * np.exp(np.cumsum(rng.normal(0, 2e-4, 5000)))
    px = [(x, x + .3, x - .3) for x in b]
    st, ac, tr = sim(px, rng.normal(0, 6, 5000), taker=5, maker=2, slip=.5, day_loss=.9, max_dd=.9, streak=999)
    open_fee = st[0, E.FEES] if st[0, E.QTY] != 0 else 0
    assert len(tr) > 20
    assert ac[E.CASH] == pytest.approx(1000 + tr[:, 9].sum() - open_fee, abs=1e-9)


def fake_grids(n, seed=0):
    rng, g = np.random.default_rng(seed), {}
    for s, tick in (("BTCUSDT", .1), ("ETHUSDT", .01)):
        k = np.sort(rng.choice(n, n * 3 // 4, replace=False))
        c = np.round(1000 * np.exp(np.cumsum(rng.normal(0, 1e-4, len(k)))) / tick) * tick
        v = rng.exponential(1e4, len(k))
        buy = rng.random(len(k)) < .5
        g[s] = to_grid(pl.DataFrame(dict(sec=k, close=c, high=c, low=c, vol=v, buy=v * buy, n=np.full(len(k), 5),
                                         nbuy=5 * buy, big=v, ask=np.where(buy, c, -1.), bid=np.where(buy, -1., c))),
                       0, n, tick)
    return g


def test_features_use_no_future_and_match_live_window():
    g = fake_grids(20000)
    k = 15000
    _, full = build(g, 0)
    past = {s: {c: v[k - WARMUP:k] for c, v in q.items()} for s, q in g.items()}
    _, live = build(past, k - WARMUP)
    for s in g:
        assert np.allclose(live[s][0][-1], full[s][0][k - 1], atol=1e-4)


def test_target_alignment():
    mid = np.arange(100) * 1e-4
    y = target(mid, np.ones(100), 10)
    assert y[0] == pytest.approx(10 / np.sqrt(10)) and np.isnan(y[89:]).all() and np.isfinite(y[88])


def test_rmax():
    x = np.random.default_rng(0).normal(size=1000)
    assert np.allclose(rmax(x, 37), pl.Series(x).rolling_max(37, min_samples=1).to_numpy())
