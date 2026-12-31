import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from mbot.data import resample
from mbot.engine import PROFILES as P, open_pos, step, run_trades, REM, SL, STAGE
from mbot.features import frame_features, context, votes
from mbot.signals import frame_signals

def fake(n=40000, seed=0):
    g = np.random.default_rng(seed); c = 100 * np.exp(np.cumsum(g.normal(0, .003, n))); o = np.r_[100, c[:-1]]
    w = np.abs(g.normal(0, .002, (2, n))); q = g.uniform(1e5, 1e6, n)
    return pd.DataFrame({"o": o, "h": np.maximum(o, c) * (1 + w[0]), "l": np.minimum(o, c) * (1 - w[1]), "c": c, "qv": q, "tbq": q * g.uniform(.3, .7, n)},
                        pd.date_range("2024-01-01", periods=n, freq="15min"))

@pytest.mark.parametrize("cut", [700, 1111, 1500])
def test_no_lookahead(cut):
    """Cắt bỏ tương lai không được làm đổi tín hiệu hay đặc trưng của quá khứ."""
    k = resample(fake(), 240); a, b = frame_signals(k), frame_signals(k.iloc[:cut])
    for x in a: assert (a[x][:cut] == b[x]).all(), x
    assert sum(v.sum() for v in b.values()) > 100
    pd.testing.assert_frame_equal(frame_features(k).iloc[:cut], frame_features(k.iloc[:cut]))
    np.testing.assert_array_equal(votes(a, len(k))[0][:cut], votes(b, cut)[0])
    two = {"BTCUSDT": k, "X": resample(fake(seed=1), 240)}
    pd.testing.assert_frame_equal(context(two)["X"].iloc[:cut], context({s: v.iloc[:cut] for s, v in two.items()})["X"])

def test_resample_drops_open_candle():
    k = resample(fake(100), 240); assert len(k) == 6 and k.h.iloc[0] == fake(100).h.iloc[:16].max()

def test_stop_loss_costs_one_r():
    for s in (1., -1.):
        p = open_pos(s, 100., 1., 0, 16, P, 0.); x = 100 - 3 * s
        assert step(p, 100., max(100, x), min(100, x), x, 0., P, 0., 0., 0.) == pytest.approx(-.025); assert p[REM] == 0

def test_gap_through_stop_fills_at_open():
    p = open_pos(1., 100., 1., 0, 16, P, 0.); assert step(p, 90., 91., 89., 90., 0., P, 0., 0., 0.) == pytest.approx(-.10)

def test_sl_first_when_both_touched():
    p = open_pos(1., 100., 1., 0, 16, P, 0.); assert step(p, 100., 110., 90., 100., 0., P, 0., 0., 0.) < 0

def test_tp1_then_breakeven_and_never_loosens():
    p = open_pos(1., 100., 1., 0, 16, P, 0.); g = step(p, 100., 102.5, 100., 102., 0., P, .0005, .0002, 0.)
    assert p[STAGE] == 1 and p[REM] == pytest.approx(.7) and p[SL] >= 100.1 and g > 0
    s = p[SL]; step(p, 102., 102., 101., 101., 0., P, .0005, .0002, 0.); assert p[SL] >= s

def test_funding_sign():
    a, b = (open_pos(s, 100., 5., 0, 16, P, 0.) for s in (1., -1.)); f = lambda p: step(p, 100., 100., 100., 100., .001, P, 0., 0., 0.)
    assert f(a) == pytest.approx(-.001) and f(b) == pytest.approx(.001)

def test_flat_market_costs_only_fees():
    n = 3000; x = np.full(n, 100.)
    t = run_trades(np.array([10]), np.array([1.]), np.array([1.]), 0, 16, x, x, x, x, x * 0, P, .0005, .0002, 0.)
    assert t[0, 2] == pytest.approx(-.001) and t[0, 4] == 0
