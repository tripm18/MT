import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd, pytest
from test_core import fake
from mbot import fast
from mbot.data import resample
from mbot.features import context
from mbot.engine import PROFILES as P

def test_limit_fill_needs_trade_through():
    H = np.array([101., 101, 101]); L = np.array([100., 99.999, 99.9]); f = lambda w: fast.fills(np.array([0]), np.array([100.]), 1., H, L, w, 1e-4)[0]
    assert f(2) == -1 and f(3) == 2

def test_fill_bar_ignores_earlier_favourable_move():
    O, H, L, C = (np.array(x, float) for x in ([110, 100], [130, 100], [99, 90], [100, 90])); z = np.zeros(2)
    xi, R = fast.label(np.array([0]), np.array([100.]), np.array([2.]), 1., 16, True, O, H, L, C, z, P, 0., 0., 0.)
    assert xi[0] == 1 and R[0] == pytest.approx(-1)       # đỉnh 130 xảy ra trước khi khớp: không được tính là chốt lời

def test_no_future_in_features(monkeypatch, tmp_path):
    full = fake(30000); cut = 27011; cur = {}
    monkeypatch.setattr(fast, "DATA", tmp_path); monkeypatch.setattr(fast, "load15", lambda s: cur["k"]); monkeypatch.setattr(fast, "funding15", lambda s, ix: np.zeros(len(ix)))
    g = np.random.default_rng(3); fl = pd.DataFrame(np.exp(g.normal(0, .1, (len(full), 7))), full.index, ["oi", "oiv", "top_n", "top_v", "all_n", "tk", "prem"]); out = []
    for k in (full, full.iloc[:cut]):
        cur["k"] = k; fl.loc[:k.index[-1]].to_parquet(tmp_path / "X_flow.parquet"); mk = fast.market_block(pd.DataFrame({'BTCUSDT': k.c}))
        fast.coin_fast(("X", 30, context({"BTCUSDT": resample(k, 240)})["BTCUSDT"], mk)); out.append(pd.read_parquet(tmp_path / "fast_30_X.parquet").set_index("t"))
    a, b = out; b = b[b.index <= full.index[cut - 1]]; assert len(b) > 5000; pd.testing.assert_frame_equal(a.loc[b.index, fast.ALL], b[fast.ALL], check_exact=False, rtol=1e-4, atol=1e-4)

def test_unfilled_orders_never_become_trades():
    n = 400; d = pd.DataFrame(dict(t=pd.date_range("2024-01-01", periods=n, freq="30min"), sym="X", px=100., atr60=1., d50_240=1., pLM60=.5, pSM60=0., RLM60=1., RSM60=1.))
    d["fL"] = np.array([-1, 0, 1, -1] * 100, "int8"); d["fS"] = np.int8(-1); o = fast.pick(d, 30, "M", 60, .1)
    assert len(o) == 200 and set((o.ti - o.t).dt.total_seconds()) == {0, 900}

def test_build_marks_unfilled(monkeypatch, tmp_path):
    k = fake(30000); monkeypatch.setattr(fast, "DATA", tmp_path); monkeypatch.setattr(fast, "load15", lambda s: k); monkeypatch.setattr(fast, "funding15", lambda s, ix: np.zeros(len(ix)))
    pd.DataFrame(1., k.index, ["oi", "oiv", "top_n", "top_v", "all_n", "tk", "prem"]).to_parquet(tmp_path / "X_flow.parquet")
    fast.coin_fast(("X", 30, context({"BTCUSDT": resample(k, 240)})["BTCUSDT"], fast.market_block(pd.DataFrame({"BTCUSDT": k.c})))); f = pd.read_parquet(tmp_path / "fast_30_X.parquet")
    assert set(f.fL) == {-1, 0, 1} == set(f.fS); g = f[f.t < f.t.max() - pd.Timedelta("15D")]; assert (g.RLM60.isna() == (g.fL < 0)).all()
