import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd, pytest
from test_core import fake
from mbot.data import resample
from mbot.candle import criteria, pattern, History, outcomes, picks
from mbot.engine import PROFILES as P

@pytest.mark.parametrize("cut", [600, 1400])
def test_criteria_do_not_see_future(cut):
    k = resample(fake(), 240); pd.testing.assert_frame_equal(criteria(k).iloc[:cut], criteria(k.iloc[:cut]))

def test_history_uses_pattern_mean_and_shrinks():
    k = resample(fake(), 240); d = criteria(k).iloc[300:].copy(); d["tf"] = 240; d["c_d50d"] = 1.; d["b_d50d"] = 1.; d["RL"] = 1.; d["RS"] = -1.
    h = History(d)(d); assert np.allclose(h.h_long, 1) and np.allclose(h.h_short, -1) and (h.h_n >= 1).all()
    new = d.iloc[[0]].copy(); new["tf"] = 480; assert History(d)(new).h_n.iloc[0] == 0

def test_outcome_stop_is_minus_one_r():
    x = np.full(50, 100.); lo = x.copy(); lo[5] = 90.; f = np.zeros(50); z = (np.array([3]), np.array([1.]))
    assert outcomes(*z, 1., 16, x, x, lo, x, f, P, 0., 0., 0.)[1][0] == pytest.approx(-1)
    assert np.isnan(outcomes(*z, 1., 16, x, x, x, x, f, P, 0., 0., 0.)[1][0])      # chưa đóng thì không có kết quả

def test_picks_side_and_abstain():
    d = pd.DataFrame(dict(t=0, sym="X", tf=240, atr=1., pL=[.3, .1, .0], pS=[.1, .4, .05])); o = picks(d, [240], [1, -1], .1)
    assert o.side.tolist() == [1, -1] and picks(d, [240], [-1], .1).side.tolist() == [-1]
