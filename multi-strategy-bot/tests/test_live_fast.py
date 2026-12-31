import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from mbot.live_fast import FastBot
T = pd.Timestamp("2026-01-05 04:00")
class M:
    lo = 99.; fail = False
    def bars(self, s, tf, n, before):
        if self.fail: raise RuntimeError("mạng")
        i = pd.date_range(end=before - pd.Timedelta(minutes=tf), periods=n, freq=f"{tf}min"); return pd.DataFrame(dict(o=100., h=100.5, l=self.lo, c=100., qv=1., tbq=1.), i)
    def funding(self, t): return {}
def make(tmp, m, pred=True):
    b = FastBot(m, None, tmp, lambda *_: None)
    b.predict = lambda t: pd.DataFrame(dict(sym=["BTCUSDT", "ETHUSDT"], px=100., d50_240=[1., -1.], atr60=2., atr240=4., L_giu_vua=.3, S_giu_vua=0., L_giu_dai=.05, S_giu_dai=0.)) if pred and t == T else None
    return b
def test_order_fill_trend_filter_and_restart(tmp_path):
    m = M(); b = make(tmp_path, m); b.tick(T + pd.Timedelta("3s")); A = b.s["acc"]
    assert [x["sym"] for x in A["giu_vua"]["orders"]] == ["BTCUSDT"] and not A["giu_dai"]["orders"]      # ETH ngược xu hướng 4h; giu_dai dưới ngưỡng
    b = make(tmp_path, m, False); m.fail = True
    with pytest.raises(RuntimeError): b.tick(T + pd.Timedelta("15min"))
    m.fail = False; b.tick(T + pd.Timedelta("15min")); q = b.s["acc"]["giu_vua"]["pos"]["BTCUSDT"]; assert q["ntl"] == pytest.approx(100)      # rủi ro 5 USDT / SL 5%
def test_unfilled_order_expires(tmp_path):
    m = M(); m.lo = 100.; b = make(tmp_path, m); b.tick(T)
    for i in (1, 2): b.tick(T + i * pd.Timedelta("15min"))
    assert not b.s["acc"]["giu_vua"]["orders"] and not b.s["acc"]["giu_vua"]["pos"] and b.s["acc"]["giu_vua"]["eq"] == 1000
