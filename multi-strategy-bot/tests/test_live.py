import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from mbot.live import Binance, Bot
from mbot.engine import REM
from mbot.config import CFG

class Http(Binance):
    """Binance giả: 5000 nến, gồm cả nến đang chạy."""
    t0 = pd.Timestamp("2026-01-01")
    def __init__(self): pass
    def get(self, path, **q):
        st = {"15m": 900, "4h": 14400}[q["interval"]] * 1000; z = int(self.t0.timestamp() * 1000); i = np.arange(5000); t = z + i * st
        t = t[t <= q["endTime"]][-q["limit"]:] if "endTime" in q else t[t >= q["startTime"]][:q["limit"]]
        return [[int(x), "1", "3", "0.5", "2", "9", 0, "100", 5, "4", "60", "0"] for x in t]

@pytest.mark.parametrize("tf", [15, 240])
def test_bars_only_closed_and_paged(tf):
    m = Http(); now = m.t0 + pd.Timedelta(minutes=tf) * 4000 + pd.Timedelta("3s"); k = m.bars("X", tf, 3500, now)
    assert len(k) == 3500 and k.index.is_unique and k.index[-1] + pd.Timedelta(minutes=tf) == now.floor("15min")
    assert list(k.iloc[0]) == [1, 3, .5, 2, 100, 60]
    if tf == 15: assert m.open_price("X", now.floor("15min")) == 1

class Flat:
    def __init__(self, px=100.): self.px = px; self.fail = False
    def bars(self, s, tf, n, before):
        if self.fail: raise RuntimeError("mạng")
        i = pd.date_range(end=before - pd.Timedelta(minutes=tf), periods=n, freq=f"{tf}min"); x = np.full(n, self.px)
        return pd.DataFrame(dict(o=x, h=x, l=x, c=x, qv=x, tbq=x), i)
    def funding(self, t): return {}

def bot_with(tmp_path, n=8, side=1):
    b = Bot(Flat(), None, tmp_path, lambda *_: None); t = pd.Timestamp("2026-01-05 04:00")
    d = pd.DataFrame([dict(sym=s, tf=240, candle="raw", strat="donchian", side=side, atr=2., p=.5 - i/100, open=100.) for i, s in enumerate(CFG["symbols"][:n])])
    b.enter(d, t); b.s["last"] = str(t); b.save(); return b, t

def test_limits_and_risk(tmp_path):
    b, _ = bot_with(tmp_path); assert len(b.s["pos"]) == CFG["risk"]["max_same_side"]
    q = next(iter(b.s["pos"].values())); assert q["ntl"] * .05 == pytest.approx(5, rel=.02)     # SL 2.5 ATR = 5% giá, rủi ro 0.5% của 1000

def test_catches_up_stop_after_downtime_and_restores(tmp_path):
    b, t = bot_with(tmp_path, 1); b = Bot(Flat(90.), None, tmp_path, lambda *_: None); assert len(b.s["pos"]) == 1
    b.m.fail = True
    with pytest.raises(RuntimeError): b.tick(t + pd.Timedelta("2h15min"))
    assert len(b.s["pos"]) == 1; b.m.fail = False
    b.tick(t + pd.Timedelta("2h15min")); assert not b.s["pos"] and b.s["eq"] == pytest.approx(1000 - 10.1, abs=.2)
    assert len((tmp_path / "trades.csv").read_text(encoding="utf-8").splitlines()) == 2

def test_daily_loss_and_halt_block_entries(tmp_path):
    for k, v in (("halted", True), ("day_eq", 1100.)):
        b = Bot(Flat(), None, tmp_path / k, lambda *_: None); b.s[k] = v
        b.enter(pd.DataFrame([dict(sym="BTCUSDT", tf=240, candle="raw", strat="donchian", side=1, atr=2., p=.5, open=100.)]), pd.Timestamp("2026-01-05")); assert not b.s["pos"]
