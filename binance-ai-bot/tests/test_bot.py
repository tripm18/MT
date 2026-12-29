import copy, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from aibot.config import load_config
from aibot.engine import Engine, SimBroker
from aibot.exchange import BinanceError, LiveBroker
from aibot.features import BAR_MS, build_features
from aibot.strategy import Position, make_signals
import run_bot


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c["state_dir"] = str(tmp_path)
    c["symbols"] = ["BTCUSDT", "ETHUSDT"]
    c["exit"].update(sl_atr=2.0, tp_atr=[1.0, 2.0, 4.0], tp_frac=[0.4, 0.3, 0.3], trail_atr=1.0, max_hold_bars=48)
    return c


def candles(n=3500, seed=1):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, .003, n)))
    o = np.r_[100, c[:-1]]
    v = r.uniform(100, 200, n)
    t = 1_700_000_100_000 // 86_400_000 * 86_400_000 + np.arange(n) * BAR_MS
    return pd.DataFrame({"open_time": t, "open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * .999,
                         "close": c, "volume": v, "close_time": t + BAR_MS - 1, "quote_volume": v * c, "trades": 10,
                         "taker_buy_base": v * r.uniform(.3, .7, n), "taker_buy_quote": v * c / 2})


def bar(o, h, l, c, atr=1.0):
    return dict(o=o, h=h, l=l, c=c, atr=atr, regime=0)


# ---------- dữ liệu ----------
def test_features_never_look_ahead():
    k, b = candles(), candles(seed=2)
    full = build_features(k, b)
    for cut in (3000, 3001, 3002, 3003):          # mọi vị trí trong một nến 60p
        part = build_features(k[:cut], b[:cut]).iloc[-1]
        pd.testing.assert_series_equal(part, full.iloc[cut - 1], check_names=False)


def test_live_window_matches_full_history():
    k, b = candles(9000), candles(9000, 2)
    a = build_features(k, b).iloc[-1]
    w = build_features(k[-3000:], b[-3000:]).iloc[-1]
    np.testing.assert_allclose(a.astype(float), w.astype(float), rtol=1e-3, atol=1e-3)


# ---------- vị thế ----------
@pytest.mark.parametrize("side", [1, -1])
def test_tp_ladder_and_dynamic_sl(cfg, side):
    cfg["cost"].update(taker=0, maker=0, slippage=0)
    e = Engine(cfg, SimBroker(cfg))
    P = lambda x: 100 + side * x                  # đối xứng long/short
    def B(o, best, worst, c):
        hi, lo = (best, worst) if side > 0 else (worst, best)
        return {"BTCUSDT": bar(P(o), P(hi), P(lo), P(c))}
    e.step(0, B(0, 0, 0, 0), {"BTCUSDT": side}, {"BTCUSDT": 1})
    p = e.positions["BTCUSDT"]
    assert p.sl == P(-2) and [t["price"] for t in p.tps] == [P(1), P(2), P(4)]
    e.step(BAR_MS, B(0, 1.5, -1, 1), {}, {})
    assert p.tp_done(1) and p.left == pytest.approx(.6 * p.qty) and p.sl == P(0)      # hoà vốn
    e.step(2 * BAR_MS, B(1, 3, .5, 2.8), {}, {})
    assert p.tp_done(2) and p.sl == pytest.approx(P(2))                               # bám đỉnh
    e.step(3 * BAR_MS, B(2.8, 2.9, 1.9, 2), {}, {})
    assert not e.positions
    assert e.trades[0]["pnl"] == pytest.approx(p.qty * (.4 * 1 + .3 * 2 + .3 * 2))
    assert e.broker.cash == pytest.approx(cfg["paper_equity"] + e.trades[0]["pnl"])


def test_sl_wins_when_bar_hits_both_and_loss_matches_risk(cfg):
    cfg["cost"].update(taker=0, maker=0, slippage=0)
    e = Engine(cfg, SimBroker(cfg))
    e.step(0, {"BTCUSDT": bar(100, 100, 100, 100)}, {"BTCUSDT": 1}, {"BTCUSDT": 1})
    e.step(BAR_MS, {"BTCUSDT": bar(100, 110, 90, 100)}, {"BTCUSDT": 1}, {"BTCUSDT": 1})
    assert e.trades[0]["exit"] == "SL"
    assert e.trades[0]["pnl"] == pytest.approx(-cfg["paper_equity"] * cfg["risk"]["risk_per_trade"])
    assert not e.positions                         # đang nghỉ sau SL, không vào lại ngay


def test_gap_through_sl_fills_at_open(cfg):
    e = Engine(cfg, SimBroker(cfg))
    e.step(0, {"BTCUSDT": bar(100, 100, 100, 100)}, {"BTCUSDT": 1}, {"BTCUSDT": 1})
    f = e.broker.sync(e.positions["BTCUSDT"], bar(95, 96, 94, 95))
    assert f[0]["price"] == pytest.approx(95 * (1 - cfg["cost"]["slippage"]))


def test_sl_never_loosens(cfg):
    r = np.random.default_rng(0)
    for side in (1, -1):
        p = Position.open("X", side, 100, 1, 1, 0, cfg)
        p.tps[0]["filled"] = p.tps[1]["filled"] = 1
        for x in 100 + np.cumsum(r.normal(0, 1, 200)):
            new = p.next_sl(x + .5, x - .5, cfg)
            assert side * (new - p.sl) >= 0
            p.sl = new


def test_risk_limits(cfg):
    syms = [f"S{i}" for i in range(12)]
    e = Engine(cfg, SimBroker(cfg))
    b = {s: bar(100, 100, 100, 100) for s in syms}
    e.step(0, b, {s: 1 if i < 6 else -1 for i, s in enumerate(syms)}, {s: 1 for s in syms})
    R, ps = cfg["risk"], e.positions.values()
    assert len(ps) <= R["max_positions"] and sum(p.side > 0 for p in ps) <= R["max_same_side"]
    assert sum(p.qty * 100 for p in ps) <= cfg["paper_equity"] * R["max_gross"] * 1.001
    e2 = Engine(cfg, SimBroker(cfg))
    e2.step(0, b, {}, {})
    e2.broker.cash *= 1 - R["daily_loss_limit"] - .001
    e2.step(BAR_MS, b, {"S0": 1}, {"S0": 1})
    assert not e2.positions                        # dừng trong ngày
    e2.broker.cash = cfg["paper_equity"] * (1 - R["max_drawdown_stop"] - .01)
    e2.step(200 * BAR_MS, b, {"S0": 1}, {"S0": 1})
    assert e2.halted and not e2.positions          # cầu dao


def test_signal_needs_30m_agreement_and_regime_gate(cfg):
    cfg["signal"].update(need_with_trend=.9, need_range=.9, need_against_trend=9, need_volatile=9)
    f = pd.DataFrame({"regime": [1, 1, -1, 2, 0, -1, 1], "atr_pct": [.01] * 6 + [.0001]})
    p = pd.DataFrame({"s60": [.95, .95, .95, .95, -.95, -.95, .95], "s30": [.8, -.8, .8, .8, -.8, -.8, .8]})
    assert make_signals(f, p, cfg).tolist() == [1, 0, 0, 0, -1, -1, 0]


# ---------- đặt lệnh trên sàn (sàn giả) ----------
class FakeExchange:
    offset = 0

    def __init__(self):
        self.pos, self.trades, self.orders, self.algos, self.calls = {}, [], {}, {}, []
        self.price, self.n, self.fail_sl, self.unknown_market = 100.0, 0, False, False
        self.k = {}

    def get(self, path, params=None, signed=False):
        return self.call("GET", path, params, signed)

    def klines(self, sym, now, bars=3000):
        d = self.k[sym]
        return d[d.close_time < now].tail(bars).reset_index(drop=True)

    def trade(self, oid, side, q, px, pnl=0.0):
        self.n += 1
        self.trades.append(dict(id=self.n, orderId=oid, side=side, qty=str(q), price=str(px), realizedPnl=str(pnl),
                                commission="0", maker=False, symbol="BTCUSDT"))

    def fill(self, sym, side, q, px, oid):
        old = self.pos.get(sym, 0.0)
        pnl = 0.0 if old * (1 if side == "BUY" else -1) >= 0 else (px - 100) * (1 if old > 0 else -1) * q
        self.pos[sym] = round(old + (q if side == "BUY" else -q), 9)
        self.trade(oid, side, q, px, pnl)

    def call(self, m, path, p=None, signed=False):
        p = p or {}
        self.calls.append((m, path, p))
        if path.endswith("exchangeInfo"):
            fl = [{"filterType": "LOT_SIZE", "stepSize": "0.001"}, {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.001"},
                  {"filterType": "PRICE_FILTER", "tickSize": "0.10"}, {"filterType": "MIN_NOTIONAL", "notional": "5"}]
            return {"symbols": [{"symbol": s, "filters": fl} for s in ("BTCUSDT", "ETHUSDT")]}
        if path.endswith("dual"): return {"dualSidePosition": False}
        if path.endswith("account"): return {"totalMarginBalance": "1000"}
        if path.endswith("positionRisk"): return [{"symbol": s, "positionAmt": str(a)} for s, a in self.pos.items()]
        if path.endswith("userTrades"): return self.trades
        if path.endswith("openAlgoOrders"): return list(self.algos.values())
        if path.endswith("algoOrder"):
            if m == "DELETE": return self.algos.pop(p["clientAlgoId"])
            if self.fail_sl: raise BinanceError(-2021, "Order would immediately trigger.")
            self.algos[p["clientAlgoId"]] = p; return p
        if path.endswith("/order"):
            if m == "GET":
                return next(o for o in self.orders.values() if o["cid"] == p["origClientOrderId"])
            if m == "DELETE": return self.orders.pop(int(p["orderId"]))
            self.n += 1
            o = {"orderId": self.n, "cid": p["newClientOrderId"], "executedQty": "0", "avgPrice": "0", "p": p}
            if p["type"] == "MARKET":
                q = float(p["quantity"])
                if p.get("reduceOnly"): q = min(q, abs(self.pos.get(p["symbol"], 0)))
                self.fill(p["symbol"], p["side"], q, self.price, self.n)
                o |= {"executedQty": str(q), "avgPrice": str(self.price)}
            self.orders[o["orderId"]] = o
            if p["type"] == "MARKET" and self.unknown_market:
                self.unknown_market = False
                raise BinanceError(503, "Unknown error", unknown=True)
            return o
        raise AssertionError(path)


def live(cfg):
    x, logs = FakeExchange(), []
    b = LiveBroker(x, cfg, logs.append)
    return x, b, Engine(cfg, b, logs.append), logs


ENTRY = ({"BTCUSDT": bar(100, 100, 100, 100)}, {"BTCUSDT": 1}, {"BTCUSDT": 1})


def test_live_entry_tp_then_sl_moves_without_gap(cfg):
    x, b, e, _ = live(cfg)
    e.step(0, *ENTRY)
    p = e.positions["BTCUSDT"]
    assert len(x.algos) == 1 and len(p.ref["tp"]) == 3
    assert sum(t["qty"] for t in p.tps) == pytest.approx(x.pos["BTCUSDT"])
    sl = next(iter(x.algos.values()))
    assert sl["triggerPrice"] == "98" and sl["reduceOnly"] == "true" and sl["side"] == "SELL"
    oid = next(o for o, l in p.ref["tp"].items() if l == 1)
    x.fill("BTCUSDT", "SELL", p.tps[0]["qty"], 101.0, int(oid))
    mark = len(x.calls)
    e.step(BAR_MS, {"BTCUSDT": bar(100, 101.2, 100, 101)}, {}, {})
    a = [m for m, path, _ in x.calls[mark:] if path.endswith("algoOrder")]
    assert a == ["POST", "DELETE"] and len(x.algos) == 1                  # đặt mới trước, huỷ cũ sau
    assert p.sl == pytest.approx(100.1) and float(next(iter(x.algos.values()))["quantity"]) == pytest.approx(p.left)
    x.fill("BTCUSDT", "SELL", p.left, 100.1, 999)                         # SL khớp trên sàn
    e.step(2 * BAR_MS, {"BTCUSDT": bar(101, 101, 100, 100.05)}, {}, {})
    assert not e.positions and e.trades[0]["exit"] == "SL" and not x.algos
    assert not [o for o in x.orders.values() if o["p"]["type"] == "LIMIT" and o["orderId"] != int(oid)]


def test_live_closes_position_when_sl_rejected(cfg):
    x, b, e, logs = live(cfg)
    x.fail_sl = True
    e.step(0, *ENTRY)
    assert not e.positions and x.pos["BTCUSDT"] == 0 and any("KHÔNG đặt được SL" in l for l in logs)


def test_live_unknown_status_does_not_double_order(cfg, monkeypatch):
    monkeypatch.setattr("aibot.exchange.time.sleep", lambda *_: None)
    x, b, e, _ = live(cfg)
    x.unknown_market = True
    e.step(0, *ENTRY)
    assert len([1 for m, path, p in x.calls if m == "POST" and p.get("type") == "MARKET"]) == 1
    assert "BTCUSDT" in e.positions


def test_live_leaves_foreign_position_alone(cfg):
    x, b, e, _ = live(cfg)
    x.pos["BTCUSDT"] = 5.0
    e.step(0, *ENTRY)
    assert not e.positions and x.pos["BTCUSDT"] == 5.0


# ---------- vòng chạy ----------
class FakeModel:
    def __init__(self, s): self.s = s
    def predict(self, f):
        return pd.DataFrame({"p30": .6, "p60": .6, "s30": self.s, "s60": self.s}, index=f.index)


def make_bot(cfg, x, broker, s=1.0):
    return run_bot.Bot(cfg, x, broker, FakeModel(s), lambda *_: None)


def test_paper_bot_runs_restarts_and_waits_for_data(cfg):
    x = FakeExchange()
    x.k = {"BTCUSDT": candles(), "ETHUSDT": candles(seed=2)}
    x.call = lambda *a, **k: []
    t = int(x.k["BTCUSDT"].open_time.iloc[3200])
    bot = make_bot(cfg, x, SimBroker(cfg))
    assert bot.tick(t + 1500) and len(bot.eng.positions) == 2
    again = make_bot(cfg, x, SimBroker(cfg))
    assert again.eng.positions.keys() == bot.eng.positions.keys() and again.broker.cash == bot.broker.cash
    n = len(again.eng.trades)
    assert again.tick(t + 1500) and len(again.eng.trades) == n             # không xử lý lại cùng một nến
    assert again.tick(t + 60 * BAR_MS + 1500) and len(again.eng.trades) >= 2     # tắt 15 giờ, chạy bù
    end = int(x.k["BTCUSDT"].open_time.iloc[-1]) + 5 * BAR_MS
    assert again.tick(end) is False


def test_crash_during_entry_is_flattened_on_restart(cfg):
    cfg["mode"] = "testnet"
    x = FakeExchange()
    b = LiveBroker(x, cfg, lambda *_: None)
    bot = make_bot(cfg, x, b)
    b.intent["BTCUSDT"] = {"side": 1, "qty": 2.0}
    bot.save()
    x.pos["BTCUSDT"] = 2.0
    b2 = LiveBroker(x, cfg, lambda *_: None)
    make_bot(cfg, x, b2)
    assert x.pos["BTCUSDT"] == 0 and not b2.intent
    assert json.loads((Path(cfg["state_dir"]) / "testnet.json").read_text())["intent"] == {}
