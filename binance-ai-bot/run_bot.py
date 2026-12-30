"""Chạy bot: python run_bot.py  (chế độ lấy từ config.yaml)."""
import json, logging, os, signal, sys, time
from pathlib import Path
import pandas as pd
from aibot.config import load_config
from aibot.engine import Engine, SimBroker
from aibot.exchange import DEMO_URL, LIVE_URL, BinanceError, Client, LiveBroker
from aibot.features import BAR_MS, REGIME_NAME, build_features
from aibot.model import Predictor
from aibot.strategy import Position, make_signals


class Stopper:
    """docker stop gửi SIGTERM: đang chờ thì dừng ngay, đang xử lý nến thì làm xong rồi mới dừng."""

    def __init__(self):
        self.waiting = self.asked = False
        signal.signal(signal.SIGTERM, self.on_signal)

    def on_signal(self, *_):
        self.asked = True
        if self.waiting:
            raise KeyboardInterrupt

    def sleep(self, seconds):
        self.waiting = True
        try:
            if self.asked:
                raise KeyboardInterrupt
            time.sleep(seconds)
        finally:
            self.waiting = False


class Bot:
    def __init__(self, cfg, market, broker, model, log):
        self.cfg, self.market, self.broker, self.model, self.log = cfg, market, broker, model, log
        self.file = Path(cfg["state_dir"]) / f"{cfg['mode']}.json"
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.eng = Engine(cfg, broker, log, self.save)
        self.last = None
        broker.save = self.save
        self.load()

    def save(self):
        e = self.eng
        d = {"last": self.last, "positions": {s: p.to_dict() for s, p in e.positions.items()},
             "cooldown": e.cooldown, "day": e.day, "day_equity": e.day_equity, "peak": e.peak,
             "halted": e.halted, "trades": e.trades[-2000:], "cash": getattr(self.broker, "cash", None),
             "intent": getattr(self.broker, "intent", {})}
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, default=lambda x: x.item()))
        tmp.replace(self.file)

    def load(self):
        if not self.file.exists():
            return
        d, e = json.loads(self.file.read_text()), self.eng
        e.positions = {s: Position(**p) for s, p in d["positions"].items()}
        e.cooldown, e.day, e.day_equity = d["cooldown"], d["day"], d["day_equity"]
        e.peak, e.halted, e.trades, self.last = d["peak"], d["halted"], d["trades"], d["last"]
        if isinstance(self.broker, SimBroker):
            self.broker.cash = d["cash"]
        else:
            self.recover(d.get("intent", {}))
        if e.halted:
            self.log("Bot đang bị khoá vì sụt giảm vốn. Chạy với --reset-halt để mở lại.")

    def recover(self, intent):
        """Bot tắt giữa lúc vào lệnh: vị thế đó có thể chưa có SL nên đóng lại."""
        amounts = self.broker.amounts() if intent else {}
        for sym, x in intent.items():
            amt = amounts.get(sym, 0.0)
            if sym not in self.eng.positions and amt * x["side"] > 0:
                self.log(f"Đóng {sym}: lần chạy trước tắt giữa lúc vào lệnh")
                self.broker.flatten(sym, x["side"], min(abs(amt), x["qty"]))
        self.broker.intent.clear()
        self.save()

    def tick(self, now_ms):
        """Xử lý nến vừa đóng. Trả về False nếu dữ liệu chưa sẵn sàng."""
        t = now_ms // BAR_MS * BAR_MS - BAR_MS
        if self.last is not None and t <= self.last:
            return True
        raw = {s: self.market.klines(s, now_ms) for s in self.cfg["symbols"]}
        if any(k.empty or k.open_time.iloc[-1] != t for k in raw.values()):
            return False
        bars, sig, stg, missed = {}, {}, {}, {}
        for s, k in raw.items():
            f = build_features(k, raw["BTCUSDT"]).iloc[[-1]]
            if not pd.notna(f[["atr", "adx_60", "atr_rank"]]).all(axis=None):
                raise RuntimeError(f"{s}: không đủ lịch sử nến")
            p, r, c = self.model.predict(f), f.iloc[0], k.iloc[-1]
            bars[s] = dict(o=c.open, h=c.high, l=c.low, c=c.close, atr=r.atr, regime=int(r.regime))
            sig[s], stg[s] = int(make_signals(f, p, self.cfg)[0]), abs(p.s60.iloc[0])
            if self.last is not None:
                missed[s] = k[(k.open_time > self.last) & (k.open_time < t)]
            self.log(f"{s:9s} {c.close:<11.6g} {REGIME_NAME[int(r.regime)]:15s} "
                     f"tăng 30p {p.p30.iloc[0]:.1%} 60p {p.p60.iloc[0]:.1%} "
                     f"mạnh {p.s60.iloc[0]:+.3f} {({1: 'LONG', -1: 'SHORT'}).get(sig[s], '')}")
        # Paper: nếu bot bị tắt vài nến, chạy bù để SL/TP giả lập vẫn khớp đúng (không mở lệnh mới)
        if isinstance(self.broker, SimBroker) and self.eng.positions and missed:
            for u in sorted(set().union(*(m.open_time for m in missed.values()))):
                b = {s: dict(o=m.open, h=m.high, l=m.low, c=m.close, atr=bars[s]["atr"], regime=0)
                     for s, d in missed.items() for m in d[d.open_time == u].itertuples()}
                self.eng.step(int(u), b, {}, {}, self.funding(int(u)))
        eq = self.eng.step(t, bars, sig, stg, self.funding(t))
        self.last = t
        self.save()
        if eq is not None:
            self.log(f"Vốn {eq:.2f} USDT, đang mở {len(self.eng.positions)} vị thế, đã đóng {len(self.eng.trades)} lệnh")
        return True

    def funding(self, t):
        """Funding cho chế độ paper; tài khoản thật do sàn tự trừ."""
        if not isinstance(self.broker, SimBroker) or not self.eng.positions or t % 3_600_000:
            return {}
        x = self.market.get("/fapi/v1/fundingRate", {"startTime": t, "endTime": t + BAR_MS - 1, "limit": 1000})
        return {r["symbol"]: float(r["fundingRate"]) for r in x}


def main():
    cfg = load_config()
    Path(cfg["state_dir"]).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(Path(cfg["state_dir"]) / f"{cfg['mode']}.log", encoding="utf-8")])
    log = logging.info
    mode = cfg["mode"]
    market = Client(LIVE_URL)                  # giá luôn lấy từ thị trường thật
    if mode == "paper":
        broker = SimBroker(cfg)
    elif mode in ("testnet", "live"):
        pre = "BINANCE_DEMO" if mode == "testnet" else "BINANCE"
        key, sec = os.getenv(f"{pre}_API_KEY"), os.getenv(f"{pre}_API_SECRET")
        if not key or not sec:
            sys.exit(f"Thiếu biến môi trường {pre}_API_KEY và {pre}_API_SECRET")
        if mode == "live" and os.getenv("CONFIRM_REAL_MONEY") != "TOI_CHAP_NHAN_RUI_RO":
            sys.exit("Chế độ live dùng TIỀN THẬT. Đặt CONFIRM_REAL_MONEY=TOI_CHAP_NHAN_RUI_RO nếu bạn chắc chắn.")
        cl = Client(DEMO_URL if mode == "testnet" else LIVE_URL, key, sec)
        cl.sync_time()
        broker = LiveBroker(cl, cfg, log)
        broker.prepare(cfg["symbols"])
    else:
        sys.exit("mode phải là paper, testnet hoặc live")
    model = Predictor.load(cfg["model_dir"])
    age = (time.time() * 1000 - model.meta["train_end"]) / 86_400_000
    if age > 60:
        log(f"CẢNH BÁO: mô hình học tới {age:.0f} ngày trước, nên huấn luyện lại (scripts/train.py)")
    bot = Bot(cfg, market, broker, model, log)
    if "--reset-halt" in sys.argv:
        bot.eng.halted, bot.eng.peak = False, 0.0
    log(f"Bot chạy chế độ {mode.upper()}")
    stop = Stopper()
    while True:
        try:
            market.sync_time()
            if mode != "paper":
                broker.c.sync_time()
            now = int(time.time() * 1000) + market.offset
            if not bot.tick(now):
                stop.sleep(2)
                continue
        except (BinanceError, RuntimeError) as e:
            log(f"LỖI: {e}")
            if getattr(e, "code", None) == 418:
                stop.sleep(600)
            stop.sleep(15)
            continue
        if "--once" in sys.argv:
            return
        now = int(time.time() * 1000) + market.offset
        stop.sleep((BAR_MS - now % BAR_MS) / 1000 + 1.5)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Đã dừng. Lệnh SL/TP trên sàn (nếu có) vẫn còn hiệu lực.")
