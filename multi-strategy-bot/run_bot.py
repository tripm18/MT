"""Bot TIỀN GIẢ trên giá thật: python run_bot.py"""
import logging, signal, sys, time
import lightgbm as lgb
from mbot.config import CFG, ROOT
from mbot.live import Binance, Bot, CandleBot, load_models
from mbot.live_fast import FastBot, load_fast
def main():
    (ROOT / "state").mkdir(exist_ok=True); signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / "state/paper.log", encoding="utf-8")])
    m = Binance(); e = CFG["engine"]; cls = {"fast": FastBot, "candle": CandleBot, "strategies": Bot}[e]; f = ROOT / "models"
    bot = cls(m, load_fast(f) if e == "fast" else load_models(f) if e == "candle" else lgb.Booster(model_file=str(f / "model.txt"))); logging.info("Bot chạy, tiền giả, không đặt lệnh thật")
    while True:
        try: bot.tick(m.now())
        except (RuntimeError, KeyError) as e: logging.info(f"LỖI, thử lại sau 15 giây: {e}"); bot = cls(m, bot.model); time.sleep(15); continue
        if "--once" in sys.argv: return
        n = m.now(); time.sleep((n.ceil("15min") - n).total_seconds() + 3)
if __name__ == "__main__": main()
