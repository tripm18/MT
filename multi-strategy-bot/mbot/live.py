"""Bot tiền giả: tín hiệu, AI, quản lý lệnh dùng chung mã với backtest."""
import csv, json, logging, time
from pathlib import Path
import numpy as np, pandas as pd, requests
import lightgbm as lgb
from .candle import COLS, History, criteria, picks
from .config import CFG, ROOT
from .engine import PROFILES as P, accepts, open_pos, step, SIDE, ENTRY, SL, REM
from .features import frame_features, context, votes, finish
from .indicators import atr
from .portfolio import size
from .signals import frame_signals, MIN_ATR
from .strategies import REVERT
M15 = pd.Timedelta("15min"); NAME = {30: "30m", 60: "1h", 120: "2h", 240: "4h", 480: "8h", 15: "15m", 1440: "1d"}
HIST, HIST15 = 1499, 4400           # nến khung vào lệnh; nến 15p để dò lệnh ảo còn mở (khoảng 45 ngày)

class Binance:
    """Chỉ đọc giá công khai. Không có khoá API, không có hàm đặt lệnh."""
    URL = "https://fapi.binance.com"
    def __init__(self): self.s = requests.Session(); self.offset = 0
    def get(self, path, **q):
        for i in range(5):
            try:
                r = self.s.get(self.URL + path, params=q, timeout=15)
                if r.status_code == 451: raise SystemExit("Binance không phục vụ địa điểm của máy này (mã 451).")
                if r.ok: return r.json()
                wait = float(r.headers.get("Retry-After", 2 ** i)) if r.status_code != 418 else 600
            except requests.RequestException: wait = 2 ** i
            time.sleep(wait)
        raise RuntimeError(f"Không gọi được {path}")
    def now(self): return pd.Timestamp(self.get("/fapi/v1/time")["serverTime"], unit="ms")
    def bars(self, sym, tf, n, before):
        """n nến gần nhất đã đóng trước hoặc đúng lúc `before`."""
        rows, end = [], int(before.timestamp() * 1000) - 1
        while len(rows) < n:
            x = self.get("/fapi/v1/klines", symbol=sym, interval=NAME[tf], limit=min(1500, n - len(rows) + 1), endTime=end)
            if not x: break
            rows, end = x + rows, x[0][0] - 1
        d = pd.DataFrame([[r[0], *map(float, (r[1], r[2], r[3], r[4], r[7], r[10]))] for r in rows], columns=["t", "o", "h", "l", "c", "qv", "tbq"])
        d["t"] = pd.to_datetime(d.t, unit="ms"); d = d.drop_duplicates("t").set_index("t").sort_index()
        return d[d.index + pd.Timedelta(minutes=tf) <= before].iloc[-n:]
    def open_price(self, sym, t):
        x = self.get("/fapi/v1/klines", symbol=sym, interval="15m", limit=1, startTime=int(t.timestamp() * 1000))
        if not x: raise RuntimeError(f"{sym}: chưa có nến {t}")
        return float(x[0][1])
    def funding(self, t):
        ms = int(t.timestamp() * 1000); x = self.get("/fapi/v1/fundingRate", startTime=ms, endTime=ms + 60000, limit=1000)
        return {r["symbol"]: float(r["fundingRate"]) for r in x}

class Bot:
    g = CFG["signal"]
    def __init__(self, market, model, state=ROOT / "state", log=logging.info):
        self.m, self.model, self.log = market, model, log; self.dir = Path(state); self.dir.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / "paper.json"; e = float(CFG["paper_equity"])
        self.s = json.loads(self.file.read_text()) if self.file.exists() else dict(cash=e, eq=e, day_eq=e, peak=e, last=None, pos={}, halted=False)
    def save(self):
        t = self.file.with_suffix(".tmp"); t.write_text(json.dumps(self.s)); t.replace(self.file)

    def signals(self, now):
        """Mọi tín hiệu của các khung vừa đóng nến lúc `now`, kèm dự đoán AI, mạnh nhất trước."""
        g, c = self.g, CFG["cost"]
        tfs = [t for t in g["timeframes"] if int(now.timestamp()) % (t * 60) == 0]
        if not tfs: return pd.DataFrame()
        h4 = {s: self.m.bars(s, 240, HIST, now) for s in CFG["symbols"]}; ctx = context(h4); rows = []
        for s in CFG["symbols"]:
            k15 = None
            for tf in tfs:
                k = h4[s] if tf == 240 else self.m.bars(s, tf, HIST, now)
                if k.index[-1] + pd.Timedelta(minutes=tf) != now: raise RuntimeError(f"{s}: nến {tf}p chưa sẵn sàng")
                a = atr(k).to_numpy(); sig = frame_signals(k); hot = [x for x, v in sig.items() if v[-1] and x[2] in g["sides"]]
                if not hot or a[-1] / k.c.iloc[-1] <= MIN_ATR: continue
                if k15 is None: k15 = self.m.bars(s, 15, HIST15, now)
                O, H, L, C = (k15[x].to_numpy() for x in "ohlc"); ent = ((k.index - k15.index[0]) // M15).to_numpy() + tf // 15
                vl, vs = votes(sig, len(k)); f = frame_features(k).iloc[-1].to_dict() | ctx[s].iloc[-1].to_dict()
                for cn, sn, sd in hot:
                    j = np.flatnonzero(sig[cn, sn, sd] & (ent >= 0) & (a / k.c.to_numpy() > MIN_ATR)); pr = int(sn in REVERT)
                    if accepts(ent[j], float(sd), a[j], pr, tf // 15, O, H, L, C, np.zeros(len(O)), P, c["taker"], c["maker"], c["slippage"]):
                        rows.append(f | dict(sym=s, tf=tf, candle=cn, strat=sn, side=sd, atr=a[-1], vl=vl[-1], vs=vs[-1]))
        if not rows: return pd.DataFrame()
        d = pd.DataFrame(rows); d["p"] = self.model.predict(finish(d)); d = d.sort_values("p", ascending=False, kind="stable")
        px = {s: self.m.open_price(s, now) for s in d.sym[d.p > g["min_expected_r"]].unique()}      # gọi mạng xong hết rồi mới đổi trạng thái
        d["open"] = d.sym.map(px); return d

    def advance(self, bar, t, fund):
        """Chạy mọi vị thế qua nến 15p mở lúc t. bar: {coin: (o,h,l,c)}"""
        S, c, mtm = self.s, CFG["cost"], 0.0
        for s in list(S["pos"]):
            q = S["pos"][s]; p = np.array(q["p"]); o, h, l, cl = bar[s]
            g = step(p, o, h, l, cl, fund.get(s, 0.0), P, c["taker"], c["maker"], c["slippage"]) * q["ntl"]
            S["cash"] += g; q["pnl"] += g; q["p"] = p.tolist()
            if p[REM] == 0:
                del S["pos"][s]; self.log(f"ĐÓNG {s} {q['pnl']:+.2f} USDT")
                f = self.dir / "trades.csv"; new = not f.exists()
                with f.open("a", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    if new: w.writerow(["vào", "ra", "coin", "hướng", "khung", "chiến lược", "nến", "AI_R", "lãi_USDT"])
                    w.writerow([q["t"], str(t + M15), s, q["side"], q["tf"], q["strat"], q["candle"], round(q["ai"], 3), round(q["pnl"], 4)])
            else: mtm += q["ntl"] * p[REM] * p[SIDE] * (cl / p[ENTRY] - 1)
        S["eq"] = S["cash"] + mtm; S["peak"] = max(S["peak"], S["eq"])
        if not S["halted"] and S["eq"] < S["peak"] * (1 - CFG["risk"]["max_drawdown_stop"]): S["halted"] = True; self.log("DỪNG mở lệnh mới: vốn giảm quá giới hạn từ đỉnh")

    def enter(self, d, now):
        S, r, c = self.s, CFG["risk"], CFG["cost"]
        for x in d[d.p > self.g["min_expected_r"]].itertuples():
            ps = S["pos"]; sd = float(x.side)
            if S["halted"] or x.sym in ps or S["eq"] <= S["day_eq"] * (1 - r["daily_loss_limit"]) or len(ps) >= r["max_positions"]: continue
            if sum(q["side"] == x.side for q in ps.values()) >= r["max_same_side"]: continue
            pr = int(x.strat in REVERT); o = x.open; gross = sum(q["ntl"] * q["p"][REM] for q in ps.values())
            v = size(S["eq"], o, P[pr, 0] * x.atr, gross, r["risk_per_trade"], r["max_notional_per_pos"], r["max_gross"])
            if v < .01 * S["eq"]: continue
            p = open_pos(sd, o, x.atr, pr, x.tf // 15, P, c["slippage"]); S["cash"] -= c["taker"] * v
            ps[x.sym] = dict(p=p.tolist(), ntl=float(v), pnl=-c["taker"] * float(v), side=int(x.side), tf=int(x.tf), strat=x.strat, candle=x.candle, ai=float(x.p), t=str(now))
            self.log(f"MỞ {'LONG' if sd > 0 else 'SHORT'} {x.sym} {v:.0f} USDT giá {p[ENTRY]:.6g} SL {p[SL]:.6g} | {x.strat}/{x.candle} {NAME[x.tf]} AI {x.p:+.2f}R")

    def tick(self, now):
        """Gọi sau mỗi mốc 15p. Mốc bị lỡ khi bot tắt: chạy bù SL/TP, không mở lệnh bù."""
        t = now.floor("15min"); S = self.s
        if S["last"] and t <= pd.Timestamp(S["last"]): return
        d = self.signals(t) if now - t < pd.Timedelta("10min") else pd.DataFrame()   # lấy trước khi đổi trạng thái
        first = pd.Timestamp(S["last"]) if S["last"] else t; steps = pd.date_range(first, t - M15, freq=M15) if first < t else []
        if len(steps) and S["pos"]:
            b = {s: self.m.bars(s, 15, len(steps), t) for s in S["pos"]}
            if any(len(x) != len(steps) for x in b.values()): raise RuntimeError("nến 15p chưa sẵn sàng")
            funds = {u: self.m.funding(u) for u in steps if u.minute == 0}
        for u in steps:
            if u.hour == 0 and u.minute == 0: S["day_eq"] = S["eq"]
            if S["pos"]: self.advance({s: tuple(b[s].loc[u, list("ohlc")]) for s in S["pos"]}, u, funds.get(u, {}))
        if t.hour == 0 and t.minute == 0: S["day_eq"] = S["eq"]
        S["last"] = str(t)
        if len(d):
            top = d.iloc[0]; self.log(f"{len(d)} tín hiệu, mạnh nhất {top.sym} {'LONG' if top.side > 0 else 'SHORT'} {top.strat} {NAME[top.tf]} AI {top.p:+.2f}R (cần > {CFG['signal']['min_expected_r']})")
            self.enter(d, t)
        self.save()
        if t.minute == 0: self.log(f"Vốn {S['eq']:.2f} USDT, đang mở {len(S['pos'])}: {', '.join(S['pos']) or 'không có'}")

class CandleBot(Bot):
    """Mỗi nến khung vào lệnh vừa đóng: tính bộ tiêu chí, tra lịch sử nến giống nó, AI dự đoán cho Long và Short."""
    g = CFG["candle"]
    def signals(self, now):
        g = self.g; tfs = [t for t in g["timeframes"] if int(now.timestamp()) % (t * 60) == 0]
        if not tfs: return pd.DataFrame()
        h4 = {s: self.m.bars(s, 240, HIST, now) for s in CFG["symbols"]}; ctx = context(h4); rows = []
        for s in CFG["symbols"]:
            for tf in tfs:
                k = h4[s] if tf == 240 else self.m.bars(s, tf, HIST, now)
                if k.index[-1] + pd.Timedelta(minutes=tf) != now: raise RuntimeError(f"{s}: nến {tf}p chưa sẵn sàng")
                a = float(atr(k).iloc[-1])
                if a / k.c.iloc[-1] > MIN_ATR: rows.append(criteria(k).iloc[-1].to_dict() | ctx[s].iloc[-1].to_dict() | dict(sym=s, tf=tf, atr=a, t=now, ltf=np.log2(tf)))
        if not rows: return pd.DataFrame()
        d = pd.DataFrame(rows); M = self.model; d = d.join(M["hist"](d)); X = d[COLS].astype("float32")
        d["pL"], d["pS"], d["pUp"] = M["RL"].predict(X), M["RS"].predict(X), M["up"].predict(X); f = self.dir / "predictions.csv"
        z = d[["t", "sym", "tf", "h_n", "h_long", "h_short", "pL", "pS", "pUp"]].copy(); z[z.columns[3:]] = z[z.columns[3:]].round(4); z["quyết định"] = np.where(d[["pL", "pS"]].max(axis=1) <= g["min_expected_r"], "đứng ngoài", np.where(d.pL >= d.pS, "LONG", "SHORT"))
        z.to_csv(f, mode="a", header=not f.exists(), index=False)
        for x in z.itertuples(index=False): self.log(f"{x.sym:8s} {NAME[x.tf]} | {x.h_n:.0f} nến giống: long {x.h_long:+.2f}R short {x.h_short:+.2f}R | AI: long {x.pL:+.2f}R short {x.pS:+.2f}R, nến sau xanh {x.pUp:.0%} | {x[-1]}")
        o = picks(d, tfs, g["sides"], g["min_expected_r"]).sort_values("p", ascending=False, kind="stable")
        return o.assign(open=o.sym.map({s: self.m.open_price(s, now) for s in o.sym.unique()}))

def load_models(folder):
    f = Path(folder); return {n: lgb.Booster(model_file=str(f / f"candle_{n}.txt")) for n in ("RL", "RS", "up")} | {"hist": History.load(f / "candle_hist.parquet")}
