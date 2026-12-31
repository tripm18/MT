"""Bot tiền giả vào lệnh 30p cùng hướng 4h. Mỗi tài khoản giả có mức giữ lệnh riêng. Thứ tự xử lý từng nến 15p giống fast._sim."""
import csv, json, logging
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
from .config import CFG, ROOT
from .engine import PROFILES as P, open_pos, step, SIDE, ENTRY, SL, REM
from .fast import PRICE, THRU, WAIT, assemble, big_block, market_block, first_bar
from .features import context
from .indicators import atr
from .portfolio import size
from .signals import MIN_ATR
HIST, M15 = 1499, pd.Timedelta("15min")

def load_fast(folder): return {a: tuple(lgb.Booster(model_file=str(Path(folder) / f"fast_R{s}M{g['hold_atr']}.txt")) for s in "LS") for a, g in CFG["fast"]["accounts"].items()}

class FastBot:
    def __init__(self, market, model, state=ROOT / "state", log=logging.info):
        self.m, self.model, self.log = market, model, log; self.dir = Path(state); self.dir.mkdir(parents=True, exist_ok=True); self.file = self.dir / "paper_fast.json"; e = float(CFG["paper_equity"])
        new = lambda: dict(cash=e, eq=e, day_eq=e, peak=e, pos={}, orders=[], halted=False)
        self.s = json.loads(self.file.read_text()) if self.file.exists() else dict(last=None, acc={})
        for a in CFG["fast"]["accounts"]: self.s["acc"].setdefault(a, new())
        self.out = []
    def save(self):
        t = self.file.with_suffix(".tmp"); t.write_text(json.dumps(self.s)); t.replace(self.file)
        for name, head, row in self.out:          # chỉ ghi nhật ký sau khi trạng thái đã lưu, để lỗi mạng không ghi trùng
            f = self.dir / name; nw = not f.exists()
            with f.open("a", newline="", encoding="utf-8") as h:
                w = csv.writer(h)
                if nw: w.writerow(head)
                w.writerow(row)
        self.out = []

    def predict(self, now):
        """Bộ tiêu chí của nến 30p vừa đóng ở mọi coin và lãi kỳ vọng của Long/Short cho từng mức giữ."""
        S = CFG["symbols"]; B = {(s, t): self.m.bars(s, t, HIST, now) for s in S for t in (30, 60, 240, 1440)}; c15 = {s: self.m.bars(s, 15, 40, now).c for s in S}
        for s in S:
            if B[s, 30].index[-1] + pd.Timedelta("30min") != now or c15[s].index[-1] + M15 != now: raise RuntimeError(f"{s}: nến chưa sẵn sàng")
            for t in (60, 240, 1440):              # nến khung lớn cuối phải là nến vừa đóng gần nhất
                if B[s, t].index[-1] + pd.Timedelta(minutes=t) != now.floor(f"{t}min"): raise RuntimeError(f"{s}: nến {t}p chưa sẵn sàng")
        ctx = context({s: B[s, 240] for s in S}); mk = market_block(pd.DataFrame(c15)); rows = []
        for s in S:
            k = B[s, 30]; f = assemble(k, 30, [big_block(h, B[s, h]) for h in (60, 240, 1440)], (ctx[s], mk), c15[s]).iloc[[-1]].assign(sym=s, px=k.c.iloc[-1], a30=atr(k).iloc[-1]); rows.append(f)
        d = pd.concat(rows, ignore_index=True); d = d[d.a30 / d.px > MIN_ATR].reset_index(drop=True); X = d[PRICE].to_numpy(np.float32)
        return d[["sym", "px", "d50_240", "atr60", "atr240"]].assign(**{f"{s}_{a}": m.predict(X) for a, ms in self.model.items() for s, m in zip("LS", ms)})

    def bar(self, name, u, b, fund):
        """Một nến 15p đã đóng, mở lúc u: khớp lệnh chờ trước, rồi chạy SL/TP mọi vị thế."""
        A, g, r, c = self.s["acc"][name], CFG["fast"]["accounts"][name], CFG["risk"], CFG["cost"]; new = set(); us = str(u)
        if u.hour == 0 and u.minute == 0: A["day_eq"] = A["eq"]
        for x in sorted(A["orders"], key=lambda z: -z["p"]):
            o, h, l, cl = b[x["sym"]]; sd = x["side"]
            if not ((sd > 0 and l < x["px"] * (1 - THRU)) or (sd < 0 and h > x["px"] * (1 + THRU))): continue
            x["done"] = True; ps = A["pos"]
            if A["halted"] or x["sym"] in ps or A["eq"] <= A["day_eq"] * (1 - r["daily_loss_limit"]) or len(ps) >= r["max_positions"] or sum(q["side"] == sd for q in ps.values()) >= r["max_same_side"]: continue
            v = float(size(A["eq"], x["px"], P[0, 0] * x["atr"], sum(q["ntl"] * q["p"][REM] for q in ps.values()), r["risk_per_trade"], r["max_notional_per_pos"], r["max_gross"]))
            if v < .01 * A["eq"]: continue
            p = open_pos(float(sd), x["px"], x["atr"], 0, g["hold_atr"] // 15, P, 0.0); A["cash"] -= c["maker"] * v; new.add(x["sym"])
            ps[x["sym"]] = dict(p=p.tolist(), ntl=v, pnl=-c["maker"] * v, side=sd, ai=x["p"], t=us); self.log(f"[{name}] MỞ {'LONG' if sd > 0 else 'SHORT'} {x['sym']} {v:.0f} USDT giá {x['px']:.6g} SL {p[SL]:.6g} | AI {x['p']:+.2f}R")
        A["orders"] = [x for x in A["orders"] if not x.get("done") and pd.Timestamp(x["until"]) > u + M15]; mtm = 0.0
        for s in list(A["pos"]):
            q = A["pos"][s]; p = np.array(q["p"]); v = b[s]; f = fund.get(s, 0.0)
            if s in new: v, f = first_bar(p[SIDE], p[ENTRY], *v), 0.0
            k = float(step(p, *v, f, P, c["taker"], c["maker"], c["slippage"]) * q["ntl"]); A["cash"] += k; q["pnl"] += k; q["p"] = p.tolist()
            if p[REM] == 0:
                del A["pos"][s]; self.log(f"[{name}] ĐÓNG {s} {q['pnl']:+.2f} USDT")
                self.out.append(("trades_fast.csv", ["tài khoản", "vào", "ra", "coin", "hướng", "AI_R", "lãi_USDT"], [name, q["t"], str(u + M15), s, q["side"], round(q["ai"], 3), round(q["pnl"], 4)]))
            else: mtm += q["ntl"] * p[REM] * p[SIDE] * (v[3] / p[ENTRY] - 1)
        A["eq"] = A["cash"] + mtm; A["peak"] = max(A["peak"], A["eq"])
        if not A["halted"] and A["eq"] < A["peak"] * (1 - r["max_drawdown_stop"]): A["halted"] = True; self.log(f"[{name}] DỪNG mở lệnh mới: vốn giảm quá giới hạn từ đỉnh")

    def orders(self, d, now):
        for a, g in CFG["fast"]["accounts"].items():
            L, S = d[f"L_{a}"].to_numpy(), d[f"S_{a}"].to_numpy(); txt = []
            for i, x in enumerate(d.itertuples(index=False)):
                sd, p = (1, L[i]) if L[i] >= S[i] else (-1, S[i]); ok = p > g["min_expected_r"] and np.sign(x.d50_240) == sd
                self.out.append(("predictions_fast.csv", ["giờ", "tài khoản", "coin", "xu hướng 4h", "AI long", "AI short", "quyết định"], [str(now), a, x.sym, "tăng" if x.d50_240 > 0 else "giảm", round(L[i], 3), round(S[i], 3), ("LONG" if sd > 0 else "SHORT") if ok else "đứng ngoài"]))
                if ok: self.s["acc"][a]["orders"].append(dict(sym=x.sym, side=sd, p=float(p), px=float(x.px), atr=float(getattr(x, f"atr{g['hold_atr']}")), until=str(now + WAIT * M15))); txt.append(f"{x.sym} {'LONG' if sd > 0 else 'SHORT'} {p:+.2f}R")
            if txt: self.log(f"[{a}] đặt lệnh chờ: " + ", ".join(txt))

    def tick(self, now):
        t = now.floor("15min"); S = self.s; last = pd.Timestamp(S["last"]) if S["last"] else t
        if S["last"] and t <= last: return
        # lấy hết dữ liệu mạng trước rồi mới đổi trạng thái
        d = self.predict(t) if t.minute % 30 == 0 and now - t < pd.Timedelta("10min") else None; steps = list(pd.date_range(last, t - M15, freq=M15)) if last < t else []
        need = {s for A in S["acc"].values() for s in [*A["pos"], *(x["sym"] for x in A["orders"])]}; b = {s: self.m.bars(s, 15, len(steps), t) for s in need} if steps else {}
        if any(len(x) != len(steps) or x.index[0] != last for x in b.values()): raise RuntimeError("nến 15p chưa sẵn sàng")
        fund = {u: self.m.funding(u) for u in steps if u.minute == 0 and u.hour % 4 == 0} if need else {}
        for u in steps:
            z = {s: tuple(x.loc[u, list("ohlc")]) for s, x in b.items()}
            for a in S["acc"]: self.bar(a, u, z, fund.get(u, {}))
        if d is not None: self.orders(d, t)
        S["last"] = str(t); self.save()
        if t.minute == 0:
            for a, A in S["acc"].items(): self.log(f"[{a}] vốn {A['eq']:.2f} USDT, đang mở {len(A['pos'])}: {', '.join(A['pos']) or 'không có'}")
