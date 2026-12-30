"""Vòng xử lý mỗi nến 15p đóng: cập nhật khớp lệnh, dời SL, thoát, rồi mở lệnh mới."""
import datetime as dt
from .strategy import Position


class SimBroker:
    """Khớp lệnh giả lập, thận trọng: một nến chạm cả SL lẫn TP thì tính là dính SL trước."""

    def __init__(self, cfg):
        self.cost = cfg["cost"]
        self.cash = float(cfg["paper_equity"])

    round_qty = staticmethod(lambda sym, q: q)
    round_px = staticmethod(lambda sym, p: p)

    def equity(self, positions, closes):
        return self.cash + sum(p.side * p.left * (closes[s] - p.entry) for s, p in positions.items())

    def _fill(self, pos, price, qty, kind, maker=False):
        if not maker:
            price *= 1 - pos.side * self.cost["slippage"]
        pnl = pos.side * qty * (price - pos.entry) - qty * price * self.cost["maker" if maker else "taker"]
        self.cash += pnl
        pos.pnl += pnl
        pos.left = max(0.0, pos.left - qty)
        return {"kind": kind, "price": price, "qty": qty}

    def enter(self, sym, side, price, qty, atr, t, cfg, regime):
        px = price * (1 + side * self.cost["slippage"])
        pos = Position.open(sym, side, px, qty, atr, t, cfg, regime)
        fee = qty * px * self.cost["taker"]
        self.cash -= fee
        pos.pnl -= fee
        return pos

    def sync(self, pos, bar):
        s = pos.side
        if s * (bar["o"] - pos.sl) <= 0:                      # mở nến đã vượt SL
            return [self._fill(pos, bar["o"], pos.left, "SL")]
        if s * ((bar["l"] if s > 0 else bar["h"]) - pos.sl) <= 0:
            return [self._fill(pos, pos.sl, pos.left, "SL")]
        fills, far = [], bar["h"] if s > 0 else bar["l"]
        for t in pos.tps:
            if t["filled"] < t["qty"] and s * (far - t["price"]) > 0:   # phải đi QUA giá limit mới tính khớp
                fills.append(self._fill(pos, t["price"], t["qty"], f"TP{t['level']}", maker=True))
                t["filled"] = t["qty"]
        if pos.left < pos.qty * 1e-9:
            pos.left = 0.0
        return fills

    def funding(self, pos, rate, price):
        x = -pos.side * pos.left * price * rate
        self.cash += x
        pos.pnl += x

    def move_sl(self, pos, sl):
        pos.sl = sl

    def close(self, pos, price, kind):
        return [self._fill(pos, price, pos.left, kind)]


class Engine:
    def __init__(self, cfg, broker, log=lambda *_: None, on_change=lambda: None):
        self.cfg, self.broker, self.log, self.on_change = cfg, broker, log, on_change
        self.positions, self.trades, self.cooldown = {}, [], {}
        self.day, self.day_equity, self.peak, self.halted = None, None, 0.0, False

    def _finish(self, pos, t, kind):
        self.positions.pop(pos.symbol, None)
        if kind == "SL" and pos.pnl < 0:
            self.cooldown[pos.symbol] = t + self.cfg["risk"]["cooldown_bars"] * 900_000
        self.trades.append({"symbol": pos.symbol, "side": pos.side, "opened": pos.opened, "closed": t,
                            "entry": pos.entry, "qty": pos.qty, "pnl": pos.pnl, "exit": kind,
                            "bars": pos.bars, "regime": pos.regime,
                            "tp_hit": sum(x["filled"] >= x["qty"] * 0.999 for x in pos.tps)})
        self.log(f"ĐÓNG {pos.symbol} {'LONG' if pos.side > 0 else 'SHORT'} ({kind}) lãi/lỗ {pos.pnl:+.2f} USDT")

    def step(self, t, bars, signals, strength, funding=None):
        """t: open_time của nến vừa đóng. bars[sym] = {o,h,l,c,atr,regime}."""
        cfg, R = self.cfg, self.cfg["risk"]
        # 1) vị thế đang mở
        for sym, pos in list(self.positions.items()):
            bar = bars.get(sym)
            if bar is None:
                continue
            pos.bars += 1
            if funding and sym in funding and hasattr(self.broker, "funding"):
                self.broker.funding(pos, funding[sym], bar["o"])
            fills = self.broker.sync(pos, bar)
            for f in fills:
                self.log(f"KHỚP {sym} {f['kind']} giá {f['price']:.6g} khối lượng {f['qty']:.6g}")
            if pos.left <= 0:
                self._finish(pos, t, fills[-1]["kind"] if fills else "SL")
                self.on_change()
                continue
            flip = cfg["exit"]["exit_on_flip"] and signals.get(sym, 0) == -pos.side
            if flip or pos.bars >= cfg["exit"]["max_hold_bars"]:
                kind = "ĐẢO CHIỀU" if flip else "HẾT GIỜ"
                self.broker.close(pos, bar["c"], kind)
                if pos.left <= 0:
                    self._finish(pos, t, kind)
                self.on_change()
                continue
            sl = pos.next_sl(bar["h"], bar["l"], cfg, lambda p: self.broker.round_px(sym, p))
            if sl != pos.sl:
                if pos.side * (bar["c"] - sl) <= 0:           # giá đã ở sai phía SL mới: đóng luôn
                    self.broker.close(pos, bar["c"], "SL")
                    if pos.left <= 0:
                        self._finish(pos, t, "SL")
                else:
                    self.broker.move_sl(pos, sl)
                self.on_change()
        # 2) giới hạn rủi ro toàn tài khoản
        closes = {s: b["c"] for s, b in bars.items()}
        if any(s not in closes for s in self.positions):
            return None                                        # thiếu giá của vị thế đang mở: không mở thêm
        eq = self.broker.equity(self.positions, closes)
        day = dt.datetime.fromtimestamp((t + 900_000) / 1000, dt.timezone.utc).date().isoformat()
        if day != self.day:
            self.day, self.day_equity = day, eq
        self.peak = max(self.peak, eq)
        if not self.halted and eq < self.peak * (1 - R["max_drawdown_stop"]):
            self.halted = True
            self.log("DỪNG mở lệnh mới: vượt mức sụt giảm vốn tối đa")
        if self.halted or eq < self.day_equity * (1 - R["daily_loss_limit"]) or eq <= 0:
            return eq
        # 3) lệnh mới, tín hiệu mạnh nhất trước
        for sym in sorted((s for s, v in signals.items() if v and s in bars), key=lambda s: -strength[s]):
            side, b = signals[sym], bars[sym]
            if sym in self.positions or self.cooldown.get(sym, 0) > t:
                continue
            if len(self.positions) >= R["max_positions"]:
                break
            if sum(p.side == side for p in self.positions.values()) >= R["max_same_side"]:
                continue
            gross = sum(p.left * closes[s] for s, p in self.positions.items())
            dist = cfg["exit"]["sl_atr"] * b["atr"]
            notional = min(eq * R["risk_per_trade"] / dist * b["c"], eq * R["max_notional_per_pos"],
                           eq * R["max_gross"] - gross)
            qty = self.broker.round_qty(sym, notional / b["c"]) if notional > 0 else 0
            if qty <= 0:
                continue
            pos = self.broker.enter(sym, side, b["c"], qty, b["atr"], t, cfg, b["regime"])
            if pos:
                self.positions[sym] = pos
                self.log(f"MỞ {sym} {'LONG' if side > 0 else 'SHORT'} giá {pos.entry:.6g} SL {pos.sl:.6g} "
                         f"TP {', '.join(format(x['price'], '.6g') for x in pos.tps)}")
                self.on_change()
        return eq
