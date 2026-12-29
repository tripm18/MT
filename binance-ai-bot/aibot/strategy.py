"""Luật vào lệnh, vị thế nhiều mức TP với SL động. Dùng chung cho backtest, paper và sàn thật."""
from dataclasses import asdict, dataclass, field
import numpy as np
from .features import RANGE, VOLATILE


def make_signals(f, pred, cfg):
    """+1 long, -1 short, 0 đứng ngoài.

    Hướng do dự đoán 60p quyết định, dự đoán 30p phải đồng thuận. Xu hướng thị trường quyết định
    tín hiệu phải mạnh tới đâu: thuận xu hướng, đi ngang và ngược xu hướng có ngưỡng riêng (ngưỡng > 1 = cấm).
    """
    s, c = cfg["signal"], cfg["cost"]
    s60, s30 = pred.s60.to_numpy(), pred.s30.to_numpy()
    reg = f.regime.to_numpy()
    want = np.sign(s60).astype(int)
    need = np.select([reg == VOLATILE, reg == RANGE, reg == want],
                     [s["need_volatile"], s["need_range"], s["need_with_trend"]], s["need_against_trend"])
    ok = (np.abs(s60) >= need) & (want * s30 >= s["min_strength_30m"])
    round_trip = 2 * (c["taker"] + c["slippage"])
    ok &= f.atr_pct.to_numpy() >= s["min_atr_cost"] * round_trip
    return np.where(ok, want, 0).astype(int)


@dataclass
class Position:
    symbol: str
    side: int            # +1 long, -1 short
    entry: float
    qty: float           # khối lượng ban đầu
    atr: float
    sl: float
    tps: list            # [{"price", "qty", "filled"}]
    opened: int          # open_time (ms) của nến phát tín hiệu
    left: float = 0.0
    bars: int = 0
    best: float = 0.0    # giá thuận lợi nhất từ khi vào
    pnl: float = 0.0     # lãi/lỗ đã chốt, đã trừ phí và funding
    regime: int = 0
    ref: dict = field(default_factory=dict)   # mã lệnh trên sàn

    @classmethod
    def open(cls, symbol, side, entry, qty, atr, opened, cfg, regime=0, round_qty=lambda q: q,
             round_px=lambda p: p):
        e = cfg["exit"]
        tps, rest = [], qty
        for i, (m, fr) in enumerate(zip(e["tp_atr"], e["tp_frac"])):
            q = rest if i == len(e["tp_atr"]) - 1 else min(rest, round_qty(qty * fr))
            rest -= q
            if q > 0:
                tps.append({"price": round_px(entry + side * m * atr), "qty": q, "filled": 0.0, "level": i + 1})
        return cls(symbol, side, entry, qty, atr, round_px(entry - side * e["sl_atr"] * atr), tps, opened,
                   left=qty, best=entry, regime=regime)

    def tp_done(self, level):
        """Mức TP đã khớp đủ. Mức bị bỏ vì khối lượng quá nhỏ tính theo việc giá đã đi tới."""
        for t in self.tps:
            if t["level"] == level:
                return t["filled"] >= t["qty"] * 0.999
        return False

    def next_sl(self, high, low, cfg, round_px=lambda p: p):
        """SL mới sau khi nến đóng. SL chỉ đi theo hướng có lợi, không bao giờ nới ra."""
        self.best = max(self.best, high) if self.side > 0 else min(self.best, low)
        sl = self.sl
        better = max if self.side > 0 else min
        if self.tp_done(1):   # hoà vốn, đã tính phí
            sl = better(sl, self.entry * (1 + self.side * 2 * (cfg["cost"]["taker"] + cfg["cost"]["slippage"])))
        if self.tp_done(2):   # bám theo đỉnh/đáy
            sl = better(sl, self.best - self.side * cfg["exit"]["trail_atr"] * self.atr)
        return better(self.sl, round_px(sl))

    def to_dict(self):
        return asdict(self)
