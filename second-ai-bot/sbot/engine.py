"""Bộ máy giao dịch từng giây: tín hiệu, khớp lệnh, SL động và quản lý rủi ro.

`step` xử lý đúng MỘT giây cho mọi coin. Backtest gọi nó trong vòng lặp; bản chạy trực tiếp
sau này gọi cùng hàm đó mỗi giây, nên hai bên không thể lệch luật.

Trình tự trong giây t (giá là của giây t, tín hiệu là của giây t-1 trở về trước):
  1. khớp lệnh đã gửi ở giây trước  2. SL / TP  3. cầu dao rủi ro  4. thoát  5. gửi lệnh mới
"""
from dataclasses import dataclass, fields
import numpy as np
from numba import njit


@dataclass
class Params:
    # chi phí (bp)
    taker: float = 5.0
    maker: float = 2.0
    slip: float = 0.5            # trượt giá thêm cho lệnh thị trường
    stop_slip: float = 1.0       # trượt giá thêm khi SL kích hoạt
    # tín hiệu
    h_trade: int = 3             # tầm dự đoán để ra quyết định: 0=10s 1=60s 2=300s 3=900s
    edge: float = 5.0            # kỳ vọng tối thiểu (bp) để vào lệnh
    confirm: int = 1             # 1: các tầm ngắn hơn phải cùng hướng
    exit_flip: float = 0.5       # thoát khi dự đoán ngược chiều vượt edge * hệ số này
    maker_entry: int = 1         # 1: đặt limit post-only, 0: lệnh thị trường
    maker_ttl: int = 30          # giây chờ khớp limit rồi huỷ
    # thoát lệnh, tính theo D = biến động kỳ vọng trên tầm dự đoán
    sl: float = 1.5
    tp: float = 2.0
    be_at: float = 1.0           # lời 1D: kéo SL về hoà vốn gồm phí
    trail: float = 1.0           # sau đó bám đỉnh/đáy cách 1D
    hold: float = 2.0            # thoát sau hold * tầm dự đoán
    min_sl: float = 10.0         # SL tối thiểu (bp)
    # rủi ro
    risk: float = 0.0025         # vốn mất nếu dính SL
    max_lev: float = 1.0         # giá trị vị thế tối đa mỗi coin / vốn
    max_gross: float = 3.0       # tổng giá trị vị thế / vốn
    max_same: int = 3            # số vị thế cùng chiều (các coin chạy cùng nhau)
    day_loss: float = 0.02       # lỗ trong ngày: đóng hết, nghỉ tới 0h UTC
    max_dd: float = 0.10         # sụt từ đỉnh: đóng hết, khoá hẳn tới khi mở tay
    streak: int = 4              # thua liên tiếp ở một coin
    streak_pause: int = 3600
    cooldown: int = 60           # nghỉ sau mỗi lệnh (giây)
    max_stale: int = 10          # không có giao dịch quá số giây này: không vào lệnh
    max_spike: float = 4.0       # biến động 60s / 30 phút vượt mức này: không vào lệnh

    def array(self):
        return np.array([float(getattr(self, f.name)) for f in fields(self)])


for _i, _f in enumerate(fields(Params)):
    globals()["K_" + _f.name] = _i
HSEC = np.array([10, 60, 300, 900])

# trạng thái mỗi coin
(QTY, ENTRY, STOP, TP, OPENED, BEST, DIST, PSIDE, PPX, PUNTIL, PNOT, PDIST, WAIT, LOSSES,
 FEES, EXITREQ, NS) = range(17)
# trạng thái tài khoản
CASH, DAY0, PEAK, HALT_DAY, HALTED, CURDAY, NA = range(7)
BID, ASK, HIGH, LOW, STALE, SIG, SPIKE = range(7)
R_STOP, R_TP, R_TIME, R_FLIP, R_RISK = 1, 2, 3, 4, 5


def new_state(n, capital):
    st, ac = np.zeros((n, NS)), np.zeros(NA)
    ac[CASH] = ac[DAY0] = ac[PEAK] = capital
    ac[CURDAY] = ac[HALT_DAY] = -1
    return st, ac


@njit(cache=True)
def equity(st, ac, bar):
    e = ac[CASH]
    for i in range(len(st)):
        q = st[i, QTY]
        if q != 0:
            e += q * ((bar[i, BID] if q > 0 else bar[i, ASK]) - st[i, ENTRY])
    return e


@njit(cache=True)
def _close(st, ac, i, px, fee_bp, reason, t, P, out, no):
    s = st[i]
    q = s[QTY]
    fee = abs(q) * px * fee_bp * 1e-4
    gross = q * (px - s[ENTRY])
    ac[CASH] += gross - fee
    net = gross - fee - s[FEES]
    notional = abs(q) * s[ENTRY]
    if no < len(out):
        r = out[no]
        r[0], r[1], r[2], r[3], r[4], r[5] = i, np.sign(q), s[OPENED], t, s[ENTRY], px
        r[6], r[7], r[8], r[9], r[10], r[11] = notional, gross, s[FEES] + fee, net, reason, s[DIST]
    s[LOSSES] = s[LOSSES] + 1 if net < 0 else 0
    s[WAIT] = t + P[K_cooldown]
    if s[LOSSES] >= P[K_streak]:
        s[WAIT] = t + P[K_streak_pause]
        s[LOSSES] = 0
    s[QTY] = s[EXITREQ] = s[PSIDE] = 0
    return no + 1


@njit(cache=True)
def _open(st, ac, i, px, fee_bp, t, P):
    s = st[i]
    side = s[PSIDE]
    s[QTY] = side * s[PNOT] / px
    s[FEES] = s[PNOT] * fee_bp * 1e-4
    ac[CASH] -= s[FEES]
    s[ENTRY] = s[BEST] = px
    s[DIST] = s[PDIST]
    s[STOP] = px * (1 - side * max(P[K_sl] * s[DIST], P[K_min_sl]) * 1e-4)
    s[TP] = px * (1 + side * P[K_tp] * s[DIST] * 1e-4)
    s[OPENED] = t
    s[PSIDE] = 0


@njit(cache=True)
def step(st, ac, t, bar, pred, P, out, no):
    """bar[coin, (bid,ask,high,low,stale,sig,spike)] của giây t; pred[coin, tầm] (bp) tính ở cuối giây t."""
    n = len(st)
    day = t // 86400
    if day != ac[CURDAY]:
        ac[CURDAY] = day
        ac[DAY0] = equity(st, ac, bar)
    slip, h = P[K_slip] * 1e-4, HSEC[int(P[K_h_trade])]
    for i in range(n):
        s, b = st[i], bar[i]
        # 1. lệnh thoát thị trường đã gửi ở giây trước
        if s[QTY] != 0 and s[EXITREQ] != 0:
            px = b[BID] * (1 - slip) if s[QTY] > 0 else b[ASK] * (1 + slip)
            no = _close(st, ac, i, px, P[K_taker], s[EXITREQ], t, P, out, no)
            continue
        # 1b. lệnh vào đang chờ
        if s[PSIDE] != 0:
            side = s[PSIDE]
            if P[K_maker_entry] == 0:
                px = b[ASK] * (1 + slip) if side > 0 else b[BID] * (1 - slip)
                _open(st, ac, i, px, P[K_taker], t, P)
                continue                                    # SL/TP có hiệu lực từ giây sau
            if s[PPX] < 0:                                  # giây đầu: lệnh vừa tới sàn
                s[PPX] = -s[PPX]
                if (side > 0 and b[ASK] <= s[PPX]) or (side < 0 and b[BID] >= s[PPX]):
                    s[PSIDE] = 0                            # post-only bị sàn từ chối
            # chỉ tính khớp khi giá đi XUYÊN QUA mức đặt (coi như đứng cuối hàng chờ)
            elif (side > 0 and b[LOW] < s[PPX]) or (side < 0 and b[HIGH] > s[PPX]):
                px = s[PPX]
                _open(st, ac, i, px, P[K_maker], t, P)
                # giá có thể quét luôn SL trong cùng giây
                if (side > 0 and b[LOW] <= s[STOP]) or (side < 0 and b[HIGH] >= s[STOP]):
                    q = min(s[STOP], b[BID]) if side > 0 else max(s[STOP], b[ASK])
                    no = _close(st, ac, i, q * (1 - side * P[K_stop_slip] * 1e-4), P[K_taker], R_STOP, t, P, out, no)
                continue
            elif t >= s[PUNTIL]:
                s[PSIDE] = 0
        # 2. SL trước, TP sau (giả định xấu nếu cùng một giây)
        if s[QTY] != 0:
            side = np.sign(s[QTY])
            if (side > 0 and b[LOW] <= s[STOP]) or (side < 0 and b[HIGH] >= s[STOP]):
                q = min(s[STOP], b[BID]) if side > 0 else max(s[STOP], b[ASK])
                no = _close(st, ac, i, q * (1 - side * P[K_stop_slip] * 1e-4), P[K_taker], R_STOP, t, P, out, no)
                continue
            if (side > 0 and b[HIGH] > s[TP]) or (side < 0 and b[LOW] < s[TP]):
                no = _close(st, ac, i, s[TP], P[K_maker], R_TP, t, P, out, no)
                continue
            # SL động: chỉ siết, không bao giờ nới
            ref = b[BID] if side > 0 else b[ASK]
            if side * (ref - s[BEST]) > 0:
                s[BEST] = ref
            gain = side * (s[BEST] / s[ENTRY] - 1) * 1e4
            if gain >= P[K_be_at] * s[DIST]:
                be = s[ENTRY] * (1 + side * (P[K_taker] * 2 + P[K_stop_slip]) * 1e-4)
                tr = s[BEST] * (1 - side * P[K_trail] * s[DIST] * 1e-4)
                new = max(be, tr) if side > 0 else min(be, tr)
                if side * (ref - new) > 0 and side * (new - s[STOP]) > 0:
                    s[STOP] = new
    # 3. cầu dao
    eq = equity(st, ac, bar)
    ac[PEAK] = max(ac[PEAK], eq)
    if eq <= ac[DAY0] * (1 - P[K_day_loss]):
        ac[HALT_DAY] = day
    if eq <= ac[PEAK] * (1 - P[K_max_dd]):
        ac[HALTED] = 1
    blocked = ac[HALTED] != 0 or ac[HALT_DAY] == day
    gross, longs, shorts = 0., 0, 0
    for i in range(n):
        s = st[i]
        if blocked:
            s[PSIDE] = 0
            if s[QTY] != 0:
                s[EXITREQ] = R_RISK
        side = np.sign(s[QTY]) if s[QTY] != 0 else np.sign(s[PSIDE])
        if side != 0:
            gross += abs(s[QTY]) * bar[i, BID] if s[QTY] != 0 else s[PNOT]
            longs += side > 0
            shorts += side < 0
    if blocked:
        return no, eq
    hi = int(P[K_h_trade])
    for i in range(n):
        s, b = st[i], bar[i]
        e = pred[i, hi]
        # 4. thoát theo AI hoặc hết giờ
        if s[QTY] != 0:
            if -np.sign(s[QTY]) * e >= P[K_edge] * P[K_exit_flip]:
                s[EXITREQ] = R_FLIP
            elif t - s[OPENED] >= P[K_hold] * h:
                s[EXITREQ] = R_TIME
            continue
        # 5. vào lệnh
        side = np.sign(e)
        if s[PSIDE] != 0:
            if side != s[PSIDE] or abs(e) < P[K_edge] * .5:
                s[PSIDE] = 0                                # tín hiệu đã tắt: rút limit
            continue
        if abs(e) < P[K_edge] or t < s[WAIT] or b[STALE] > P[K_max_stale] or b[SPIKE] > P[K_max_spike]:
            continue
        if P[K_confirm] != 0:
            agree = True
            for j in range(hi):
                agree = agree and side * pred[i, j] > 0
            if not agree:
                continue
        if (longs if side > 0 else shorts) >= P[K_max_same]:
            continue
        dist = b[SIG] * np.sqrt(h)
        sl = max(P[K_sl] * dist, P[K_min_sl]) + P[K_taker] * 2 + P[K_stop_slip]
        notional = min(eq * P[K_risk] / (sl * 1e-4), eq * P[K_max_lev], eq * P[K_max_gross] - gross)
        if notional < eq * .02:
            continue
        s[PSIDE], s[PNOT], s[PDIST] = side, notional, dist
        s[PPX] = -(b[BID] if side > 0 else b[ASK])          # âm: chưa tới sàn
        s[PUNTIL] = t + P[K_maker_ttl]
        gross += notional
        longs += side > 0
        shorts += side < 0
    return no, eq


@njit(cache=True)
def run(st, ac, t0, bars, preds, P, out, no, eqs):
    for k in range(len(bars)):
        no, e = step(st, ac, t0 + k, bars[k], preds[k], P, out, no)
        if k % 60 == 59:
            eqs[k // 60] = e
    return no
