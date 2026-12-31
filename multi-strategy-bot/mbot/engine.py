"""Quản lý một vị thế, dùng CHUNG cho backtest và bot chạy thật. Bước theo nến 15p."""
import numpy as np
from numba import njit
# vị thế = mảng số thực
SIDE, ENTRY, ATR, SL, REM, EXT, STAGE, LEFT, PROF = range(9)
# mỗi kiểu thoát: SL, TP1, TP2 (đơn vị ATR của khung vào lệnh), tỉ lệ chốt 1, 2, khoảng bám đuôi, số nến giữ tối đa
PROFILES = np.array([[2.5, 2.0, 4.0, 0.3, 0.3, 3.0, 60],     # 0 theo xu hướng: 40% cuối bám đuôi
                     [2.0, 1.0, 2.0, 0.5, 0.5, 99., 20]])    # 1 đảo chiều: chốt hết ở TP2

@njit(cache=True)
def open_pos(side, price, atr, prof, tfbars, P, slip):
    p = np.zeros(9); e = price * (1 + side * slip)
    p[SIDE], p[ENTRY], p[ATR], p[REM], p[EXT], p[PROF] = side, e, atr, 1.0, e, prof
    p[SL] = e - side * P[prof, 0] * atr; p[LEFT] = P[prof, 6] * tfbars
    return p

@njit(cache=True)
def step(p, o, h, l, c, fund, P, taker, maker, slip):
    """Chạy vị thế qua một nến 15p. Trả về lãi/lỗ đã chốt, tính theo giá trị lúc vào lệnh, đã trừ phí thoát."""
    s, e, a = p[SIDE], p[ENTRY], p[ATR]; q = P[int(p[PROF])]
    pnl = -s * fund * p[REM] * o / e
    hi, lo = (h, l) if s > 0 else (l, h)            # phía có lợi, phía bất lợi
    if s * (lo - p[SL]) <= 0:                       # nến chạm cả SL lẫn TP: tính là dính SL (thận trọng)
        x = p[SL] if s * (o - p[SL]) > 0 else o     # mở cửa nhảy qua SL: khớp ở giá mở
        x *= 1 - s * slip
        pnl += p[REM] * (s * (x / e - 1) - taker * x / e); p[REM] = 0.0
        return pnl
    while p[STAGE] < 2:
        k = int(p[STAGE]); tp = e + s * q[1 + k] * a
        if s * (hi - tp) <= 0: break
        f = min(q[3 + k], p[REM]); pnl += f * (s * (tp / e - 1) - maker * tp / e)
        p[REM] -= f; p[STAGE] += 1
        be = e * (1 + s * 2 * taker)                # sau TP1: SL về hoà vốn gồm phí
        if s * (be - p[SL]) > 0: p[SL] = be
        if p[REM] < 1e-9: p[REM] = 0.0; return pnl
    if s * (hi - p[EXT]) > 0: p[EXT] = hi
    t = p[EXT] - s * q[5] * a
    if s * (t - p[SL]) > 0: p[SL] = t
    p[LEFT] -= 1
    if p[LEFT] <= 0 or s * (c - p[SL]) <= 0:
        x = c * (1 - s * slip); pnl += p[REM] * (s * (x / e - 1) - taker * x / e); p[REM] = 0.0
    return pnl

@njit(cache=True)
def run_trades(idx, side, atr, prof, tfbars, O, H, L, C, F, P, taker, maker, slip):
    """Mỗi tín hiệu: vào ở giá mở nến 15p idx. Bỏ tín hiệu khi lệnh trước còn mở.
    Trả về (chỉ số tín hiệu, nến thoát, lãi ròng, R ròng, R không phí)."""
    out = np.empty((len(idx), 5)); m = 0; busy = -1; n = len(O)
    for j in range(len(idx)):
        i = idx[j]
        if i <= busy or i >= n: continue
        p = open_pos(side[j], O[i], atr[j], prof, tfbars, P, slip)
        g = open_pos(side[j], O[i], atr[j], prof, tfbars, P, 0.0)
        r = -taker; rg = 0.0; k = i
        while k < n and p[REM] > 0:
            r += step(p, O[k], H[k], L[k], C[k], F[k], P, taker, maker, slip); k += 1
        end = k - 1; done = p[REM] == 0
        k = i
        while k < n and g[REM] > 0:
            rg += step(g, O[k], H[k], L[k], C[k], 0.0, P, 0.0, 0.0, 0.0); k += 1
        if not done: break
        risk = P[prof, 0] * atr[j] / O[i]
        out[m, 0] = j; out[m, 1] = end; out[m, 2] = r; out[m, 3] = r / risk; out[m, 4] = rg / risk; m += 1; busy = end
    return out[:m]

@njit(cache=True)
def accepts(idx, side, atr, prof, tfbars, O, H, L, C, F, P, taker, maker, slip):
    """Bot chạy thật: tín hiệu cuối (vào ở nến sắp mở, idx = len(O)) có được nhận không, theo đúng luật
    của run_trades: bỏ qua nếu lệnh ảo trước đó của cùng chiến lược còn mở."""
    busy = -1; n = len(O)
    for j in range(len(idx)):
        i = idx[j]
        if i <= busy: continue
        if i >= n: return True
        p = open_pos(side, O[i], atr[j], prof, tfbars, P, slip); k = i
        while k < n and p[REM] > 0:
            step(p, O[k], H[k], L[k], C[k], F[k], P, taker, maker, slip); k += 1
        if p[REM] > 0: return False
        busy = k - 1
    return False
