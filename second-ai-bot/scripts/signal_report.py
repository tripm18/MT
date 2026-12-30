"""Độ chính xác của dự đoán ngoài mẫu, và kỳ vọng thu được so với chi phí. Không đụng luật giao dịch."""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbot.data import DAY, SYMBOLS, day_sec, day_str
H = [10, 60, 300, 900]
BINS = [0, .25, .5, 1, 2, 3, 5, 8, 12, 1e9]


def one(day):
    """Tổng dồn theo ngày; lợi suất tính từ giá giữa 1 giây SAU khi dự đoán."""
    z = np.load(f"work/pred/{day}.npz")
    P, mid = z["P"].astype(float), np.log((z["B"][..., 0] + z["B"][..., 1]) / 2) * 1e4
    q, bins = np.zeros((len(H), 7)), np.zeros((len(H), len(BINS) - 1, 3))
    for j, h in enumerate(H):
        e = DAY - h - 1
        y, p = mid[1 + h:] - mid[1:1 + e], P[:e, :, j]
        zz = z["B"][:e, :, 5] * np.sqrt(h)
        a, b = (p / zz).ravel(), np.clip(y / zz, -5, 5).ravel()
        q[j] = [len(a), a.sum(), b.sum(), (a * a).sum(), (b * b).sum(), (a * b).sum(), 0]
        k = np.digitize(np.abs(p), BINS).ravel() - 1
        g, nz = (np.sign(p) * y).ravel(), (y != 0).ravel()
        for m in range(len(BINS) - 1):
            w = k == m
            bins[j, m] = w.sum(), g[w].sum(), (g[w & nz] > 0).sum() / max((w & nz).sum(), 1) * w.sum()
    return q, bins


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-09-01")
    ap.add_argument("--end", default="2026-11-15")
    a = ap.parse_args()
    days = [day_str(t) for t in range(day_sec(a.start), day_sec(a.end) + 1, DAY)]
    with ProcessPoolExecutor(4) as ex:
        r = list(ex.map(one, days))
    Q, B = np.array([x[0] for x in r]), np.array([x[1] for x in r])
    res = {}
    for j, h in enumerate(H):
        n, sa, sb, aa, bb, ab, _ = Q[:, j].sum(0)
        ic = (ab / n - sa * sb / n**2) / np.sqrt((aa / n - (sa / n)**2) * (bb / n - (sb / n)**2))
        print(f"\n== {h}s  tương quan {ic:.4f}\n  |dự đoán| bp      % số giây   đúng hướng   thu được bp (sai số theo ngày)")
        rows = []
        for m in range(len(BINS) - 1):
            c = B[:, j, m]
            if c[:, 0].sum() < 1000:
                continue
            nn = c[:, 0].sum()
            mean = c[:, 1].sum() / nn
            se = np.sqrt(((c[:, 1] - mean * c[:, 0])**2).sum()) / nn          # cụm theo ngày
            rows.append(dict(lo=BINS[m], hi=BINS[m + 1], share=nn / n, hit=c[:, 2].sum() / nn, bp=mean, se=se))
            print(f"  {BINS[m]:>5}-{BINS[m+1]:<8.4g} {nn/n:>10.3%} {rows[-1]['hit']:>10.1%} {mean:>10.2f} ± {se:.2f}")
        res[h] = dict(ic=ic, bins=rows)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/signal_{a.start}_{a.end}.json").write_text(json.dumps(res, indent=1))
