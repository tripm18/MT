"""Claude (gói Claude của bạn, không cần API key) dự đoán nến kế tiếp tăng hay giảm, rồi tự chấm đúng/sai.
Chỉ đọc giá công khai của Binance Futures. Không có khoá API, không có mã đặt lệnh.

  python du_doan.py chay    chạy liên tục, mỗi nến đóng gọi Claude Code một lần
  python du_doan.py hoi     in câu hỏi cho nến mới nhất (dùng với tác vụ hẹn giờ của Claude Desktop)
  python du_doan.py ghi     ghi câu trả lời trong state/tra_loi.json
  python du_doan.py cham    bảng điểm"""
import json, math, os, re, shutil, subprocess, sys, time, urllib.parse, urllib.request
from pathlib import Path
from nen import GUIDE, NEED, describe

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
STATE = HERE / "state"
MS = {"15m": 900_000, "30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000}
LATE = 1 / 3      # trả lời sau 1/3 nến thì bỏ

def get(path, **q):
    url = CFG["binance"] + path + ("?" + urllib.parse.urlencode(q) if q else "")
    with urllib.request.urlopen(url, timeout=20) as r:
        return json.loads(r.read())

def now(): return get("/fapi/v1/time")["serverTime"]

def closed(sym, tf, t, limit=NEED + 2):
    """Các nến đã đóng trước thời điểm t."""
    k = get("/fapi/v1/klines", symbol=sym, interval=tf, limit=limit)
    return [(x[0], *map(float, x[1:6]), float(x[9])) for x in k if x[0] + MS[tf] <= t]

def read(name):
    f = STATE / name
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.exists() else []

def append(name, rows):
    STATE.mkdir(exist_ok=True)
    with (STATE / name).open("a", encoding="utf-8") as h:
        h.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

def due(t, tfs=None):
    done = {(r["khung"], r["nen"]) for r in read("du_doan.jsonl")}
    return [tf for tf in tfs or CFG["khung"] if (tf, t // MS[tf] * MS[tf]) not in done and t % MS[tf] < MS[tf] * LATE]

def ask(tf, t):
    """Câu hỏi về nến đang bắt đầu tại nen; Claude chỉ thấy các nến đóng trước đó."""
    nen = t // MS[tf] * MS[tf]
    data = {s: closed(s, tf, nen) for s in dict.fromkeys(["BTCUSDT", *CFG["coin"]])}
    for s, b in data.items():
        if len(b) < NEED or b[-1][0] + MS[tf] != nen: raise RuntimeError(f"{s} {tf}: nến chưa sẵn sàng")
    truoc = {s: "tăng" if data[s][-1][4] > data[s][-1][1] else "giảm" for s in CFG["coin"]}
    text = f"Khung {tf}.\n\n" + "\n\n".join(f"{s}\n{describe(data[s], data['BTCUSDT'])}" for s in CFG["coin"])
    return dict(khung=tf, nen=nen, truoc=truoc), text

FORM = '\n\nChỉ trả về một khối JSON, đủ mọi coin, dạng {"BTCUSDT": {"p_tang": 0.52, "ly_do": "dưới 12 chữ"}}'

def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m: raise ValueError("không thấy JSON trong câu trả lời")
    return json.loads(m.group(0))

def save(q, ans, nguon):
    """Ghi dự đoán kèm giá lúc ghi, để tính lãi lỗ như vào lệnh thật sự ở thời điểm đó."""
    t = now(); tf = q["khung"]
    if t - q["nen"] >= MS[tf] * LATE: raise RuntimeError(f"{tf}: trả lời quá muộn, bỏ nến này")
    if any(r["khung"] == tf and r["nen"] == q["nen"] for r in read("du_doan.jsonl")): raise RuntimeError(f"{tf}: nến này đã ghi rồi")
    px = {x["symbol"]: float(x["price"]) for x in get("/fapi/v1/ticker/price")}; rows = []
    for s in CFG["coin"]:
        a = ans.get(s); p = a.get("p_tang") if isinstance(a, dict) else a
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1: raise ValueError(f"{tf} {s}: thiếu hoặc sai p_tang")
        rows.append(dict(khung=tf, nen=q["nen"], coin=s, p=round(float(p), 4), truoc=q["truoc"][s], gia=px[s], tre_giay=round((t - q["nen"]) / 1000),
                         ly_do=str(a.get("ly_do", ""))[:200] if isinstance(a, dict) else "", nguon=nguon))
    append("du_doan.jsonl", rows); return rows

def claude(prompt):
    exe = CFG.get("claude") or shutil.which("claude")
    if not exe: raise RuntimeError("không thấy lệnh claude: cài Claude Code rồi chạy `claude` một lần để đăng nhập")
    # bỏ khoá API để luôn dùng gói Claude, không phát sinh tiền API
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    empty = STATE / "trong"; empty.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([exe, "-p", "--model", CFG["model"], "--output-format", "json", "--safe-mode", "--strict-mcp-config", "--no-session-persistence", "--tools", ""],
                       input=prompt, capture_output=True, text=True, encoding="utf-8", env=env, cwd=empty, timeout=CFG["cho_toi_da_giay"])
    try: o = json.loads(r.stdout)
    except ValueError: raise RuntimeError(f"claude lỗi: {(r.stderr or r.stdout)[:300]}") from None
    if o.get("is_error"): raise RuntimeError(f"claude lỗi: {str(o.get('result'))[:300]}")
    return o["result"], o.get("usage") or {}

def score():
    """Chấm các dự đoán mà nến đã đóng."""
    done = {(r["khung"], r["nen"], r["coin"]) for r in read("ket_qua.jsonl")}; t = now(); out = []; todo = {}
    for r in read("du_doan.jsonl"):
        if (r["khung"], r["nen"], r["coin"]) not in done and r["nen"] + MS[r["khung"]] <= t: todo.setdefault((r["khung"], r["coin"]), []).append(r)
    for (tf, s), rs in todo.items():
        bars = {b[0]: b for b in closed(s, tf, t, min(1500, (t - min(r["nen"] for r in rs)) // MS[tf] + 2))}
        for r in rs:
            b = bars.get(r["nen"])
            if not b: continue
            side = 0 if r["p"] == 0.5 else 1 if r["p"] > 0.5 else -1
            out.append(dict(khung=tf, nen=r["nen"], coin=s, p=r["p"], truoc=r["truoc"], tang=b[4] > b[1], huong=side, lai=side * (b[4] / r["gia"] - 1) * 100 - (CFG["phi_khu_hoi_phan_tram"] if side else 0)))
    append("ket_qua.jsonl", out); return out

def table(rows):
    L = []
    for tf in CFG["khung"]:
        x = [r for r in rows if r["khung"] == tf and r["huong"]]
        if not x: L.append(f"{tf}: chưa có nến nào được chấm"); continue
        n = len(x); acc = lambda f: 100 * sum(f(r) for r in x) / n
        by = {}                                  # các coin cùng nến đi cùng nhau, nên sai số tính theo nến
        for r in x: by.setdefault(r["nen"], []).append((r["huong"] > 0) == r["tang"])
        hit = acc(lambda r: (r["huong"] > 0) == r["tang"]); m = len(by)
        se = 100 * math.sqrt(sum((sum(v) - hit / 100 * len(v)) ** 2 for v in by.values()) * m / (m - 1)) / n if m > 1 else float("nan")
        sure = [r for r in x if abs(r["p"] - .5) >= CFG["lech_tu_tin"]]
        L += [f"{tf}: {n} dự đoán trên {m} nến", f"  Claude đúng {hit:.1f}% (sai số khoảng ±{1.96 * se:.1f})" if m >= 30 else f"  Claude đúng {hit:.1f}% (còn quá ít nến để kết luận)",
              f"  So sánh: luôn đoán giảm {acc(lambda r: not r['tang']):.1f}%, đoán ngược nến trước {acc(lambda r: (r['truoc'] == 'giảm') == r['tang']):.1f}%",
              f"  Nếu vào lệnh theo mọi dự đoán: {sum(r['lai'] for r in x) / n:+.3f}% mỗi lệnh sau phí"]
        if sure: L.append(f"  Riêng lúc tự tin (lệch từ {CFG['lech_tu_tin']:.2f}): {len(sure)} dự đoán, {sum(r['lai'] for r in sure) / len(sure):+.3f}% mỗi lệnh sau phí")
    return "\n".join(L)

def log(s): print(time.strftime("%d/%m %H:%M:%S"), s, flush=True)

def once(tries):
    t = now()
    for tf in due(t):
        key = (tf, t // MS[tf] * MS[tf])
        if tries.get(key, 0) >= 2: continue      # tối đa 2 lần gọi mỗi nến để không phí hạn mức
        q, text = ask(tf, t); tries[key] = tries.get(key, 0) + 1
        try:
            ans, use = claude(GUIDE + "\n\n" + text + FORM); rows = save(q, parse(ans), CFG["model"])
            log(f"{tf}: " + ", ".join(f"{r['coin'][:-4]} {'-' if r['p'] == .5 else 'tăng' if r['p'] > .5 else 'giảm'} {r['p']:.2f}" for r in rows) + f" | {use.get('output_tokens', '?')} token trả lời")
        except (RuntimeError, ValueError, AttributeError, subprocess.TimeoutExpired) as e: log(f"{tf}: {e}")
    if score(): log("Bảng điểm\n" + table(read("ket_qua.jsonl")))

def main(cmd):
    if cmd == "chay":
        tries = {}; log("Bắt đầu. Chỉ dự đoán và chấm điểm, không đặt lệnh.")
        while True:
            try: once(tries)
            except Exception as e: log(f"lỗi, thử lại sau: {e}")
            time.sleep(20)
    elif cmd == "hoi":
        t = now(); Q = [ask(tf, t) for tf in due(t)]; STATE.mkdir(exist_ok=True)
        (STATE / "cau_hoi.json").write_text(json.dumps([q for q, _ in Q], ensure_ascii=False), encoding="utf-8")
        print(GUIDE + "\n\n" + "\n\n".join(x for _, x in Q) + '\n\nGhi vào state/tra_loi.json dạng {"30m": {"BTCUSDT": {"p_tang": 0.52, "ly_do": "dưới 12 chữ"}}}, đủ mọi khung và coin ở trên.' if Q else "KHÔNG CÓ NẾN MỚI")
    elif cmd == "ghi":
        f = STATE / "tra_loi.json"; ans = json.loads(f.read_text(encoding="utf-8-sig"))
        for q in json.loads((STATE / "cau_hoi.json").read_text(encoding="utf-8")): print(q["khung"], "đã ghi", len(save(q, ans[q["khung"]], "claude-desktop")), "dự đoán")
        f.unlink(); score()
    elif cmd == "cham": score(); print(table(read("ket_qua.jsonl")))
    else: print(__doc__)

if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else "")
