import json, random, subprocess, types
import pytest
import du_doan as d

T0 = 1_800_000_000_000 // d.MS["4h"] * d.MS["4h"]

class Fake:
    """Binance giả: nến ngẫu nhiên cố định, nến đang chạy cũng được trả về như thật."""
    def __init__(s): s.t = T0 + 5000
    def bar(s, sym, tf, t):
        r = random.Random(f"{sym}{tf}{t}"); o = 100 + r.random(); c = 100 + r.random(); return [t, str(o), str(max(o, c) + .2), str(min(o, c) - .2), str(c), "10", t + d.MS[tf] - 1, "0", 5, "5", "0", "0"]
    def __call__(s, path, **q):
        if path.endswith("time"): return {"serverTime": s.t}
        if path.endswith("price"): return [dict(symbol=x, price="100.5") for x in d.CFG["coin"]]
        m = d.MS[q["interval"]]; last = s.t // m * m; return [s.bar(q["symbol"], q["interval"], last - i * m) for i in range(q["limit"] - 1, -1, -1)]

@pytest.fixture
def f(tmp_path, monkeypatch):
    x = Fake(); monkeypatch.setattr(d, "get", x); monkeypatch.setattr(d, "STATE", tmp_path / "state"); return x

def answer(p=.6): return json.dumps({s: dict(p_tang=p, ly_do="thử") for s in d.CFG["coin"]})

def test_question_ignores_running_candle(f, monkeypatch):
    a = d.ask("30m", f.t); old = f.bar
    monkeypatch.setattr(f, "bar", lambda s, tf, t: old(s, tf, t) if t + d.MS[tf] <= f.t else [t, "1", "999", "1", "999", "9", 0, "0", 5, "9", "0", "0"])
    assert d.ask("30m", f.t) == a

def test_loop_predicts_once_then_scores(f, monkeypatch):
    calls = []; monkeypatch.setattr(d, "claude", lambda p: (calls.append(p), ("```json\n" + answer() + "\n```", {}))[1]); tries = {}
    d.once(tries); d.once(tries); assert len(calls) == 2 and len(d.read("du_doan.jsonl")) == 20 and not d.read("ket_qua.jsonl")
    f.t += d.MS["30m"]; d.once(tries); d.once(tries); k = d.read("ket_qua.jsonl"); assert len(k) == 10 and {r["khung"] for r in k} == {"30m"} and len(calls) == 3
    b = f.bar("BTCUSDT", "30m", T0); r = next(r for r in k if r["coin"] == "BTCUSDT")
    assert r["tang"] == (float(b[4]) > float(b[1])) and r["lai"] == pytest.approx((float(b[4]) / 100.5 - 1) * 100 - .14)
    assert "10 dự đoán trên 1 nến" in d.table(k)

def test_bad_answers_limited_and_not_saved(f, monkeypatch):
    calls = []; monkeypatch.setattr(d, "claude", lambda p: (calls.append(1), ('{"BTCUSDT": {"p_tang": 7}}', {}))[1]); tries = {}
    for _ in range(4): d.once(tries)
    assert len(calls) == 4 and not d.read("du_doan.jsonl")       # 2 khung x tối đa 2 lần

def test_late_answer_rejected(f):
    q, _ = d.ask("30m", f.t); f.t += 11 * 60_000
    with pytest.raises(RuntimeError, match="muộn"): d.save(q, json.loads(answer()), "x")

def test_desktop_flow(f, capsys):
    d.main("hoi"); assert "Khung 30m" in capsys.readouterr().out
    (d.STATE / "tra_loi.json").write_text(json.dumps({tf: json.loads(answer(.4)) for tf in d.CFG["khung"]}), encoding="utf-8"); d.main("ghi")
    assert len(d.read("du_doan.jsonl")) == 20; d.main("hoi"); assert "KHÔNG CÓ NẾN MỚI" in capsys.readouterr().out

def test_claude_uses_plan_not_api_key(f, monkeypatch):
    seen = {}; monkeypatch.setenv("ANTHROPIC_API_KEY", "x"); monkeypatch.setitem(d.CFG, "claude", "claude")
    monkeypatch.setattr(subprocess, "run", lambda a, **k: seen.update(k, a=a) or types.SimpleNamespace(stdout='{"is_error": false, "result": "ok"}', stderr=""))
    assert d.claude("hi")[0] == "ok" and "ANTHROPIC_API_KEY" not in seen["env"] and seen["a"][-2:] == ["--tools", ""]
