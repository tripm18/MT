"""Kết nối Binance USDⓈ-M Futures: REST client và bộ đặt lệnh dùng chung giao diện với SimBroker.

SL dùng /fapi/v1/algoOrder: từ 11/2025 /fapi/v1/order từ chối lệnh điều kiện (mã -4120).
"""
import hashlib, hmac, time, uuid
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from urllib.parse import urlencode
import pandas as pd
import requests
from .strategy import Position

LIVE_URL, DEMO_URL = "https://fapi.binance.com", "https://demo-fapi.binance.com"


class BinanceError(Exception):
    def __init__(self, code, msg, unknown=False):
        super().__init__(f"{code}: {msg}")
        self.code, self.unknown = code, unknown     # unknown: không rõ lệnh đã được thực hiện hay chưa


class Client:
    def __init__(self, base, key="", secret=""):
        self.base, self.secret, self.offset = base, secret.encode(), 0
        self.http = requests.Session()
        if key:
            self.http.headers["X-MBX-APIKEY"] = key

    def sync_time(self):
        self.offset = self.get("/fapi/v1/time")["serverTime"] - int(time.time() * 1000)

    def call(self, method, path, params=None, signed=False):
        delay = 0.5
        for attempt in range(5):
            p = dict(params or {})
            if signed:
                p |= {"timestamp": int(time.time() * 1000) + self.offset, "recvWindow": 5000}
            q = urlencode(p)
            if signed:
                q += "&signature=" + hmac.new(self.secret, q.encode(), hashlib.sha256).hexdigest()
            try:
                r = self.http.request(method, f"{self.base}{path}?{q}", timeout=10)
            except requests.RequestException as e:
                if method == "GET" and attempt < 4:
                    time.sleep(delay); delay *= 2
                    continue
                raise BinanceError("NET", type(e).__name__, unknown=method != "GET") from None
            if r.ok:
                return r.json()
            try:
                body = r.json(); code, msg = body.get("code"), body.get("msg", "")
            except ValueError:
                code, msg = r.status_code, r.text[:200]
            if r.status_code == 451:
                raise SystemExit("Binance không phục vụ địa điểm của máy này (mã 451). Bot dừng.")
            unknown = r.status_code == 503 and "Unknown error" in msg
            if r.status_code == 418:
                raise BinanceError(418, "IP bị Binance khoá tạm thời, dừng gọi API")
            retry = r.status_code == 429 or code == -1008 or (r.status_code >= 500 and not unknown)
            if (retry or (unknown and method == "GET")) and attempt < 4:
                time.sleep(max(delay, float(r.headers.get("Retry-After", 0)))); delay *= 2
                continue
            raise BinanceError(code, msg, unknown)

    def get(self, path, params=None, signed=False):
        return self.call("GET", path, params, signed)

    def klines(self, symbol, now_ms, bars=3000):
        """Nến 15p ĐÃ ĐÓNG, cùng tên cột với dữ liệu huấn luyện."""
        rows, end = [], now_ms
        while len(rows) < bars:
            x = self.get("/fapi/v1/klines", {"symbol": symbol, "interval": "15m", "limit": 1500, "endTime": end})
            if not x:
                break
            rows, end = x + rows, x[0][0] - 1
            if len(x) < 1500:
                break
        d = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "close_time",
                                        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "x"])
        d = d.drop(columns="x").astype(float).astype({"open_time": "int64", "close_time": "int64"})
        return d[d.close_time < now_ms].drop_duplicates("open_time").reset_index(drop=True)


class LiveBroker:
    """Đặt lệnh thật (Demo hoặc Live). TP là lệnh limit reduce-only, SL là STOP_MARKET reduce-only."""

    def __init__(self, client, cfg, log):
        self.c, self.cfg, self.log = client, cfg, log
        self.intent, self.save = {}, lambda: None
        self.rules = {}
        for s in client.get("/fapi/v1/exchangeInfo")["symbols"]:
            if s["symbol"] in cfg["symbols"]:
                f = {x["filterType"]: x for x in s["filters"]}
                step = max(Decimal(f["LOT_SIZE"]["stepSize"]), Decimal(f.get("MARKET_LOT_SIZE", f["LOT_SIZE"])["stepSize"]))
                self.rules[s["symbol"]] = {"step": step, "tick": Decimal(f["PRICE_FILTER"]["tickSize"]),
                                           "min_notional": float(f.get("MIN_NOTIONAL", {}).get("notional", 5))}
        if client.get("/fapi/v1/positionSide/dual", signed=True)["dualSidePosition"]:
            raise SystemExit("Tài khoản đang ở Hedge Mode. Hãy chuyển sang One-way Mode trong cài đặt Futures.")

    def prepare(self, symbols):
        for s in symbols:
            try:
                self.c.call("POST", "/fapi/v1/marginType", {"symbol": s, "marginType": "ISOLATED"}, True)
            except BinanceError as e:
                if e.code != -4046:      # -4046: đã là ISOLATED
                    raise
            self.c.call("POST", "/fapi/v1/leverage", {"symbol": s, "leverage": self.cfg["risk"]["leverage"]}, True)

    # --- làm tròn theo quy định của sàn
    def round_qty(self, sym, q):
        st = self.rules[sym]["step"]
        return float((Decimal(repr(float(q))) / st + Decimal("1e-9")).to_integral_value(ROUND_DOWN) * st)

    def round_px(self, sym, p):
        t = self.rules[sym]["tick"]
        return float((Decimal(repr(float(p))) / t).to_integral_value(ROUND_HALF_UP) * t)

    def _q(self, sym, q):
        return format(Decimal(repr(self.round_qty(sym, q))).normalize(), "f")

    def _p(self, sym, p):
        return format(Decimal(repr(self.round_px(sym, p))).normalize(), "f")

    # --- trạng thái tài khoản
    def equity(self, positions=None, closes=None):
        return float(self.c.get("/fapi/v3/account", signed=True)["totalMarginBalance"])

    def amounts(self):
        return {p["symbol"]: float(p["positionAmt"]) for p in self.c.get("/fapi/v3/positionRisk", signed=True)
                if float(p["positionAmt"]) != 0}

    # --- đặt lệnh
    def _order(self, params):
        """Gửi lệnh; nếu không rõ kết quả thì tra theo mã lệnh thay vì gửi lại (tránh vào lệnh hai lần)."""
        params = {"newClientOrderId": "aib-" + uuid.uuid4().hex[:24], "newOrderRespType": "RESULT", **params}
        try:
            return self.c.call("POST", "/fapi/v1/order", params, True)
        except BinanceError as e:
            if not e.unknown:
                raise
            for _ in range(5):
                time.sleep(1)
                try:
                    return self.c.get("/fapi/v1/order", {"symbol": params["symbol"],
                                                         "origClientOrderId": params["newClientOrderId"]}, True)
                except BinanceError as e2:
                    if e2.code != -2013:       # -2013: lệnh không tồn tại
                        raise
            raise BinanceError("NOT_PLACED", "lệnh không tới sàn") from None

    def _place_sl(self, sym, side, qty, price):
        cid = "aibsl-" + uuid.uuid4().hex[:24]
        p = {"algoType": "CONDITIONAL", "symbol": sym, "side": "SELL" if side > 0 else "BUY",
             "type": "STOP_MARKET", "triggerPrice": self._p(sym, price), "quantity": self._q(sym, qty),
             "reduceOnly": "true", "workingType": "CONTRACT_PRICE", "clientAlgoId": cid}
        try:
            self.c.call("POST", "/fapi/v1/algoOrder", p, True)
        except BinanceError as e:
            if not e.unknown:
                raise
            time.sleep(1)
            opened = self.c.get("/fapi/v1/openAlgoOrders", {"symbol": sym}, True)
            if not any(o["clientAlgoId"] == cid for o in opened):
                raise
        return cid

    def _cancel(self, path, params):
        try:
            self.c.call("DELETE", path, params, True)
        except BinanceError as e:
            self.log(f"Huỷ lệnh không thành công ({params}): {e}")

    def flatten(self, sym, side, qty):
        """Đóng theo giá thị trường, reduce-only nên không thể mở ngược vị thế."""
        return self._order({"symbol": sym, "side": "SELL" if side > 0 else "BUY", "type": "MARKET",
                            "quantity": self._q(sym, qty), "reduceOnly": "true"})

    def enter(self, sym, side, price, qty, atr, t, cfg, regime):
        if qty * price < self.rules[sym]["min_notional"] * 1.05:
            self.log(f"Bỏ qua {sym}: giá trị lệnh {qty * price:.1f} USDT dưới mức tối thiểu của sàn")
            return None
        if sym in self.amounts():
            self.log(f"Bỏ qua {sym}: tài khoản đã có vị thế không do bot mở")
            return None
        start = int(time.time() * 1000) + self.c.offset - 1000
        self.intent[sym] = {"side": side, "qty": qty}      # ghi trước, để khởi động lại còn biết mà xử lý
        self.save()
        try:
            o = self._order({"symbol": sym, "side": "BUY" if side > 0 else "SELL", "type": "MARKET",
                             "quantity": self._q(sym, qty)})
        except BinanceError as e:
            self.log(f"Không mở được {sym}: {e}")
            if not e.unknown:
                self.intent.pop(sym); self.save()
            return None
        filled = float(o.get("executedQty") or 0)
        if filled <= 0:
            filled = abs(self.amounts().get(sym, 0.0))
        if filled <= 0:
            self.intent.pop(sym); self.save()
            return None
        entry = float(o.get("avgPrice") or 0) or price
        pos = Position.open(sym, side, entry, filled, atr, t, cfg, regime,
                            lambda q: self.round_qty(sym, q), lambda p: self.round_px(sym, p))
        pos.ref = {"start": start, "seen": [], "tp": {}, "sl": None}
        try:
            pos.ref["sl"] = self._place_sl(sym, side, filled, pos.sl)
        except BinanceError as e:                            # không có SL thì không giữ vị thế
            self.log(f"KHÔNG đặt được SL cho {sym} ({e}), đóng vị thế ngay")
            self.flatten(sym, side, filled)
            self.intent.pop(sym); self.save()
            return None
        for tp in pos.tps:
            try:
                r = self._order({"symbol": sym, "side": "SELL" if side > 0 else "BUY", "type": "LIMIT",
                                 "timeInForce": "GTC", "quantity": self._q(sym, tp["qty"]),
                                 "price": self._p(sym, tp["price"]), "reduceOnly": "true"})
                pos.ref["tp"][str(r["orderId"])] = tp["level"]
            except BinanceError as e:
                self.log(f"Không đặt được TP{tp['level']} cho {sym}: {e} (SL vẫn hoạt động)")
        self.intent.pop(sym)
        return pos

    def sync(self, pos, bar=None):
        """Đọc các lần khớp thật từ sàn và cập nhật vị thế."""
        sym, fills = pos.symbol, []
        amt = self.amounts().get(sym, 0.0)
        trades = self.c.get("/fapi/v1/userTrades", {"symbol": sym, "startTime": pos.ref["start"], "limit": 1000}, True)
        seen = set(pos.ref["seen"])
        for x in trades:
            if x["id"] in seen:
                continue
            pos.ref["seen"].append(x["id"])
            pos.pnl += float(x["realizedPnl"]) - float(x["commission"])
            if (x["side"] == "BUY") == (pos.side > 0):
                continue                                      # lần khớp lúc vào lệnh
            q, level = float(x["qty"]), pos.ref["tp"].get(str(x["orderId"]))
            for tp in pos.tps:
                if tp["level"] == level:
                    tp["filled"] += q
            fills.append({"kind": f"TP{level}" if level else pos.ref.get("closing", "SL"),
                          "price": float(x["price"]), "qty": q})
        pos.left = abs(amt) if amt * pos.side > 0 else 0.0
        if pos.left == 0:
            self._cleanup(pos)
        return fills

    def _cleanup(self, pos):
        for oid in pos.ref["tp"]:
            level = pos.ref["tp"][oid]
            if not pos.tp_done(level):
                self._cancel("/fapi/v1/order", {"symbol": pos.symbol, "orderId": oid})
        if pos.ref["sl"]:
            self._cancel("/fapi/v1/algoOrder", {"clientAlgoId": pos.ref["sl"]})
            pos.ref["sl"] = None

    def move_sl(self, pos, sl):
        """Đặt SL mới TRƯỚC rồi mới huỷ SL cũ, nên lúc nào cũng có SL trên sàn."""
        try:
            new = self._place_sl(pos.symbol, pos.side, pos.left, sl)
        except BinanceError as e:
            self.log(f"Không dời được SL {pos.symbol} ({e}), giữ SL cũ {pos.sl:.6g}")
            return
        old, pos.ref["sl"], pos.sl = pos.ref["sl"], new, sl
        if old:
            self._cancel("/fapi/v1/algoOrder", {"clientAlgoId": old})

    def close(self, pos, price, kind):
        pos.ref["closing"] = kind
        try:
            self.flatten(pos.symbol, pos.side, pos.left)
        except BinanceError as e:
            self.log(f"Đóng {pos.symbol} chưa thành công ({e}), sẽ thử lại ở nến sau; SL vẫn trên sàn")
        return self.sync(pos)
