# Bot AI trading Binance USDⓈ-M Futures

Bot giao dịch long/short trên nến 15 phút với 10 coin lớn. AI dự đoán hướng giá 30 và 60 phút tới để chọn hướng lệnh. Mỗi lệnh có 3 mức TP và SL động.

> **Kết quả backtest hiện tại là LỖ sau phí.** Chỉ nên chạy `paper` hoặc `testnet`. Xem mục [Kết quả](#kết-quả).

## Cách hoạt động

```
Nến 15p của 10 coin
  → chỉ báo kỹ thuật khung 15p, 30p, 60p + dòng tiền mua/bán + BTC dẫn dắt
  → phân loại xu hướng: TĂNG / GIẢM / ĐI NGANG / BIẾN ĐỘNG MẠNH
  → AI: xác suất tăng sau 30p và sau 60p
  → bộ lọc: 60p đủ mạnh, 30p cùng hướng, sóng đủ lớn so với phí
  → giới hạn rủi ro → mở LONG/SHORT, đặt SL và TP1/TP2/TP3
  → mỗi nến 15p: dời SL, đóng sớm nếu AI đảo chiều hoặc hết giờ
```

| Phần | Cách làm |
|---|---|
| AI dự đoán | Hai mô hình LightGBM (30p, 60p), học chung 10 coin trên 12 tháng gần nhất |
| Chỉ báo | EMA, RSI, MACD, ADX/DI, Bollinger, Donchian, ATR, VWAP, khối lượng, tỉ lệ mua chủ động |
| Xu hướng | Khung 60p: ADX > 20 và EMA20/EMA50 cùng hướng. ATR cao nhất 2% của 15 ngày = biến động mạnh |
| Hướng lệnh | Dự đoán 60p quyết định, 30p phải đồng thuận. Mỗi loại xu hướng có ngưỡng riêng |
| Chốt lời | TP1 40% ở 1.5 ATR, TP2 30% ở 3 ATR, TP3 30% ở 5 ATR |
| SL động | Ban đầu 3 ATR. Sau TP1 về hoà vốn (gồm phí). Sau TP2 bám đỉnh/đáy cách 2.5 ATR. Không bao giờ nới ra |
| Rủi ro | Khoảng 0.5% vốn mỗi lệnh, tối đa 6 vị thế và 4 lệnh cùng chiều, đòn bẩy 3x cô lập, dừng khi lỗ 3%/ngày hoặc 15% từ đỉnh |

Tất cả thông số nằm trong `config.yaml`.

## Chạy bằng Docker (khuyên dùng)

Trên Windows: cài [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/), mở nó lên, rồi mở PowerShell trong thư mục này:

```powershell
docker compose up -d --build        # build và chạy nền, mặc định paper
docker compose logs -f              # xem bot đang làm gì (Ctrl+C chỉ thoát xem, bot vẫn chạy)
docker compose down                 # tắt bot; vốn giả lập và vị thế vẫn lưu trong state/
docker compose restart              # sau khi sửa config.yaml
```

Bot chỉ chạy khi máy bật và không ngủ. Nếu tắt một lúc, chế độ paper sẽ chạy bù các nến đã lỡ cho vị thế đang mở.

**Testnet:** chép `.env.example` thành `.env`, điền khoá Demo, đổi `mode: testnet` trong `config.yaml`, rồi chạy lại `docker compose up -d`.

**Huấn luyện lại** (mỗi 1-2 tháng, đổi `--end` thành tháng trước):

```powershell
docker compose run --rm bot python scripts/download_data.py --start 2025-11 --end 2026-12
docker compose run --rm bot python scripts/train.py
docker compose restart
```

Mở khoá sau khi sụt giảm vốn: `docker compose down`, chạy `docker compose run --rm bot python run_bot.py --reset-halt --once`, rồi `docker compose up -d`.

## Chạy bằng Python

Cần Python 3.11+.

```bash
pip install -r requirements.txt
python run_bot.py          # mặc định: paper, giá thật, tiền giả, không cần API key
```

**Testnet (Binance Demo):** tạo API key Futures trên Binance Demo Trading, đổi `mode: testnet`, rồi:

```bash
export BINANCE_DEMO_API_KEY=...
export BINANCE_DEMO_API_SECRET=...
python run_bot.py
```

Tài khoản phải ở One-way Mode. Nên dùng tài khoản (hoặc sub-account) riêng cho bot.

**Tiền thật:** `mode: live` cần `BINANCE_API_KEY`, `BINANCE_API_SECRET` và `CONFIRM_REAL_MONEY=TOI_CHAP_NHAN_RUI_RO`. Khoá API chỉ bật quyền Futures, **tắt quyền rút tiền**, và giới hạn IP. Không đưa khoá vào mã nguồn.

Dừng bot bằng Ctrl+C: SL/TP trên sàn vẫn còn hiệu lực. Bot nhớ vị thế và chạy tiếp khi mở lại. Khi bị khoá do sụt giảm vốn, mở lại bằng `python run_bot.py --reset-halt`.

## Huấn luyện và backtest lại

```bash
python scripts/download_data.py --start 2024-06 --end 2026-11   # khoảng 2 phút
python scripts/train.py                 # mô hình để chạy bot; nên làm mỗi 1-2 tháng
python scripts/walkforward.py           # dự đoán cuốn chiếu cho backtest
python scripts/tune.py                  # so tham số, chỉ trên giai đoạn phát triển
python scripts/backtest.py --final      # kết quả và biểu đồ trong results/
python -m pytest tests
```

## Kết quả

Dữ liệu thật của Binance, vốn giả lập 1000 USDT. Mô hình luôn chỉ học quá khứ. Tham số được chọn trên giai đoạn phát triển; giai đoạn kiểm tra cuối chỉ được chấm sau khi đã chốt tham số.

| | Phát triển 06/2025-05/2026 | Kiểm tra cuối 06-11/2026 |
|---|---|---|
| Lợi nhuận sau phí | -1.9% | **-5.8%** |
| Sụt giảm lớn nhất | -6.7% | -8.9% |
| Số lệnh | 348 (0.95/ngày) | 246 (1.3/ngày) |
| Tỉ lệ thắng | 59.5% | 56.9% |
| Profit factor | 0.95 | 0.81 |
| Nếu không có phí và trượt giá | +13.8% | +5.2% |
| Chỉ dùng chỉ báo, không AI | -88.6% | -70.3% |
| AI đúng hướng 60p, mọi nến | 52.4% | 52.2% |
| AI đúng hướng 60p, tín hiệu mạnh nhất | 62.1% | 58.6% |

![Đường vốn](results/backtest.png)

- AI có tín hiệu thật nhưng nhỏ. Phí và trượt giá khoảng 0.14% mỗi vòng ăn hết phần lời.
- **Càng nhiều lệnh càng lỗ.** Với cùng cách thoát lệnh 2 giờ, trên giai đoạn phát triển: 1 lệnh/ngày lỗ 2%, 2 lệnh/ngày lỗ 14%, 3.7 lệnh/ngày lỗ 40%, 6.5 lệnh/ngày lỗ 62%.
- Đã thử 54 bộ tham số, không bộ nào có lãi sau phí trên giai đoạn phát triển.

## Giới hạn cần biết

- Backtest giả định vào lệnh ngay ở giá đóng nến cộng 0.02% trượt giá. Lúc thị trường giật mạnh, trượt giá thật có thể lớn hơn nhiều.
- Backtest tắt cầu dao 15% để thấy trọn giai đoạn; bot chạy thật có bật.
- Danh sách 10 coin được chọn theo hiện tại, nên quá khứ có thể trông đẹp hơn thực tế một chút.
- SL là lệnh thị trường, không đảm bảo đúng giá khi thị trường nhảy vọt.
- Phần đặt lệnh đã kiểm thử với sàn giả lập trong bộ test, **chưa chạy với máy chủ Binance**. Phải chạy testnet trước khi nghĩ tới tiền thật.
