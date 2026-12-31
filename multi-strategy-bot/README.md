# Bot AI dự đoán từng nến

Bot đang đặt ở chế độ [vào lệnh 30p](#bot-đang-dùng-vào-30p-hai-mức-giữ-lệnh). Phần ngay dưới đây mô tả bản 4h/8h.

Mỗi khi một nến 4h hoặc 8h đóng, bot mô tả nến đó bằng một bộ khoảng 50 tiêu chí, xem các nến giống nó trong lịch sử đã thắng hay thua, rồi AI dự đoán lãi kỳ vọng của Long và Short. Hướng tốt hơn phải trên 0.10R sau phí (R = số tiền rủi ro của lệnh), nếu không thì đứng ngoài. Bot **chỉ giao dịch tiền giả**: mã không có hàm đặt lệnh thật.

![Kết quả](results/tung_nen.png)

## Bộ tiêu chí của một nến

- **Hình nến:** thân, râu trên, râu dưới, thân nến Heikin-Ashi và nến làm mịn, số nến liên tiếp cùng màu
- **Xu hướng và động lượng:** khoảng cách tới EMA 20/50/200, độ dốc, RSI, ADX, lãi 1 đến 60 nến, vị trí trong biên độ 50 nến
- **Biến động và khối lượng:** ATR, khối lượng so với trung bình, tỉ lệ mua chủ động
- **Bối cảnh lớn:** xu hướng 1/7/30/50 ngày của coin và của BTC, bao nhiêu coin đang tăng
- **12 chiến lược:** chiến lược nào vừa báo long hoặc short, và mức đồng thuận
- **Lịch sử:** lãi trung bình của long và short ở các nến cùng mẫu trước đó, và số nến đó

Học từ 2.07 triệu nến (10 coin, 7 khung, 2020-2026). Kết quả của một nến là lãi/lỗ thật nếu vào lệnh ngay sau nến đó với SL/TP của bot, trừ phí, trượt giá và funding.

## Kết quả sau phí

| | 2022-2025 (dùng để chọn cấu hình) | 2026 |
|---|---|---|
| **AI từng nến, 4h + 8h (`engine: candle`)** | +81.7% | **+22.6%** |
| Sụt giảm lớn nhất | -14.6% | -14.5% |
| Số lệnh | 1439 (1/ngày) | 299 (0.8/ngày) |
| Tỉ lệ thắng / profit factor | 54% / 1.22 | 58% / 1.42 |
| Trượt giá 0.07% thay vì 0.02% | +63.5% | +22.9% |
| Thêm khung 2h | +83.2% | +12.3% |
| Bản trước (AI chấm tín hiệu của 12 chiến lược) | +66.8% | +11.3% |

- **2026 không còn là bài kiểm tra sạch:** nó đã được xem khi chấm bản trước, trước khi thiết kế bản này. Cấu hình bản này vẫn được chốt trên 2022-2025 rồi mới chấm 2026, sau khi so 65 cấu hình.
- Bốc lại ngẫu nhiên lãi theo tuần của 2026: khoảng 90% từ -4% đến +55%, 8% khả năng lỗ.
- Long và short thay nhau có lãi theo năm. Chỉ long: gần hoà vốn trong 2022-2025.
- **Chỉ dùng thống kê nến giống trong lịch sử, không có AI, thì lỗ** (-2.8% trong 2022-2025).
- AI đoán đúng màu nến kế tiếp khoảng 53%. Con số này chỉ để tham khảo, không dùng để vào lệnh.
- `replay.py` chạy chính mã bot trên 5 đoạn dữ liệu 2026: các lệnh khớp với backtest.

## Nghiên cứu vào lệnh 15p và 30p

Dự đoán trên mọi nến 15p và 30p (3.5 triệu nến), thêm xu hướng 1h/4h/1 ngày, open interest, tỉ lệ long/short và premium index. So 108 cách vào/thoát trên 2022-2024, chốt 4 cách, rồi chấm 2025-2026. Bốn cách này đều chỉ đánh cùng hướng xu hướng 4h (giá so với EMA 50) và vào bằng lệnh chờ ở giá đóng nến.

![Khung nhỏ](results/khung_nho.png)

| Vào lệnh | SL/TP theo ATR | Giữ lệnh trung vị | 2022-2024 | 2025-2026 | Sụt lớn nhất 2025-2026 | Khả năng lỗ 2 năm |
|---|---|---|---|---|---|---|
| **30p** | 4h | 60 giờ | +44.9% | **+27.8%** | -13.0% | 12% |
| 15p | 4h | 58 giờ | +47.9% | +16.0% | -12.4% | 25% |
| 15p | 1h | 15 giờ | +79.1% | +4.4% | -20.9% | 42% |
| 30p | 1h | 14 giờ | +90.5% | +0.1% | -19.9% | 50% |

- SL/TP theo ATR của chính khung 15p/30p không ổn định trên 2022-2024 nên không được chọn.
- Lọc theo xu hướng 4h tốt hơn không lọc. Lọc theo xu hướng 1 ngày thì kém hơn.
- Dữ liệu dòng tiền: giúp ở 15p, không giúp ở 30p (trên 2022-2024).
- Lãi 2025-2026 gần như chỉ đến từ short. Năm 2025 gần hoà vốn, lãi nằm ở 2026.
- Bản 4h/8h lãi 51% trong cùng 2025-2026, nhưng cấu hình của nó được chọn có dùng 2025.
- Dữ liệu 2025-2026 đã được xem ở các bản trước.
- Bản đầu của bảng này có lỗi: khoảng 2% lệnh chờ không khớp vẫn bị tính là khớp. Số ở đây đã sửa.

```bash
python scripts/download_flow.py 2026-12-30 && python scripts/fast_build.py
python scripts/fast_walk.py 15 2022,2023,2024 && python scripts/fast_walk.py 30 2022,2023,2024 && python scripts/fast_tune.py
python scripts/fast_walk.py 15 2025,2026 && python scripts/fast_walk.py 30 2025,2026 && python scripts/fast_check.py all 2025 2026
```

## Bot đang dùng: vào 30p, hai mức giữ lệnh

`engine: fast` chạy hai tài khoản giả song song, mỗi tài khoản 1000 USDT. Chỉ dùng giá và khối lượng, không dùng dữ liệu dòng tiền.

| Tài khoản | Giữ lệnh trung vị | 2022-2024 | 2025 | 2026 | 2025-2026 | Sụt lớn nhất 2025-2026 |
|---|---|---|---|---|---|---|
| `giu_vua` (ATR 1h) | 14 giờ | +69.2% | -21.7% | +16.1% | **-9.1%** | -30.9% |
| Không dùng (ATR 2h, ngưỡng 0.15R) | 28 giờ | +54.7% | -26.1% | +21.6% | -10.1% | -32.4% |
| `giu_dai` (ATR 4h) | 60 giờ | +65.8% | +4.1% | +33.1% | **+38.5%** | -14.1% |

Mã bot chạy lại trên cả năm 2026 với dự đoán đã lưu khớp 661/661 lệnh. Phần tính dự đoán được đối chiếu riêng ở 4 thời điểm, sai lệch dưới 0.0000001R.
Lệnh chờ giả lập được đặt ngay khi nến đóng; bot thật chậm hơn vài giây nên có thể khớp ít hơn.
Nhật ký: `state/trades_fast.csv`, `state/predictions_fast.csv`.

```bash
python scripts/fast_walk.py 30 2022,2023,2024,2025,2026 price RLM60,RSM60,RLM120,RSM120,RLM240,RSM240 && python scripts/hold_check.py
python scripts/fast_train.py                                        # mô hình cho bot
python scripts/fast_replay.py 2026-01-01 2026-07-01 scored          # đối chiếu bot với backtest
```

## Chạy lại bản từng nến

```bash
python scripts/candle_build.py && python scripts/candle_walk.py && python scripts/candle_tune.py
python scripts/candle_walk.py --final && python scripts/candle_final.py && python scripts/candle_chart.py
python scripts/candle_train.py           # mô hình cho bot, nên làm lại mỗi quý
```

Mọi dự đoán của bot nằm trong `state/predictions.csv`. Đổi `engine: strategies` trong `config.yaml` để quay lại bản trước.

---

# Bản trước: AI lọc tín hiệu của 12 chiến lược

12 chiến lược chạy song song trên 10 coin Binance Futures. AI chấm điểm từng tín hiệu và chỉ giữ tín hiệu có lãi kỳ vọng sau phí. Bot hiện **chỉ giao dịch tiền giả**: mã không có hàm đặt lệnh thật.

![Kết quả](results/ketqua.png)

## Cách hoạt động

1. **Nến:** mỗi chiến lược chạy trên nến thường, Heikin-Ashi và nến làm mịn (EMA 6 rồi đổi sang Heikin-Ashi). Giá vào, SL, TP luôn dùng giá thật.
2. **Chiến lược:** đổi màu nến, cắt EMA 20/50, phá đỉnh/đáy 20 nến, Supertrend, MACD, Bollinger đảo chiều, RSI hồi, nến nhấn chìm, pin bar, nén rồi bung, động lượng 30 nến, ba nến liên tiếp.
3. **AI (LightGBM):** dự đoán lãi/lỗ kỳ vọng của từng tín hiệu từ chỉ báo, khối lượng mua/bán, mức đồng thuận giữa các chiến lược, xu hướng lớn của coin và BTC. Chỉ vào khi dự đoán trên 0.15R (R = số tiền rủi ro của lệnh).
4. **Khung vào lệnh:** 4h và 8h, cả long và short.
5. **Thoát lệnh:** theo xu hướng thì SL 2.5 ATR, chốt 30% ở 2 ATR, 30% ở 4 ATR, 40% còn lại bám đuôi 3 ATR. Đảo chiều thì SL 2 ATR, chốt 50% ở 1 ATR, 50% ở 2 ATR. Sau TP1, SL về hoà vốn.
6. **Rủi ro:** 0.5% vốn mỗi lệnh, tối đa 6 vị thế và 5 cùng chiều, ngừng mở lệnh khi lỗ 3% trong ngày hoặc 15% từ đỉnh.

## Kết quả sau phí, trượt giá và funding

| | 2022-2025 (dùng để chọn cấu hình) | 2026 (kiểm tra) |
|---|---|---|
| **Có AI, 4h + 8h (bản trước)** | +66.8% | **+11.3%** |
| Sụt giảm lớn nhất | -11.6% | -9.5% |
| Số lệnh | 729 (0.5/ngày) | 147 (0.4/ngày) |
| Tỉ lệ thắng / profit factor | 58% / 1.41 | 58% / 1.44 |
| Cùng tín hiệu, không AI | +17.8% | -9.0% |
| Bản nhiều lệnh (1h đến 8h, ngưỡng 0.05R) | +116.8%, sụt 19.1% | +22.9%, sụt 14.5%, 1.8 lệnh/ngày |
| Bản trước, trượt giá 0.07% thay vì 0.02% | +60.3% | +8.2% |
| Bản nhiều lệnh, trượt giá 0.07% | +57.1% | +8.4% |

AI được huấn luyện lại mỗi quý và chỉ học lệnh đã đóng trước quý đó. Cấu hình và mã được commit trước khi chấm 2026.

## Giới hạn cần biết

- **Chưa đủ để tin chắc.** 147 lệnh là ít. Bốc lại ngẫu nhiên lãi theo tuần của 2026 cho khoảng 90% từ -3% đến +29%, và 11% khả năng năm đó lỗ.
- **Phần lớn lãi đến từ short**, trong khi năm 2026 cả 10 coin giảm trung bình 51%. Khi thị trường tăng mạnh, kết quả có thể kém hơn. Long đơn lẻ gần như hoà vốn.
- Trong 2026, xét riêng từng tín hiệu qua ngưỡng 0.15R (gồm cả tín hiệu trùng nhau mà danh mục không vào), short 4h và 8h trung bình lỗ nhẹ (-0.08R và -0.04R). Lãi của danh mục vì vậy phụ thuộc một phần vào việc lệnh nào vào trước.
- Đã so 52 cấu hình trên 2022-2025, nên con số giai đoạn đó đẹp hơn thực tế. Giai đoạn 06-12/2026 từng được xem khi thử hai bot trước (chiến lược khác).
- 10 coin được chọn theo hiện tại. Funding tháng 12/2026 dùng mức mặc định 0.01% mỗi 8 giờ vì Binance chưa công bố file tháng.

## Chạy bot tiền giả

```bash
docker compose up -d --build     # hoặc: pip install -r requirements.txt && python run_bot.py
docker compose logs -f
```

Không cần khoá API. Lệnh đã đóng nằm trong `state/trades.csv`. Bot chỉ xét vào lệnh lúc nến 4h và 8h đóng.

## Làm lại từ đầu (không chạy trên máy đang có bot tiền thật, vì tốn bộ nhớ)

```bash
python scripts/download_data.py --end 2026-11 --end-day 2026-12-30
python scripts/build_trades.py          # giả lập mọi chiến lược
python scripts/walkforward.py && python scripts/tune.py
python scripts/walkforward.py --final && python scripts/final.py && python scripts/robust.py
python scripts/train.py                 # mô hình cho bot, nên làm lại mỗi quý
python scripts/train.py 2026-10-01 /tmp/q4.txt && python scripts/replay.py 2026-10-01 2026-12-01 /tmp/q4.txt
python -m pytest tests
```

`replay.py` chạy chính mã bot trên dữ liệu cũ: tháng 10-11/2026 khớp 34/34 lệnh với backtest. Bản Docker chưa được build thử. Bot chưa chạy với máy chủ Binance vì môi trường viết mã bị Binance chặn theo địa điểm.
