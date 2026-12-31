# Bot nhiều chiến lược theo nến, có AI lọc lệnh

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
| **Có AI, 4h + 8h (bot đang dùng)** | +66.8% | **+11.3%** |
| Sụt giảm lớn nhất | -11.6% | -9.5% |
| Số lệnh | 729 (0.5/ngày) | 147 (0.4/ngày) |
| Tỉ lệ thắng / profit factor | 58% / 1.41 | 58% / 1.44 |
| Cùng tín hiệu, không AI | +17.8% | -9.0% |
| Bản nhiều lệnh (1h đến 8h, ngưỡng 0.05R) | +116.8%, sụt 19.1% | +22.9%, sụt 14.5%, 1.8 lệnh/ngày |
| Bot đang dùng, trượt giá 0.07% thay vì 0.02% | +60.3% | +8.2% |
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
