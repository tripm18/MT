# Bot AI dự đoán mỗi giây (Binance USDⓈ-M Futures)

Bản nghiên cứu và backtest: AI dự đoán lại mỗi giây cho 6 coin, bộ máy giao dịch có quản lý rủi ro.

> **Kết quả: LỖ sau phí trên dữ liệu ngoài mẫu.** Chưa có phần đặt lệnh thật, và chưa nên viết phần đó.

## Kết quả

Vốn giả lập 1000 USDT, phí maker 0,02% và taker 0,05%, độ trễ 1 giây. Tham số chọn trong 96 bộ trên giai đoạn phát triển, sau đó chấm một lần trên giai đoạn kiểm tra.

| Cách giao dịch | Phát triển 01/09-15/11 | Kiểm tra 16/11-28/12 | Lệnh/ngày (kiểm tra) | Kiểm tra, nếu không có phí |
|---|---|---|---|---|
| Kén lệnh nhất | +0,6% (chỉ 13 lệnh) | **-2,1%** | 1,9 | -1,7% |
| Hằng ngày | -1,9% | **-6,2%** | 14 | -0,5% |
| Liên tục | -31,2% | **-40,4%** | 77 | -1,4% |

Cầu dao sụt giảm 10% được tắt để thấy trọn giai đoạn. Khi bật, cách "liên tục" dừng ở -10%.
"Không có phí" vẫn phải trả chênh lệch giá mua/bán.

AI đoán đúng hướng 10 giây tới khoảng 57-60% khi tín hiệu rõ, nhưng phần giá thu được chỉ 0,3-0,4 bp (0,003-0,004%), trong khi một vòng vào ra tốn ít nhất 4 bp phí nếu cả hai lệnh đều là maker và 10 bp nếu đều là taker.

## Cách hoạt động

- `sbot/data.py`: gộp lệnh khớp thành thanh 1 giây.
- `sbot/features.py`: 54 đặc trưng mỗi giây (đà giá, dòng tiền mua/bán chủ động, biến động, VWAP, BTC dẫn dắt, cả thị trường). Tính trực tiếp trên đoạn đuôi 2 giờ cho kết quả giống hệt backtest.
- `scripts/walkforward.py`: 4 mô hình LightGBM (10 giây, 1, 5, 15 phút), học lại khoảng 15 ngày một lần trên 50 ngày trước đó.
- `sbot/engine.py`: `step()` xử lý đúng một giây: khớp lệnh, SL/TP, SL động, cầu dao, vào lệnh. Mọi ngưỡng nằm trong `Params`.

## Chạy lại

```bash
pip install -r requirements.txt
python scripts/download_data.py --start 2026-07-01 --end 2026-12-28   # khoảng 7 phút, 1,8 GB
python scripts/walkforward.py                                         # khoảng 15 phút với 4 nhân
python scripts/signal_report.py                                       # độ chính xác dự đoán
python scripts/tune.py                                                # chỉ dùng giai đoạn phát triển
python scripts/final.py                                               # chấm giai đoạn kiểm tra
python -m pytest tests
```

## Giới hạn

- Kho dữ liệu công khai của Binance ngừng có sổ lệnh từng tích tắc (bookTicker) từ 03/2024, nên giá mua/bán được suy từ lệnh khớp cuối với chênh lệch 1 bước giá.
- Lệnh limit chỉ tính là khớp khi giá đi xuyên qua mức đặt. Cách này thận trọng, kết quả thật có thể nhỉnh hơn một chút.
- Chưa tính phí funding.
- Giai đoạn kiểm tra đã được xem, nên lần chỉnh sau cần dữ liệu mới.
