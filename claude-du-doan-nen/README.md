# Claude dự đoán nến kế tiếp tăng hay giảm

Mỗi khi nến 30 phút hoặc 4 giờ đóng, Claude xem 10 coin và cho xác suất nến kế tiếp tăng. Khi nến đó đóng, chương trình tự chấm đúng/sai và tính lãi lỗ sau phí nếu đã vào lệnh. Dùng gói Claude đang có, không cần API key. **Không có mã đặt lệnh và không cần khoá Binance.**

## Cách 1: Claude Code chạy nền (nên dùng)

Cần Python 3.10 trở lên và Claude Code đã đăng nhập bằng gói Claude (chạy `claude` một lần). Không phải cài thêm thư viện nào.

```
python du_doan.py chay
python du_doan.py cham      # xem bảng điểm
```

Khoảng 54 lần gọi mỗi ngày (48 nến 30 phút, 6 nến 4 giờ), mỗi lần gộp cả 10 coin, tính vào hạn mức của gói. Muốn bớt thì đổi `khung` trong `config.json` thành `["4h"]`, còn 6 lần mỗi ngày. Hết hạn mức thì nến đó bị bỏ qua.

## Cách 2: tác vụ hẹn giờ trong Claude Desktop

Mở một phiên Code trên máy trong thư mục này và nhắn:

> Tạo tác vụ hẹn giờ chạy mỗi 30 phút, vào phút 1 và 31, với nội dung: "Chạy `python du_doan.py hoi`. Nếu in ra KHÔNG CÓ NẾN MỚI thì dừng. Nếu không, chỉ dựa vào số liệu vừa in, không tra thêm giá ở đâu khác, ghi câu trả lời vào `state/tra_loi.json` theo mẫu được yêu cầu rồi chạy `python du_doan.py ghi`."

Ứng dụng phải mở và máy phải thức. Tác vụ có thể trễ vài phút; câu trả lời sau 1/3 nến (10 phút với nến 30 phút) bị bỏ.

Chỉ chạy một trong hai cách.

## Phải đoán đúng bao nhiêu mới có lãi

Nến Binance Futures 2026 của 10 coin. Giả định mức biến động như nhau khi đoán đúng và sai:

| Khung | Nến đổi trung bình | Cần đúng, phí và trượt giá 0.14% | Cần đúng nếu chỉ dùng lệnh chờ, phí 0.04% |
|---|---|---|---|
| 30 phút | 0.31% | 73% | 57% |
| 4 giờ | 0.89% | 58% | 52% |

## Thử trước

Claude (Opus 5.6) đoán 120 nến ngẫu nhiên của tháng 11-12/2026, không thấy tên coin, ngày hay giá thật. Bỏ 11 nến bị lộ kết quả qua mẫu khác, còn 109:

| Khung | Đúng | Khoảng tin cậy 95% |
|---|---|---|
| 30 phút | 30/60 = 50.0% | 38-62% |
| 4 giờ | 26/49 = 53.1% | 39-66% |
| Cả hai | 56/109 = 51.4% | 42-61% |

Chưa khác tung đồng xu. Mẫu này quá nhỏ để thấy lợi thế vài phần trăm. Claude trả lời cả loạt trong một phiên chat, không phải từng nến qua `claude -p`, và chương trình mặc định dùng Sonnet.

## Giới hạn

- Môi trường viết mã bị Binance chặn và chưa đăng nhập Claude Code, nên mới thử với Binance giả và câu trả lời giả. Chưa chạy thật đầu cuối.
- Dự đoán nằm trong `state/du_doan.jsonl`, kết quả trong `state/ket_qua.jsonl`.

Kiểm tra mã: `python -m pytest`
