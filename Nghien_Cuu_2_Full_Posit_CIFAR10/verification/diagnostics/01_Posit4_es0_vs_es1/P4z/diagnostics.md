# Chẩn đoán P4z

So sánh cùng mẫu validation. Các bước SGD thăm dò chạy trên bản sao checkpoint.

| Checkpoint | Đúng / tổng | Top‑1 | Loss | Logits bằng nhau |
| --- | ---: | ---: | ---: | ---: |
| warmup | 1/4 | 25.00% | 1.9758 | 0 |
| transferred | 0/4 | 0.00% | 2.3022 | 4 |
| current | 0/4 | 0.00% | 2.3022 | 4 |
| best | 0/4 | 0.00% | 2.3022 | 4 |

## Dấu hiệu và bằng chứng

- Độ tin cậy thấp với 2 ảnh train, 4 ảnh validation và 1 epoch đích đã hoàn tất. Mỗi ảnh validation tương ứng 25.00 điểm phần trăm.
- Tập train thiếu 8/10 lớp. Xem số ảnh theo lớp trong báo cáo.
- Scale được ước lượng từ 2 ảnh train. Nếu nhiều lớp bị underflow hoặc clipping, hãy đo lại với nhiều batch calibration hơn.
- Cả 4/4 ảnh có 10 logits bằng nhau. Argmax chọn lớp đầu theo quy tắc xử lý hòa.
- Tín hiệu trên mẫu đo cho thấy mất 1 ảnh đúng và có thêm 0 ảnh đúng ngay sau khi chuyển từ warm-up Posit16 (p=1).
- Warm-up Posit16 đã ở mức dự đoán lớp phổ biến nhất hoặc thấp hơn trên cùng mẫu validation.
- transfer · A/blocks.2.add có 8192/8192 giá trị khác 0 trước lượng tử hóa bị về 0. Xem từng lớp trong quantization.csv.
- Chỉ đổi sigma từ 2 sang -1 đã giảm số ảnh có logits bằng nhau từ 4/4 xuống 0/4 ngay ở bước chuyển định dạng. Scale ảnh hưởng trực tiếp đến hiện tượng này trên mẫu đã đo.

## Đối chiếu khi chỉ thay sigma lúc chuyển định dạng

| Sigma | Đúng / tổng | Logits bằng nhau |
| ---: | ---: | ---: |
| 2 | 0/4 | 4 |
| 1 | 0/4 | 4 |
| 0 | 0/4 | 4 |
| -1 | 1/4 | 0 |

Các giá trị này dùng cùng checkpoint warm-up và cùng ảnh validation. Đo sau khi chuyển định dạng, trước khi huấn luyện với sigma mới.

Đọc `quantization.csv` cho từng phép lượng tử hóa và `optimizer_updates.csv` cho từng tham số.
