# ResNet‑18 CIFAR‑10 dùng Posit toàn bộ

Các ca mặc định là **Posit(4,1), Posit(6,1), Posit(8,1) và Posit(16,1)**. Mỗi ca dùng cùng một định dạng cho cả mô hình. Có hai đường vào độc lập.

| Lệnh | Trọng số ban đầu | Phạm vi Posit |
| --- | --- | --- |
| `train` | Khởi tạo bằng số nguyên rồi làm tròn sang Posit | Forward, loss, backward, thống kê BatchNorm, momentum và cập nhật SGD từ bước đầu. |
| `infer` | Checkpoint `.npz` Posit từ `import-t00` hoặc từ `train` | Tiền xử lý pixel, Conv, BatchNorm, ReLU, cộng residual, pooling, Linear và loss đánh giá. |

Conv và Linear tích lũy tích vô hướng chính xác bằng số nguyên rồi làm tròn về mã Posit. Phép cộng, nhân, chia và căn bậc hai cũng dùng trung gian nguyên. `exp` và `log` của cross-entropy dùng chuỗi tính gần đúng trên số nguyên điểm cố định 384 bit phần lẻ, rồi trả về mã Posit. Backward dùng công thức đạo hàm của từng lớp với các phép tính làm tròn về Posit. Ảnh gốc, nhãn, chỉ số, số đếm và bộ đo thời gian giữ kiểu phù hợp với dữ liệu của chúng. PyTorch chỉ được nạp khi nhập checkpoint T00 và phần chuyển đổi đọc trực tiếp bit IEEE của checkpoint.

Mã định dạng `(n, es)` và lượng tử hóa gần nhất, hòa chọn mã chẵn, đi theo quy ước notebook cũ. Kết quả hữu hạn vượt dải được bão hòa và kết quả đủ nhỏ có thể về 0. Với Posit ít bit, LR có thể làm tròn về 0 khi giảm theo lịch. Xem `lr_posit` trong kết quả mỗi epoch. Epsilon của BatchNorm có sàn bằng `minpos` để phép chia luôn xác định. Các mảng dùng container `int8` hoặc `int16` cho mã Posit có dấu, tùy số bit. [Posit Standard 2022](https://posithub.org/docs/posit_standard-2.pdf)

## Chạy trên máy này

Các lệnh dưới đây chạy từ trong `Posit_ResNet18_Full_Posit`. Cài NumPy và Pillow từ `requirements.txt`. Lệnh nhập T00 cần thêm PyTorch.

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
```

Giải nén [gói đầu ra T00](../kaggle_outputs/Posit_ResNet18_CIFAR10_Part_slides_T00.zip) ở thư mục gốc của repo để có tệp checkpoints/T00_s17/best.pt trước khi chạy import-t00.

Đổi `C:\data\cifar10` thành thư mục bộ PNG có `train/<lớp>` và `test/<lớp>`. Khi huấn luyện, runner chia train/validation theo lớp với seed 2026. Cấu trúc đủ của bộ PNG cho 45.000 ảnh train, 5.000 validation và 10.000 test.

```powershell
python -B run.py import-t00 --checkpoint "..\checkpoints\T00_s17\best.pt" --output runs/t00
python -B run.py infer --data "C:\data\cifar10" --checkpoints runs/t00 --eval-limit 10
python -B run.py train --data "C:\data\cifar10" --epochs 1 --train-limit 2 --eval-limit 2 --log-every 1
```

Để kiểm tra luồng khi chưa có CIFAR-10, dùng `python -B run.py train --synthetic --formats P8a`. Để chạy một định dạng khác có trong notebook cũ, truyền ví dụ `--formats P6b P8b`. `--formats all` chọn cả 11 định dạng. Để suy luận từ checkpoint do lệnh `train` tạo, trỏ `--checkpoints` tới `runs/train`.

Muốn dùng toàn bộ dữ liệu, bỏ `--train-limit` và `--eval-limit`. Cài `--epochs 70` nếu muốn dùng số epoch như profile cũ. Đường này chạy trên CPU và có thể mất rất lâu với tập đầy đủ. Thời gian `forward_seconds` đo phần forward CPU của cả tập đánh giá đã chọn.

Mỗi định dạng ghi một `metrics.json`. Huấn luyện ghi thêm `best.npz` được chọn theo độ chính xác validation. `runs/t00/` chứa checkpoint đã chuyển từ T00, sẵn sàng cho lệnh `infer`.

## Chạy trên Kaggle

Mở [Full_Posit_Kaggle.ipynb](Full_Posit_Kaggle.ipynb), gắn bộ PNG CIFAR‑10 cũ và thư mục mã nguồn qua **Add Input**. Khi chọn `TASK = "infer"`, gắn thêm ZIP T00 cũ hoặc đặt `POSIT_CHECKPOINTS` tới thư mục chứa checkpoint Posit. Chọn `TASK`, `FORMATS` và `PROFILE` ở ô đầu. Kết quả nằm trong `/kaggle/working/posit_full_cases`.

## Kết quả chạy mẫu

`runs/sample_infer/` dùng checkpoint T00 epoch 60 và 10 ảnh test thật, mỗi lớp một ảnh. Các hàng nguồn có ID 0, 1, 3, 4, 6, 11, 12, 13, 22 và 25 trong split `test`. Đây là kiểm tra luồng trên một mẫu nhỏ. [CIFAR-10 tại Hugging Face](https://huggingface.co/datasets/uoft-cs/cifar10)

`runs/sample_train/` dùng hai ảnh train thật cho một bước SGD mỗi định dạng. Mỗi lượt đánh giá dùng hai ảnh. `P4z` dùng `--lr 0.25` vì LR `0.1` làm tròn về 0 trong định dạng đó. Những checkpoint này dùng để kiểm tra đường cập nhật. Kết quả cho cả tập cần chạy với profile đầy đủ.
