# ResNet‑18 trên CIFAR‑10 · FP32 và Posit · 70 epoch

[Notebook Kaggle gộp](ResNet18_CIFAR10_FP32_vs_Posit_Lu2019_70ep.ipynb) chạy theo thứ tự FP32, Posit rồi tổng hợp. Gắn CIFAR‑10 PNG, bật GPU và chọn **Save Version → Save & Run All**. Notebook tự truyền checkpoint FP32 cuối epoch 1 sang Posit. Nếu cần thêm phiên, gắn output đã lưu và đặt `RESUME_FROM` tới thư mục `resnet18_cifar10_lu2019_two_cases` trong nguồn vừa gắn.

Notebook gộp mặc định dùng `POSIT_ENGINE="layer"`. Theo Hình 3, phép chuyển Posit đặt tại các tensor trọng số, activation, gradient trọng số, sai số truyền ngược và trọng số đã cập nhật. Bản mô phỏng này giữ các giá trị đã lượng tử hóa trong bộ đệm FP32 và dùng kernel PyTorch/cuDNN cho Conv, Linear và BatchNorm. Softmax và cross-entropy dùng FP32. Tệp model cuối đóng gói theo bit Posit. Báo cáo ghi riêng dung lượng tệp và bộ nhớ khi chạy, với nhãn `layer_posit_torch_fp32_mac`. Mục III mô tả huấn luyện Posit, còn Hình 3 chỉ ra vị trí ép kiểu và không đặc tả từng phép trung gian của BatchNorm hoặc loss. [Hình 3 và mục III](https://arxiv.org/html/1909.03831#S3)

Khi dùng `RESUME_FROM` với output bản cũ, notebook lấy lại baseline FP32 và checkpoint cuối epoch 1. Nhánh mới ghi vào `01_posit_layer`, bắt đầu Posit ở epoch 2. Chọn `POSIT_ENGINE="integer"` nếu muốn tiếp tục đường mô phỏng từng phép tính từ checkpoint `01_posit` cũ. Có thể đặt `POSIT_MAX_STEPS=5` để đo vài batch rồi đặt lại `None` để chạy đủ epoch.

| Notebook | Công việc |
| --- | --- |
| [00 · FP32 gốc](00_Train_ResNet18_FP32_70ep.ipynb) | Khởi tạo ResNet‑18 và huấn luyện FP32 đủ 70 epoch. Xuất checkpoint cuối epoch 1 và kết quả baseline. |
| [01 · Posit theo bài báo](01_Train_ResNet18_Posit_Lu2019_70ep.ipynb) | Dùng chung epoch 1 FP32 với baseline. Huấn luyện tiếp 69 epoch bằng Posit, chọn checkpoint theo validation rồi đánh giá toàn bộ test. |
| [02 · So sánh](02_So_sanh_FP32_Posit.ipynb) | Ghép dự đoán theo từng ảnh, xuất bảng, biểu đồ, chẩn đoán và đo tốc độ, bộ nhớ trên cùng máy. |

## Thiết lập chung

ResNet‑18 bản CIFAR có stem `3×3` stride 1, chiều rộng 64 và đầu phân loại 10 lớp. Cả hai ca dùng cùng CIFAR‑10 PNG, chia 45.000 train, 5.000 validation và 10.000 test. Seed 17, SGD momentum 0,9, LR đầu 0,1, weight decay 0,0005. Batch 32 giới hạn kích thước trung gian trên Kaggle. Giảm LR sau các epoch 14, 35 và 58, tương ứng với việc thu lịch 60/150/250 từ 300 xuống 70 epoch. Bài báo dùng batch 512 và 300 epoch. [Lu và cộng sự, mục III và Bảng III](https://arxiv.org/pdf/1909.03831#page=4)

| Phép tính trong nhánh Posit | Định dạng |
| --- | --- |
| Trọng số và activation ở Conv/Linear | Posit(8,1) |
| Gradient và sai số truyền ngược ở Conv/Linear | Posit(8,2) |
| Forward và cập nhật tham số BatchNorm | Posit(16,1) |
| Backward của BatchNorm | Posit(16,2) |

Từ checkpoint FP32 cuối epoch 1, notebook đo phân bố trên mẫu train và tính số mũ scale `s = round(mean(log₂(abs(x)))) + 2` trên giá trị khác 0. Chuyển kiểu theo `Q(x / 2ˢ) × 2ˢ`, dùng làm tròn về 0. Vị trí chuyển chưa có thống kê hoặc tensor toàn số 0 dùng scale 1. Các ca dùng chung thứ tự dữ liệu và lịch học. Số liệu bộ nhớ và tốc độ đặc trưng cho đường mô phỏng đã đo. [Lu và cộng sự, mục III](https://arxiv.org/html/1909.03831#S3)

## Chạy trên Kaggle

1. Import `00` và mở **Add Input** để gắn bộ CIFAR‑10 PNG. Bật GPU, chọn **Save Version → Save & Run All**. Sau khi notebook hoàn tất, mục Output chứa `FP32/fp32_warmup.npz` và `slide_bundle.zip`. [Dataset CIFAR‑10 PNG](https://www.kaggle.com/datasets/swaroopkml/cifar10-pngs-in-folders)
2. Import `01`, gắn cùng dataset và chọn output của `00` trong **Add Input**. Notebook tự tìm checkpoint. Nếu có nhiều bản, đặt `FP32_WARMUP` tới đúng file `fp32_warmup.npz`, ZIP hoặc thư mục output của `00`. [Hướng dẫn Kaggle](https://www.kaggle.com/docs/notebooks)
3. Khi phiên của notebook tách dừng, lưu output và đặt `RESUME_FROM` tới thư mục chứa `FP32/` hoặc `P8a/` của đúng ca. Giữ nguyên batch, dataset và checkpoint warm-up. Posit lưu checkpoint sau batch đầu và định kỳ. Nếu ca Posit đã xuất model và chưa xuất chẩn đoán do hết thời gian, gắn lại output và chạy `01` với `DIAGNOSTICS_ONLY = True`.
4. Import `02`, gắn hai output hoặc hai `slide_bundle.zip` cùng CIFAR‑10. Notebook yêu cầu đúng hai ca hoàn tất 70 epoch, cùng split và cùng mã SHA‑256 của warm-up. Có thể điền `BUNDLE_PATHS` để chỉ rõ hai bản kết quả.

## Số liệu xuất cho phần 6

- `6A_accuracy_storage.csv` và `6A_test_top1.png` ghi checkpoint được chọn, accuracy, macro‑F1, loss và chênh lệch với FP32.
- `6B_curves.csv`, `6B_learning_curves.png` và `6B_same_machine_benchmark.csv` ghi hội tụ, dung lượng tệp, RAM/VRAM, độ trễ p50/p95 và throughput. Phép đo cùng máy dùng cùng ảnh và batch. Tỷ số tốc độ lớn hơn 1 nghĩa là nhanh hơn FP32 trong phép đo đó.
- `6C_findings.csv`, `6C_by_class.csv`, `6C_quantization.csv` và `6C_optimizer_updates.csv` theo dõi điểm ngay lúc chuyển định dạng và sau huấn luyện. Các bảng ghi ảnh/lớp bị giảm điểm, tensor có giá trị về 0 hoặc vượt dải, và bước SGD bị lượng tử hóa. `6C_component_ranking.csv` ghi sai số theo trọng số, activation, gradient và lỗi truyền ngược, với scale 1 và scale theo lớp.

Phần 6 của slide được dùng làm bố cục trình bày. Kết quả đo quyết định mức cải thiện về bộ nhớ, tốc độ và độ chính xác. [Slide tham khảo](../docs/Posit8_Transformer_ASPLOS24_with_Posit4.pptx)
