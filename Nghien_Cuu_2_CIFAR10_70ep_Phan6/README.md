# Nghiên cứu 2 · CIFAR‑10 · 70 epoch · số liệu phần 6

Bộ này chạy **ResNet‑18 đầy đủ trên CIFAR‑10**, với một baseline FP32 gốc và 12 ca Posit. Hai notebook cuối tổng hợp kết quả và đo tốc độ/bộ nhớ cùng máy. Cấu trúc số liệu dựa trên phần 6 của slide tham khảo, slide 21–31, từ độ chính xác và hội tụ đến dung lượng và chẩn đoán từng lớp. [Slide tham khảo](../docs/Posit8_Transformer_ASPLOS24_with_Posit4.pptx)

| Notebook | Ca chạy |
| --- | --- |
| [00 · Baseline FP32](00_FP32_baseline_70ep.ipynb) | FP32 gốc suốt forward, backward và SGD. |
| [01 · Posit4](01_Posit4_es0_vs_es1.ipynb) | Posit(4,0), Posit(4,1). |
| [02 · Posit6](02_Posit6_es0_vs_es1.ipynb) | Posit(6,0), Posit(6,1). |
| [03 · Posit8](03_Posit8_es0_vs_es1.ipynb) | Posit(8,0), Posit(8,1). |
| [04 · Posit16](04_Posit16_es0_vs_es1.ipynb) | Posit(16,0), Posit(16,1). |
| [05 · Posit `es=2`](05_Posit4_vs_Posit6_es2.ipynb) | Posit(4,2), Posit(6,2). |
| [06 · Posit `es=2`](06_Posit8_vs_Posit16_es2.ipynb) | Posit(8,2), Posit(16,2). |
| [07 · Gộp phần 6](07_Gop_phan_6.ipynb) | Gộp bundle của FP32 và Posit thành bảng CSV, hình PNG và ghi chú phân tích. |
| [08 · Đo cùng máy](08_Do_bo_nho_toc_do_cung_may.ipynb) | Đo checkpoint đã train của từng ca trên cùng CPU hoặc GPU, trong tiến trình riêng. |

## Giao thức so sánh

| Train | Validation | Test | ResNet‑18 | Batch mặc định | Epoch |
| ---: | ---: | ---: | --- | ---: | ---: |
| 45.000 | 5.000 | 10.000 | Chiều rộng gốc 64 | 32 | **70** |

FP32 và Posit cùng seed 17, cùng ảnh và thứ tự ảnh, cùng crop/flip, cùng giá trị khởi tạo trước khi làm tròn và cùng lịch SGD. LR bắt đầu 0,1 và giảm 10 lần sau epoch 14, 35 và 58. Momentum 0,9, weight decay 0,0005. Validation chạy ở epoch 1 và 2, mỗi 5 epoch và ở epoch cuối. Mỗi ca chọn checkpoint theo validation top‑1 rồi đánh giá trên **toàn bộ test**. Bộ gộp chính thức chỉ nhận đủ 13 ca, cùng chữ ký cấu hình, đủ 70 epoch và trùng ID ảnh.

Mỗi ca Posit có **1 epoch warm-up FP32 và 69 epoch ở định dạng đích**. Các ca cùng dùng checkpoint cuối epoch 1 của baseline, với scale `2^(round(mean(log₂(abs(x)))) + 2)` ước lượng trên các giá trị khác 0 ở mẫu train FP32. Conv/Linear dùng định dạng đích cho W/A và cùng số bit với `es=2` cho G/E. BatchNorm dùng Posit(16,1) ở forward và Posit(16,2) ở backward. Phép chuyển dùng RTZ. Baseline dùng PyTorch FP32 với TF32 tắt. Ở ca Posit, GEMM trên GPU tách thành các phép nhân int8 tích lũy int32 rồi ghép kết quả chính xác bằng số nguyên. Các phép còn lại chạy trên CPU. [Lu và cộng sự, mục III](https://arxiv.org/pdf/1909.03831#page=3) · [GEMM nguyên của PyTorch/cuBLAS](https://raw.githubusercontent.com/pytorch/pytorch/main/aten/src/ATen/cuda/CUDABlas.cpp)

Batch 32 giới hạn bộ nhớ của mảng trung gian trong hiện thực Posit. Baseline T00 lịch sử dùng batch 128. Đối chứng chính thức được train mới với batch giống Posit. `FP32_DEVICE` mặc định chọn CUDA khi có, `POSIT_MATMUL="auto"` ưu tiên CUDA cho phép nhân nguyên. Chọn `numpy` để kiểm tra tham chiếu CPU. [Log T00 lịch sử](../results/cifar10/parts/Posit_ResNet18_CIFAR10_Part_slides_T00/records/T00_s17/metrics.csv)

### Đối chiếu trực tiếp với bài báo

| Tham số CIFAR‑10 | Lu và cộng sự | Thí nghiệm trong bộ notebook |
| --- | --- | --- |
| Kiến trúc | CIFAR‑ResNet‑18 | CIFAR‑ResNet‑18, chiều rộng 64 |
| Epoch và batch | 300 epoch, batch 512 | 70 epoch, batch 32 |
| LR và momentum | LR 0,1, momentum 0,9, giảm LR tại 60/150/250 | Cùng LR và momentum, mốc 14/35/58 theo tỷ lệ 70/300 |
| Warm-up | 1 epoch FP32 | 1 epoch FP32, lấy checkpoint cuối epoch 1 từ baseline |
| Định dạng chính | Conv W/A Posit(8,1), G/E Posit(8,2). BN lần lượt Posit(16,1) và Posit(16,2) | Ca `P8a` khớp các định dạng này. 11 ca còn lại khảo sát thêm số bit và `es`. |
| Độ chính xác công bố | Validation top‑1 FP32 93,40%, Posit 92,87%, chênh −0,53 điểm phần trăm | So trực tiếp với FP32 70 epoch trên cùng split. Số liệu bài báo là mốc tham khảo theo cấu hình 300 epoch. |

[Lu và cộng sự, mục III và Bảng III](https://arxiv.org/pdf/1909.03831#page=4)

## Chạy trên Kaggle

1. Import `00` và `01`–`06`, bật GPU và gắn cùng bộ CIFAR‑10 PNG bằng **Add Input**. Đặt `CIFAR_ROOT` nếu bạn gắn dữ liệu dưới tên đường dẫn khác. Gắn cùng dataset vào notebook `08` khi đo tốc độ và bộ nhớ. [CIFAR‑10 PNG của swaroopkml](https://www.kaggle.com/datasets/swaroopkml/cifar10-pngs-in-folders)
2. Chạy `00` đủ 70 epoch bằng **Save Version → Save & Run All**. Sau khi phiên hoàn tất, mở **Add Input** ở `01`–`06` rồi chọn output của `00` chứa `FP32/fp32_warmup.npz`. Bản hiện tại cũng lưu checkpoint này trong `slide_bundle.zip` của baseline. Nếu có nhiều bản, điền `FP32_WARMUP` bằng đường dẫn NPZ, ZIP hoặc thư mục output của đúng baseline đã được gắn vào phiên. Các ca Posit bắt đầu từ epoch 2. [Hướng dẫn Kaggle về tái sử dụng output](https://www.kaggle.com/docs/notebooks)
3. Giữ output đầy đủ khi dừng giữa chừng. `SESSION_MINUTES` mặc định 540 phút trên Kaggle, có checkpoint theo batch. Phiên mới dùng `RESUME_FROM` tới output riêng của notebook đó. Log Posit in ảnh/giây và thời gian huấn luyện ước tính còn lại trong epoch. Toàn bộ ma trận Posit có thể cần nhiều phiên vì đây là hiện thực phần mềm và còn phép toán trên CPU.
4. Gắn bảy `slide_bundle.zip` hoàn tất vào `07` và `08`. Notebook `07` xuất báo cáo accuracy và chẩn đoán. Notebook `08` chạy các model đã lưu, đánh giá trong tiến trình riêng trên **cùng máy**, mặc định CPU. Có thể chạy thêm lượt `BENCH_DEVICE="cuda"` để đo FP32 CUDA với đường Posit CPU + GEMM nguyên CUDA.

`slide_bundle.zip` chứa dữ liệu dựng slide, model xuất FP32 hoặc Posit đóng gói, và tensor đối chứng ở baseline. Để resume ca Posit, giữ `last.npz`, `best.npz` của ca và cùng file `fp32_warmup.npz` từ `00`. `DIAGNOSTICS_ONLY=True` đo lại checkpoint đã có. `ABLATION_IMAGES` điều khiển số ảnh cho phép đổi riêng activation của từng nhóm. Python cục bộ cần NumPy 2, Pillow, PyTorch, Matplotlib và psutil để lấy RSS.

PNG được đọc và giải mã một lần vào RAM. Bộ pixel đầy đủ chiếm khoảng 176 MiB, cộng phần quản lý mảng. Fingerprint vẫn tính từ nội dung tệp PNG gốc, nên checkpoint cũ cùng giao thức và nguồn dữ liệu có thể tiếp tục. Log Posit in batch 1, 2, 5 và mỗi 25 batch theo mặc định, với thời gian đọc batch, forward và loss, backward, cập nhật SGD và số phép GEMM đã tăng tốc hoặc chuyển sang CPU. Checkpoint được lưu sau batch đầu của mỗi epoch và theo lịch định kỳ. Hai GPU trong phiên Kaggle vẫn cần hiện thực phân phối riêng để cùng tham gia một lượt train.

Đường Posit rút các bit 0 chung từ mã trước khi giải mã toán hạng GEMM và dùng bảng ngưỡng nguyên khi làm tròn RTZ với mẫu số vô hướng. Bảng quy đổi mã giữa hai scale được dùng lại cho tensor lớn. Các phép đo chẩn đoán vẫn lưu giá trị trước khi làm tròn để tính underflow và clipping. Nhánh Posit tiếp tục dùng mã Posit và tích lũy nguyên chính xác.

## Chạy nối tiếp trên một máy

`run_full_study.py` dùng cùng cấu hình với notebook. Script chạy FP32 và lưu checkpoint cuối epoch 1, sau đó chạy sáu cặp Posit từ checkpoint đó rồi tự xuất báo cáo và benchmark. Chạy lại với cùng đường dẫn dữ liệu và thư mục output để tiếp tục từ checkpoint. `--device cuda` dùng FP32 CUDA và Posit với nhân ma trận nguyên CUDA. Tùy chọn này báo lỗi nếu CUDA không dùng được.

```powershell
python -B -u run_full_study.py --data 'D:\PositResNet18Study\data\cifar-10-batches-bin' --output 'D:\PositResNet18Study\full70' --device cuda
```

## Gắn các tệp lên slide

| Phần | Tệp | Cách đọc |
| --- | --- | --- |
| **6A · Thiết kế và kết quả** | `manifest.json`, `6A_accuracy_storage.csv`, `6A_accuracy_size_tradeoff.csv`, `6A_test_top1.png` | Số ảnh, định dạng W/A và G/E, epoch tốt nhất, val/test top‑1, macro‑F1, loss, chênh lệch so với FP32 theo điểm phần trăm. Bảng tradeoff giữ các cấu hình có top‑1 tốt nhất tại mức dung lượng tương ứng. |
| **6B · Hội tụ và tài nguyên** | `6B_learning_curves.png`, `6B_model_artifact.png`, `6B_same_machine_benchmark.csv`, `6B_forward_latency.png`, `6B_forward_ram.png`, `Toc_do_bo_nho_phan_6.md` | So hội tụ và dung lượng tệp thật. Đo riêng FP32, Posit nạp sẵn mã, Posit giữ đóng gói tới từng lớp. Có p50/p95, throughput, byte mã đang giữ, RAM và VRAM trong cùng môi trường. |
| **6C · Tại sao thấp hơn FP32** | `6C_findings.csv`, `6C_by_class.csv`, `6C_examples.csv`, `6C_quantization.csv`, `6C_fp32_weight_probe.csv`, `6C_fp32_activation_gradient_probe.csv`, `6C_component_ranking.csv`, `6C_group_ablation.csv`, `Noi_dung_phan_6.md` | So cặp trên cùng ảnh, xem lớp và ảnh mất dự đoán đúng, đối chiếu underflow, clipping, relative L2 và SQNR, rồi xem các phép can thiệp có kiểm soát. |

Độ trễ đo forward phần mềm sau chuẩn hóa ảnh và bao gồm giải mã, tích lũy, cùng mọi chuyển CPU–GPU bên trong đường Posit. Đo một lượt phần mềm có thể cho thấy Posit tiết kiệm dung lượng nhưng chậm hơn FP32. Tỷ số tốc độ trong notebook 08 lấy `p50 FP32 / p50 Posit` trên cùng máy và batch. Dung lượng tệp, byte tensor đang giữ, RAM và VRAM là những phép đo riêng.

## Truy nguyên chênh lệch

1. **Ảnh và lớp nào giảm.** Dùng `6C_by_class.csv` và `6C_examples.csv`. Bảng ghép cặp đếm riêng ảnh FP32 đúng nhưng Posit sai và ảnh có chiều ngược lại, kèm p-value McNemar chính xác.
2. **Giảm ở giai đoạn nào.** So FP32 ở epoch 1 với mô hình vừa chuyển sang định dạng đích trên cùng ảnh validation. Sau đó xem checkpoint tốt nhất và đường hội tụ để xác định phần thay đổi sau các epoch huấn luyện Posit.
3. **Tensor nào mất tín hiệu.** Đọc `6C_quantization.csv` theo `role` W/A/G/E/M. Tỷ lệ underflow là số giá trị khác 0 bị đưa về 0 chia cho số đầu vào khác 0. `relative_l2` và `sqnr_db` dùng phép đo trên mẫu. `6C_optimizer_updates.csv` cho biết bước khác 0 nào vẫn giữ nguyên mã trọng số. `6C_fp32_weight_probe.csv` áp các codec lên cùng trọng số Conv/Linear đã train FP32 với scale 1 và với scale calibration của ca Posit. Đây là đối chứng số học trên cùng đầu vào, bên cạnh số đo trong các ca huấn luyện.
4. **Kiểm tra từng nhóm activation.** `6C_group_ablation.csv` tăng activation của đúng một nhóm lên Posit16a trong lúc đánh giá, giữ cùng checkpoint trọng số và cùng ảnh. Nếu điểm phục hồi, báo cáo ghi nhóm nhạy và mức độ bằng chứng. `6C_sigma_ablation.csv` ghi đối chiếu sigma/no-scale khi bước chuyển sụp logits hoặc có tín hiệu giảm rõ. Kết quả từ những phép đo này được ghi theo phạm vi, vì lỗi trong lúc train và lỗi lượng tử hóa lúc suy luận có thể cùng tồn tại.

5. **Định dạng tốt ở phần nào.** `6C_component_ranking.csv` so W, A, G và E trên cùng tensor FP32 đã đo với checkpoint train xong. Bảng ghi định dạng thực của từng phần, relative L2, underflow và clipping. Dùng các phép đo này để giải thích cơ chế, rồi đối chiếu top‑1, dung lượng và benchmark cùng máy để xếp theo mục tiêu.

Giao thức chính thức mang mã `cifar10-full70-lu2019-fp32-warmup-v3`. Notebook tổng hợp và benchmark yêu cầu đủ 13 ca từ cùng checkpoint warm-up FP32 và toàn bộ split. Các checkpoint warm-up Posit16 của phiên bản cũ thuộc giao thức khác.
