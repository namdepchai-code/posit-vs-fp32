# PositNN · LeNet-5 với Kaggle GPU T4 ×2

Bộ này có **7 notebook huấn luyện, mỗi notebook chứa hai cấu hình**, và một notebook tổng hợp. Có 13 cấu hình khác nhau. Notebook 07 dùng lại FP32 làm đối chứng và ưu tiên nạp checkpoint FP32 từ notebook 01 nếu bạn gắn Notebook Output của nó.

| Notebook | Hai cấu hình |
| --- | --- |
| 01 | FP32 và O12L10 |
| 02 | P16E1 và P12E1 |
| 03 | P10E1 và Q-P10E1 |
| 04 | P8E0 và Q-P8E0 |
| 05 | Q-P8E1 và Q-P8E2 |
| 06 | O12L8 và O12L12 |
| 07 | O10L10 và FP32 |
| 08 | Tổng hợp CSV, Excel, đồ thị và bảng dự báo thời gian của các notebook đã chạy |

## Chạy trên Kaggle

1. Import file `.ipynb` vào Kaggle Code. Mỗi notebook đã chứa mã GPU.
2. Trong **Add Input**, gắn **Fashion MNIST** của **Zalando Research**. Notebook đọc bốn tệp IDX trên Kaggle, kiểm tra SHA-256 và dùng 60.000 ảnh train cùng 10.000 ảnh test. [Dataset Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist)
3. Mở **Settings → Accelerator → GPU T4 x2**. Với notebook 08, chọn CPU. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [Thiết lập GPU của NVIDIA](https://docs.nvidia.com/datascience/deployment/26.10/platforms/kaggle/)
4. Chạy notebook 01 trước. Để lưu đầu ra, chọn **Save Version → Save & Run All**. Gắn Notebook Output đã lưu để tiếp tục ở phiên sau hoặc tổng hợp bằng notebook 08.

## Chọn 50 hay 100 epoch

- **EPOCHS = 50** là mặc định. Chọn **100** để tăng mục tiêu hoặc **"auto"** để chọn 100 nếu dự báo đủ thời gian, rồi thử 50. Chọn **1** để chỉ đo một epoch đầy đủ cho cả hai mô hình.
- Notebook đo epoch đầu của từng cấu hình trên chính phiên GPU rồi xuất **forecast.csv** cho 50 và 100 epoch. Khi đã có lịch sử, dự báo dùng trung vị của tối đa 3 epoch gần nhất.
- **HOURS = 6** là ngân sách cho cả cặp trong một notebook. Trình chạy dự phòng 25% thời gian mỗi epoch và hạ mốc nếu dự báo vượt ngân sách. **run_plan.json** ghi mốc yêu cầu, mốc được chọn và số epoch hoàn tất. Tổng thời gian chạy tất cả notebook còn phụ thuộc GPU quota.
- Checkpoint **latest.npz** ghi mỗi epoch hoàn tất. Có bản riêng ở 10, 50 và 100 khi đạt các mốc đó. Nếu bị ngắt giữa epoch, có thể gắn Notebook Output đã lưu và tiếp tục từ checkpoint.

## Giao thức và độ chính xác số học

- LeNet-5, chuẩn hóa dữ liệu, batch train toàn cục 64, batch test 1024, seed 2026, SGD momentum 0,5. Learning rate theo lịch bài báo trong 10 epoch đầu, sau đó giữ 1/64 cho phần mở rộng đến 50 hoặc 100. [Bài báo PositNN](https://arxiv.org/pdf/2105.00053) · [Mã PositNN 2021](https://github.com/hpc-ulisboa/posit-neuralnet/tree/64718d7642b11cc6a255f0de68b6435f0f803145)
- Mỗi GPU xử lý một nửa batch toàn cục. Hai tiến trình dùng NCCL để cộng gradient và giữ cùng trọng số. Với posit, gradient cục bộ đã qua làm tròn trước khi đồng bộ. Vì vậy số học của phép giảm gradient hai GPU có thể khác lượt C++ PositNN một tiến trình.
- Backend CUDA dùng mã posit dạng số nguyên. Chế độ tắt quire làm tròn sau mỗi phép nhân và cộng. Chế độ quire chứng nhận kết quả dot product bằng cận sai số FP64 và dùng số nguyên 128 bit cho các tổng còn mơ hồ. Cross-entropy và SGD áp kiểu posit tương ứng của từng cấu hình. Kết quả GPU có nhãn **cuda**. Bộ CPU nguồn gốc vẫn dùng để đối chiếu.

## Tệp kết quả

- **comparison.csv** và **PositNN_comparison.xlsx** ghi test accuracy, loss, ảnh/giây, giây/epoch, RAM đỉnh, dung lượng pool của từng GPU và byte trọng số đóng gói. So sánh chính dùng cùng mốc epoch. Có cột riêng cho các mốc 10, 50 và 100.
- **epochs_all.csv**, **per_class.csv**, **confusion_all.csv** và PNG cung cấp dữ liệu từng epoch, từng lớp và đồ thị.
- Mỗi cấu hình xuất trọng số nhị phân và metadata. Pool GPU gồm phần bộ nhớ CuPy giữ lại cho các phép tính. CUDA context và bộ nhớ thư viện ngoài pool nằm ngoài phép đo đó.
- Đầu ra mặc định nằm trong **/kaggle/working/positnn_t4x2**. Để gộp các cặp đã chạy trong các phiên riêng, gắn Notebook Outputs của chúng vào notebook 08.
