# Tài liệu Bàn giao Dự án — Task 3: Nhận diện Biển số Xe Ô tô (LPR)

**Ngày cập nhật:** 04/12/2026  
**Repository GitHub:** `https://github.com/Manny402/Group11-Deep-Learning-Final-Project.git` (nhánh `main`)  
**Google Drive dùng chung của nhóm:** `https://drive.google.com/drive/folders/12-9ozi4n27ZSAGTSLeuUGMIHIEGR1ApQ?usp=drive_link`

Tài liệu này giúp **thành viên mới** (và **agent mới**, xem thêm [`docs/AGENT_BRIEF.md`](AGENT_BRIEF.md)) nắm trọn bối cảnh, tiến độ hiện tại và tiếp tục hoàn thành phần còn lại mà không cần hỏi lại từ đầu.

---

## 1. Tổng quan Dự án trong 1 Phút

* **Bài toán (Task 3 — Image-to-Sequence Prediction):** Nhận đầu vào là ảnh biển số xe ô tô đã cắt (`64 × 160` RGB) và dự đoán chuỗi ký tự biển số đầu ra (độ dài 7–9 ký tự).
* **Phạm vi dữ liệu đã chốt:** Cả **2 loại biển số xe ô tô** trong bộ VNLP — **`one_row`** (biển dài 1 hàng) và **`two_rows`** (biển vuông 2 hàng); **loại bỏ** tập biển xe máy (`two_rows_label_xe_may`) do lệch domain (camera bãi xe ban đêm lóa đèn hậu) và khác cấu trúc chuỗi.
* **Mô hình duy nhất (PyTorch):** `VGG-CNN Encoder (4 khối VGG + BatchNorm, giữ lưới không gian 4×20) → Row-major Flatten (80 bước) → BiLSTM Encoder → Bahdanau Attention → LSTM Decoder + Softmax` (`4,587,106` tham số).
  * Thiết kế giữ nguyên lưới `4 × 20` để cùng 1 mô hình đọc mượt cả biển 1 hàng lẫn biển 2 hàng mà không làm chồng chập ký tự hàng trên–hàng dưới.
  * Giải mã hỗ trợ cả **Greedy Search** và **Beam Search (`k = 3`)**.
* **Chỉ số đánh giá bắt buộc:** **`R²`** (bình phương hệ số tương quan Pearson), **`NSE`** (Nash–Sutcliffe Efficiency), **`MAE`**, **`RMSE`** áp dụng cho mô hình Sequence-to-Sequence theo 2 dạng:
  1. Trên phân phối xác suất **Softmax vs. One-Hot** tại các vị trí khác `<pad>` *(phương pháp chính)*.
  2. Trên chuỗi chỉ số **Token ID (`N × 10`)** sau giải mã *(đối chiếu cùng cấu trúc chuỗi nhiều bước với Task 2)*.
  * Kèm `Character Accuracy (%)` và `Exact Plate Accuracy (%)` để đối chiếu trực quan.
* **Tổ chức gọn nhẹ:** Toàn bộ Task 3 được gói gọn trong **2 file Notebook tiếng Anh độc lập** (`01_preprocess_data.ipynb` và `02_train_val_test.ipynb`), không tách lẻ nhiều file `.py` để mọi thành viên chạy trực tiếp trên **VS Code + Google Colab GPU** dễ nhất.

---

## 2. Tiến độ Hiện tại: Đã làm được gì & Còn gì chưa làm?

### 2.1. Những việc ĐÃ HOÀN THÀNH
- [x] **Khảo sát & kiểm toán dữ liệu VNLP:**
  * Phát hiện lỗi mô tả tọa độ trong README gốc của bộ dữ liệu: 4 số cuối tên file là `(x_min, y_min, x_max, y_max)` chứ không phải `(x, y, width, height)`.
  * Lọc nhãn hợp lệ bằng regex biển ô tô Việt Nam `^[0-9]{2}[A-Z]{1,2}[0-9]{4,5}$`: loại bỏ đúng **34 ảnh lỗi gõ nhãn** (`17` ở `one_row`, `17` ở `two_rows`), giữ lại **31,670 ảnh sạch** (`19,069 one_row` + `12,601 two_rows`) thuộc **17,681 biển số duy nhất**.
  * Phát hiện có hơn 10,000 xe xuất hiện ở cả tập `one_row` (biển trước) lẫn `two_rows` (biển sau) $\rightarrow$ bắt buộc phải chia tập gom nhóm theo `plate_text`.
- [x] **Tiền xử lý, cắt ảnh & đóng gói (`01_preprocess_data.ipynb` đã chạy hoàn chỉnh):**
  * Cắt toàn bộ `31,670` biển số (+ biên đệm `2px`), resize về `64 × 160` RGB, loại bỏ nền xe và dòng chữ ngày giờ ở góc ảnh gốc.
  * Chia tập **Grouped Split 70/15/15** không rò rỉ dữ liệu (`0` biển trùng giữa `train / val / test`), khóa cứng trong `data_processed/split_grouped.csv`:
    * **Train:** `22,123` ảnh (`13,345 one_row` + `8,778 two_rows` — `69.85%`)
    * **Val:** `4,732` ảnh (`2,825 one_row` + `1,907 two_rows` — `14.94%`)
    * **Test:** `4,815` ảnh (`2,899 one_row` + `1,916 two_rows` — `15.20%`)
    * **SHA256 cố định:** `6047ad26678478d8656565367905bd049f41c753199fc9024109a6fd81d7be29`
  * Đóng gói `data_processed/vnlp_car_crops.zip` (`175.78 MB`) và đã đẩy lên GitHub bằng Git LFS.
  * Xuất 2 biểu đồ EDA: `outputs/eda_before_after_crop.png` và `outputs/eda_distributions.png`.
- [x] **Hoàn thiện code & kiểm thử (Smoke Test) cho `02_train_val_test.ipynb`:**
  * Đã tích hợp sẵn link Google Drive dùng chung (tự tìm `Task 3/vnlp_car_crops.zip` trên Drive/Shortcut, tự fallback sang tải bằng `gdown` nếu chưa gắn Shortcut).
  * Đã chuyển toàn bộ Markdown, comment và log ở cả 2 notebook sang **tiếng Anh** và bỏ toàn bộ tham chiếu giáo trình/chương học.
  * Đã chạy kiểm thử kỹ thuật (`nbformat.validate`, Python AST, Drive lookup/unzip, forward/backward + `Adam`, Greedy & Beam Search, và kiểm tra công thức `R²` vs `NSE`) $\rightarrow$ **PASS 100%**.
- [x] **Khởi tạo GitHub & Git LFS:** Đã push commit đầu tiên `b7c2aeb` lên `Manny402/Group11-Deep-Learning-Final-Project`.

### 2.2. Những việc CHƯA HOÀN THÀNH (Cần người nhận tiếp tục)

| Ưu tiên | Hạng mục chưa hoàn thành | Trạng thái chi tiết | Đầu ra kỳ vọng |
| :---: | :--- | :--- | :--- |
| **P1 (Bắt buộc)** | **Upload `vnlp_car_crops.zip` lên Google Drive chung** | Cần xác nhận file `data_processed/vnlp_car_crops.zip` (`175.78 MB`) đã nằm trong thư mục con **`Task 3`** của link Drive chung và bật chia sẻ *"Anyone with the link"* (hoặc chia sẻ quyền Editor cho các thành viên). | `Task 3/vnlp_car_crops.zip` có mặt trên Drive |
| **P1 (Bắt buộc)** | **Chạy huấn luyện & đánh giá cuối (`02_train_val_test.ipynb`) trên Colab GPU (T4)** | Notebook hiện chưa được chạy thật trên GPU (`0/8` cell có output). Cần chạy trọn vẹn tối đa 30 epochs (~8–15 phút trên GPU T4), sau đó chấm tập `test` 1 lần duy nhất (Greedy & Beam Search `k=3`). | `checkpoints/best_model.pt`, `outputs/train_history.csv`, `outputs/training_curves.png`, `outputs/test_metrics_summary.csv`, `outputs/test_metrics_per_step.csv`, `outputs/test_predictions.csv`, `outputs/attention_visualization.png`, `outputs/sample_predictions.png` |
| **P1 (Bắt buộc)** | **Đồng bộ kết quả & Notebook đã có output lên GitHub** | Sau khi chạy xong trên Colab, chép các file `.csv` và `.png` từ Drive `outputs/` về thư mục `outputs/` của repo (cùng file `02_train_val_test.ipynb` đã lưu output) rồi `git commit` & `git push`. *(Không nên đẩy file checkpoint `.pt` quá lớn lên Git trừ khi cần thiết — giữ `.pt` trên Drive).* | Commit kết quả cuối trên GitHub |
| **P2 (Bắt buộc)** | **Viết phần Task 3 & Kết luận vào Báo cáo Word** | File báo cáo `Final Major Assignment Report 2026.docx` nằm ở thư mục cha trên máy local (chưa nằm trong repo này). Cần điền Mục 3.1–3.4 và Part 3 bằng số liệu thật từ `outputs/*.csv` và hình từ `outputs/*.png`. | Hoàn thiện phần Task 3 trong báo cáo Word |
| **P3 (Tùy chọn)** | **Chạy lại phần vẽ EDA ở `01_preprocess_data.ipynb`** | Hai ảnh `outputs/eda_before_after_crop.png` và `outputs/eda_distributions.png` hiện có được xuất trước khi đổi notebook sang tiếng Anh nên nhãn trên hình vẫn đang là tiếng Việt. Nếu muốn báo cáo đồng bộ 100% tiếng Anh, chỉ cần chạy lại Cell 5 của Notebook 1 *(chú ý: KHÔNG ghi đè `split_grouped.csv`)*. | 2 ảnh EDA bản tiếng Anh |

---

## 3. Hướng dẫn Chạy tiếp Ngay (Cho Người nhận trên Laptop Cá nhân)

### Bước 1: Clone repo & kiểm tra file dữ liệu
```bash
git clone https://github.com/Manny402/Group11-Deep-Learning-Final-Project.git
cd Group11-Deep-Learning-Final-Project
git lfs pull
```
*(Nếu `data_processed/vnlp_car_crops.zip` chưa có trên thư mục **`Task 3`** của Google Drive dùng chung, hãy upload file này từ máy lên `Task 3/vnlp_car_crops.zip` trên Drive).*

### Bước 2: Thiết lập Google Drive (khuyến nghị để lưu Checkpoint bền vững)
1. Mở link Drive chung: `https://drive.google.com/drive/folders/12-9ozi4n27ZSAGTSLeuUGMIHIEGR1ApQ?usp=drive_link`
2. Bấm **Organize $\rightarrow$ Add shortcut $\rightarrow$ My Drive** (để thư mục dùng chung hiện trong *My Drive* của bạn).
3. Nếu không thêm shortcut, Notebook 2 vẫn sẽ tự động tải `Task 3/vnlp_car_crops.zip` qua `gdown` (miễn là link Drive bật quyền *Anyone with the link*), và lưu checkpoint về `MyDrive/DL_Task3_LPR/`.

### Bước 3: Chạy `02_train_val_test.ipynb` trên Google Colab GPU (qua VS Code hoặc trình duyệt)
* **Cách A — Ngay trong VS Code:**
  1. Cài 3 extension: `Python`, `Jupyter`, và `Google Colab` (của Google).
  2. Mở `02_train_val_test.ipynb` $\rightarrow$ góc phải trên bấm **Select Kernel** $\rightarrow$ **Colab** $\rightarrow$ **New Colab Server** $\rightarrow$ chọn **GPU (T4)**.
  3. Nhấn `Ctrl + Shift + P` $\rightarrow$ chạy **`Colab: Mount Google Drive to Server...`**.
  4. Bấm **Run All**.
* **Cách B — Trên trình duyệt Google Colab:**
  1. Upload hoặc mở `02_train_val_test.ipynb` trực tiếp từ GitHub trên `colab.research.google.com`.
  2. Chọn **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU**.
  3. Chọn **Runtime $\rightarrow$ Run all**.

> **Lưu ý khi Colab ngắt kết nối:** Sau mỗi epoch, Notebook 2 đều tự lưu `last_checkpoint.pt` và `train_history.csv`. Nếu hết phiên hoặc rớt mạng, chỉ cần **Run All** lại — code sẽ tự động nạp `last_checkpoint.pt` và chạy tiếp từ epoch dở dang.

---

## 4. Các Quy tắc Quan trọng Không Được Phá

1. **KHÔNG tạo lại hoặc sửa `data_processed/split_grouped.csv`:** Bản chia tập đã được khóa cố định (`SHA256: 6047ad26678478d8656565367905bd049f41c753199fc9024109a6fd81d7be29`). Mọi lần chạy đều phải dùng chung bản split này.
2. **KHÔNG bật `RandomHorizontalFlip`:** Lật ngang ảnh biển số sẽ đảo ngược chuỗi ký tự thành vô nghĩa.
3. **Giữ đúng phạm vi kiến trúc & thước đo đã chốt:** Không thêm `Positional Encoding`, `CTC Loss`, `AdamW`, hay bỏ bộ 4 chỉ số `R²`, `NSE`, `MAE`, `RMSE`.
4. **Không tự bịa số liệu báo cáo:** Mọi con số đưa vào Mục 3.4 của báo cáo Word phải lấy nguyên gốc từ `outputs/test_metrics_summary.csv` và `outputs/test_metrics_per_step.csv`.
5. **Luôn `git pull` trước khi `git push`:** Đặc biệt khi nhiều thành viên hoặc agent cùng cập nhật kết quả/tài liệu.

---

## 5. Xử lý Nhanh Sự cố Thường gặp

| Sự cố | Nguyên nhân & Cách xử lý |
| :--- | :--- |
| `drive.mount` treo trên VS Code | Dùng lệnh `Ctrl+Shift+P` $\rightarrow$ `Colab: Mount Google Drive to Server...`, hoặc cập nhật extension `Google Colab` lên bản mới nhất. Nếu vẫn không mount được, Cell 1 tự fallback sang tải zip bằng `gdown`. |
| `Could not find 'Task 3/vnlp_car_crops.zip'` | Kiểm tra lại tên thư mục con trên Drive phải chính xác là **`Task 3`** (có dấu cách, viết hoa chữ `T`), bên trong có `vnlp_car_crops.zip`, và quyền chia sẻ đang là *"Anyone with the link"*. |
| `Out of Memory (CUDA OOM)` trên GPU | Giảm `CONFIG["batch_size"]` từ `64` xuống `32` ở Cell 1 của `02_train_val_test.ipynb` (trên T4 16GB thì `batch_size=64` chạy rất dư dả, thường chỉ tốn ~2–3 GB VRAM). |
| `vnlp_car_crops.zip` chỉ nặng ~130 bytes sau khi clone | Máy chưa cài Git LFS $\rightarrow$ cài `git-lfs` rồi chạy `git lfs pull` (hoặc lấy trực tiếp file zip từ Google Drive dùng chung). |
