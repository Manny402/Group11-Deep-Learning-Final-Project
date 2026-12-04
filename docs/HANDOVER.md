# Tài liệu Bàn giao Dự án — Task 3: Nhận diện Biển số Xe Ô tô (LPR)

**Ngày cập nhật:** 05/12/2026  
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
  * Kèm `Character Accuracy (%)` (độ chính xác token theo vị trí, **không** dựa trên khoảng cách chỉnh sửa/edit distance) và `Exact Plate Accuracy (%)` để đối chiếu trực quan.
  * **Quy ước tính điểm:** cả 4 chỉ số (ở cả 2 dạng) chỉ tính trên các vị trí đáp án khác `<pad>` (các ký tự biển số + đúng 1 token `<eos>`). Dự đoán của **cả 2 bộ giải mã** sau token `<eos>` đầu tiên được gán về `<pad>`. `NSE` / `R²` trả về `NaN` khi tổng bình phương xấp xỉ 0 (`< 1e-12`); `MAE` / `RMSE` luôn được báo cáo.
  * **Bộ giải mã chính (headline): Beam Search (`k = 3`)**, được khai báo trước khi chạy test; Greedy là kết quả phụ. Tập `test` không được dùng để chọn bộ giải mã.
  * **Khoảng tin cậy:** nhóm `Overall` có CI 95% theo cluster bootstrap (lấy mẫu lại theo `plate_text`, `B = 1000`, seed `42`) trong `outputs/test_metrics_ci.csv`.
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
    * **SHA256 cố định (byte gốc, xuống dòng CRLF):** `6047ad26678478d8656565367905bd049f41c753199fc9024109a6fd81d7be29` — khớp với bản trong file zip và bản checkout trên Windows.
    * **SHA256 sau khi chuẩn hóa xuống dòng về LF:** `34d84f1010c8e5a59df7159130ab8181c764c3e31a1efe5ab4cfdee2e1334c74` — giống nhau trên mọi hệ điều hành; đây là giá trị Notebook 2 kiểm tra khi khởi động.
  * Đóng gói `data_processed/vnlp_car_crops.zip` (`175.78 MB`) và đã đẩy lên GitHub bằng Git LFS.
  * Xuất 2 biểu đồ EDA: `outputs/eda_before_after_crop.png` và `outputs/eda_distributions.png`.
- [x] **Hoàn thiện code & kiểm thử (Smoke Test) cho `02_train_val_test.ipynb`:**
  * Đã tích hợp sẵn link Google Drive dùng chung (tự tìm `Task 3/vnlp_car_crops.zip` trên Drive/Shortcut, tự fallback sang tải bằng `gdown` nếu chưa gắn Shortcut).
  * Đã chuyển toàn bộ Markdown, comment và log ở cả 2 notebook sang **tiếng Anh** và bỏ toàn bộ tham chiếu giáo trình/chương học.
  * Đã chạy kiểm thử kỹ thuật (`nbformat.validate`, Python AST, Drive lookup/unzip, forward/backward + `Adam`, Greedy & Beam Search, và kiểm tra công thức `R²` vs `NSE`) $\rightarrow$ **PASS 100%**.
- [x] **Gia cố `02_train_val_test.ipynb` để chạy GPU thật** (mô hình, siêu tham số và động lực huấn luyện giữ nguyên):
  * **Lưu trữ:** trên Colab, checkpoint và kết quả chỉ được ghi vào **Drive cá nhân** tại `MyDrive/DL_Task3_LPR/<RUN_NAME>/{checkpoints,outputs}` (`RUN_NAME = "final_seed42"`); thư mục Drive dùng chung chỉ để đọc file zip (hoặc `gdown` dự phòng, đã tương thích `gdown` 6.x), không bao giờ bị ghi. Nếu chưa mount Drive, notebook báo `RuntimeError` ngay (trừ khi đặt `ALLOW_EPHEMERAL_CHECKPOINTS = True`).
  * **Chạy local:** thư mục làm việc là thư mục gốc của repo; chỉ giải nén ảnh crop từ `data_processed/vnlp_car_crops.zip` (không ghi đè `split_grouped.csv` đã commit); kết quả vào `outputs/`, checkpoint vào `outputs/checkpoints/` (đã được `.gitignore`, cùng với `*.pt`).
  * **Toàn vẹn dữ liệu:** kiểm tra SHA256 (đã chuẩn hóa LF) của `split_grouped.csv` khi khởi động.
  * **Checkpoint an toàn:** lưu theo kiểu atomic (ghi `.tmp` rồi `os.replace`). Khi resume, notebook **từ chối** checkpoint có `CONFIG` (trừ `epochs`) hoặc hash split khác, hoặc file không đọc được $\rightarrow$ cần đặt `RUN_NAME` mới.
  * **Chỉ số & kết quả:** áp dụng quy ước ở Mục 1; bổ sung `test_metrics_ci.csv`, `test_predictions_greedy.csv`, và cột `Decoding` trong `test_metrics_per_step.csv` (cả 2 bộ giải mã).
  * **Kiểm thử tự động:** có bộ pytest `tests/nb_harness.py` + `tests/test_notebook02.py` (`python -m pytest tests -q`, chạy CPU ~2 phút). Lưu ý `test_training_dynamics_unchanged` ghim giá trị loss epoch 1 theo bản `torch` trên máy của người viết test, nên máy khác có thể báo lỗi dù code không hỏng.
- [x] **Theo dõi notebook Task 2** (`task2_encoder_decoder_attention.ipynb`: Keras GRU encoder–decoder + attention, dự báo độ ẩm 5 giờ tới cho TP.HCM) trong repo, giữ nguyên. Hai file dữ liệu `weather_hcm_hourly.csv` và `weather_hcm_daily.csv` **không nằm trong repo này**. Task 1 đã bị giảng viên/người hướng dẫn gỡ bỏ.
- [x] **Khởi tạo GitHub & Git LFS:** Đã push commit đầu tiên `b7c2aeb` lên `Manny402/Group11-Deep-Learning-Final-Project`.

### 2.2. Những việc CHƯA HOÀN THÀNH (Cần người nhận tiếp tục)

Các lỗi/hạn chế của notebook đã được sửa xong (xem 2.1). Phần còn lại chỉ là: **chạy trên Colab**, **nhận lại kết quả**, và **viết báo cáo** (do nhóm tự viết).

| Ưu tiên | Hạng mục chưa hoàn thành | Trạng thái chi tiết | Đầu ra kỳ vọng |
| :---: | :--- | :--- | :--- |
| **P1 (Bắt buộc)** | **Upload `vnlp_car_crops.zip` lên Google Drive chung** | Cần xác nhận file `data_processed/vnlp_car_crops.zip` (`175.78 MB`) đã nằm trong thư mục con **`Task 3`** của link Drive chung và bật chia sẻ *"Anyone with the link"* (hoặc chia sẻ quyền Editor cho các thành viên). | `Task 3/vnlp_car_crops.zip` có mặt trên Drive |
| **P1 (Bắt buộc)** | **Chạy huấn luyện & đánh giá cuối (`02_train_val_test.ipynb`) trên Colab GPU (T4)** | Notebook hiện chưa được chạy thật trên GPU (`0/8` cell có output). Khuyến nghị chạy trên **Colab trình duyệt**. Cần chạy trọn vẹn tối đa 30 epochs (ước tính khoảng 30–60 phút trên T4 — đây là ước tính, chưa đo thực tế), sau đó chấm tập `test` 1 lần duy nhất (Greedy & Beam Search `k=3`, headline là Beam). | Trong `MyDrive/DL_Task3_LPR/final_seed42/`: `checkpoints/best_model.pt`, `outputs/train_history.csv`, `outputs/training_curves.png`, `outputs/test_metrics_summary.csv`, `outputs/test_metrics_per_step.csv`, `outputs/test_metrics_ci.csv`, `outputs/test_predictions.csv`, `outputs/test_predictions_greedy.csv`, `outputs/attention_visualization.png`, `outputs/sample_predictions.png` |
| **P1 (Bắt buộc)** | **Đồng bộ kết quả & Notebook đã có output lên GitHub** | Sau khi chạy xong trên Colab, chép các file `.csv` và `.png` từ `MyDrive/DL_Task3_LPR/final_seed42/outputs/` về thư mục `outputs/` của repo (cùng file `02_train_val_test.ipynb` đã lưu output) rồi `git commit` & `git push`. *(KHÔNG đẩy file checkpoint `.pt` lên Git — `*.pt` và `outputs/checkpoints/` đã nằm trong `.gitignore`; giữ `.pt` trên Drive).* | Commit kết quả cuối trên GitHub |
| **P2 (Bắt buộc)** | **Viết phần Task 3 & Kết luận vào Báo cáo Word** | File báo cáo `Final Major Assignment Report 2026.docx` nằm ở thư mục cha trên máy local (chưa nằm trong repo này). Nhóm tự viết. Cần điền Mục 3.1–3.4 và Part 3 bằng số liệu thật từ `outputs/*.csv` và hình từ `outputs/*.png`, đồng thời đọc kỹ Mục 6 (lưu ý về chỉ số). | Hoàn thiện phần Task 3 trong báo cáo Word |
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

### Bước 2: Thiết lập Google Drive (bắt buộc mount Drive trên Colab; shortcut là tùy chọn)
1. Mở link Drive chung: `https://drive.google.com/drive/folders/12-9ozi4n27ZSAGTSLeuUGMIHIEGR1ApQ?usp=drive_link`
2. Bấm **Organize $\rightarrow$ Add shortcut $\rightarrow$ My Drive** (để thư mục dùng chung hiện trong *My Drive* của bạn).
3. Nếu không thêm shortcut, Notebook 2 vẫn sẽ tự động tải `Task 3/vnlp_car_crops.zip` qua `gdown` (miễn là link Drive bật quyền *Anyone with the link*).
4. **Nơi lưu kết quả:** Notebook 2 chỉ ghi vào **Drive cá nhân** của người chạy: `MyDrive/DL_Task3_LPR/<RUN_NAME>/{checkpoints,outputs}` (mặc định `RUN_NAME = "final_seed42"`), không bao giờ ghi vào thư mục dùng chung. Với mọi lần chạy thử/gỡ lỗi, hãy dùng `RUN_NAME` khác; chỉ giữ `"final_seed42"` cho lần chạy chính thức. **Bắt buộc phải mount Drive** (xem Bước 3); nếu không, notebook dừng với `RuntimeError`.

### Bước 3: Chạy `02_train_val_test.ipynb` trên Google Colab GPU (khuyến nghị: trình duyệt)
* **Cách A — Trên trình duyệt Google Colab (KHUYẾN NGHỊ cho lần chạy chính thức):**
  1. Upload hoặc mở `02_train_val_test.ipynb` trực tiếp từ GitHub trên `colab.research.google.com`.
  2. Chọn **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU**.
  3. Chọn **Runtime $\rightarrow$ Run all** và cho phép Colab mount Google Drive khi có hộp thoại.
* **Cách B — Ngay trong VS Code:**
  1. Cài 3 extension: `Python`, `Jupyter`, và `Google Colab` (của Google).
  2. Mở `02_train_val_test.ipynb` $\rightarrow$ góc phải trên bấm **Select Kernel** $\rightarrow$ **Colab** $\rightarrow$ **New Colab Server** $\rightarrow$ chọn **GPU (T4)**.
  3. **TRƯỚC KHI Run All**, nhấn `Ctrl + Shift + P` $\rightarrow$ chạy **`Colab: Mount Google Drive to Server...`** (bắt buộc; `drive.mount` đôi khi bị treo trên VS Code).
  4. Bấm **Run All**.
* **Cách C — Chạy local (tùy chọn, rất chậm trên CPU):** mở Jupyter với thư mục làm việc là thư mục gốc repo (đã `git lfs pull`). Notebook chỉ giải nén ảnh crop từ `data_processed/vnlp_car_crops.zip` (không ghi đè `split_grouped.csv`), ghi kết quả vào `outputs/` và checkpoint vào `outputs/checkpoints/`.
* **Kiểm thử nhanh trên CPU:** `python -m pytest tests -q` (~2 phút).

> **Lưu ý khi Colab ngắt kết nối:** Sau mỗi epoch, Notebook 2 đều tự lưu (kiểu atomic) `last_checkpoint.pt` và `train_history.csv` vào `MyDrive/DL_Task3_LPR/<RUN_NAME>/`. Nếu hết phiên hoặc rớt mạng, chỉ cần **Run All** lại (giữ nguyên `RUN_NAME`) — code sẽ tự động nạp `last_checkpoint.pt` và chạy tiếp từ epoch dở dang. Nếu bạn đổi `CONFIG` (trừ `epochs`) hoặc dùng bản split khác, notebook sẽ **từ chối** resume và yêu cầu đặt `RUN_NAME` mới.

---

## 4. Các Quy tắc Quan trọng Không Được Phá

1. **KHÔNG tạo lại hoặc sửa `data_processed/split_grouped.csv`:** Bản chia tập đã được khóa cố định (SHA256 byte gốc/CRLF: `6047ad26678478d8656565367905bd049f41c753199fc9024109a6fd81d7be29`; SHA256 chuẩn hóa LF: `34d84f1010c8e5a59df7159130ab8181c764c3e31a1efe5ab4cfdee2e1334c74`). Mọi lần chạy đều phải dùng chung bản split này.
2. **KHÔNG bật `RandomHorizontalFlip`:** Lật ngang ảnh biển số sẽ đảo ngược chuỗi ký tự thành vô nghĩa.
3. **Giữ đúng phạm vi kiến trúc & thước đo đã chốt:** Không thêm `Positional Encoding`, `CTC Loss`, `AdamW`, hay bỏ bộ 4 chỉ số `R²`, `NSE`, `MAE`, `RMSE`.
4. **Không tự bịa số liệu báo cáo:** Mọi con số đưa vào Mục 3.4 của báo cáo Word phải lấy nguyên gốc từ `outputs/test_metrics_summary.csv`, `outputs/test_metrics_ci.csv` và `outputs/test_metrics_per_step.csv`.
5. **KHÔNG commit file `.pt` và thư mục `data_processed/crops/`** (đã nằm trong `.gitignore`).
6. **Chỉ số chính cho báo cáo:** Beam Search (`k=3`) là bộ giải mã headline (đã khai báo trước), Greedy là phụ; không chọn lại bộ giải mã sau khi xem kết quả test.
7. **Luôn `git pull` trước khi `git push`:** Đặc biệt khi nhiều thành viên hoặc agent cùng cập nhật kết quả/tài liệu.

---

## 5. Xử lý Nhanh Sự cố Thường gặp

| Sự cố | Nguyên nhân & Cách xử lý |
| :--- | :--- |
| `drive.mount` treo trên VS Code | Dùng lệnh `Ctrl+Shift+P` $\rightarrow$ `Colab: Mount Google Drive to Server...` **trước khi Run All**, hoặc cập nhật extension `Google Colab` lên bản mới nhất, hoặc chạy trên Colab trình duyệt (khuyến nghị). Việc tải zip bằng `gdown` vẫn là dự phòng cho file dữ liệu, nhưng **không** thay thế Drive để lưu checkpoint. |
| `RuntimeError` báo chưa mount Drive | Trên Colab, notebook không ghi checkpoint ra `/content` (sẽ mất khi ngắt kết nối). Hãy mount Drive (xem dòng trên) rồi chạy lại. Chỉ khi chấp nhận mất checkpoint mới đặt `ALLOW_EPHEMERAL_CHECKPOINTS = True`. |
| `RuntimeError` khi resume: `different setup` / `unreadable` | Checkpoint cũ có `CONFIG` (trừ `epochs`) hoặc hash split khác, hoặc file bị hỏng. Đặt `RUN_NAME` mới (ví dụ `"final_seed42_v2"`) để chạy mới, hoặc khôi phục đúng cấu hình ban đầu. |
| Giải nén zip trên Colab bị gián đoạn, chạy lại vẫn lỗi dữ liệu | Bước kiểm tra chỉ xem thư mục `crops/` đã tồn tại hay chưa. Xóa thư mục `/content/data_processed` rồi chạy lại để giải nén lại từ đầu. |
| `Could not find 'Task 3/vnlp_car_crops.zip'` | Kiểm tra lại tên thư mục con trên Drive phải chính xác là **`Task 3`** (có dấu cách, viết hoa chữ `T`), bên trong có `vnlp_car_crops.zip`, và quyền chia sẻ đang là *"Anyone with the link"*. |
| `Out of Memory (CUDA OOM)` trên GPU | Giảm `CONFIG["batch_size"]` từ `64` xuống `32` ở ô code cấu hình (ô chứa `CONFIG`) của `02_train_val_test.ipynb` (trên T4 16GB thì `batch_size=64` chạy rất dư dả, thường chỉ tốn ~2–3 GB VRAM). Lưu ý: đổi `batch_size` sau khi đã có checkpoint sẽ bị từ chối resume, hãy đặt `RUN_NAME` mới. |
| `vnlp_car_crops.zip` chỉ nặng ~130 bytes sau khi clone | Máy chưa cài Git LFS $\rightarrow$ cài `git-lfs` rồi chạy `git lfs pull` (hoặc lấy trực tiếp file zip từ Google Drive dùng chung). |

---

## 6. Lưu ý về Chỉ số khi Viết Báo cáo

Hãy nêu rõ các điểm sau cạnh mọi bảng số liệu trong báo cáo:

* **Token ID chỉ là nhãn định danh (nominal):** các chỉ số `Token_` (`R²`, `NSE`, `MAE`, `RMSE`) coi chỉ số từ vựng tùy ý như số thực, nên chỉ là thước đo thay thế do môn học yêu cầu, **không** phản ánh chất lượng nhận diện.
* **`Prob_` `MAE` / `RMSE` được lấy trung bình trên 34 ô one-hot** của mỗi vị trí, nên giá trị rất nhỏ và **không so sánh trực tiếp được** với `Token_`.
* **`Prob_NSE` = 1 − Brier/(1 − 1/34):** điểm kỹ năng Brier (Brier skill score) so với bộ dự đoán đều 1/34 (dự đoán đều = 0). `Prob_R2` là bình phương hệ số tương quan trên các vector 34 chiều đã làm phẳng. Cả hai **không** so sánh được với NSE/R² trên biến mục tiêu liên tục.
* **`Char_Acc` tính cả vị trí `<eos>`** (khoảng 1 trên 9 vị trí, hầu như luôn đúng). Hãy gọi là "độ chính xác token theo vị trí, gồm `<eos>`", không gọi là độ chính xác ký tự.
* **Các chỉ số `Prob_` là xác suất dọc theo chuỗi đã giải mã:** sau `<eos>` được dự đoán, softmax của mô hình bị thay bằng one-hot `<pad>`.
* **Khoảng tin cậy chỉ phản ánh việc lấy mẫu lại tập test** (một seed huấn luyện). CI của Greedy và Beam là không ghép cặp: không kết luận ý nghĩa thống kê chỉ từ việc các khoảng chồng lấn hay không.
* **Xác suất phụ thuộc vào các dự đoán trước đó của chính mô hình** (giải mã tự hồi quy / free-running), không phải vào chuỗi đáp án thật.

**Khuyến nghị:** dùng **Exact Plate Acc** và **Char Acc** (kèm khoảng tin cậy 95% trong `test_metrics_ci.csv`) làm số liệu chính, cùng với 4 chỉ số bắt buộc của môn học. Báo cáo Beam Search (`k=3`) làm kết quả chính và Greedy làm kết quả phụ.
