# Group 11 — Deep Learning Final Project (Task 3: License Plate Recognition)

Image-to-Sequence Vietnamese car license plate recognition covering both **single-row (`one_row`)** and **double-row (`two_rows`)** plates using a unified **`VGG-CNN Encoder + BiLSTM + Bahdanau Attention + LSTM Decoder`** architecture in PyTorch.

> **Joining the project or resuming with a new AI agent?**
> - **Teammates (Vietnamese):** Start with [`docs/HANDOVER.md`](docs/HANDOVER.md) for current progress, remaining tasks, and step-by-step Colab GPU instructions.
> - **AI Coding Agents:** Read [`docs/AGENT_BRIEF.md`](docs/AGENT_BRIEF.md) first for locked technical constraints, file contracts, and exact next actions.

---

## Project Snapshot (as of 2026-12-04)

| Stage | Status | Details |
| :--- | :---: | :--- |
| Dataset Audit & Cleaning (`01_preprocess_data.ipynb`) | **Done** | 31,704 raw images audited $\rightarrow$ **31,670** valid car plates retained (`34` malformed labels dropped) |
| Crop & Resize (`64 × 160` RGB) + Archive | **Done** | `data_processed/vnlp_car_crops.zip` (`175.78 MB`, tracked via Git LFS) |
| Leak-Free Grouped Split (`70 / 15 / 15`) | **Done (Frozen)** | Grouped by `plate_text` across **17,681** unique vehicles (`0` leakage across splits) |
| EDA Figures (`outputs/eda_*.png`) | **Done** | `eda_before_after_crop.png` & `eda_distributions.png` generated |
| Model & Training Notebook (`02_train_val_test.ipynb`) | **Code Ready / Not Trained Yet** | Smoke-tested on CPU; **needs full GPU run on Google Colab T4** |
| Held-out Test Evaluation (`R²`, `NSE`, `MAE`, `RMSE`) | **Pending** | Runs automatically in Sections 7–8 of `02_train_val_test.ipynb` after training |
| Final Report (Task 3 Sections 3.1–3.4 & Conclusion) | **Pending** | To be filled once final test metrics and figures are produced |

---

## Frozen Dataset Split (`data_processed/split_grouped.csv`)

* **SHA256:** `6047ad26678478d8656565367905bd049f41c753199fc9024109a6fd81d7be29`
* **Grouping Key:** `plate_text` (prevents front `one_row` and rear `two_rows` images of the same vehicle from leaking across splits).

| Split | `one_row` | `two_rows` | Total | Share |
| :--- | ---: | ---: | ---: | ---: |
| `train` | 13,345 | 8,778 | **22,123** | 69.85% |
| `val` | 2,825 | 1,907 | **4,732** | 14.94% |
| `test` | 2,899 | 1,916 | **4,815** | 15.20% |
| **Total** | **19,069** | **12,601** | **31,670** | **100.00%** |

---

## Model Architecture & Evaluation

* **Input:** Cropped RGB license plate `(B, 3, 64, 160)`.
* **Encoder:** 4 VGG-style blocks (`Conv2d 3×3 + BatchNorm2d + ReLU + MaxPool2d`, preserving a `4 × 20` spatial grid) $\rightarrow$ row-major flatten (`80` spatial steps) $\rightarrow$ **BiLSTM** (`hidden=256` per direction $\rightarrow$ `512`).
* **Attention & Decoder:** **Bahdanau Additive Attention** (`4 × 20` attention map) + **LSTMCell Decoder** (`hidden=256`, `Embedding(34, 128)`) + `Linear(256 → 34)` + `Softmax`.
* **Parameters:** `4,587,106` trainable parameters.
* **Vocabulary (`|Y| = 34`):** `0: <pad>`, `1: <bos>`, `2: <eos>`, `0–9`, `A–Z` (31 valid Vietnamese car plate symbols), fixed sequence length `num_steps = 10`.
* **Decoding:** Autoregressive **Greedy Search** and **Beam Search (`k = 3`)**.
* **Evaluation Metrics:** `R²` (squared Pearson correlation), `NSE` (Nash–Sutcliffe Efficiency), `MAE`, and `RMSE` computed on both Softmax probability vs. One-Hot vectors and decoded token index sequences, alongside reference Character Accuracy and Exact Plate Accuracy.

---

## Repository Structure

```text
Group11-Deep-Learning-Final-Project/
├── README.md                          # Project overview & quick start
├── docs/
│   ├── HANDOVER.md                    # Team handover guide (Vietnamese): progress, TODOs, Colab/Drive workflow
│   └── AGENT_BRIEF.md                 # Technical onboarding brief for AI coding agents
├── 01_preprocess_data.ipynb           # Local CPU preprocessing, audit, grouped split, EDA & zip packaging
├── 02_train_val_test.ipynb            # Self-contained Colab GPU training, validation, test evaluation & visualization
├── data_processed/
│   ├── split_grouped.csv              # Frozen 70/15/15 grouped split metadata
│   └── vnlp_car_crops.zip             # 31,670 cropped 64x160 plates + split CSV (Git LFS, 175.78 MB)
├── outputs/
│   ├── eda_before_after_crop.png      # Sample raw bbox vs. cropped plate visualization
│   └── eda_distributions.png          # Split, label length, and character frequency charts
├── .gitattributes                     # Git LFS tracking rule for *.zip
└── .gitignore                         # Ignores extracted data_processed/crops/ and caches
```

---

## Quick Start (Running Training on Google Colab GPU via VS Code)

1. **Shared Google Drive Folder:** `https://drive.google.com/drive/folders/12-9ozi4n27ZSAGTSLeuUGMIHIEGR1ApQ?usp=drive_link`
   * Ensure `vnlp_car_crops.zip` is uploaded to the **`Task 3`** subfolder inside that shared Drive link (or add a shortcut of the shared folder to your *My Drive*).
2. **In VS Code:** Install extensions `Python`, `Jupyter`, and `Google Colab` (by Google).
3. Open `02_train_val_test.ipynb` $\rightarrow$ click **Select Kernel** $\rightarrow$ **Colab** $\rightarrow$ **New Colab Server (GPU T4)**.
4. Run Command Palette (`Ctrl+Shift+P`) $\rightarrow$ `Colab: Mount Google Drive to Server...` (optional if using `gdown` fallback, recommended so checkpoints persist on Drive).
5. Click **Run All**. Checkpoints (`best_model.pt`, `last_checkpoint.pt`) and test artifacts (`*.csv`, `*.png`) are saved automatically after every epoch and resume cleanly if Colab disconnects.
