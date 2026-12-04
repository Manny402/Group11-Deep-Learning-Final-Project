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
| Model & Training Notebook (`02_train_val_test.ipynb`) | **Hardened / Not Trained Yet** | Run-isolated Drive storage, atomic resumable checkpoints, split-hash guard; CPU-tested with `python -m pytest tests -q`; **needs full GPU run on Google Colab T4** |
| Held-out Test Evaluation (`R²`, `NSE`, `MAE`, `RMSE`) | **Pending** | Runs automatically in Sections 7–8 of `02_train_val_test.ipynb` after training, with 95% cluster-bootstrap CIs |
| Final Report (Task 3 Sections 3.1–3.4 & Conclusion) | **Pending** | Written by the team once final test metrics and figures are produced |

---

## Other Work in This Repo

* **Task 2 (`task2_encoder_decoder_attention.ipynb`):** Keras GRU encoder–decoder with attention, forecasting humidity 5 hours ahead for Ho Chi Minh City. Its data files `weather_hcm_hourly.csv` and `weather_hcm_daily.csv` are **not in this repo**; place them next to the notebook to re-run it.
* **Task 1** was removed by the supervisor and is not part of this repo.

---

## Frozen Dataset Split (`data_processed/split_grouped.csv`)

* **SHA256 (raw bytes, CRLF):** `6047ad26678478d8656565367905bd049f41c753199fc9024109a6fd81d7be29`. This matches the copy inside the zip and Windows checkouts.
* **SHA256 (LF-normalised, `\r\n` → `\n`):** `34d84f1010c8e5a59df7159130ab8181c764c3e31a1efe5ab4cfdee2e1334c74`. This is identical on every platform and is what `02_train_val_test.ipynb` asserts at startup.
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
* **Decoding:** Autoregressive **Greedy Search** and **Beam Search (`k = 3`)**. **Beam Search (`k = 3`) is the pre-declared headline decoder**; greedy is secondary.
* **Evaluation Metrics:** `R²` (squared Pearson correlation), `NSE` (Nash–Sutcliffe Efficiency), `MAE`, and `RMSE` computed on both Softmax probability vs. One-Hot vectors and decoded token index sequences, alongside Character Accuracy (positional token accuracy, not edit-distance based) and Exact Plate Accuracy.
* **Metric conventions:**
  * All four metrics (both formulations) are scored only on non-`<pad>` ground-truth positions: the plate characters plus the single `<eos>`.
  * Predictions of both decoders after the first predicted `<eos>` are set to `<pad>`.
  * `NSE` / `R²` are `NaN` when a sum of squares is ~0 (`< 1e-12`); `MAE` / `RMSE` are always reported.
* **Confidence intervals:** the Overall group carries 95% cluster-bootstrap CIs (resampled by `plate_text`, `B = 1000`, seed `42`, percentile interval) in `outputs/test_metrics_ci.csv`.
* **Metric caveats:** see "Metric caveats for the report" in [`docs/AGENT_BRIEF.md`](docs/AGENT_BRIEF.md). Prefer Exact Plate Acc / Char Acc with CIs as headline numbers alongside the 4 course metrics.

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
├── task2_encoder_decoder_attention.ipynb  # Task 2: Keras GRU encoder-decoder + attention, 5-hour humidity forecast (HCMC); data CSVs not in repo
├── tests/
│   ├── nb_harness.py                  # Runs the notebook's code cells on a small real-data subset (CPU)
│   └── test_notebook02.py             # pytest checks for 02_train_val_test.ipynb
├── data_processed/
│   ├── split_grouped.csv              # Frozen 70/15/15 grouped split metadata
│   └── vnlp_car_crops.zip             # 31,670 cropped 64x160 plates + split CSV (Git LFS, 175.78 MB)
├── outputs/
│   ├── eda_before_after_crop.png      # Sample raw bbox vs. cropped plate visualization
│   ├── eda_distributions.png          # Split, label length, and character frequency charts
│   └── checkpoints/                   # Local-run checkpoints only (gitignored); Colab keeps them on Drive
├── .gitattributes                     # Git LFS tracking rule for *.zip
└── .gitignore                         # Ignores extracted data_processed/crops/, outputs/checkpoints/, *.pt and caches
```

---

## Quick Start (Training on a Google Colab T4 GPU)

1. **Shared Google Drive Folder (read-only source of the dataset):** `https://drive.google.com/drive/folders/12-9ozi4n27ZSAGTSLeuUGMIHIEGR1ApQ?usp=drive_link`
   * Ensure `vnlp_car_crops.zip` is in the **`Task 3`** subfolder of that link (or add a shortcut of the shared folder to your *My Drive*). If it is not found on a mounted Drive, the notebook falls back to `gdown`.
2. **Recommended venue for the official run: browser Colab.** Open `02_train_val_test.ipynb` at `colab.research.google.com` (File $\rightarrow$ Open notebook $\rightarrow$ GitHub), choose **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU**, then **Runtime $\rightarrow$ Run all** and approve the Drive mount prompt.
3. **VS Code alternative:** install `Python`, `Jupyter` and `Google Colab` extensions, open the notebook, **Select Kernel** $\rightarrow$ **Colab** $\rightarrow$ **New Colab Server (GPU T4)**. **Before Run All**, run Command Palette (`Ctrl+Shift+P`) $\rightarrow$ `Colab: Mount Google Drive to Server...`. Without a mounted Drive the notebook stops with a `RuntimeError` (unless `ALLOW_EPHEMERAL_CHECKPOINTS = True`, which risks losing checkpoints on disconnect).
4. **Where results go:** Colab writes checkpoints and outputs **only** to your personal Drive: `MyDrive/DL_Task3_LPR/<RUN_NAME>/{checkpoints,outputs}` (`RUN_NAME = "final_seed42"` by default). The shared folder is never written to. Use a different `RUN_NAME` for any trial/debug run; keep `"final_seed42"` for the official run only.
5. **Resume:** checkpoints are saved atomically after every epoch. If Colab disconnects, Run All again to resume. Resume refuses a checkpoint whose `CONFIG` (except `epochs`) or split hash differs, or that is unreadable; set a new `RUN_NAME` to start fresh.
6. **Local run (optional, slow on CPU):** start Jupyter with the repo root as the working directory. The notebook extracts only the crops from `data_processed/vnlp_car_crops.zip` (the committed `split_grouped.csv` is never overwritten) and writes to `outputs/` and `outputs/checkpoints/`.
7. **Tests (CPU, ~2 min):** `python -m pytest tests -q`.

### Result files (in `<RUN_NAME>/outputs/`, or `outputs/` locally)

`train_history.csv`, `training_curves.png`, `test_metrics_summary.csv`, `test_metrics_per_step.csv` (has a `Decoding` column; both decoders), `test_metrics_ci.csv` (95% bootstrap CIs), `test_predictions.csv` (beam, headline), `test_predictions_greedy.csv`, `attention_visualization.png`, `sample_predictions.png`. Full table in [`docs/AGENT_BRIEF.md`](docs/AGENT_BRIEF.md).
