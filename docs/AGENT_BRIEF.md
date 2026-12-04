# AI Agent Onboarding Brief — Task 3 (License Plate Recognition)

**Last Verified:** 2026-12-04  
**Repo:** `https://github.com/Manny402/Group11-Deep-Learning-Final-Project.git` (branch `main`)  
**Shared Drive URL:** `https://drive.google.com/drive/folders/12-9ozi4n27ZSAGTSLeuUGMIHIEGR1ApQ?usp=drive_link` (expected archive path: `Task 3/vnlp_car_crops.zip`)

Read this file before modifying any notebook, metric, or data artifact.

---

## 1. Current Verified State

### Completed & Committed
1. **Preprocessing (`01_preprocess_data.ipynb`)** — already executed on raw `VNLP_detection/detection/{one_row, two_rows}` (31,704 raw images):
   - Cleaned using Vietnam car plate regex `^[0-9]{2}[A-Z]{1,2}[0-9]{4,5}$` (34 malformed labels dropped; **31,670 valid images**, **17,681 unique plates**).
   - Fixed raw dataset bounding box parsing: filename tokens `parts[4:8]` are `(x_min, y_min, x_max, y_max)`, NOT `(x, y, w, h)`.
   - Cropped with `pad = 2px` and resized to `(W=160, H=64)` RGB.
   - Created leak-free **Grouped Split (`70 / 15 / 15`)** grouped by `plate_text` (`0` overlap between splits even when a vehicle has both front `one_row` and rear `two_rows` plates):
     - `train`: `22,123` (`13,345 one_row` + `8,778 two_rows`)
     - `val`: `4,732` (`2,825 one_row` + `1,907 two_rows`)
     - `test`: `4,815` (`2,899 one_row` + `1,916 two_rows`)
   - **Frozen split artifact:** `data_processed/split_grouped.csv` (`SHA256: 6047ad26678478d8656565367905bd049f41c753199fc9024109a6fd81d7be29`).
   - **Packaged archive:** `data_processed/vnlp_car_crops.zip` (`175.78 MB`, tracked via Git LFS in `.gitattributes`).
   - **EDA outputs:** `outputs/eda_before_after_crop.png`, `outputs/eda_distributions.png`.
2. **Training & Evaluation Notebook (`02_train_val_test.ipynb`)** — written, refactored to **100% English** with zero course/chapter references, and smoke-tested on CPU:
   - Self-contained (`PlateTokenizer`, `LPRDataset`, `CNNEncoder`, `BahdanauAttention`, `AttentionLSTMDecoder`, `LicensePlateSeq2Seq`, `compute_regression_metrics`, `evaluate_model`, training loop, test eval, 2D attention visualization).
   - Verified with `nbformat.validate`, Python `ast.parse`, Drive discovery/extraction sandbox test, and synthetic `(2, 3, 64, 160)` CPU forward/backward/greedy/beam/metrics pass.

### Pending / Incomplete
1. **Colab T4 GPU Training & Test Evaluation:** `02_train_val_test.ipynb` has `0/8` executed cells. No trained weights (`best_model.pt`) or test CSVs/figures exist yet.
2. **Verify/Upload Archive to Shared Drive:** Ensure `Task 3/vnlp_car_crops.zip` is uploaded to the shared Drive folder with link access enabled (or mounted via shortcut).
3. **Commit Final Results:** After running `02_train_val_test.ipynb` on Colab GPU, sync `outputs/*.csv`, `outputs/*.png`, and the executed notebook back to GitHub.
4. **Optional Polish:** Regenerate `outputs/eda_before_after_crop.png` and `outputs/eda_distributions.png` from the English version of `01_preprocess_data.ipynb` (existing PNGs were generated prior to the English rewrite). Do **NOT** overwrite `split_grouped.csv`.
5. **Final Word Report (external to this repo):** Populate Task 3 (Sections 3.1–3.4) and Conclusion using verified numbers from `outputs/test_metrics_summary.csv` and `outputs/test_metrics_per_step.csv`.

---

## 2. Locked Technical Constraints (Do Not Violate)

1. **Two Self-Contained Notebooks Only:** Do NOT refactor into external `src/*.py` modules unless the user explicitly asks; the user intentionally chose 2 self-contained notebooks (`01_preprocess_data.ipynb`, `02_train_val_test.ipynb`) for frictionless VS Code + Colab GPU execution.
2. **Single Unified Model Only:** Do NOT add multi-model comparisons (`E1/E2/E3`) unless explicitly requested. The locked model is `VGG-CNN (4 blocks, 4×20 grid) + BiLSTM + Bahdanau Attention + LSTM Decoder` (`4,587,106` params).
3. **Strict Scope Boundaries:**
   - Keep optimizer as `torch.optim.Adam(lr=1e-3, weight_decay=1e-5)` + `ReduceLROnPlateau` + `EarlyStopping(patience=5)` + `CrossEntropyLoss(ignore_index=0)` + gradient clipping `5.0`.
   - Do **NOT** introduce Transformer Positional Encoding, CTC Loss, `AdamW`, mixed precision (`AMP`), or `CER/Levenshtein` as primary metrics unless the user asks.
   - Never add `RandomHorizontalFlip` to `train_transform`.
4. **Exact Metric Formulas (Distinguish `R²` vs `NSE`):**
   - `NSE` $= 1 - \sum(y - \hat{y})^2 / \sum(y - \bar{y})^2$ (equivalent to `sklearn.metrics.r2_score`).
   - `R²` $= \left[\text{corr}(y, \hat{y})\right]^2$ (squared Pearson correlation).
   - `MAE` $= \text{mean}(|y - \hat{y}|)$, `RMSE` $= \sqrt{\text{mean}((y - \hat{y})^2)}$.
   - Keep both Seq2Seq formulations in `evaluate_model`: (1) Softmax probability vs. One-Hot on non-`<pad>` tokens, and (2) Decoded token index sequence `(N, 10)`, plus reference Character/Exact Plate Accuracy and Greedy vs. Beam Search (`k=3`).
5. **Language & Style:** All notebook markdown, code comments, docstrings, print logs, and plot labels must remain **English-only** with **zero references** to course chapters, slide numbers, or class notebooks.
6. **Frozen Split Integrity:** Never regenerate or alter `data_processed/split_grouped.csv`. Verify SHA256 `6047ad26678478d8656565367905bd049f41c753199fc9024109a6fd81d7be29` if re-checking data.

---

## 3. Expected Artifacts After Running `02_train_val_test.ipynb`

| Artifact | Location | Purpose |
| :--- | :--- | :--- |
| `best_model.pt` | Drive `.../checkpoints/` | Best validation checkpoint (monitored on `val_exact_acc`, tie-break `val_loss`) |
| `last_checkpoint.pt` | Drive `.../checkpoints/` | Full training state for automatic Colab resume |
| `train_history.csv` | `outputs/` | Per-epoch train/val loss, `R²`, `NSE`, `MAE`, `RMSE`, accuracy, LR, duration |
| `training_curves.png` | `outputs/` | Loss curve & validation Exact Plate Acc / Softmax `R²` curves |
| `test_metrics_summary.csv` | `outputs/` | Final held-out test metrics (`Overall`, `one_row`, `two_rows`; Greedy & Beam `k=3`) |
| `test_metrics_per_step.csv` | `outputs/` | Per-decoding-step (`t'=1..10`) `R²`, `NSE`, `MAE`, `RMSE` |
| `test_predictions.csv` | `outputs/` | Per-image test predictions & `is_correct` flag for error analysis |
| `attention_visualization.png` | `outputs/` | `4×20` Bahdanau attention heatmaps overlaid on 1-row & 2-row test plates |
| `sample_predictions.png` | `outputs/` | Grid of 6 correct and 6 incorrect test predictions |

---

## 4. Fast Verification Command (Local CPU)

Run this to verify notebook validity and repository cleanliness after any edit:

```powershell
python -c "import ast, nbformat; from pathlib import Path; [nbformat.validate(nbformat.read(p, as_version=4)) or [ast.parse(c.source) for c in nbformat.read(p, as_version=4).cells if c.cell_type=='code'] for p in [Path('01_preprocess_data.ipynb'), Path('02_train_val_test.ipynb')]]; print('ALL NOTEBOOKS VALID')"
```
