# AI Agent Onboarding Brief — Task 3 (License Plate Recognition)

**Last Verified:** 2026-12-05  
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
   - **Frozen split artifact:** `data_processed/split_grouped.csv` (raw-bytes `SHA256: 6047ad26678478d8656565367905bd049f41c753199fc9024109a6fd81d7be29`, which is the CRLF form found in the zip copy and Windows checkouts; **LF-normalised `SHA256: 34d84f1010c8e5a59df7159130ab8181c764c3e31a1efe5ab4cfdee2e1334c74`**, identical on every platform).
   - **Packaged archive:** `data_processed/vnlp_car_crops.zip` (`175.78 MB`, tracked via Git LFS in `.gitattributes`).
   - **EDA outputs:** `outputs/eda_before_after_crop.png`, `outputs/eda_distributions.png`.
2. **Training & Evaluation Notebook (`02_train_val_test.ipynb`)** — written, refactored to **100% English** with zero course/chapter references, and smoke-tested on CPU:
   - Self-contained (`PlateTokenizer`, `LPRDataset`, `CNNEncoder`, `BahdanauAttention`, `AttentionLSTMDecoder`, `LicensePlateSeq2Seq`, `compute_regression_metrics`, `evaluate_model`, training loop, test eval, 2D attention visualization).
   - Verified with `nbformat.validate`, Python `ast.parse`, Drive discovery/extraction sandbox test, and synthetic `(2, 3, 64, 160)` CPU forward/backward/greedy/beam/metrics pass.
3. **GPU-run hardening of `02_train_val_test.ipynb`** (done; training dynamics, model and hyperparameters unchanged):
   - **Storage:** on Colab, checkpoints and outputs are written **only** to `MyDrive/DL_Task3_LPR/<RUN_NAME>/{checkpoints,outputs}` (`RUN_NAME = "final_seed42"`). The dataset zip is still read from the shared Drive `Task 3/vnlp_car_crops.zip` (or the `gdown` fallback, compatible with gdown 6.x). If Drive is not mounted, the setup code cell (the one holding `CONFIG`) raises `RuntimeError` unless `ALLOW_EPHEMERAL_CHECKPOINTS = True`. **Browser Colab is the recommended venue for the official run**; VS Code users must run `Colab: Mount Google Drive to Server...` **before** Run All.
   - **Local run:** cwd = repo root; crops are extracted from `data_processed/vnlp_car_crops.zip` without overwriting the committed CSV; outputs go to `outputs/`, checkpoints to `outputs/checkpoints/` (gitignored, as is `*.pt`).
   - **Split integrity:** the LF-normalised SHA256 of `split_grouped.csv` is asserted at startup. The data-ready guard checks only that `data_processed/crops/` exists.
   - **Checkpoints:** every save is atomic (`.tmp` then `os.replace`). Resume refuses a checkpoint whose `CONFIG` (except `epochs`) or split hash differs, or that is unreadable; the fix is a new `RUN_NAME`.
   - **Metrics and outputs:** see section 2, item 4, and the artifact table in section 3.
   - **Tests:** `tests/nb_harness.py` and `tests/test_notebook02.py` (`python -m pytest tests -q`; CPU, ~2 min). `test_training_dynamics_unchanged` pins the epoch-1 loss on the torch build of the machine that wrote it, so a different torch build can fail it without a real regression.
4. **Task 2 notebook** (`task2_encoder_decoder_attention.ipynb`, Keras GRU encoder–decoder + attention, 5-hour humidity forecast for HCMC) is tracked unchanged. Its data files `weather_hcm_hourly.csv` and `weather_hcm_daily.csv` are **not in this repo**. Task 1 was removed by the supervisor.

### Pending / Incomplete
The notebook fixes are done. What remains:
1. **Colab T4 GPU run (user-run, not automated):** confirm `Task 3/vnlp_car_crops.zip` is on the shared Drive, then Run All `02_train_val_test.ipynb` on a Colab T4. `02_train_val_test.ipynb` has `0/8` executed cells and no trained weights or test CSVs/figures exist yet.
2. **Results intake:** copy `MyDrive/DL_Task3_LPR/<RUN_NAME>/outputs/*.csv`, `*.png` and the executed notebook into the repo's `outputs/` and root, sanity-check the numbers, then commit. Never commit `.pt` files or `data_processed/crops/`. Commit and push only on the user's go-ahead.
3. **Final Word report (external to this repo; the team writes it):** populate Task 3 (Sections 3.1–3.4) and Conclusion using only verified numbers from `outputs/test_metrics_summary.csv`, `outputs/test_metrics_ci.csv` and `outputs/test_metrics_per_step.csv`. Respect the metric caveats in section 5.
4. **Optional polish:** regenerate `outputs/eda_before_after_crop.png` and `outputs/eda_distributions.png` from the English version of `01_preprocess_data.ipynb` (existing PNGs predate the English rewrite). Do **NOT** overwrite `split_grouped.csv`.

---

## 2. Locked Technical Constraints (Do Not Violate)

1. **Two Self-Contained Notebooks Only (Task 3):** Do NOT refactor into external `src/*.py` modules unless the user explicitly asks; the user intentionally chose 2 self-contained notebooks (`01_preprocess_data.ipynb`, `02_train_val_test.ipynb`) for frictionless VS Code + Colab GPU execution. `tests/` only drives the notebook cells and holds no notebook logic.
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
   - **Conventions (do not change):** all four metrics, both formulations, are scored only on non-`<pad>` ground-truth positions (plate characters + the single `<eos>`). Predictions of **both** decoders after the first predicted `<eos>` are set to `<pad>` (one-hot `<pad>` probabilities). `NSE` / `R²` are `NaN` when a sum of squares is ~0 (`< 1e-12`); `MAE` / `RMSE` are always reported. `Char Acc` is positional token accuracy on scored positions (`<eos>` included), not edit distance.
   - **Headline decoder: Beam Search (`k=3`)**, pre-declared before any test run; greedy is secondary. Never pick the decoder after looking at test results.
   - **Confidence intervals:** cluster bootstrap resampling `plate_text` groups, `B=1000`, `seed=42`, percentile `[2.5, 97.5]`, Overall group, both decoders.
5. **Language & Style:** All notebook markdown, code comments, docstrings, print logs, and plot labels must remain **English-only** with **zero references** to course chapters, slide numbers, or class notebooks.
6. **Frozen Split Integrity:** Never regenerate or alter `data_processed/split_grouped.csv`. Verify the LF-normalised SHA256 `34d84f1010c8e5a59df7159130ab8181c764c3e31a1efe5ab4cfdee2e1334c74` (what the notebook asserts), or the raw SHA256 `6047ad26678478d8656565367905bd049f41c753199fc9024109a6fd81d7be29` (valid for the zip copy and Windows/CRLF checkouts only).

---

## 3. Expected Artifacts After Running `02_train_val_test.ipynb`

On Colab, everything lands in `MyDrive/DL_Task3_LPR/<RUN_NAME>/` (default `RUN_NAME = "final_seed42"`); locally, in `outputs/` and `outputs/checkpoints/`. Use a different `RUN_NAME` for any trial/debug run; keep `"final_seed42"` for the official run only.

| Artifact | Location | Purpose |
| :--- | :--- | :--- |
| `best_model.pt` | `<RUN_NAME>/checkpoints/` | Best validation checkpoint (monitored on `val_exact_acc`, tie-break `val_loss`) |
| `last_checkpoint.pt` | `<RUN_NAME>/checkpoints/` | Full training state (plus `config` and `split_sha256`) for automatic Colab resume |
| `train_history.csv` | `<RUN_NAME>/outputs/` | Per-epoch train/val loss, `R²`, `NSE`, `MAE`, `RMSE`, accuracy, LR, duration |
| `training_curves.png` | `<RUN_NAME>/outputs/` | Loss curve & validation Exact Plate Acc / Softmax `R²` curves |
| `test_metrics_summary.csv` | `<RUN_NAME>/outputs/` | Final held-out test metrics (`Overall`, `one_row`, `two_rows`; Greedy & Beam `k=3`) |
| `test_metrics_per_step.csv` | `<RUN_NAME>/outputs/` | Per-decoding-step (`t'=1..10`) `R²`, `NSE`, `MAE`, `RMSE`; now has a **`Decoding`** column and covers both decoders |
| `test_metrics_ci.csv` | `<RUN_NAME>/outputs/` | **New.** 95% cluster-bootstrap CIs, Overall group, both decoders. Columns: `Decoding, Metric, Point, CI_low, CI_high, B` (`B=1000`, seed 42) |
| `test_predictions.csv` | `<RUN_NAME>/outputs/` | Per-image **beam** (headline) test predictions & `is_correct` flag for error analysis |
| `test_predictions_greedy.csv` | `<RUN_NAME>/outputs/` | **New.** Per-image greedy test predictions |
| `attention_visualization.png` | `<RUN_NAME>/outputs/` | `4×20` Bahdanau attention heatmaps overlaid on 1-row & 2-row test plates |
| `sample_predictions.png` | `<RUN_NAME>/outputs/` | Grid of 6 correct and 6 incorrect test predictions |

`*.pt` and `outputs/checkpoints/` are gitignored. Keep checkpoints on Drive.

---

## 4. Fast Verification Command (Local CPU)

Run this to verify notebook validity and repository cleanliness after any edit (covers both Task 3 notebooks and the Task 2 notebook):

```powershell
python -c "import ast, nbformat; from pathlib import Path; [nbformat.validate(nbformat.read(p, as_version=4)) or [ast.parse(c.source) for c in nbformat.read(p, as_version=4).cells if c.cell_type=='code'] for p in [Path('01_preprocess_data.ipynb'), Path('02_train_val_test.ipynb'), Path('task2_encoder_decoder_attention.ipynb')]]; print('ALL NOTEBOOKS VALID')"
```

Behavioural tests for `02_train_val_test.ipynb` (CPU, ~2 min):

```powershell
python -m pytest tests -q
```

---

## 5. Metric Caveats for the Report

State these in the report next to any metric table:

* **Token IDs are nominal labels.** The `Token_` `R²` / `NSE` / `MAE` / `RMSE` treat arbitrary vocabulary indices as numbers, so they are a course-mandated surrogate, not a measure of recognition quality.
* **`Prob_` `MAE` / `RMSE` are averaged over 34 one-hot cells** per position, so they are numerically tiny and **not comparable** to `Token_` values.
* **`Prob_NSE` = 1 − Brier/(1 − 1/34):** a Brier skill score against a uniform 1/34 predictor (uniform = 0). `Prob_R2` is the squared correlation over the flattened 34-dim vectors. Neither is comparable to NSE/R² on continuous targets.
* **`Char_Acc` includes the `<eos>` position** (about 1 of 9 positions, almost always correct). Call it "positional token accuracy incl. `<eos>`", not character accuracy.
* **`Prob_` metrics are probabilities along the decoded sequence:** after a predicted `<eos>` the model's softmax is replaced by one-hot `<pad>`.
* **CIs reflect test-set resampling only** (one training seed). Greedy vs. beam CIs are unpaired: do not claim significance from overlap or non-overlap.
* **Probabilities are conditioned on the model's own earlier predictions** (free-running decoding), not on the ground-truth prefix.

**Recommendation:** use **Exact Plate Acc** and **Char Acc** (with their 95% CIs from `test_metrics_ci.csv`) as the headline numbers, alongside the 4 course-mandated metrics. Report the Beam Search (`k=3`) rows as headline and greedy as secondary.
