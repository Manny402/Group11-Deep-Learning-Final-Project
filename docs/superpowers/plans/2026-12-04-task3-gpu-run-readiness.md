# Task 3 GPU-Run Readiness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `02_train_val_test.ipynb` safe to run once on a Colab T4. It must produce correct metrics, keep checkpoints safe, and report 95% bootstrap CIs, without changing how the locked model trains.

**Architecture:** Minimal in-place edits to existing notebook cells; no new modules. A pytest harness in `tests/` checks the cells. It `exec`s the notebook's code cells into one namespace with a tiny real-data subset, on CPU.

**Tech Stack:** Python 3.14 (local, CPU torch 2.9.1), PyTorch/torchvision, pandas, numpy, nbformat, pytest 9; Colab T4 for the real run.

**Spec:** `docs/superpowers/specs/2026-12-04-task3-gpu-run-readiness-design.md`

## Global Constraints

- Locked model, optimizer, loss and hyperparameters are unchanged: `Adam(lr=1e-3, weight_decay=1e-5)`, `ReduceLROnPlateau(factor=0.5, patience=2)`, `CrossEntropyLoss(ignore_index=0)`, grad clip `5.0`, `teacher_forcing_ratio=0.5`, `epochs=30`, `patience=5`, `batch_size=64`.
- Use no AMP, CTC, AdamW, positional encoding or `RandomHorizontalFlip`. Add no new `.py` modules for notebook logic.
- Never modify `data_processed/split_grouped.csv`. Raw SHA256 `6047ad26678478d8656565367905bd049f41c753199fc9024109a6fd81d7be29`; LF-normalised SHA256 `34d84f1010c8e5a59df7159130ab8181c764c3e31a1efe5ab4cfdee2e1334c74`.
- Notebook text (markdown, comments, logs, plot labels) is English only, with no course, chapter or slide references.
- Headline decoder: **Beam Search (k=3)**, pre-declared. Greedy is secondary.
- Bootstrap: cluster on `plate_text`, `B=1000`, `seed=42`, percentile `[2.5, 97.5]`.
- Colab writes only to `MyDrive/DL_Task3_LPR/<RUN_NAME>/{checkpoints,outputs}`. Default `RUN_NAME = "final_seed42"`, and `ALLOW_EPHEMERAL_CHECKPOINTS = False`.
- Existing artifact filenames are kept. New ones: `test_metrics_ci.csv`, `test_predictions_greedy.csv`.
- Never commit `.pt` files or `data_processed/crops/`.

## Review Focus

1. A Colab session where Drive is not mounted should raise a clear `RuntimeError` before any training, and leave no half-written run dir. Owned by Task 3: test `test_colab_requires_drive`, which monkeypatches `IN_COLAB=True` and a missing `MyDrive`.
2. A rerun after a finished run (`epoch == 30` or early-stopped) should skip training and load `best_model.pt`, not crash or retrain. Owned by Task 4: test `test_rerun_after_finish_skips_training`.
3. The test split has 0 incorrect predictions, or fewer than 6 of them. The sample-prediction figure should still render. Owned by Task 5: test `test_sample_figure_handles_few_errors`.
4. A plate is 9 characters long: the attention figure should show all 9 steps. Owned by Task 5: assert inside `test_full_smoke_outputs` that the figure has 9 columns.
5. Greedy predicts `<eos>` at step 1. Token metrics should still be finite where the variance is non-zero, and no crash. Owned by Task 2: test `test_metrics_early_eos_prediction`.

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `02_train_val_test.ipynb` | Modify cells 2, 10, 12, 13 (md), 14, 16, and 9 (md) | All runtime behaviour |
| `tests/nb_harness.py` | Create | Load code cells from the notebook; build a subset dataset; run cells in one namespace |
| `tests/test_notebook02.py` | Create | All tests in this plan |
| `.gitignore` | Modify | Ignore `outputs/checkpoints/` and `*.pt` |
| `README.md`, `docs/AGENT_BRIEF.md`, `docs/HANDOVER.md` | Modify | Artifacts, storage, metric conventions, caveats |
| `task2_encoder_decoder_attention.ipynb` | Add as-is | Track the finished Task 2 notebook |

Code-cell order (index in `[c for c in nb.cells if c.cell_type == "code"]`): `0`=cell 2 setup, `1`=cell 4 tokenizer, `2`=cell 6 data, `3`=cell 8 model, `4`=cell 10 metrics, `5`=cell 12 train, `6`=cell 14 test, `7`=cell 16 figures.

**Harness rule:** every new helper in cell 2 must be defined **above** the line `seed_everything(CONFIG["seed"])`. The harness runs only that prefix of cell 2. The full cell 2 is tested separately in Task 3.

---

### Task 0: Branch and harness, plus the pre-edit baseline

**Files:**
- Create: `tests/nb_harness.py`, `tests/test_notebook02.py`

**Interfaces:**
- Produces:
  - `load_code_cells(nb_path: Path) -> list[str]`
  - `build_subset(dst: Path, n_train=128, n_val=64, n_test=64, seed=0) -> Path`. It returns a `DATA_ROOT` holding `split_grouped.csv` (subset) plus `crops/...`, copied from `data_processed/vnlp_car_crops.zip` (read directly from the zip).
  - `run_cells(data_root: Path, work: Path, upto: int, config_overrides: dict | None = None, ns: dict | None = None) -> dict`. It executes the cell-2 prefix, then sets `DEVICE=cpu`, `DATA_ROOT`, `CHECKPOINT_DIR=work/"checkpoints"`, `OUTPUT_DIR=work/"outputs"`, `SPLIT_SHA256` (the real file's normalised hash) and `display=print`. Then it calls `seed_everything(42)`, applies `config_overrides` to `CONFIG`, and executes code cells `1..upto`. It returns the namespace. It sets `MPLBACKEND=Agg`.

- [ ] **Step 1:** Create branch `git switch -c task3-gpu-readiness`.
- [ ] **Step 2:** Write the harness. Write `test_baseline_epoch1_loss`: run `run_cells(..., upto=5, config_overrides={"epochs": 1})`, then read `train_history.csv` and print `train_loss`. Run it on the **unedited** notebook: `python -m pytest tests/test_notebook02.py::test_baseline_epoch1_loss -s`. Record the printed value as `BASELINE_EPOCH1_LOSS` (a constant in the test file). Expected: PASS, prints a float near 3.3–3.6.
- [ ] **Step 3:** Change the test so it asserts `abs(train_loss - BASELINE_EPOCH1_LOSS) < 1e-6`. Rename it to `test_training_dynamics_unchanged`. Run it: PASS.
- [ ] **Step 4:** Commit `test: add notebook harness and epoch-1 loss baseline`.

### Task 1: Metric conventions (D1, D2) — cell 10, md cell 9

**Interfaces:**
- Produces (cell 10):
  - `compute_regression_metrics(y_true, y_pred) -> dict`. Same keys as today. `NSE=nan` if `ss_tot < 1e-12`; `R2=nan` if either variance is `< 1e-12`; the `eps` is removed.
  - `mask_after_eos(pred_ids: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]`. Positions strictly after the first `EOS_IDX` in each row become `PAD_IDX`, and their prob vectors become one-hot `PAD`. Inputs are not mutated.
  - `_subset_metrics(...)`: Token metrics use `t_ids[non_pad], p_ids[non_pad]`.
  - `evaluate_model(...)`: on the greedy path it applies `mask_after_eos`. Per-step Token metrics use `non_pad_t`. The return dict gains `"arrays": {"true_ids", "pred_ids", "probs", "true_texts", "pred_texts", "plate_types"}` (numpy arrays or lists, aligned by row).

- [ ] **Step 1: Write failing tests**
  - `test_nan_on_constant_truth`: `m = compute_regression_metrics(np.full(5, 2.0), np.arange(5.0))`. Assert `np.isnan(m["NSE"]) and np.isnan(m["R2"]) and m["MAE"] == 1.6`.
  - `test_mask_after_eos`: `ids = [[5, 2, 7, 9], [5, 6, 7, 2]]`. Expect `[[5, 2, 0, 0], [5, 6, 7, 2]]`, and `probs[0, 2:]` equal to one-hot index 0.
  - `test_token_metrics_ignore_pad`: build `true = [[5, 6, 2, 0], [7, 8, 2, 0]]` and `pred = same but pred[:, 3] = 9`. Assert `_subset_metrics(...)["Token_MAE"] == 0.0`.
  - `test_metrics_early_eos_prediction`: greedy-style `pred = [[2, 0, 0, 0], [5, 2, 0, 0]]`, with `true` as above. All four Token values are finite or NaN, and no exception is raised.
- [ ] **Step 2:** Run `python -m pytest tests -k "nan_on or mask_after or ignore_pad or early_eos"`. Expected: FAIL (`mask_after_eos` is not defined, and the NaN assertion fails).
- [ ] **Step 3:** Implement the cell-10 changes above. Update md cell 9 to state the scored positions (non-pad truth = characters + `<eos>`), the NaN rule, and the name "positional token accuracy".
- [ ] **Step 4:** Run the whole `tests/` folder. Expected: all PASS, including `test_training_dynamics_unchanged`.
- [ ] **Step 5:** Commit `fix(task3): score token metrics on non-pad positions, NaN on zero variance`.

### Task 2: Data location and split integrity (D6) — cell 2

**Interfaces:**
- Produces (cell 2, above the seed line):
  - `split_sha256_normalized(path: Path) -> str`. SHA256 of the bytes with `b"\r\n"` replaced by `b"\n"`.
  - `FROZEN_SPLIT_SHA256_LF = "34d84f1010c8e5a59df7159130ab8181c764c3e31a1efe5ab4cfdee2e1334c74"`.
  - `extract_dataset_zip(zip_path, extract_base) -> Path`. Same signature. It skips the member `data_processed/split_grouped.csv` when that target file already exists.
- After setup on both branches, `SPLIT_SHA256 = split_sha256_normalized(DATA_ROOT / "split_grouped.csv")`, then `assert SPLIT_SHA256 == FROZEN_SPLIT_SHA256_LF`. The data-ready guard is `(DATA_ROOT / "crops").is_dir()`. Local branch: `TASK3_DIR = Path.cwd()`, `local_zip = TASK3_DIR / "data_processed" / ZIP_FILENAME`, and `gdown` only if that file is missing.

- [ ] **Step 1: Write failing tests**
  - `test_split_hash_normalized`: the hash of the repo CSV equals the constant. Also, a temp copy rewritten with CRLF gives the same hash.
  - `test_extract_keeps_committed_csv`: zip with a CSV member plus a crop. Pre-create the target CSV with content `b"keep"`. After extraction the CSV still equals `b"keep"` and the crop exists.
  - `test_local_setup_full_cell2`: run the **full** cell 2 with `cwd` set to a temp dir that contains `data_processed/split_grouped.csv` (copied) and `data_processed/vnlp_car_crops.zip` (a small zip built from 10 real crops plus the real CSV). Assert all of: `DATA_ROOT == tmp/"data_processed"`; `crops/` exists; the CSV bytes are unchanged; no `Final Project` dir exists; `gdown` was not imported (`"gdown" not in sys.modules`).
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement the cell-2 changes.
- [ ] **Step 4:** Run the whole `tests/` folder. Expected: all PASS.
- [ ] **Step 5:** Commit `fix(task3): local data path, keep committed split, verify split hash`.

### Task 3: Run isolation on Colab (D3, D5b) — cell 2

**Interfaces:**
- Produces (cell 2): the constants `RUN_NAME = "final_seed42"` and `ALLOW_EPHEMERAL_CHECKPOINTS = False`, next to `DRIVE_TASK3_DIR_OVERRIDE`.
- Colab branch rules:
  - `PERSIST_DIR = DRIVE_MYDRIVE / "DL_Task3_LPR" / RUN_NAME`. The shared-folder write path is deleted, and so is `is_dir_writable` if it is unused.
  - If `MyDrive` is missing after the mount attempt and `ALLOW_EPHEMERAL_CHECKPOINTS` is false, raise `RuntimeError`. The message names the browser `drive.mount` and VS Code `Colab: Mount Google Drive to Server...`. It is raised before any dir is created.
  - With the override set to true: use `/content/task3_lpr_artifacts/<RUN_NAME>` and print a `WARNING` line.

- [ ] **Step 1: Write failing test** `test_colab_requires_drive`. Exec the full cell 2 with `Path("/content")` existence faked: monkeypatch `IN_COLAB` detection by pre-seeding `sys.modules["google.colab"]` with a stub whose `drive.mount` is a no-op. Point `DRIVE_MYDRIVE` at a non-existent temp path through a module-level override hook. Assert `RuntimeError` matching `"Mount Google Drive"`. *(Builder: if faking the path is impractical, lift the mount/persist decision into a helper above the seed line, `resolve_persist_dir(drive_mydrive: Path, run_name: str, allow_ephemeral: bool) -> Path`, and test that helper directly.)*
- [ ] **Step 2:** Run it. Expected: FAIL.
- [ ] **Step 3:** Implement it.
- [ ] **Step 4:** Run the whole `tests/` folder. Expected: all PASS.
- [ ] **Step 5:** Commit `fix(task3): write runs to personal Drive per RUN_NAME, fail fast without Drive`.

### Task 4: Safe checkpoints and resume guard (D4, D5) — cells 2 and 12

**Interfaces:**
- Produces (cell 2, above the seed line): `atomic_torch_save(obj, path: Path) -> None`. It saves to `path.with_name(path.name + ".tmp")`, then `os.replace`.
- Cell 12:
  - Every `torch.save` becomes `atomic_torch_save`.
  - `last_checkpoint.pt` gains `"config": CONFIG` and `"split_sha256": SPLIT_SHA256`.
  - Write order within an epoch: best first, then last.
  - Resume: `torch.load` is wrapped. On failure, raise `RuntimeError("last_checkpoint.pt is unreadable ... set a new RUN_NAME or delete the file")`. If `ckpt["config"] != CONFIG` or `ckpt["split_sha256"] != SPLIT_SHA256`, raise `RuntimeError` that names the mismatched key and suggests a new `RUN_NAME`.

- [ ] **Step 1: Write failing tests.** Each test uses its own `work` dir and `config_overrides={"epochs": 1}` unless stated.
  - `test_resume_continues`: first run with epochs 1, then rerun with `{"epochs": 2}`. This must not raise a config mismatch: compare the config with the `"epochs"` key excluded from the guard, as the spec allows extending epochs. `train_history.csv` has epochs `[1, 2]`.
    *(Decision: the guard compares every key except `"epochs"`, so a stopped run can be extended.)*
  - `test_resume_config_mismatch_raises`: first run, then rerun with `{"epochs": 1, "lr": 5e-4}`. Expect `RuntimeError` matching `"lr"`.
  - `test_corrupt_checkpoint_raises`: write `b"garbage"` to `work/checkpoints/last_checkpoint.pt` and run. Expect `RuntimeError` matching `"unreadable"`.
  - `test_no_tmp_left`: after a run, no `*.tmp` remains in `checkpoints/`.
  - `test_rerun_after_finish_skips_training`: first run with epochs 1, then rerun the same config with `upto=6` (through the test cell). It completes, and the history still has 1 row.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement it.
- [ ] **Step 4:** Run the whole `tests/` folder. Expected: all PASS, and `test_training_dynamics_unchanged` still passes.
- [ ] **Step 5:** Commit `fix(task3): atomic checkpoints and config/split guard on resume`.

### Task 5: Test evaluation, CIs and figures — cells 10, 13 (md), 14, 16

**Interfaces:**
- Produces (cell 10): `cluster_bootstrap_ci(arrays: dict, groups: np.ndarray, vocab_size: int, B: int = 1000, seed: int = 42) -> pd.DataFrame`.
  - Columns: `Metric, Point, CI_low, CI_high, B`.
  - Metrics: `Exact_Plate_Acc(%)`, `Char_Acc(%)`, and `Prob_/Token_` `R2`, `NSE`, `MAE`, `RMSE`.
  - `Point` is computed by `_subset_metrics` on the full set.
  - Resampling: draw unique groups with replacement, then take all rows of the drawn groups, repeated per draw.
  - Percentiles use `np.nanpercentile`.
  - `groups` = the `true_texts` array, since `plate_text` is the group key.
- Cell 14:
  - Beam call with `criterion=None`.
  - Write `test_predictions_greedy.csv` (greedy `pred_df`).
  - `test_metrics_per_step.csv` holds both decoders and gets a `Decoding` column.
  - Write `test_metrics_ci.csv` with an added `Decoding` column; both decoders, Overall group.
  - Assert that each CI `Point` equals the matching `summary_df` value (`np.isclose`, NaN-equal).
  - Print the CI table.
- Md cell 13 states: "Beam Search (k=3) is the pre-declared headline decoder; greedy is reported as secondary."
- Cell 16: `max_chars_show = 9`. The sample grid tolerates fewer than 6 correct or incorrect rows: hide unused axes.

- [ ] **Step 1: Write failing tests**
  - `test_ci_contains_point_and_matches_summary`: on synthetic `arrays` (40 rows, 15 groups), `Point` equals `_subset_metrics(...)` for each metric, and `CI_low <= Point <= CI_high` wherever the value is not NaN.
  - `test_bootstrap_runtime`: `B=1000` on a synthetic set shaped like the test split (4815 rows, 10 steps, 34 vocab, ~2700 groups) finishes in under 120 s on this CPU.
  - `test_sample_figure_handles_few_errors`: run cell 16 with a `test_beam["pred_df"]` that has 2 incorrect rows. No exception, and the figure is saved.
  - `test_full_smoke_outputs`: run `upto=7` with `{"epochs": 1, "beam_size": 3}` on the subset. These files exist in `work/outputs`: `train_history.csv`, `training_curves.png`, `test_metrics_summary.csv`, `test_metrics_per_step.csv` (with a `Decoding` column holding 2 values), `test_predictions.csv`, `test_predictions_greedy.csv`, `test_metrics_ci.csv`, `attention_visualization.png` *(only if a correct greedy sample exists; skip the assert otherwise, since the model is barely trained)* and `sample_predictions.png`. When the attention figure is produced, it has 9 columns.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement it.
- [ ] **Step 4:** Run the whole `tests/` folder. Expected: all PASS.
- [ ] **Step 5:** Commit `feat(task3): bootstrap 95% CIs, greedy predictions, per-step for both decoders`.

### Task 6: Docs, hygiene, Task 2 notebook

**Files:** `.gitignore`, `README.md`, `docs/AGENT_BRIEF.md`, `docs/HANDOVER.md`, `task2_encoder_decoder_attention.ipynb`

- [ ] **Step 1:** Add `outputs/checkpoints/` and `*.pt` to `.gitignore`. Then run `git check-ignore outputs/checkpoints/x.pt`. Expected: the path is printed.
- [ ] **Step 2:** Update the docs per spec §8.6:
  - the artifact table (2 new files, the `Decoding` column);
  - storage at `MyDrive/DL_Task3_LPR/<RUN_NAME>/`;
  - browser Colab as the recommended venue, plus the VS Code mount-first rule;
  - the metric conventions and the headline-decoder rule;
  - both split hashes;
  - a "Metric caveats for the report" list (4 bullets from the spec);
  - README: list Task 2 and note that its data files are not in the repo;
  - HANDOVER: tick the fixed items, keep it in Vietnamese.
- [ ] **Step 3:** Run the AGENT_BRIEF validity command (`nbformat.validate` + `ast.parse`, extended to the Task 2 notebook). Expected: `ALL NOTEBOOKS VALID`.
- [ ] **Step 4:** Commit `docs: update run storage, metric conventions, artifacts; track Task 2 notebook`. This adds the Task 2 notebook unchanged.

### Task 7: Final verification and review

- [ ] **Step 1:** Run `python -m pytest tests -v`. Expected: all PASS. Record the run time.
- [ ] **Step 2:** Run `superpowers:verification-before-completion`, and confirm that `git status` is clean apart from intended files and that no `.pt` or `crops/` is staged.
- [ ] **Step 3:** Dispatch `mle-reviewer` on the branch diff. Fix blocking findings, each with its own test, and rerun the tests.
- [ ] **Step 4:** Report to the user. Do **not** push: pushing waits for the user's go-ahead.

### Task 8 (user-run, after merge approval): Colab run and results intake

- [ ] **Step 1 (user):** Confirm that `Task 3/vnlp_car_crops.zip` is on the shared Drive. Open the notebook in browser Colab on a T4 and choose Run All.
- [ ] **Step 2 (user):** Copy `MyDrive/DL_Task3_LPR/final_seed42/outputs/*` and the executed notebook into the repo. Alternatively, let the agent fetch them through the Drive connector, if the accounts match (spec §10).
- [ ] **Step 3 (agent):** Sanity-check the result files and post a summary for the report writers:
  - The files are complete.
  - The CI `Point` values equal the summary values.
  - The per-step NaNs appear only where the variance is 0.
  - Headline numbers: beam Exact Acc / Char Acc with CIs, plus the 4 course metrics.
  Commit after the user approves.
