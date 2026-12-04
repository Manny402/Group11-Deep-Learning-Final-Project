# Task 3 GPU-Run Readiness — Design

**Date:** 2026-12-04
**Status:** Draft, awaiting approval
**Scope owner:** Group 11 (Task 3 only)

## 1. Intent

`02_train_val_test.ipynb` has not been run on a GPU yet. The team will run it **once** on a Colab T4. That run produces the Task 3 numbers that go into the final report. The team writes the report themselves.

Before that run, the notebook must do three things:

1. Produce numbers that are **correct and defensible**. Today the token-ID metrics are distorted by padding, and the per-step tables can contain meaningless values of about −10¹⁰.
2. **Not lose or mix up checkpoints.** Today a shared Drive folder can be overwritten, or a teammate's run can be resumed silently. Also, a disconnect mid-save can corrupt a checkpoint.
3. Report **uncertainty** with 95% bootstrap confidence intervals. These need no retraining.

The work must keep GPU time and code churn minimal.

## 2. Context (verified 2026-12-04)

- The course requires Tasks 1–3, each evaluated with R², NSE, MAE and RMSE.
  - The supervisor removed Task 1.
  - Task 2 is finished in `task2_encoder_decoder_attention.ipynb` (Keras, GRU encoder–decoder + dot attention, humidity in HCMC, executed). It is untracked in git at the moment.
  - Task 3 lives in this repo.
- Data is verified:
  - `split_grouped.csv` SHA256 = `6047ad26…7be29` (matches the docs).
  - All 31,670 labels use only the 31 tokenizer characters, with lengths 7, 8 or 9.
  - The zip holds every `rel_path`.
  - No plate appears in more than one split.
- Smoke test on real data, on CPU:
  - Forward, backward, Adam and beam search all work.
  - CPU speed is ~8 s/batch, so ~45 min/epoch. A GPU is mandatory.
- The Task 2 metric definitions match Task 3: NSE = 1 − SSres/SStot and R² = corr². The report can describe both tasks with one metric section.

## 3. Goals

- G1. Fix the defects that corrupt reported numbers (D1, D2 below).
- G2. Fix the defects that can lose or mix up training state (D3, D4, D5).
- G3. Fix the local-run path so the notebook can also be smoke-tested on the repo itself (D6).
- G4. Add cluster-bootstrap 95% CIs for the Overall test metrics of both decoders.
- G5. Keep the docs (README, AGENT_BRIEF, HANDOVER) accurate about artifacts, paths and metric conventions.
- G6. Track the finished Task 2 notebook in the repo.

## 4. Non-goals

- No report writing. The team writes it.
- No Task 1. No edits to the Task 2 notebook.
- No architecture, optimizer, loss or hyperparameter changes. No second model and no ablation.
- No new `.py` modules. The 2 self-contained notebooks stay as they are.
- No regeneration of the EDA figures. No touching `split_grouped.csv`.
- No AMP, CTC, AdamW or Levenshtein/CER. This follows the locked constraints in `docs/AGENT_BRIEF.md`.
- No batched beam search. The per-sample beam runs once and takes minutes.

## 5. Anti-goals (failure even if it "works")

- Any change that alters the training dynamics of the locked model. Epoch-1 loss on the smoke subset must be unchanged by the edits.
- Test-set information influencing any choice, such as picking the headline decoder after seeing test numbers.
- Checkpoints or `.pt` files committed to git.
- Silently continuing without durable checkpoint storage on Colab.

## 6. Defects to fix

| ID | Where | Defect | Effect |
|---|---|---|---|
| D1 | Cell 10 `_subset_metrics`, `evaluate_model` | Token-ID metrics are scored on all 10 positions, pad positions included. Beam hard-fills post-`<eos>` positions with PAD, which matches the truth. Greedy leaves arbitrary tokens there. | Beam looks better than greedy purely because of the pad convention. The numbers mostly measure padding. |
| D2 | Cell 10 `compute_regression_metrics` | `eps=1e-12` is added to near-zero `ss_tot`. | Per-step NSE at steps 8–10 is about −10¹⁰ and R² is garbage. |
| D3 | Cell 2 (Colab branch) | `PERSIST_DIR` is the shared `Task 3` folder when it is writable. | Teammates overwrite each other's `best_model.pt`/`last_checkpoint.pt`. A teammate's run can be resumed silently. |
| D4 | Cell 12 | Resume does not check that CONFIG or the split match. | Test metrics can be reported for a model trained with a different config. |
| D5 | Cell 12 | `torch.save` writes in place on Drive FUSE. | A disconnect mid-write leaves a corrupt `.pt`, and the next run crashes. |
| D5b | Cell 2 | If the Drive mount fails, the notebook only prints a note, then writes to `/content`. | A disconnect wipes all checkpoints. |
| D6 | Cell 2 (local branch) | `TASK3_DIR = cwd/"Final Project"/"task3_lpr"` does not exist in this repo. The data guard checks the committed CSV, not `crops/`. | A local run creates junk dirs and downloads 175 MB, or crashes on the first image. |

Minor fixes in the same edit:

- Beam evaluation is called with `criterion`, which runs an extra greedy forward pass whose loss is unused. Pass `None`.
- The greedy prediction CSV is missing. The attention figure uses greedy, while the CSV uses beam.
- The attention figure shows 8 columns but plates have up to 9 characters.
- `.gitignore` does not exclude `outputs/checkpoints/` or `*.pt`.

## 7. Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| **A. Minimal in-place edits to notebook 02 cells (chosen)** | Smallest diff. Keeps the 2-notebook contract and the Colab "Run All" workflow. Each fix stays local to its cell. | **Chosen** (user picked "Must-fix + 95% CI"). |
| B. Extract the logic to `src/*.py` with pytest, keeping thin notebooks | Better testability, but it breaks the locked "2 self-contained notebooks" constraint and the Colab single-file workflow. | Rejected. |
| C. Must-fix + attention ablation (second model) | Shows the value of attention the way Task 2 does, but breaks the single-model rule and doubles GPU time. | Rejected by the user. |

Training venue: **Colab T4** (user choice). The local GTX 1650 would need a CUDA PyTorch reinstall on Python 3.14.

## 8. Design (decided)

### 8.1 Storage and run isolation (D3, D4, D5, D5b)

- **Read** the dataset zip from the shared Drive (existing discovery plus `gdown` fallback, unchanged).
- **Write** only to the user's personal Drive: `MyDrive/DL_Task3_LPR/<RUN_NAME>/{checkpoints,outputs}`.
  - `RUN_NAME` is a new top-level constant next to `DRIVE_TASK3_DIR_OVERRIDE`, default `"final_seed42"`.
  - The notebook never writes into the shared folder.
- If `/content/drive/MyDrive` does not exist after the mount attempt, raise a `RuntimeError` that explains how to mount.
  - *Builder-check call:* `drive.mount()` can hang under VS Code + Colab (HANDOVER §5). The existing code calls it only when `MyDrive` is missing, so the fix is procedural, not code:
    - The docs make **browser Colab the recommended venue for the official run**.
    - VS Code users must run `Colab: Mount Google Drive to Server...` **before** Run All.
    - The `RuntimeError` message names both options.
  - The override is a constant `ALLOW_EPHEMERAL_CHECKPOINTS = False`. Setting it to `True` restores today's `/content` fallback with a loud warning.
- `last_checkpoint.pt` stores `config` (the CONFIG dict) and `split_sha256`. On resume:
  - If either differs from the current values, raise a `RuntimeError` that tells the user to set a new `RUN_NAME`.
  - The CONFIG comparison skips the `epochs` key, so a stopped run can be extended. *(Planning call.)*
  - If `last_checkpoint.pt` fails to load (corrupt file), raise with a clear message. Do not fall back to another file silently.
- Every `torch.save` goes through one helper: save to `<path>.tmp`, then `os.replace`. Write `last_checkpoint.pt` **after** `best_model.pt` within an epoch. A crash between the two writes then makes the resumed epoch re-run, which is safe because `best` is only ever overwritten by a better model.

### 8.2 Data location and integrity (D6)

- Data-ready guard on both branches: `(DATA_ROOT / "crops").is_dir()` instead of checking for the CSV.
- Local branch:
  - `TASK3_DIR = Path.cwd()` (the repo root).
  - Extract **only the `data_processed/crops/` members** of `data_processed/vnlp_car_crops.zip`. Never overwrite the committed `split_grouped.csv`. `data_processed/crops/` is already gitignored.
  - Write outputs to `outputs/`, and checkpoints to `outputs/checkpoints/` (to be gitignored).
  - Use `gdown` only if the local zip is missing.
- **Split integrity check.** After the data is ready, compute the SHA256 of `DATA_ROOT/split_grouped.csv` after normalising line endings (`bytes.replace(b"\r\n", b"\n")`). Assert that it equals `34d84f1010c8e5a59df7159130ab8181c764c3e31a1efe5ab4cfdee2e1334c74`.
  - *Builder-check call:* git stores the CSV with LF line endings, and Windows checks it out with CRLF. The documented raw hash `6047ad26…7be29` matches only the CRLF bytes (the zip copy and Windows checkouts). The normalised hash is identical for the zip copy, Windows checkouts and Linux/Mac checkouts. The file itself is not changed.
  - The docs keep the raw hash and add the normalised one.

### 8.3 Metric conventions (D1, D2)

- **Scored positions.** All four metrics, in both formulations, are computed only on positions where the truth is not `<pad>`. That is the plate characters plus the single `<eos>` position. Truth positions after `<eos>` are never scored.
- **Greedy post-processing.** In `evaluate_model`, every greedy-predicted token after the first predicted `<eos>` is set to `<pad>`. The probabilities at those positions are set to one-hot `<pad>`. This mirrors what beam search already does, so both decoders share one convention. Text decoding is unaffected because it already stops at `<eos>`.
- **Degenerate variance.** In `compute_regression_metrics`, if `ss_tot < 1e-12`, NSE is NaN. If either variance is below `1e-12`, R² is NaN. The `eps` is removed. MAE and RMSE are always reported.
- **Per-step table.**
  - The Prob and Token metrics per step use the same non-pad mask.
  - `Valid_Tokens` stays as a column.
  - The table is produced for **both** decoders: `test_metrics_per_step.csv` gains a `Decoding` column.
- **Char accuracy** keeps its current definition (positional token accuracy on non-pad truth positions, `<eos>` included). Docs and markdown call it "positional token accuracy" and state that it is not edit-distance-based.

### 8.4 Headline decoder (anti-goal: no test-based selection)

- **Pre-declared here, before any test run:** Beam Search (k=3) is the headline decoder. Greedy is reported as secondary.
- Notebook markdown in Section 7 states this rule.
- `test_predictions.csv` stays the beam predictions (filename contract kept). A new file `test_predictions_greedy.csv` holds the greedy predictions.

### 8.5 Bootstrap 95% CI (G4)

- **Unit of resampling:** `plate_text` groups, because the same vehicle can have several test images (front and rear). This is a cluster bootstrap.
- B = 1000 resamples with fixed seed 42. CIs are percentile intervals [2.5%, 97.5%].
- **Metrics:** Exact Plate Acc, Char Acc, and Prob_ and Token_ R² / NSE / MAE / RMSE, for the Overall group, for both decoders.
- `evaluate_model` additionally returns the per-sample arrays it already builds (`true_ids`, `pred_ids`, `probs`, texts, types). It also returns `plate_text`, which comes from the dataset's existing `plate_texts`.
- **Output:** `outputs/test_metrics_ci.csv` with columns `Decoding, Metric, Point, CI_low, CI_high, B`. The point estimate equals the value in `test_metrics_summary.csv` (asserted).
- Runtime target: under 2 minutes total on Colab CPU.

### 8.6 Docs and repo hygiene (G5, G6)

- `.gitignore`: add `outputs/checkpoints/` and `*.pt`.
- README, AGENT_BRIEF and HANDOVER updates:
  - the new artifact list (`test_metrics_ci.csv`, `test_predictions_greedy.csv`, the `Decoding` column in per-step);
  - the personal-Drive `RUN_NAME` storage;
  - the metric conventions (8.3) and the headline-decoder rule (8.4);
  - a short "metric caveats for the report" list: token IDs are nominal, so Token_ metrics are a course-mandated surrogate; the Prob_ MAE/RMSE are scaled by the 34-dim sparsity; Prob_ R²/NSE are Brier-like; probabilities are conditioned on the model's own earlier predictions.
- Add `task2_encoder_decoder_attention.ipynb` to git as-is. The README notes that its data files (`weather_hcm_hourly.csv`, `weather_hcm_daily.csv`) are not in this repo.

## 9. Verification (definition of done, before the Colab run)

1. The notebook is valid: `nbformat.validate` and `ast.parse` pass on all code cells.
2. A CPU smoke run on a small real-data subset (scratch harness that `exec`s the notebook cells) shows:
   - The epoch-1 training loss is identical (same seed) before and after the edits. This confirms the training dynamics are untouched.
   - A resume works: stop after epoch 1, re-run, and training continues at epoch 2.
   - A CONFIG mismatch on resume raises.
   - A corrupt `last_checkpoint.pt` raises a clear error.
   - The evaluation of both decoders, the per-step CSV, the CI CSV and both figures complete. The CI point estimates equal the summary values.
3. Unit asserts:
   - `compute_regression_metrics` returns NaN when the truth is constant.
   - Greedy pad masking zeroes the tokens after `<eos>`.
   - On a hand-built example, Token metrics ignore pad positions.
4. Independent re-review by `mle-reviewer` of the final notebook. Fix any blocking finding.

## 10. After approval: the user's run (not automated)

1. Confirm `Task 3/vnlp_car_crops.zip` is on the shared Drive.
2. On a Colab T4, Run All. Expect about 30–60 min. This is an estimate, not a measurement.
3. Bring `outputs/*.csv`, `outputs/*.png` and the executed notebook back into the repo.
   - **Default:** the runner downloads `MyDrive/DL_Task3_LPR/<RUN_NAME>/outputs/` and the executed notebook, then copies them into the repo's `outputs/` and root.
   - **Optional:** the agent fetches them through the Google Drive connector. This works only if the runner's Google account is the connector's account, or the runner shares the `<RUN_NAME>` folder with it. *(Builder-check call.)*
4. The agent sanity-checks the result files and summarizes the numbers for the report writers. Commit and push happen only on the user's go-ahead.

## 11. Left to the builder

- The exact helper names and the placement of the new code inside the existing cells.
- How the bootstrap is vectorised, as long as it meets the runtime target.
- The wording of markdown and doc updates, as long as it stays English-only with no course or chapter references (locked style rule).
