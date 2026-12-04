import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from nb_harness import SPLIT_CSV, ZIP_PATH, build_subset, load_code_cells, run_cells  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")

BASELINE_EPOCH1_LOSS = 3.44624  # unedited notebook, 128 train/64 val subset, CPU, seed 42 (train_history.csv is rounded to 5 dp)


@pytest.fixture(scope="session")
def subset_root(tmp_path_factory):
    return build_subset(tmp_path_factory.mktemp("subset"))


def test_training_dynamics_unchanged(subset_root, tmp_path):
    run_cells(subset_root, tmp_path, upto=5, config_overrides={"epochs": 1})
    train_loss = pd.read_csv(tmp_path / "outputs" / "train_history.csv")["train_loss"].iloc[0]
    assert abs(train_loss - BASELINE_EPOCH1_LOSS) < 1e-6, train_loss


@pytest.fixture(scope="module")
def metrics_ns(subset_root, tmp_path_factory):
    return run_cells(subset_root, tmp_path_factory.mktemp("metrics"), upto=4)


def test_nan_on_constant_truth(metrics_ns):
    m = metrics_ns["compute_regression_metrics"](np.full(5, 2.0), np.arange(5.0))
    assert np.isnan(m["NSE"]) and np.isnan(m["R2"])
    assert m["MAE"] == pytest.approx(1.2)


def test_mask_after_eos(metrics_ns):
    ids = np.array([[5, 2, 7, 9], [5, 6, 7, 2]])
    probs = np.full((2, 4, 6), 1 / 6)
    ids0, probs0 = ids.copy(), probs.copy()
    out_ids, out_probs = metrics_ns["mask_after_eos"](ids, probs)
    assert out_ids.tolist() == [[5, 2, 0, 0], [5, 6, 7, 2]]
    onehot_pad = np.eye(6)[0]
    assert np.array_equal(out_probs[0, 2:], np.tile(onehot_pad, (2, 1)))
    assert np.array_equal(out_probs[1], probs0[1])
    assert np.array_equal(ids, ids0) and np.array_equal(probs, probs0)


TRUE = np.array([[5, 6, 2, 0], [7, 8, 2, 0]])


def _call_subset(ns, pred):
    v = ns["tokenizer"].vocab_size
    probs = np.eye(v)[pred]
    return ns["_subset_metrics"](np.ones(2, bool), TRUE, pred, probs, ["a", "b"], ["a", "b"], v)


def test_token_metrics_ignore_pad(metrics_ns):
    pred = TRUE.copy()
    pred[:, 3] = 9
    assert _call_subset(metrics_ns, pred)["Token_MAE"] == 0.0


def test_metrics_early_eos_prediction(metrics_ns):
    pred = np.array([[2, 0, 0, 0], [5, 2, 0, 0]])
    m = _call_subset(metrics_ns, pred)
    for k in ("Token_R2", "Token_NSE", "Token_MAE", "Token_RMSE"):
        assert np.isfinite(m[k]) or np.isnan(m[k])


FROZEN_SPLIT_SHA256_LF = "34d84f1010c8e5a59df7159130ab8181c764c3e31a1efe5ab4cfdee2e1334c74"


def test_split_hash_normalized(metrics_ns, tmp_path):
    h = metrics_ns["split_sha256_normalized"]
    assert metrics_ns["FROZEN_SPLIT_SHA256_LF"] == FROZEN_SPLIT_SHA256_LF
    assert h(SPLIT_CSV) == FROZEN_SPLIT_SHA256_LF
    crlf = tmp_path / "crlf.csv"
    crlf.write_bytes(SPLIT_CSV.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert h(crlf) == FROZEN_SPLIT_SHA256_LF


def test_extract_keeps_committed_csv(metrics_ns, tmp_path):
    zp = tmp_path / "d.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("data_processed/split_grouped.csv", b"from-zip")
        zf.writestr("data_processed/crops/a.jpg", b"img")
    base = tmp_path / "base"
    (base / "data_processed").mkdir(parents=True)
    (base / "data_processed" / "split_grouped.csv").write_bytes(b"keep")
    root = metrics_ns["extract_dataset_zip"](zp, base)
    assert root == base / "data_processed"
    assert (root / "split_grouped.csv").read_bytes() == b"keep"
    assert (root / "crops" / "a.jpg").read_bytes() == b"img"


def test_local_setup_full_cell2(tmp_path, monkeypatch):
    assert not Path("/content").exists() and "google.colab" not in sys.modules
    dp = tmp_path / "data_processed"
    dp.mkdir()
    csv_bytes = SPLIT_CSV.read_bytes()
    (dp / "split_grouped.csv").write_bytes(csv_bytes)
    with zipfile.ZipFile(ZIP_PATH) as src, zipfile.ZipFile(dp / "vnlp_car_crops.zip", "w") as dst:
        crops = [n for n in src.namelist() if n.startswith("data_processed/crops/") and not n.endswith("/")][:10]
        for n in crops:
            dst.writestr(n, src.read(n))
        dst.writestr("data_processed/split_grouped.csv", src.read("data_processed/split_grouped.csv"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delitem(sys.modules, "gdown", raising=False)
    ns = {"__name__": "nb_cell2"}
    exec(compile(load_code_cells()[0], "<nb code cell 0>", "exec"), ns)
    assert ns["IN_COLAB"] is False
    assert ns["DATA_ROOT"] == tmp_path / "data_processed"
    assert (ns["DATA_ROOT"] / "crops").is_dir()
    assert (dp / "split_grouped.csv").read_bytes() == csv_bytes
    assert not (tmp_path / "Final Project").exists()
    assert "gdown" not in sys.modules


def test_colab_requires_drive(metrics_ns, tmp_path):
    missing = tmp_path / "drive" / "MyDrive"
    with pytest.raises(RuntimeError, match="Mount Google Drive") as exc:
        metrics_ns["resolve_persist_dir"](missing, "r1", False)
    assert "Colab: Mount Google Drive to Server..." in str(exc.value)
    assert 'drive.mount("/content/drive")' in str(exc.value)
    assert "ALLOW_EPHEMERAL_CHECKPOINTS = True" in str(exc.value)
    assert list(tmp_path.iterdir()) == []


def test_resolve_persist_dir_uses_personal_drive(metrics_ns, tmp_path):
    mydrive = tmp_path / "MyDrive"
    mydrive.mkdir()
    out = metrics_ns["resolve_persist_dir"](mydrive, "r1", False)
    assert out == mydrive / "DL_Task3_LPR" / "r1"
    assert not out.exists()


def test_resolve_persist_dir_ephemeral_warns(metrics_ns, tmp_path, capsys):
    out = metrics_ns["resolve_persist_dir"](tmp_path / "nope", "r1", True)
    assert out == Path("/content/task3_lpr_artifacts") / "r1"
    assert capsys.readouterr().out.startswith("WARNING")


def test_gdown_call_matches_installed_signature(metrics_ns, tmp_path, monkeypatch):
    import inspect

    import gdown

    real = inspect.signature(gdown.download_folder)

    def stub(*args, **kwargs):
        real.bind(*args, **kwargs)  # TypeError on kwargs the installed gdown does not know
        return []

    monkeypatch.setattr(gdown, "download_folder", stub)
    with pytest.raises(FileNotFoundError):
        metrics_ns["download_zip_from_shared_drive"]("http://x", "Task 3", "z.zip", tmp_path / "z.zip")


def test_resume_continues(subset_root, tmp_path):
    run_cells(subset_root, tmp_path, upto=5, config_overrides={"epochs": 1})
    run_cells(subset_root, tmp_path, upto=5, config_overrides={"epochs": 2})
    assert pd.read_csv(tmp_path / "outputs" / "train_history.csv")["epoch"].tolist() == [1, 2]


def test_resume_config_mismatch_raises(subset_root, tmp_path):
    run_cells(subset_root, tmp_path, upto=5, config_overrides={"epochs": 1})
    with pytest.raises(RuntimeError, match="lr") as exc:
        run_cells(subset_root, tmp_path, upto=5, config_overrides={"epochs": 1, "lr": 5e-4})
    assert "RUN_NAME" in str(exc.value)


def test_corrupt_checkpoint_raises(subset_root, tmp_path):
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "last_checkpoint.pt").write_bytes(b"garbage")
    with pytest.raises(RuntimeError, match="unreadable"):
        run_cells(subset_root, tmp_path, upto=5, config_overrides={"epochs": 1})


def test_no_tmp_left(subset_root, tmp_path):
    run_cells(subset_root, tmp_path, upto=5, config_overrides={"epochs": 1})
    assert list((tmp_path / "checkpoints").glob("*.tmp")) == []


def test_rerun_after_finish_skips_training(subset_root, tmp_path):
    run_cells(subset_root, tmp_path, upto=5, config_overrides={"epochs": 1})
    run_cells(subset_root, tmp_path, upto=6, config_overrides={"epochs": 1})
    assert len(pd.read_csv(tmp_path / "outputs" / "train_history.csv")) == 1


def _synthetic_arrays(ns, n_rows, n_groups, steps=10, seed=0):
    rng = np.random.default_rng(seed)
    v = ns["tokenizer"].vocab_size
    group_of_row = np.concatenate([np.arange(n_groups), rng.integers(0, n_groups, n_rows - n_groups)])
    plates = np.zeros((n_groups, steps), dtype=np.int64)
    for g in range(n_groups):
        k = rng.integers(6, 9)
        plates[g, :k] = rng.integers(3, v, k)
        plates[g, k] = 2  # <eos>
    true_ids = plates[group_of_row]
    pred_ids = true_ids.copy()
    flip = rng.random(true_ids.shape) < 0.15
    pred_ids[flip] = rng.integers(0, v, flip.sum())
    probs = rng.random((n_rows, steps, v)) * 0.2
    probs[np.arange(n_rows)[:, None], np.arange(steps)[None, :], pred_ids] += 1.0
    probs = (probs / probs.sum(-1, keepdims=True)).astype(np.float32)
    pred_ids, probs = ns["mask_after_eos"](pred_ids, probs)
    true_texts = np.array([f"p{g}" for g in group_of_row])
    pred_texts = true_texts.copy()
    pred_texts[rng.random(n_rows) < 0.3] = "x"
    arrays = dict(true_ids=true_ids, pred_ids=pred_ids, probs=probs,
                  true_texts=list(true_texts), pred_texts=list(pred_texts))
    return arrays, true_texts


def _point(ns, arrays):
    n = len(arrays["true_ids"])
    return ns["_subset_metrics"](np.ones(n, bool), arrays["true_ids"], arrays["pred_ids"], arrays["probs"],
                                 arrays["true_texts"], arrays["pred_texts"], ns["tokenizer"].vocab_size)


def test_ci_contains_point_and_matches_summary(metrics_ns):
    arrays, groups = _synthetic_arrays(metrics_ns, 40, 15)
    v = metrics_ns["tokenizer"].vocab_size
    ci = metrics_ns["cluster_bootstrap_ci"](arrays, groups, v, B=200, seed=42)
    assert list(ci.columns) == ["Metric", "Point", "CI_low", "CI_high", "B"]
    assert len(ci) == 10 and (ci["B"] == 200).all()
    point = _point(metrics_ns, arrays)
    for _, r in ci.iterrows():
        assert np.isclose(r["Point"], point[r["Metric"]], equal_nan=True), r["Metric"]
        if not np.isnan(r["Point"]):
            assert r["CI_low"] <= r["Point"] <= r["CI_high"], r["Metric"]


def test_ci_matches_naive_resampling(metrics_ns):
    arrays, groups = _synthetic_arrays(metrics_ns, 40, 15, seed=1)
    v, B = metrics_ns["tokenizer"].vocab_size, 30
    ci = metrics_ns["cluster_bootstrap_ci"](arrays, groups, v, B=B, seed=7).set_index("Metric")
    uniq, gid = np.unique(groups, return_inverse=True)
    draws = np.random.default_rng(7).integers(0, len(uniq), size=(B, len(uniq)))
    reps = []
    for d in draws:
        idx = np.concatenate([np.flatnonzero(gid == g) for g in d])
        sub = {k: ([a[i] for i in idx] if isinstance(a, list) else a[idx]) for k, a in arrays.items()}
        reps.append(_point(metrics_ns, sub))
    for metric in ci.index:
        vals = np.array([r[metric] for r in reps])
        assert np.isclose(ci.loc[metric, "CI_low"], np.nanpercentile(vals, 2.5), equal_nan=True), metric
        assert np.isclose(ci.loc[metric, "CI_high"], np.nanpercentile(vals, 97.5), equal_nan=True), metric


def test_bootstrap_runtime(metrics_ns):
    import time

    arrays, groups = _synthetic_arrays(metrics_ns, 4815, 2700)
    t0 = time.time()
    metrics_ns["cluster_bootstrap_ci"](arrays, groups, metrics_ns["tokenizer"].vocab_size, B=1000, seed=42)
    assert time.time() - t0 < 120


@pytest.fixture(scope="module")
def smoke_ns(subset_root, tmp_path_factory):
    return run_cells(subset_root, tmp_path_factory.mktemp("smoke"), upto=7,
                     config_overrides={"epochs": 1, "beam_size": 3})


def _grid_counts(ns, n_wrong, n_correct):
    df = ns["test_beam"]["pred_df"].copy()
    df["pred_text"] = df["true_text"]
    df["is_correct"] = True
    df.loc[df.index[:n_wrong], ["pred_text", "is_correct"]] = ["WRONG", False]
    df = pd.concat([df[~df["is_correct"]], df[df["is_correct"]].head(n_correct)], ignore_index=True)
    ns["test_beam"] = {**ns["test_beam"], "pred_df": df}
    (ns["OUTPUT_DIR"] / "sample_predictions.png").unlink(missing_ok=True)
    exec(compile(load_code_cells()[7], "<nb code cell 7>", "exec"), ns)
    assert (ns["OUTPUT_DIR"] / "sample_predictions.png").exists()
    return [sum(len(a.images) > 0 for a in row) for row in ns["axes"]]


def test_sample_figure_handles_few_errors(smoke_ns):
    original = smoke_ns["test_beam"]
    try:
        assert _grid_counts(smoke_ns, n_wrong=2, n_correct=10) == [6, 2]
        assert _grid_counts(smoke_ns, n_wrong=8, n_correct=2) == [2, 6]
    finally:
        smoke_ns["test_beam"] = original


def test_full_smoke_outputs(smoke_ns):
    out = smoke_ns["OUTPUT_DIR"]
    for name in ["train_history.csv", "training_curves.png", "test_metrics_summary.csv",
                 "test_metrics_per_step.csv", "test_predictions.csv", "test_predictions_greedy.csv",
                 "test_metrics_ci.csv", "sample_predictions.png"]:
        assert (out / name).exists(), name
    assert pd.read_csv(out / "test_metrics_per_step.csv")["Decoding"].nunique() == 2
    ci = pd.read_csv(out / "test_metrics_ci.csv")
    assert list(ci.columns) == ["Decoding", "Metric", "Point", "CI_low", "CI_high", "B"]
    assert ci["Decoding"].nunique() == 2 and (ci["B"] == 1000).all()
    if (out / "attention_visualization.png").exists():  # only when the barely trained model got a plate right
        assert smoke_ns["attn_axes"].shape[1] == 9


def test_gdown_remaining_ok_passed_when_supported(metrics_ns, tmp_path, monkeypatch):
    import gdown

    seen = {}

    def stub(url, output=None, quiet=False, skip_download=False, remaining_ok=False):
        seen["remaining_ok"] = remaining_ok
        return []

    monkeypatch.setattr(gdown, "download_folder", stub)
    with pytest.raises(FileNotFoundError):
        metrics_ns["download_zip_from_shared_drive"]("http://x", "Task 3", "z.zip", tmp_path / "z.zip")
    assert seen["remaining_ok"] is True


def test_missing_crop_fails_fast(subset_root, tmp_path):
    import shutil

    root = tmp_path / "subset"
    shutil.copytree(subset_root, root)
    victim = pd.read_csv(root / "split_grouped.csv")["rel_path"].iloc[0]
    (root / victim).unlink()
    with pytest.raises(AssertionError, match="missing"):
        run_cells(root, tmp_path / "work", upto=2)
