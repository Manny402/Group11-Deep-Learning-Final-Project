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
