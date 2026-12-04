import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from nb_harness import build_subset, run_cells  # noqa: E402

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
