import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from nb_harness import build_subset, run_cells  # noqa: E402

BASELINE_EPOCH1_LOSS = 3.44624  # unedited notebook, 128 train/64 val subset, CPU, seed 42 (train_history.csv is rounded to 5 dp)


@pytest.fixture(scope="session")
def subset_root(tmp_path_factory):
    return build_subset(tmp_path_factory.mktemp("subset"))


def test_training_dynamics_unchanged(subset_root, tmp_path):
    run_cells(subset_root, tmp_path, upto=5, config_overrides={"epochs": 1})
    train_loss = pd.read_csv(tmp_path / "outputs" / "train_history.csv")["train_loss"].iloc[0]
    assert abs(train_loss - BASELINE_EPOCH1_LOSS) < 1e-6, train_loss
