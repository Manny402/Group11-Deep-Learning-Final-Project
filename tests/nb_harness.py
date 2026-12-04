"""Run code cells of 02_train_val_test.ipynb on CPU against a tiny real-data subset."""
import hashlib
import io
import os
import zipfile
from pathlib import Path

import nbformat
import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")

REPO = Path(__file__).resolve().parents[1]
NB_PATH = REPO / "02_train_val_test.ipynb"
ZIP_PATH = REPO / "data_processed" / "vnlp_car_crops.zip"
SPLIT_CSV = REPO / "data_processed" / "split_grouped.csv"
SEED_LINE = 'seed_everything(CONFIG["seed"])'


def load_code_cells(nb_path: Path = NB_PATH) -> list[str]:
    nb = nbformat.read(nb_path, as_version=4)
    return [c.source for c in nb.cells if c.cell_type == "code"]


def build_subset(dst: Path, n_train=128, n_val=64, n_test=64, seed=0) -> Path:
    """Copy a split-sampled subset (one_row + two_rows mixed) straight from the zip."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        df = pd.read_csv(io.BytesIO(zf.read("data_processed/split_grouped.csv")))
        parts = [df[df["split"] == s].sample(n, random_state=seed)
                 for s, n in (("train", n_train), ("val", n_val), ("test", n_test))]
        sub = pd.concat(parts).reset_index(drop=True)
        for rel in sub["rel_path"]:
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(zf.read(f"data_processed/{rel}"))
    sub.to_csv(dst / "split_grouped.csv", index=False)
    return dst


def run_cells(data_root: Path, work: Path, upto: int, config_overrides: dict | None = None,
              ns: dict | None = None) -> dict:
    import torch

    cells = load_code_cells()
    ns = {"__name__": "nb_harness"} if ns is None else ns
    assert SEED_LINE in cells[0], "seed line missing from code cell 0; harness prefix split would run everything"
    exec(cells[0].split(SEED_LINE)[0], ns)  # imports, CONFIG, helpers only (no Drive/path logic)
    work = Path(work)
    raw = SPLIT_CSV.read_bytes().replace(b"\r\n", b"\n")
    ns.update(
        DEVICE=torch.device("cpu"),
        DATA_ROOT=Path(data_root),
        CHECKPOINT_DIR=work / "checkpoints",
        OUTPUT_DIR=work / "outputs",
        SPLIT_SHA256=hashlib.sha256(raw).hexdigest(),
        display=print,
    )
    ns["CHECKPOINT_DIR"].mkdir(parents=True, exist_ok=True)
    ns["OUTPUT_DIR"].mkdir(parents=True, exist_ok=True)
    ns["seed_everything"](42)
    ns["CONFIG"].update(config_overrides or {})
    for i in range(1, upto + 1):
        exec(compile(cells[i], f"<nb code cell {i}>", "exec"), ns)
    return ns
