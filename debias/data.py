"""CONDA files, splits and batches.

Splits (all by conversation, i.e. by CONDA `matchid`, so no conversation is split across sets):

1. `prepare`: the 12,152 conversation ids, sorted, go through sklearn's `train_test_split`
   (test 20 %, seed 42, no stratification). `data/CONDA_test_20.csv` holds the rows of the
   test conversations (12,216 rows, 12,212 with text) and is never used in training; the rest
   is `data/CONDA_full_separated.csv`. Rows keep their file order.
2. `training_splits`, inside every training run, as in ToxBuster's trainer: the training file
   is split again 80/20 (seed 42) into a pool and an internal test set, and the pool 80/20
   (seed 93, the training seed) into train and validation: 32,395 / 8,023 / 9,838 lines.

Step 2 uses ToxBuster's own `SplitDataset`, given the conversation column by name: its default
is a one-element list of columns, which pandas >= 2 turns into tuple keys, and the split then
selects nothing. With the column name it gives the same sets as in the original runs (32,395 /
8,023 / 9,838 lines with the original class supports).
"""
from __future__ import annotations

import argparse
import warnings
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from debias import upstream

DATA_DIR = upstream.REPO_ROOT / "data"
FULL, TRAIN_FILE, TEST_FILE = "CONDA_full.csv", "CONDA_full_separated.csv", "CONDA_test_20.csv"
HELDOUT_SEED, POOL_SEED, VAL_SEED = 42, 42, 93
CLASS_NAMES = ["Hate & Harassment", "Flaming", "Non-toxic"]


# --------------------------------------------------------------------------- files
def prepare(toxbuster_dir: Path = upstream.TOXBUSTER_DIR, out_dir: Path = DATA_DIR) -> dict:
    """Write data/CONDA_full.csv, data/CONDA_full_separated.csv and data/CONDA_test_20.csv
    from ToxBuster's copy of CONDA (`data/CONDA.csv`, `;`-separated, one row per chat line)."""
    src = Path(toxbuster_dir) / "data" / "CONDA.csv"
    df = pd.read_csv(src, sep=";")
    ids = sorted(df["matchid"].unique().tolist())
    _, test_ids = train_test_split(ids, test_size=0.2, random_state=HELDOUT_SEED)
    in_test = df["matchid"].isin(set(test_ids)).to_numpy()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / FULL).write_bytes(src.read_bytes())
    # Written through pandas like the original files (so a chat line reading "nan" is stored
    # as an empty field; pandas reads both as missing).
    df[in_test].to_csv(out_dir / TEST_FILE, sep=";", index=False, lineterminator="\n")
    df[~in_test].to_csv(out_dir / TRAIN_FILE, sep=";", index=False, lineterminator="\n")
    return {"conversations": len(ids), "test_conversations": len(test_ids),
            "test_rows": int(in_test.sum()), "train_rows": int((~in_test).sum())}


def load_lines(csv_path: str | Path) -> pd.DataFrame:
    """One row per chat line (lines without text dropped), sorted by (matchid, line_index),
    with ToxBuster's columns: `full_text` (words), `context` (words of all earlier lines of
    the match), `label` (per-word labels) and `min_category_id` (the line's class)."""
    return upstream.data_pipeline(csv_path)().reset_index(drop=True)


# --------------------------------------------------------------------------- splits
def split_by_conversation(df: pd.DataFrame, seed: int, train_size: float = 0.8, test_size: float = 0.2,
                          tolerance: float = 0.05):
    """ToxBuster's `SplitDataset`: conversation-level split, stratified on each conversation's
    mean non-zero class id; if the line ratio or a class's line ratio is more than `tolerance`
    away from `train_size`, it retries with seed + 1. Returns (a, b)."""
    SplitDataset = upstream._import("src.Data_PipeLine.DataOutput").SplitDataset
    split = SplitDataset(train_percentage=train_size, test_percentage=test_size, random_state=seed,
                         shuffle=True, conversation_grouper="matchid", ratio_tolerance=tolerance)
    with warnings.catch_warnings():  # "mean of empty slice" for conversations without toxic lines
        warnings.simplefilter("ignore", RuntimeWarning)
        return split(df)


def training_splits(train_file_lines: pd.DataFrame, val_seed: int = VAL_SEED):
    """(train, val, internal_test) from the lines of CONDA_full_separated.csv."""
    pool, internal_test = split_by_conversation(train_file_lines, POOL_SEED)
    train, val = split_by_conversation(pool, val_seed)
    return train, val, internal_test


# --------------------------------------------------------------------------- batches
def line_label(word_labels) -> int:
    """ToxBuster's line label: the most frequent non-zero word label (smallest on ties), else 0.
    Every CONDA line has one span covering the whole line, so this is the line's class id."""
    counts = Counter(int(x) for x in word_labels if int(x) > 0)
    if not counts:
        return 0
    top = max(counts.values())
    return min(label for label, n in counts.items() if n == top)


class Collate:
    """ToxBuster's SentenceCollate plus the line label: input_ids, token_type_ids,
    attention_mask and (for labelled data) labels."""

    def __init__(self):
        self.encode = upstream.sentence_collate()

    def __call__(self, items) -> dict[str, torch.Tensor]:
        batch = self.encode(items)
        batch.pop("prediction_mask", None)
        batch.pop("labels", None)  # ToxBuster's placeholder (all 1) when built with train=False
        if items[0].label is not None:
            batch["labels"] = torch.tensor([line_label(it.label) for it in items], dtype=torch.long)
        return batch


def dataset(df: pd.DataFrame):
    return upstream.tox_dataset(df, with_labels=True)


def class_counts(df: pd.DataFrame) -> list[int]:
    c = df["min_category_id"].value_counts()
    return [int(c.get(i, 0)) for i in range(len(CLASS_NAMES))]


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="write the three CSVs into data/")
    p.add_argument("--toxbuster", type=Path, default=upstream.TOXBUSTER_DIR)
    p.add_argument("--out", type=Path, default=DATA_DIR)
    s = sub.add_parser("stats", help="print split sizes and class counts")
    s.add_argument("--data", type=Path, default=DATA_DIR)
    a = ap.parse_args()

    if a.cmd == "prepare":
        print(prepare(a.toxbuster, a.out))
    else:
        train, val, internal = training_splits(load_lines(a.data / TRAIN_FILE))
        test = load_lines(a.data / TEST_FILE)
        for name, d in [("train", train), ("val", val), ("internal_test", internal), ("held_out_test", test)]:
            print(f"{name:14s} lines {len(d):6d}  conversations {d.matchid.nunique():5d}  "
                  f"classes (H&H, Flaming, Non-toxic) {class_counts(d)}")


if __name__ == "__main__":
    main()
