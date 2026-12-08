"""Predict the class of every line of a CONDA file with a trained checkpoint.

    python -m debias.predict --checkpoint checkpoints/adversarial/best.pt \
        --data data/CONDA_test_20.csv --out outputs/adversarial/predictions.csv

The output holds numbers only (no chat text): matchid, line_index, gold, pred and the three
class probabilities. Each line is read with its whole chat history before it, as in training
(`[CLS] history [SEP] line [SEP]`, history cut from the left at 512 tokens).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from debias import data, upstream

PROB_COLUMNS = ["p_hate", "p_flaming", "p_ok"]


@torch.inference_mode()
def predict_lines(model, df: pd.DataFrame, device, batch_size: int = 32) -> tuple[pd.DataFrame, float]:
    """Run `model` on the lines of `df` (from `data.load_lines`). Returns one row per line
    and the mean cross-entropy over batches."""
    model.eval()
    loader = DataLoader(data.dataset(df), batch_size=batch_size, shuffle=False, collate_fn=data.Collate())
    probs, losses = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")
        logits = model(**batch).logits.float()
        losses.append(F.cross_entropy(logits, labels).item())
        probs.append(logits.softmax(dim=-1).cpu().numpy())
    p = np.concatenate(probs)
    out = pd.DataFrame({"matchid": df["matchid"].to_numpy(), "line_index": df["line_index"].to_numpy(),
                        "gold": df["min_category_id"].to_numpy(), "pred": p.argmax(1)})
    for i, col in enumerate(PROB_COLUMNS):
        out[col] = p[:, i]
    return out, float(np.mean(losses))


def scores(gold, pred) -> dict:
    """Per-class precision / recall / F1 and the weighted F1 (ToxBuster's model-selection metric)."""
    rep = classification_report(gold, pred, labels=[0, 1, 2], target_names=data.CLASS_NAMES,
                                output_dict=True, zero_division=0)
    return {"weighted_f1": rep["weighted avg"]["f1-score"], "macro_f1": rep["macro avg"]["f1-score"],
            "accuracy": float(np.mean(np.asarray(gold) == np.asarray(pred))),
            "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")}
                          for c in data.CLASS_NAMES}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=data.DATA_DIR / data.TEST_FILE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="only the first N lines (smoke test)")
    a = ap.parse_args()

    device = upstream.pick_device(a.device)
    model = upstream.build_model()
    info = upstream.load_weights(model, a.checkpoint)
    model.to(device)
    df = data.load_lines(a.data)
    if a.limit:
        df = df.iloc[: a.limit]
    out, _ = predict_lines(model, df, device, a.batch_size)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    s = scores(out.gold, out.pred)
    print(f"{len(out)} lines -> {a.out}  (checkpoint {info})")
    print("F1 per class:", {c: round(v["f1-score"], 4) for c, v in s["per_class"].items()},
          "macro", round(s["macro_f1"], 4))


if __name__ == "__main__":
    main()
