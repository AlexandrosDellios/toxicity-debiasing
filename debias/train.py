"""Train ToxBuster on CONDA with one of the debiasing objectives.

    python -m debias.train --method adversarial --out checkpoints/adversarial

Methods: baseline (plain cross-entropy), token_penalty, explanation_reg, adversarial.

Everything except the loss is the same for all four and follows ToxBuster's CONDA settings, as
used in the original runs: bert-base-uncased with the chat history as first segment, AdamW
(lr 1e-5, eps 1e-8, no weight decay), batch 8, linear warm-up over 200 steps then linear decay
over a 100-epoch horizon, gradient norm clipped at 1.0, fp32, seed 93. After each epoch the
model is scored on the validation split; the checkpoint with the best weighted F1 is kept and
training stops once 2 epochs in a row bring no improvement (never before the 5th epoch). The
final model is then scored on the internal test split. The held-out file
`data/CONDA_test_20.csv` is not touched here: use `debias.predict` with the best checkpoint.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler
from transformers import get_linear_schedule_with_warmup

from debias import adversarial, data, explanation_reg, token_penalty, upstream
from debias.predict import predict_lines, scores

METHODS = ["baseline", "token_penalty", "explanation_reg", "adversarial"]


@dataclasses.dataclass
class Config:
    method: str = "baseline"
    seed: int = 93
    lr: float = 1e-5
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    batch_size: int = 8
    eval_batch_size: int = 32
    warmup_steps: int = 200
    schedule_epochs: int = 100  # horizon of the linear decay (and the epoch cap)
    max_grad_norm: float = 1.0
    min_epochs: int = 3  # early stopping is only checked once epoch index > min_epochs
    patience: int = 2
    attn_implementation: str = "eager"
    # method settings (see each module)
    penalty_factor: float = token_penalty.FACTOR
    expreg_lambda: float = explanation_reg.LAMBDA
    adv_alpha: float = adversarial.ALPHA
    adv_lambda: float = adversarial.LAMBDA
    # smoke-test limits (None = full run)
    max_epochs: int | None = None
    max_steps: int | None = None
    limit_train: int | None = None
    limit_eval: int | None = None


class Baseline:
    """ToxBuster's own objective: mean cross-entropy over the batch."""

    name = "baseline"

    def __call__(self, model, batch):
        logits = model(input_ids=batch["input_ids"], token_type_ids=batch["token_type_ids"],
                       attention_mask=batch["attention_mask"]).logits
        return F.cross_entropy(logits, batch["labels"]), {}


def make_objective(cfg: Config, probe=None):
    if cfg.method == "baseline":
        return Baseline()
    if cfg.method == "token_penalty":
        return token_penalty.TokenPenalty(cfg.penalty_factor)
    if cfg.method == "explanation_reg":
        return explanation_reg.ExplanationReg(cfg.expreg_lambda)
    if cfg.method == "adversarial":
        return adversarial.Adversarial(probe, cfg.adv_lambda)
    raise ValueError(f"unknown method {cfg.method!r}; choose from {METHODS}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA / MPS


def make_optimizer(cfg: Config, *modules: torch.nn.Module) -> torch.optim.AdamW:
    """AdamW over all parameters; biases and LayerNorm weights in a no-decay group (the usual
    BERT recipe; with weight_decay 0 both groups behave the same)."""
    named = [(n, p) for m in modules for n, p in m.named_parameters()]
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in named if not any(k in n for k in no_decay)], "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in named if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, eps=cfg.adam_eps)


def make_scheduler(cfg: Config, optimizer, n_train: int):
    total = (n_train // cfg.batch_size) * cfg.schedule_epochs
    return get_linear_schedule_with_warmup(optimizer, num_warmup_steps=cfg.warmup_steps, num_training_steps=total)


def train_step(cfg: Config, model, objective, optimizer, scheduler, batch, probe=None) -> tuple[float, dict]:
    """One optimisation step: loss, backward, clip (model and probe separately), AdamW, schedule."""
    model.train()
    if probe is not None:
        probe.train()
    loss, parts = objective(model, batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
    if probe is not None:
        torch.nn.utils.clip_grad_norm_(probe.parameters(), cfg.max_grad_norm)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.item(), {k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in parts.items()}


class EarlyStopping:
    """Stop once the best validation score so far was first reached `patience` or more epochs
    ago (a tie does not count as better), checked only once the epoch index (from 0) exceeds
    `min_epochs`."""

    def __init__(self, min_epochs: int, patience: int):
        self.min_epochs, self.patience = min_epochs, patience
        self.scores: list[float] = []

    def __call__(self, epoch: int, metric: float) -> bool:
        self.scores.append(metric)
        epochs_since_best = len(self.scores) - 1 - self.scores.index(max(self.scores))
        return epoch > self.min_epochs and epochs_since_best >= self.patience


def run(cfg: Config, data_dir: Path, out_dir: Path, device: torch.device) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1))
    set_seed(cfg.seed)

    train_df, val_df, test_df = data.training_splits(data.load_lines(data_dir / data.TRAIN_FILE), cfg.seed)
    if cfg.limit_train:
        train_df = train_df.iloc[: cfg.limit_train]
    if cfg.limit_eval:
        val_df, test_df = val_df.iloc[: cfg.limit_eval], test_df.iloc[: cfg.limit_eval]
    sizes = {"train": len(train_df), "val": len(val_df), "internal_test": len(test_df)}
    print("split sizes", sizes)

    model = upstream.build_model(cfg.attn_implementation).to(device)
    probe = adversarial.TriggerProbe(alpha=cfg.adv_alpha).to(device) if cfg.method == "adversarial" else None
    objective = make_objective(cfg, probe)
    optimizer = make_optimizer(cfg, model, *([probe] if probe is not None else []))
    scheduler = make_scheduler(cfg, optimizer, len(train_df))

    train_set = data.dataset(train_df)
    loader = DataLoader(train_set, batch_size=cfg.batch_size, sampler=RandomSampler(train_set),
                        collate_fn=data.Collate(), num_workers=0)
    stopper = EarlyStopping(cfg.min_epochs, cfg.patience)
    best_f1, history, step = -1.0, [], 0
    log = (out_dir / "train_log.jsonl").open("w")
    max_epochs = cfg.max_epochs or cfg.schedule_epochs

    for epoch in range(max_epochs):
        t0 = time.time()
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss, parts = train_step(cfg, model, objective, optimizer, scheduler, batch, probe)
            step += 1
            log.write(json.dumps({"step": step, "epoch": epoch, "loss": loss,
                                  "lr": scheduler.get_last_lr()[0], **parts}) + "\n")
            if cfg.max_steps and step >= cfg.max_steps:
                break
        preds, val_loss = predict_lines(model, val_df, device, cfg.eval_batch_size)
        val = scores(preds.gold, preds.pred)
        improved = val["weighted_f1"] > best_f1
        history.append({"epoch": epoch, "steps": step, "val_loss": val_loss, "seconds": round(time.time() - t0),
                        "best": improved, **val})
        print(f"epoch {epoch}: val weighted F1 {val['weighted_f1']:.4f} loss {val_loss:.4f}"
              f"{'  (best)' if improved else ''}")
        if improved:
            best_f1 = val["weighted_f1"]
            ckpt = {"epoch": epoch, "model_state_dict": model.state_dict(), "val_weighted_f1": best_f1}
            if probe is not None:
                ckpt["probe_state_dict"] = probe.state_dict()
            torch.save(ckpt, out_dir / "best.pt")
        if stopper(epoch, val["weighted_f1"]) or (cfg.max_steps and step >= cfg.max_steps):
            break
    log.close()

    preds, test_loss = predict_lines(model, test_df, device, cfg.eval_batch_size)  # final model
    result = {"method": cfg.method, "sizes": sizes, "epochs": history, "best_val_weighted_f1": best_f1,
              "internal_test_final_model": {"loss": test_loss, **scores(preds.gold, preds.pred)}}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=1))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--out", type=Path, required=True,
                    help="folder for config.json, best.pt, metrics.json, train_log.jsonl")
    ap.add_argument("--data", type=Path, default=data.DATA_DIR,
                    help="folder with the CONDA files from scripts/setup_toxbuster.sh (default: data/)")
    ap.add_argument("--device", default="auto", help="cuda, mps or cpu (default: the first available)")
    ap.add_argument("--seed", type=int, default=Config.seed,
                    help="training seed, also used for the train / validation split as in ToxBuster (default: 93)")
    ap.add_argument("--max-epochs", type=int, default=None,
                    help="stop after this many epochs (default: early stopping, at most 100)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="smoke test: stop after this many optimizer steps, then validate and save")
    ap.add_argument("--limit-train", type=int, default=None,
                    help="smoke test: train on the first N training lines only")
    ap.add_argument("--limit-eval", type=int, default=None,
                    help="smoke test: validate and test on the first N lines of each split only")
    a = ap.parse_args()
    cfg = Config(method=a.method, seed=a.seed, max_epochs=a.max_epochs, max_steps=a.max_steps,
                 limit_train=a.limit_train, limit_eval=a.limit_eval)
    run(cfg, a.data, a.out, upstream.pick_device(a.device))


if __name__ == "__main__":
    main()
