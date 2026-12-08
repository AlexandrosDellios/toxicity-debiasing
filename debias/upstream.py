"""Access to ToxBuster (Ubisoft La Forge), imported unmodified at runtime.

ToxBuster is licensed CC BY-NC-ND 4.0, so none of its code is copied into this repository.
`scripts/setup_toxbuster.sh` clones it, at a pinned commit, into `third_party/toxbuster`
(gitignored). This module puts that folder on `sys.path` and imports from it the pieces this
project builds on:

* the data pipeline (`DataPipeline` with `MergeLinesWithMultipleToxicSpans`,
  `ConvertFullTextToWordToken`, `BuildContext`): one row per chat line, with the words of the
  line and the words of every earlier line of the same match as context;
* `ToxDataset` and `SentenceCollate`: `[CLS] context [SEP] line [SEP]`, left-truncated at 512
  tokens;
* `ToxicSentenceClassification`: the 3-class BERT line classifier (`bert-base-uncased`).

Everything around them (data split, losses, training loop, evaluation, SHAP audit) is this
repository's own code.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
TOXBUSTER_DIR = Path(os.environ.get("TOXBUSTER_DIR", REPO_ROOT / "third_party" / "toxbuster"))
TOXBUSTER_URL = "https://github.com/ubisoft/ubisoft-laforge-toxbuster.git"
TOXBUSTER_COMMIT = "cf9857ef1a831a493071bfb60ec8035359411ec0"

MODEL_NAME = "bert-base-uncased"
NUM_CLASSES = 3
MAX_TOKENS = 512


def _import(module: str):
    """Import a ToxBuster module (its top-level package is called `src`)."""
    if not (TOXBUSTER_DIR / "src" / "Models").is_dir():
        raise RuntimeError(
            f"ToxBuster not found in {TOXBUSTER_DIR}. Run scripts/setup_toxbuster.sh first "
            "(or set TOXBUSTER_DIR to an unmodified clone)."
        )
    if str(TOXBUSTER_DIR) not in sys.path:
        sys.path.insert(0, str(TOXBUSTER_DIR))
        try:  # ToxBuster logs every step through loguru; keep warnings and errors only.
            from loguru import logger

            logger.remove()
            logger.add(sys.stderr, level=os.environ.get("TOXBUSTER_LOG_LEVEL", "WARNING"))
        except ImportError:  # pragma: no cover - loguru is a ToxBuster requirement
            pass
    return importlib.import_module(module)


def data_pipeline(csv_path: str | Path):
    """ToxBuster's pipeline as configured in its CONDA configs, without its train/test split
    (that split is re-done in `debias.data`, see the note there)."""
    DataPipeline = _import("src.Data_PipeLine.DataPipeline").DataPipeline
    return DataPipeline(
        data_retrieval_method="RetrieveFromCSV",
        data_retrieval_init_args={"file_name": str(csv_path)},
        data_transformations=[
            ("MergeLinesWithMultipleToxicSpans", {}),
            ("ConvertFullTextToWordToken", {}),
            ("BuildContext", {}),
        ],
        data_output_method="",
    )


def tox_dataset(df, with_labels: bool = True):
    """ToxBuster's Dataset: each item carries the context words, the line words and (if
    `with_labels`) the per-word labels of the line."""
    return _import("src.Data.Dataset").ToxDataset(df, train=with_labels)


def sentence_collate():
    """ToxBuster's SentenceCollate with the settings of its CONDA configs.

    It is built with `train=False`, so it only tokenises; the line label is attached by
    `debias.data.Collate` (ToxBuster's own label helper calls a SciPy API that changed in
    SciPy 1.11)."""
    SentenceCollate = _import("src.Data.Collate").SentenceCollate
    return SentenceCollate(
        tokenizer=MODEL_NAME,
        max_token_length=MAX_TOKENS,
        train=False,
        truncation_strategy="only_first",
        truncation_side="left",
    )


def build_model(attn_implementation: str = "eager") -> torch.nn.Module:
    """ToxBuster's `ToxicSentenceClassification` (BERT + linear head over the pooled [CLS],
    3 classes); parameters are named `lm.*`.

    `attn_implementation="eager"` gives the attention code the original runs used (older
    transformers had no SDPA for BERT). It is also required by the explanation regulariser,
    whose double backward is not implemented for every SDPA kernel. ToxBuster's wrapper does
    not expose this option, so it is passed to `from_pretrained` for the duration of the call.
    """
    module = _import("src.Models.ToxicSentenceClassification")
    auto_cls = module.AutoModelForSequenceClassification

    class _WithAttention:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            kwargs.setdefault("attn_implementation", attn_implementation)
            return auto_cls.from_pretrained(*args, **kwargs)

    module.AutoModelForSequenceClassification = _WithAttention
    try:
        return module.ToxicSentenceClassification(model_name=MODEL_NAME, num_labels=NUM_CLASSES)
    finally:
        module.AutoModelForSequenceClassification = auto_cls


def load_weights(model: torch.nn.Module, checkpoint_path: str | Path) -> dict:
    """Load a checkpoint written by ToxBuster's trainer or by `debias.train`.

    Checkpoints made with transformers < 4.31 store `bert.embeddings.position_ids` as a
    buffer; newer versions no longer have it, so it is dropped before a strict load.
    Returns the checkpoint's other entries (epoch, metric, ...) without the tensors."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=True)
    state = {k: v for k, v in ckpt["model_state_dict"].items() if not k.endswith("position_ids")}
    model.load_state_dict(state, strict=True)
    return {k: v for k, v in ckpt.items() if not k.endswith("state_dict")}


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
