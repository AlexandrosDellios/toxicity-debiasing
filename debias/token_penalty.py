"""Method 1, token penalty: up-weight the loss of samples that contain a targeted word.

    loss = mean_i( w_i * CE_i ),   w_i = 5 if sample i contains a targeted token, else 1

Every flagged sample is up-weighted, right or wrong; since a confident correct prediction has a
small loss, the extra weight mostly lands on mistakes on trigger-word samples, so the model
cannot get away with "trigger word => Hate". It looks only at token ids, not at how the model
uses them, which makes it the simplest control for the two other methods. The mean is over
the batch (not a weighted mean), and gradient clipping at norm 1 applies afterwards, as in
every run.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from debias import triggers

FACTOR = 5.0


def token_penalty_loss(logits: torch.Tensor, labels: torch.Tensor, flagged: torch.Tensor,
                       factor: float = FACTOR) -> torch.Tensor:
    ce = F.cross_entropy(logits, labels, reduction="none")
    weights = torch.where(flagged, torch.full_like(ce, factor), torch.ones_like(ce))
    return (weights * ce).mean()


class TokenPenalty:
    name = "token_penalty"

    def __init__(self, factor: float = FACTOR):
        self.factor = factor

    def __call__(self, model, batch):
        logits = model(input_ids=batch["input_ids"], token_type_ids=batch["token_type_ids"],
                       attention_mask=batch["attention_mask"]).logits
        flagged = triggers.flags(batch["input_ids"])
        loss = token_penalty_loss(logits, batch["labels"], flagged, self.factor)
        return loss, {"flagged": flagged.sum()}
