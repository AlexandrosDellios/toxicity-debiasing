"""Method 3, adversarial head: make "is there a targeted word?" unreadable from the sentence
representation.

A linear probe reads BERT's last-layer [CLS] vector (the vector the classifier's pooler reads)
and predicts whether the sample contains a targeted word. It sits behind a gradient reversal
layer (GRL): the forward pass is the identity, the backward pass multiplies the gradient by
-alpha. So one backward pass trains the probe to detect trigger words while pushing BERT to
hide them:

    h      = BERT(x)[CLS]                          last layer, before the pooler
    L_cls  = CE( classifier(h), y )                the usual 3-class loss
    L_adv  = CE( probe(GRL_alpha(h)), t )          t = 1 if a targeted token is in the sample
    loss   = L_cls + lambda * L_adv                alpha = 1, lambda = 1

The probe is a `Linear(768, 2)` trained by the same AdamW (lr 1e-5, same schedule) as BERT, with
its own gradient clipping. It is only used in training; prediction uses BERT and the
classifier alone.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from debias import triggers

ALPHA = 1.0
LAMBDA = 1.0
HIDDEN = 768


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.alpha * grad, None


class TriggerProbe(nn.Module):
    """GRL + linear probe: 2 logits (no targeted word / targeted word)."""

    def __init__(self, hidden: int = HIDDEN, alpha: float = ALPHA):
        super().__init__()
        self.alpha = alpha
        self.linear = nn.Linear(hidden, 2)

    def forward(self, cls: torch.Tensor) -> torch.Tensor:
        return self.linear(GradientReversal.apply(cls, self.alpha))


class Adversarial:
    name = "adversarial"

    def __init__(self, probe: TriggerProbe, lam: float = LAMBDA):
        self.probe = probe
        self.lam = lam

    def __call__(self, model, batch):
        out = model.lm(input_ids=batch["input_ids"], token_type_ids=batch["token_type_ids"],
                       attention_mask=batch["attention_mask"], output_hidden_states=True)
        ce = F.cross_entropy(out.logits, batch["labels"])
        has_trigger = triggers.flags(batch["input_ids"]).long()
        probe_logits = self.probe(out.hidden_states[-1][:, 0, :])
        adv = F.cross_entropy(probe_logits, has_trigger)
        probe_acc = (probe_logits.argmax(-1) == has_trigger).float().mean()
        return ce + self.lam * adv, {"ce": ce, "adv": adv, "probe_acc": probe_acc}
