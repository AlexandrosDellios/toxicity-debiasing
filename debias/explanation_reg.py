"""Method 2, explanation regularisation: penalise the attribution the Hate logit puts on the
targeted words, more strongly when the model is wrong.

For sample i with input word embeddings e_i (one 768-d vector per token):

    phi_ij = sum_d | e_ijd * d z_i,Hate / d e_ijd |        Input x Gradient of the Hate logit,
                                                           summed over the 768 dimensions
    E_i    = 1 - p_i(y_i)                                  error: 0 when confidently right
    R_i    = E_i * sum_{j : token j is targeted} phi_ij^2
    loss   = mean_i( CE_i + lambda * R_i ),   lambda = 10

* The attribution is always that of the Hate & Harassment logit (class 0), whatever the gold
  class: the goal is that a targeted word alone should not push a line towards Hate.
* The error term scales the penalty, so it fires on samples the model gets (partly) wrong,
  whatever their class, and fades on confident correct ones. It is not detached: the model
  can also lower the penalty by becoming more confident in the right class.
* phi sums absolute values over the hidden dimensions before squaring (a squared L1 norm of
  the per-dimension contributions; the report calls it a squared L2 norm).
* The attribution gradient is kept in the graph (`create_graph=True`), so the update is a
  second-order (double) backward through BERT; use eager attention for this.
* Every occurrence counts, in the target line and in the chat history.

When the term fires it can be ~100x the cross-entropy; the clipping of the gradient norm to
1.0 then makes it dominate the direction of that update.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from debias import triggers

LAMBDA = 10.0
TARGET_CLASS = 0  # Hate & Harassment


def input_x_gradient(target_logit: torch.Tensor, embeds: torch.Tensor) -> torch.Tensor:
    """[batch, seq] attribution of `target_logit` ([batch]) to each input embedding.
    Samples are independent in the forward pass, so the gradient of the summed logit gives
    each sample's own gradient."""
    grad = torch.autograd.grad(target_logit.sum(), embeds, create_graph=True)[0]
    return (grad * embeds).abs().sum(dim=-1)


class ExplanationReg:
    name = "explanation_reg"

    def __init__(self, lam: float = LAMBDA, target_class: int = TARGET_CLASS):
        self.lam = lam
        self.target_class = target_class

    def __call__(self, model, batch):
        bert = model.lm  # the Hugging Face model inside ToxBuster's wrapper
        input_ids, labels = batch["input_ids"], batch["labels"]
        embeds = bert.get_input_embeddings()(input_ids)
        logits = bert(inputs_embeds=embeds, token_type_ids=batch["token_type_ids"],
                      attention_mask=batch["attention_mask"]).logits
        ce = F.cross_entropy(logits, labels, reduction="none")

        targeted = triggers.token_mask(input_ids)
        if not bool(targeted.any()):  # nothing to penalise: the term is exactly zero
            return ce.mean(), {"penalty": torch.zeros((), device=ce.device)}

        phi = input_x_gradient(logits[:, self.target_class], embeds)
        error = 1.0 - logits.softmax(dim=-1).gather(1, labels[:, None]).squeeze(1)
        penalty = error * (phi.pow(2) * targeted).sum(dim=1)
        loss = (ce + self.lam * penalty).mean()
        return loss, {"penalty": penalty.mean()}
