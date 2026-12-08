"""Fast checks of the three objectives on a tiny random BERT (no download, no ToxBuster, no data).

    python -m pytest tests

The checks against the original trainers, on the real checkpoints, are described in the README
("Reproducibility"); they need files that are not public.
"""
import torch
import torch.nn.functional as F
from torch import nn
from transformers import BertConfig, BertForSequenceClassification

from debias import adversarial, explanation_reg, token_penalty, triggers

T = triggers.TRIGGER_IDS


class Wrapper(nn.Module):
    """Same shape as ToxBuster's ToxicSentenceClassification: the HF model lives in `.lm`."""

    def __init__(self):
        super().__init__()
        cfg = BertConfig(vocab_size=16000, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=64, num_labels=3, attn_implementation="eager")
        self.lm = BertForSequenceClassification(cfg)

    def forward(self, **kw):
        return self.lm(**kw)


def batch():
    ids = torch.tensor([[101, 2023, 102, 5236, 102, 0],      # trigger in the line
                        [101, 6616, 102, 2003, 102, 0],      # trigger in the history only
                        [101, 2003, 2023, 102, 2003, 102],   # no trigger
                        [101, 5637, 5637, 102, 2845, 102]])  # three triggers
    return {"input_ids": ids, "token_type_ids": torch.zeros_like(ids), "attention_mask": (ids > 0).long(),
            "labels": torch.tensor([0, 1, 2, 2])}


def model():
    torch.manual_seed(0)
    return Wrapper().eval()


def test_trigger_detection():
    b = batch()
    assert triggers.flags(b["input_ids"]).tolist() == [True, True, False, True]
    assert triggers.token_mask(b["input_ids"]).sum().item() == 5
    assert len(set(T)) == 7


def test_token_penalty_is_weighted_ce():
    m, b = model(), batch()
    loss, _ = token_penalty.TokenPenalty()(m, b)
    logits = m(input_ids=b["input_ids"], token_type_ids=b["token_type_ids"], attention_mask=b["attention_mask"]).logits
    ce = [F.cross_entropy(logits[i:i + 1], b["labels"][i:i + 1]).item() for i in range(4)]
    expected = sum(c * (5.0 if f else 1.0) for c, f in zip(ce, [1, 1, 0, 1])) / 4
    assert abs(loss.item() - expected) < 1e-6


def test_explanation_reg_matches_a_per_token_loop():
    m, b = model(), batch()
    loss, _ = explanation_reg.ExplanationReg()(m, b)
    # reference: per-sample gradient of the Hate logit, summed |e * g| per token, squared, error-weighted
    emb = m.lm.get_input_embeddings()(b["input_ids"])
    logits = m.lm(inputs_embeds=emb, token_type_ids=b["token_type_ids"], attention_mask=b["attention_mask"]).logits
    total = 0.0
    for i in range(4):
        g = torch.autograd.grad(logits[i, 0], emb, retain_graph=True)[0][i]
        phi = (g * emb[i]).abs().sum(-1)
        err = 1 - logits[i].softmax(-1)[b["labels"][i]]
        pen = sum(err * phi[j] ** 2 for j in range(phi.numel()) if b["input_ids"][i, j].item() in T)
        total += F.cross_entropy(logits[i:i + 1], b["labels"][i:i + 1]) + 10.0 * pen
    assert abs(loss.item() - total.item() / 4) < 1e-5 * max(1.0, abs(total.item()))
    loss.backward()  # second-order backward runs
    assert m.lm.classifier.weight.grad is not None


def test_gradient_reversal():
    x = torch.randn(3, 4, requires_grad=True)
    y = adversarial.GradientReversal.apply(x, 0.5)
    assert torch.equal(y, x)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.5))


def test_adversarial_loss_and_reversed_gradient():
    m, b = model(), batch()
    torch.manual_seed(1)
    probe = adversarial.TriggerProbe(hidden=32)
    loss, parts = adversarial.Adversarial(probe)(m, b)
    assert abs(loss.item() - (parts["ce"] + parts["adv"]).item()) < 1e-6
    # the probe descends L_adv while BERT's [CLS] receives -dL_adv/dh
    out = m.lm(input_ids=b["input_ids"], token_type_ids=b["token_type_ids"], attention_mask=b["attention_mask"],
               output_hidden_states=True)
    h = out.hidden_states[-1][:, 0, :].detach().requires_grad_(True)
    adv = F.cross_entropy(probe(h), triggers.flags(b["input_ids"]).long())
    (g_rev,) = torch.autograd.grad(adv, h)
    adv_plain = F.cross_entropy(probe.linear(h), triggers.flags(b["input_ids"]).long())
    (g_plain,) = torch.autograd.grad(adv_plain, h)
    assert torch.allclose(g_rev, -g_plain)
