"""The seven targeted words and how a training sample is flagged.

The words were picked from the top Hate & Harassment features of a SHAP audit of an early
baseline run (profanity, insults and identity terms on purpose). They are stored as `bert-base-uncased` token ids, exactly as the original training scripts matched them,
so this file holds no profanity; `words()` decodes them at runtime when the plain strings are
needed (per-word metrics).

A sample is flagged when any of these ids appears anywhere in its encoded input, i.e. in the
target line or in the chat history before it. Only whole-word tokens and word-initial pieces
match ("gays" -> gay ##s matches; "f*cking" is a separate vocabulary entry and does not).
About 21 % of the training samples are flagged, 3.7 % by their own line.
"""
from __future__ import annotations

import torch

# Report order. Display names are masked; the ids are what the code uses.
TRIGGERS: dict[str, int] = {
    "stupid": 5236,
    "russian": 2845,
    "sh*t": 4485,
    "gay": 5637,
    "trash": 11669,
    "dumb": 12873,
    "f*ck": 6616,
}
TRIGGER_IDS: list[int] = list(TRIGGERS.values())
DISPLAY: list[str] = list(TRIGGERS.keys())


_PLAIN: dict[int, str] = {}


def _plain() -> dict[int, str]:
    if not _PLAIN:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("bert-base-uncased")
        _PLAIN.update(zip(TRIGGER_IDS, tok.convert_ids_to_tokens(TRIGGER_IDS)))
    return _PLAIN


def words() -> list[str]:
    """The targeted words as plain lowercase strings, in report order."""
    plain = _plain()
    return [plain[i] for i in TRIGGER_IDS]


def display(word: str) -> str:
    """Masked display form of a plain targeted word (other words are returned unchanged)."""
    by_plain = {_plain()[tid]: name for name, tid in TRIGGERS.items()}
    return by_plain.get(word, word)


def flags(input_ids: torch.Tensor) -> torch.Tensor:
    """Bool [batch]: does the sample contain a targeted token id anywhere?"""
    return token_mask(input_ids).any(dim=1)


def token_mask(input_ids: torch.Tensor) -> torch.Tensor:
    """Bool [batch, seq]: positions holding a targeted token id."""
    ids = torch.tensor(TRIGGER_IDS, device=input_ids.device)
    return torch.isin(input_ids, ids)
