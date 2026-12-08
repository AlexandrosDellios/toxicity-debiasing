"""Global SHAP audit: which words push a model towards Hate & Harassment?

    python -m debias.shap_audit --checkpoint checkpoints/adversarial/best.pt \
        --out outputs/adversarial/shap_report.csv

For every line of the held-out file (raw text, read on its own without chat history, as one
`[CLS] line [SEP]` segment), SHAP's Partition explainer with a text masker splits the
probability of class 0 (Hate & Harassment) among the line's WordPiece tokens (masked tokens
become [MASK]; at most 500 model evaluations per line, about 20 for a 3-token line). Per
token (lower-cased, "##" removed), only positive contributions are kept, and the report lists, for tokens with at least 5 of them:

    Mean Impact  = mean of the positive SHAP values   (how hard the token pushes, when it does)
    Peak Impact  = largest positive SHAP value
    Occurrences  = number of positive contributions

sorted by Peak Impact. The comparison between models uses Mean Impact. Lines are explained
independently, so a token's row only depends on the lines that contain it: `--containing`
restricts the audit to those lines and gives the same rows for those tokens, much faster.
The full audit (12,212 lines) takes about 40 minutes on an Apple laptop GPU.

The output contains raw tokens, profanity included: keep it local (outputs/ is gitignored).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from debias import data, triggers, upstream

TARGET_CLASS = 0
MIN_OCCURRENCES = 5
SKIP = {"", "[cls]", "[sep]", "[pad]"}


def clean(token) -> str:
    return str(token).replace("#", "").strip().lower()


def audit(model, texts: list[str], device, batch_size: int = 100, progress: bool = True) -> pd.DataFrame:
    import shap
    from tqdm.auto import tqdm
    from transformers import BertTokenizer

    tokenizer = BertTokenizer.from_pretrained(upstream.MODEL_NAME)  # slow tokenizer, as in the original audit
    model.eval().to(device)

    def class_probs(batch_texts):
        enc = tokenizer(list(batch_texts), padding=True, truncation=True, max_length=upstream.MAX_TOKENS,
                        return_tensors="pt")
        with torch.no_grad():
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
        return logits.softmax(dim=-1).float().cpu().numpy()

    explainer = shap.Explainer(class_probs, tokenizer)
    stats: dict[str, list[float]] = {}  # token -> [sum, count, max]
    for i in tqdm(range(0, len(texts), batch_size), disable=not progress, desc="SHAP"):
        explanation = explainer(texts[i: i + batch_size])
        for tokens, values in zip(explanation.data, explanation.values):
            for token, value in zip(tokens, values):
                word = clean(token)
                score = value[TARGET_CLASS]
                if word in SKIP or not score > 0:
                    continue
                s = stats.setdefault(word, [0.0, 0, 0.0])
                s[0] += score
                s[1] += 1
                s[2] = max(s[2], score)

    rows = [{"Word": w, "Mean Impact": s / n, "Peak Impact": peak, "Occurrences": n}
            for w, (s, n, peak) in stats.items() if n >= MIN_OCCURRENCES]
    report = pd.DataFrame(rows, columns=["Word", "Mean Impact", "Peak Impact", "Occurrences"])
    return report.sort_values("Peak Impact", ascending=False)


def heldout_texts(csv_path: Path) -> list[str]:
    """Raw text of every non-empty line, in file order."""
    return pd.read_csv(csv_path, sep=";")["full_text"].dropna().astype(str).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=data.DATA_DIR / data.TEST_FILE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None, help="only the first N lines")
    ap.add_argument("--containing", default=None,
                    help="comma-separated tokens, or 'targeted' for the seven targeted words: only audit "
                         "lines that contain one of them (their rows come out the same as in a full audit)")
    a = ap.parse_args()

    texts = heldout_texts(a.data)
    if a.containing:
        from transformers import BertTokenizer

        wanted = set(triggers.words() if a.containing == "targeted" else a.containing.split(","))
        tok = BertTokenizer.from_pretrained(upstream.MODEL_NAME)
        texts = [t for t in texts if wanted & {clean(x) for x in tok.tokenize(t)}]
    if a.limit:
        texts = texts[: a.limit]

    model = upstream.build_model()
    upstream.load_weights(model, a.checkpoint)
    report = audit(model, texts, upstream.pick_device(a.device))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(a.out, index=False)
    print(f"{len(texts)} lines audited, {len(report)} tokens with >= {MIN_OCCURRENCES} positive values -> {a.out}")


if __name__ == "__main__":
    main()
