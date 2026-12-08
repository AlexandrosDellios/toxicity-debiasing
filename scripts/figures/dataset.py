"""CONDA at a glance, and what one model input looks like.

Left: the dataset (summary.json -> dataset): lines and conversations, the class balance,
and how the lines were split by conversation (held-out test file, then the trainer's own
train / validation / internal-test split). Right: one real held-out line from examples.json
("stop trash talking", gold Non-toxic) with the chat lines before it, turned into the
model's input: [CLS] history [SEP] line [SEP], history as segment A and the line as
segment B, no speaker ids. The tokens come from the bert-base-uncased tokenizer when the
transformers package and the tokenizer files are available (offline); otherwise the figure
falls back to whole words and says so.

    python scripts/figures/dataset.py --summary results/summary.json --examples results/examples.json \
        --font-dir path/to/fonts --site-dir site/media

Writes docs/figures/dataset.png (1800 px wide) and, with --site-dir, the same file there.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import style
from style import ACCENT, ACCENT_INK, FAINT, HATE, HATE_INK, INK, INK_2, PAPER, PAPER_2

W, H = 1800, 860
EXAMPLE = "stop trash talking"
TRIGGERS = ("russian", "gay", "trash", "stupid", "dumb")   # unmasked triggers that can be shown as tokens


def tokens(history: List[str], line: str) -> Tuple[List[Tuple[str, int]], bool]:
    """[(token, segment)] for [CLS] history [SEP] line [SEP]; second value: real WordPiece tokens?"""
    hist_words = " ".join(history).split()
    try:
        import os
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("bert-base-uncased")
        enc = tok(hist_words or [""], line.split(), is_split_into_words=True)
        out = list(zip(tok.convert_ids_to_tokens(enc["input_ids"]), enc["token_type_ids"]))
        return out, True
    except Exception:
        print("warning: the bert-base-uncased tokenizer is not in the local Hugging Face cache; drawing "
              "whole words instead of WordPiece tokens (docs/figures/dataset.png uses the tokens)",
              file=sys.stderr)
        out = [("[CLS]", 0)] + [(w.lower(), 0) for w in hist_words] + [("[SEP]", 0)]
        out += [(w.lower(), 1) for w in line.split()] + [("[SEP]", 1)]
        return out, False


def stacked_bar(cv: style.Canvas, x: float, y: float, width: float, h: float, parts, total: int):
    """parts: [(label, count, fill, text_fill)]; returns the segment spans."""
    spans = []
    pos = x
    for i, (lbl, n, fill, _) in enumerate(parts):
        w = width * n / total
        cv.rect((pos, y, pos + w - (2 if i < len(parts) - 1 else 0), y + h), fill=fill)
        spans.append((pos, pos + w))
        pos += w
    cv.rect((x, y, x + width, y + h), outline=INK, width=1.5)
    return spans


def left_panel(cv: style.Canvas, s: dict) -> None:
    d = s["dataset"]
    x0, x1 = 60, 840
    cv.label((x0, 178), "CONDA at a glance", size=14, weight=600)
    # headline numbers
    stats = [(style.thousands(d["total_lines"]), "chat lines"), (style.thousands(d["conversations"]), "conversations"),
             (f"{d['lines_per_conversation']['median']}", "lines per conversation (median)"),
             (f"{d['words_per_line_mean']:.1f}", "words per line (mean)")]
    xs = [x0, x0 + 210, x0 + 430, x0 + 610]
    for (big, small), x in zip(stats, xs):
        cv.text((x, 238), big, "sans", 600, 40, INK)
        for i, line in enumerate(cv.wrap(small, 160 if x < xs[-1] else 170, "sans", 400, 15)):
            cv.text((x, 264 + i * 19), line, "sans", 400, 15, INK_2)

    # class balance
    c = d["class_counts_all"]
    total = sum(c.values())
    names = {cl["key"]: cl["name"] for cl in s["classes"]}
    cv.label((x0, 348), "Label of each line", size=13, fill=INK)
    parts = [(names["hate"], c["hate"], HATE, PAPER), (names["flaming"], c["flaming"], INK_2, PAPER),
             (names["ok"], c["ok"], PAPER_2, INK)]
    spans = stacked_bar(cv, x0, 362, x1 - x0, 40, parts, total)
    # labels under the bar; Flaming is narrow, so its label sits right of Hate's with a leader
    for i, ((lbl, n, fill, _), (a, b)) in enumerate(zip(parts, spans)):
        pct = 100 * n / total
        if i == 0:
            lx = a
        elif i == 1:
            lx = spans[0][1] + 100
        else:
            lx = b
        anchor = "rs" if i == 2 else "ls"
        cv.text((lx, 436), lbl, "sans", 600, 17, INK, anchor=anchor)
        cv.text((lx, 458), f"{style.thousands(n)} · {pct:.0f}%", "mono", 500, 14, INK_2, anchor=anchor)
        if i == 1:
            mid = (a + b) / 2
            cv.line([(mid, 404), (mid, 416), (lx - 6, 416), (lx - 6, 424)], fill=INK_2, width=1.2)
    cv.text((x0, 486), "Names from the report; by their lines, likely CONDA's explicit and implicit "
                       "toxicity (e.g. “ez” taunts).", "sans", 400, 14.5, INK_2)

    # splits
    t, inner = d["test_file"], d["inside_training"]
    usable = d["usable_lines"]
    cv.label((x0, 552), "How the lines were split (by conversation)", size=13, fill=INK)
    parts = [("train", inner["train"], INK, PAPER), ("validation", inner["val"], INK_2, PAPER),
             ("internal test", inner["internal_test"], FAINT, INK), ("held-out test", t["usable_lines"], ACCENT, INK)]
    spans = stacked_bar(cv, x0, 566, x1 - x0, 40, parts, usable)
    for i, ((lbl, n, fill, fg), (a, b)) in enumerate(zip(parts, spans)):
        cv.text((a + 10, 592), style.thousands(n), "mono", 600, 15, fg)
        cv.text((a, 632), lbl, "sans", 600, 16, ACCENT_INK if i == 3 else INK)
    share = 100 * inner["train"] / usable
    rows = [f"Held-out test: {style.thousands(t['conversations'])} whole conversations (seed 42), never seen in "
            "training; the matched F1 scores",
            f"and the SHAP numbers come from it. Inside training the rest is split again, so the models learn from "
            f"{style.thousands(inner['train'])} lines ({share:.0f}%)."]
    cv.lines((x0, 662), rows, 21, family="sans", weight=400, size=15, fill=INK_2)


def right_panel(cv: style.Canvas, s: dict, ex: dict) -> None:
    mi = s["dataset"]["model_input"]
    x0, x1 = 920, 1740
    cv.label((x0, 178), "What the model reads for one line", size=14, weight=600)

    # chat panel
    py0 = 198
    hist = ex["history"]
    earlier = ex["history_lines_before_total"] - len(hist)
    rows = len(hist) + 1 + (1 if earlier else 0)
    py1 = py0 + 26 + rows * 40
    cv.box((x0 + 4, py0, x1, py1), fill=PAPER_2, shadow=5)
    y = py0 + 40

    def speaker(sp):
        return f"{'ALLY' if sp['team'] == 0 else 'ENEMY'} {sp['slot'] % 5 + 1}"

    if earlier:
        cv.text((x0 + 128, y), f"… {earlier} earlier line{'s' if earlier > 1 else ''}", "sans", 400, 17, FAINT)
        y += 40
    for h in hist:
        cv.label((x0 + 24, y), speaker(h), size=12, fill=INK_2)
        cv.text((x0 + 128, y), h["text"], "sans", 500, 21, INK_2)
        y += 40
    cv.rect((x0 + 12, y - 30, x1 - 8, y + 12), fill=(232, 239, 218))
    cv.label((x0 + 24, y), speaker(ex["speaker"]), size=12, fill=INK)
    cv.text((x0 + 128, y), ex["text"], "sans", 600, 23, INK)
    cv.label((x1 - 22, y), "line to judge", size=12, fill=ACCENT_INK, anchor="rs", weight=600)

    # tokens
    toks, real = tokens([h["text"] for h in hist], ex["text"])
    ty = py1 + 56
    cv.label((x0, ty - 18), "Input tokens" + (" (bert-base-uncased WordPiece)" if real else " (words)"), size=12,
             fill=INK_2)
    x = x0
    row_y = ty
    fc_w = lambda t: cv.width(t, "mono", 500, 15.5) + 13
    if earlier:
        toks = [toks[0], ("…", 0)] + toks[1:]
    for t, seg in toks:
        w = fc_w(t)
        if x + w > x1:
            x, row_y = x0, row_y + 64
        trig = t in TRIGGERS
        fill = PAPER if t.startswith("[") else (PAPER_2 if seg == 0 else (232, 239, 218))
        cv.rect((x, row_y, x + w, row_y + 32), fill=ACCENT if trig else fill, outline=INK, width=1.2)
        cv.text((x + w / 2, row_y + 16), t, "mono", 600 if trig else 500, 15.5, INK, anchor="mm")
        cv.rect((x, row_y + 38, x + w, row_y + 43), fill=ACCENT_INK if seg == 1 else INK_2)
        x += w + 5
    ly = row_y + 72
    cv.rect((x0, ly - 10, x0 + 26, ly - 5), fill=INK_2)
    cv.text((x0 + 34, ly), "segment A (token type 0): every earlier line of the match, no speaker ids",
            "sans", 400, 15.5, INK_2)
    cv.rect((x0, ly + 16, x0 + 26, ly + 21), fill=ACCENT_INK)
    cv.text((x0 + 34, ly + 26), "segment B (token type 1): the line to judge", "sans", 400, 15.5, INK_2)
    cv.rect((x0, ly + 40, x0 + 26, ly + 52), fill=ACCENT, outline=INK, width=1)
    cv.text((x0 + 34, ly + 52), "a trigger token: this input is flagged for the token penalty and the adversary",
            "sans", 400, 15.5, INK_2)

    names = {c["key"]: c["name"] for c in s["classes"]}
    preds = {m: ex["predictions"][m]["label"] for m in ex["predictions"]}
    same = len(set(preds.values())) == 1
    verdict = (f"all four models: {names[preds['baseline']]}" if same else
               f"baseline: {names[preds['baseline']]}, adversarial head: {names[preds['adversarial']]}")
    cv.text((x0, ly + 92), f"True label: {names[ex['gold']]}  \u00b7  {verdict} "
                           f"(baseline p = {ex['predictions']['baseline']['probs'][preds['baseline']]:.2f})",
            "sans", 600, 16, HATE_INK if preds["baseline"] != ex["gold"] else INK)

    # context statistics
    pl, tk = mi["previous_lines_in_context"], mi["tokens_before_truncation"]
    sy = ly + 140
    cv.label((x0, sy), "Across the held-out test set", size=12, fill=INK)
    facts = [
        f"earlier lines in the window: median {pl['median']}, max {pl['max']}; "
        f"{100 * pl['share_with_no_history']:.0f}% of lines have none",
        f"input length: median {tk['median']} tokens; {tk['lines_over_512']} of "
        f"{style.thousands(s['dataset']['test_file']['usable_lines'])} exceed 512 (the oldest history is cut first)",
    ]
    cv.lines((x0, sy + 26), facts, 22, family="sans", weight=400, size=15.5, fill=INK_2)


def build(summary: dict, examples: dict):
    cv = style.Canvas(W, H)
    ex = style.example_by_text(examples, EXAMPLE)
    cv.text((60, 74), "The data: in-game chat, labelled line by line", "sans", 600, 34)
    cv.text((60, 112), "CONDA (Weld et al., 2021): chat from public match logs, each line labelled with its "
                       "conversation as context. The model judges one line at a time.", "sans", 400, 19, INK_2)
    left_panel(cv, summary)
    right_panel(cv, summary, ex)
    cv.line([(880, 160), (880, H - 90)], fill=INK_2, width=1, dash=(4, 5))
    cv.text((60, H - 40), "Chat lines from the CONDA dataset (Weld et al., 2021), built on the Kaggle “Dota 2 "
                          "Matches” logs (CC BY-SA 4.0); profanity masked. Speaker tags are anonymous team "
                          "and slot numbers.", "sans", 400, 15, INK_2)
    return cv.image()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    style.common_args(parser, examples=True)
    args = parser.parse_args(argv)
    style.set_font_dir(args.font_dir)
    img = build(style.load_json(args.summary), style.load_json(args.examples))
    for p in style.save_png(img, "dataset", args.out_dir, args.site_dir):
        print(f"-> {p} ({p.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
