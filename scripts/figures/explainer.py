""""Right for the wrong reasons": which training lines each debiasing term pushes on.

A 2 x 2 of (the model is right / wrong) x (a trigger word is in the input window / not),
each cell with one real test line from examples.json (masked) and the baseline's saved
verdict, then what the three loss terms do to such a line during training:

  (1) token penalty      cross-entropy x 5 when a trigger token is in the window, so it pushes
                         hard only when the line is also wrong (the loss is small when right);
  (2) explanation reg.   penalty = 10 x (1 - p_true) x attribution^2 on trigger tokens, so it
                         fades away on lines the model already gets right;
  (3) adversarial head   [CLS] must hide whether a trigger is there, right or wrong, on every
                         line: the probe is trained on 'no trigger' lines too (label 0), so the
                         reversed gradient reaches them as well.

The meters show the extra push from each term (on top of the normal loss): none, weak or strong.
This is a reading of the loss formulas (see the pipeline figure), not a measurement.

    python scripts/figures/explainer.py --examples results/examples.json --font-dir path/to/fonts \
        --site-dir site/media

Writes docs/figures/explainer.png (1800 px wide) and, with --site-dir, the same file there.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import style
from style import ACCENT, ACCENT_INK, HATE, HATE_INK, INK, INK_2, PAPER, PAPER_2

W, H = 1800, 1150
CELL_W, CELL_H = 680, 392
COLS = (350, 1070)
ROWS = (214, 646)

CHIP = {"hate": ("HATE", HATE, PAPER), "flaming": ("FLAMING", INK_2, PAPER), "ok": ("OK", PAPER, INK)}
GOLD = {"hate": "HATE", "flaming": "FLAMING", "ok": "NON-TOXIC"}
METHODS = ("Token penalty", "Explanation regularization", "Adversarial head")

# (example line, title, [(level 0-3, effect) for methods 1, 2, 3])
CELLS = {
    (0, 0): ("stupid mid!", "Right, and leaning on the word", [
        (1, "× 5, but the loss is already small"),
        (1, "almost none: the error 1 − p_true ≈ 0"),
        (3, "[CLS] must hide the word, even when it is the insult"),
    ]),
    (0, 1): ("yep, i'm gay", "Wrong because of the word", [
        (3, "× 5 on a large loss"),
        (3, "penalty grows with the error × attribution²"),
        (3, "same push as when right"),
    ]),
    (1, 0): ("oh sorry", "Right, nothing to unlearn", [
        (0, "× 1: the normal loss only"),
        (0, "no trigger token, no penalty"),
        (3, "pushed anyway: the probe also learns 'no trigger'"),
    ]),
    (1, 1): ("NO WARD", "Wrong for another reason", [
        (0, "× 1: the normal loss only"),
        (0, "no trigger token, no penalty"),
        (3, "same push, not aimed at this error"),
    ]),
}


def meter(cv: style.Canvas, x: float, y: float, level: int) -> None:
    """Three small boxes, filled up to level; 'strong' fills all three."""
    for i in range(3):
        fill = ACCENT if i < level else PAPER
        cv.rect((x + i * 26, y, x + i * 26 + 20, y + 14), fill=fill, outline=INK, width=1.5)
    word = {0: "none", 1: "weak", 3: "strong"}.get(level, "")
    cv.label((x + 86, y + 12), word, size=12, fill=ACCENT_INK if level else INK_2, weight=600 if level else 500)


def example_strip(cv: style.Canvas, x0: float, y0: float, ex: dict) -> None:
    x1, y1 = x0 + CELL_W - 48, y0 + 64
    cv.rect((x0, y0, x1, y1), fill=PAPER_2, outline=INK, width=1.5)
    spk = ex["speaker"]
    tag = f"{'ALLY' if spk['team'] == 0 else 'ENEMY'} {spk['slot'] % 5 + 1}"
    cv.label((x0 + 16, y0 + 37), tag, size=12, fill=INK_2)
    tx = x0 + 104
    text = ex["text"]
    base_y = y0 + 42
    cv.text((tx, base_y), text, "sans", 500, 28, INK)
    pos = 0
    for word in text.split(" "):
        if any(t.lower() in word.lower() for t in ex["targeted_words"]):
            a = tx + cv.width(text[:pos], "sans", 500, 28)
            b = tx + cv.width(text[:pos + len(word)], "sans", 500, 28)
            cv.rect((a, base_y + 7, b, base_y + 12), fill=ACCENT)
        pos += len(word) + 1
    # right side: true label, then the baseline's verdict
    pred = ex["predictions"]["baseline"]["label"]
    label, fill, fg = CHIP[pred]
    cw = 108
    cx1 = x1 - 46
    cx0 = cx1 - cw
    cv.rect((cx0 - 3, y0 + 18 + 3, cx1 - 3, y0 + 48 + 3), fill=INK)
    cv.rect((cx0, y0 + 18, cx1, y0 + 48), fill=fill, outline=INK, width=1.5)
    cv.label(((cx0 + cx1) / 2, y0 + 33), label, size=13, fill=fg, anchor="mm", weight=600)
    if pred == ex["gold"]:
        cv.check((x1 - 22, y0 + 33), 18)
    else:
        cv.cross((x1 - 22, y0 + 33), 14)
    cv.label((cx0 - 14, y0 + 27), "baseline", size=11, fill=INK_2, anchor="rs")
    cv.label((cx0 - 14, y0 + 47), f"true: {GOLD[ex['gold']]}", size=11, fill=INK_2, anchor="rs")


def draw_cell(cv: style.Canvas, r: int, c: int, examples: dict) -> None:
    text, title, effects = CELLS[(r, c)]
    ex = style.example_by_text(examples, text)
    x0, y0 = COLS[c], ROWS[r]
    cv.box((x0, y0, x0 + CELL_W, y0 + CELL_H), fill=PAPER, shadow=6)
    cv.text((x0 + 24, y0 + 42), title, "sans", 600, 23, INK)
    example_strip(cv, x0 + 24, y0 + 62, ex)
    for i, (level, effect) in enumerate(effects):
        y = y0 + 168 + i * 66
        cv.rect((x0 + 24, y - 4, x0 + 54, y + 26), fill=ACCENT if level else PAPER, outline=INK, width=1.5)
        cv.text((x0 + 39, y + 11), str(i + 1), "mono", 600, 17, INK, anchor="mm")
        cv.text((x0 + 70, y + 8), METHODS[i], "sans", 600, 18, INK if level else INK_2)
        cv.text((x0 + 70, y + 32), effect, "sans", 400, 16.5, INK_2)
        meter(cv, x0 + CELL_W - 190, y + 1, level)
    if (r, c) == (1, 1):
        cv.text((x0 + 70, y0 + CELL_H - 22), "None of the three targets this error.", "sans", 600, 17, HATE_INK)


def build(examples: dict):
    cv = style.Canvas(W, H)
    cv.text((60, 74), "Right for the wrong reasons: which training lines each method pushes on", "sans", 600, 34)
    cv.text((60, 112), "Four kinds of chat line, judged by the baseline. Each meter is the extra push a debiasing "
                       "term adds during training, read off its loss formula.", "sans", 400, 19, INK_2)

    # column heads
    for c, (word, ok) in enumerate((("The model is right", True), ("The model is wrong", False))):
        x = COLS[c] + CELL_W / 2
        w = cv.label((x + 14, 190), word, size=15, weight=600, anchor="ms")
        if ok:
            cv.check((x - w / 2 - 12, 185), 18)
        else:
            cv.cross((x - w / 2 - 12, 185), 14)
    # row heads
    heads = (("Trigger word", "in the input window, and the model leans on it"),
             ("No trigger word", "anywhere in the window (history included)"))
    for r, (head, sub) in enumerate(heads):
        y = ROWS[r] + 42
        cv.label((60, y), head, size=15, weight=600)
        for i, line in enumerate(cv.wrap(sub, 250, "sans", 400, 17)):
            cv.text((60, y + 30 + i * 24), line, "sans", 400, 17, INK_2)
        if r == 0:
            cv.rect((60, y + 92, 100, y + 97), fill=ACCENT)
            cv.text((110, y + 98), "= targeted word", "sans", 400, 15, INK_2)

    for r in range(2):
        for c in range(2):
            draw_cell(cv, r, c, examples)

    foot = ("1 token penalty · 2 explanation regularization · 3 adversarial head. Terms 1 and 3 look for a trigger "
            "token anywhere in the input window; term 2 penalises every trigger-token position.")
    cv.text((60, H - 62), foot, "sans", 400, 16, INK_2)
    cv.text((60, H - 36), "Lines from the CONDA test set (Weld et al., 2021; chat logs CC BY-SA 4.0), profanity "
                          "masked; verdicts are the saved predictions of the baseline.", "sans", 400, 16, INK_2)
    return cv.image()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    style.common_args(parser, examples=True)
    args = parser.parse_args(argv)
    style.set_font_dir(args.font_dir)
    examples = style.load_json(args.examples)
    img = build(examples)
    for p in style.save_png(img, "explainer", args.out_dir, args.site_dir):
        print(f"-> {p} ({p.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
