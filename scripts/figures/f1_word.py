"""F1 per targeted word: macro F1 of each model on the test lines that contain the word.

A heat table, 7 words x 4 models, on the same 12,088 held-out lines (summary.json ->
robustness.per_word_f1; the report's Table 2 rule: a line counts if it contains the word
anywhere, case-insensitive, and macro F1 averages the classes present). A first, dashed
column repeats the report's baseline values, which came from another test split, so the
reader can see where the report's "gay 0.81 -> 0.41" came from (0.62 -> 0.40 here). The
number of lines behind each row is shown: these scores rest on 10 to 327 lines.

    python scripts/figures/f1_word.py --summary results/summary.json --font-dir path/to/fonts \
        --site-dir site/media

Writes docs/figures/f1-word.png (1800 px wide) and, with --site-dir, the same file there.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import style
from style import ACCENT, HATE_INK, INK, INK_2, PAPER

W, H = 1800, 1100
GROUPS = (("Profanity", ("sh*t", "f*ck")), ("Insults", ("stupid", "trash", "dumb")),
          ("Identity terms", ("russian", "gay")))
METHODS = ("baseline", "token_penalty", "explanation_reg", "adversarial")
LO, HI = 0.25, 0.75                     # colour scale range of F1
X_WORD, X_LINES, X_GHOST = 60, 290, 420
X_CELLS = 640
CW, CH, GAP = 236, 58, 8
GW = 190                                # width of the report's (ghost) column
TOP = 236
LIGHT, DARK = (234, 238, 216), (46, 74, 12)   # one-hue sequential ramp through the accent green


def shade(v: float):
    t = min(1.0, max(0.0, (v - LO) / (HI - LO)))
    fill = style.mix(LIGHT, ACCENT, t * 2) if t < 0.5 else style.mix(ACCENT, DARK, (t - 0.5) * 2)
    return fill, (PAPER if t > 0.62 else INK)


def build(summary: dict):
    cv = style.Canvas(W, H)
    r = summary["robustness"]
    f1, n_lines = r["per_word_f1"], r["word_counts"]["substring"]
    report = summary["per_word_f1"]["baseline"]
    key = style.word_keys(summary)       # masked word -> summary.json key
    n = r["matched_n_lines"]

    cv.text((60, 74), "Macro F1 on the lines that contain each word", "sans", 600, 34)
    cv.text((60, 112), f"All four models on the same {n:,} held-out test lines. Few lines per word and few "
                       "changed predictions, so read these as fragile.", "sans", 400, 19, INK_2)

    # column heads
    yh = TOP - 26
    cv.label((X_WORD, yh), "word", size=13, fill=INK_2)
    cv.label((X_LINES + 60, yh), "lines", size=13, fill=INK_2, anchor="rs")
    cv.label((X_GHOST + GW / 2, yh - 22), "report's baseline", size=12, fill=INK_2, anchor="ms")
    cv.label((X_GHOST + GW / 2, yh), "(other test split)", size=12, fill=INK_2, anchor="ms")
    for k, m in enumerate(METHODS):
        x = X_CELLS + k * (CW + GAP) + CW / 2
        cv.text((x, yh), style.METHOD_SHORT[m], "sans", 600, 18, INK, anchor="ms")

    y = TOP
    gay_cell = None
    for gname, words in GROUPS:
        cv.label((X_WORD, y + 16), gname, size=12, fill=INK, weight=600)
        cv.line([(X_WORD, y + 26), (X_CELLS + 4 * (CW + GAP) - GAP, y + 26)], fill=INK, width=1)
        y += 40
        for w in words:
            cy = y + CH / 2
            cv.text((X_WORD, cy), w, "sans", 600, 24, INK, anchor="lm")
            cv.text((X_LINES + 60, cy), f"{n_lines[key[w]]}", "mono", 500, 17, INK_2, anchor="rm")
            # ghost column
            cv.box((X_GHOST, y, X_GHOST + GW, y + CH), fill=PAPER, outline=INK_2, width=1.5, shadow=0, dash=True)
            cv.text((X_GHOST + GW / 2, cy), style.f2(report[key[w]]), "mono", 500, 20, INK_2, anchor="mm")
            for k, m in enumerate(METHODS):
                x = X_CELLS + k * (CW + GAP)
                v = f1[m][key[w]]
                fill, fg = shade(v)
                cv.rect((x, y, x + CW, y + CH), fill=fill)
                cv.text((x + CW / 2, cy), style.f2(v), "mono", 600, 21, fg, anchor="mm")
                if w == "gay" and m == "adversarial":
                    gay_cell = (x, y, x + CW, y + CH)
            y += CH + GAP
        y += 14

    cv.line([(X_CELLS - 12, yh - 34), (X_CELLS - 12, y - 14)], fill=INK_2, width=1, dash=(4, 4))

    # the "gay" drop
    x0, y0, x1, y1 = gay_cell
    cv.rect((x0 - 4, y0 - 4, x1 + 4, y1 + 4), outline=HATE_INK, width=4)
    bx = X_CELLS
    gb = f1["baseline"]["gay"]
    ga = f1["adversarial"]["gay"]
    note_y = y1 + 46
    rep_adv = summary["per_word_f1"]["adversarial"]["gay"]
    cv.text((bx, note_y), f"\u201cgay\u201d {style.f2(gb)} \u2192 {style.f2(ga)} with the adversarial head "
                          f"(report: {style.f2(report['gay'])} \u2192 {style.f2(rep_adv)}).",
            "sans", 600, 18, HATE_INK)
    why = (f"On one of these {n_lines['gay']} lines (a true-Hate line) the head predicts Flaming, so a third "
           "class with F1\u00a0=\u00a00 enters the macro average.")
    cv.lines((bx, note_y + 27), cv.wrap(why, x1 - bx - 230, "sans", 400, 17), 24, family="sans", weight=400,
             size=17, fill=INK_2)
    cv.line([((x0 + x1) / 2, y1 + 6), ((x0 + x1) / 2, note_y - 22)], fill=HATE_INK, width=2)

    # colour scale
    sx, sy = 60, H - 92
    cv.label((sx, sy - 12), "colour = F1", size=12, fill=INK_2)
    steps = 40
    for i in range(steps):
        v = LO + (HI - LO) * i / (steps - 1)
        cv.rect((sx + i * 6, sy, sx + i * 6 + 6, sy + 16), fill=shade(v)[0])
    cv.text((sx, sy + 36), f"{LO:.2f}", "mono", 500, 14, INK_2)
    cv.text((sx + steps * 6, sy + 36), f"{HI:.2f}", "mono", 500, 14, INK_2, anchor="rs")
    cv.text((360, sy + 6), "A line counts for a word if it contains it anywhere (so “f*cking” counts); "
                           "macro F1 averages the classes present in the gold labels or the predictions.",
            "sans", 400, 16, INK_2)
    cv.text((360, sy + 32), "Dashed column: the report's baseline, an earlier run scored on a different test split; "
                            "shown only to explain the report's numbers.", "sans", 400, 16, INK_2)
    return cv.image()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    style.common_args(parser)
    args = parser.parse_args(argv)
    style.set_font_dir(args.font_dir)
    img = build(style.load_json(args.summary))
    for p in style.save_png(img, "f1-word", args.out_dir, args.site_dir):
        print(f"-> {p} ({p.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
