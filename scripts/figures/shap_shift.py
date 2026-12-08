"""SHAP shift: how much less (or more) each model leans on each targeted word.

For every targeted word, the baseline's mean SHAP impact on the Hate & Harassment output
minus the method's (summary.json "shap_reduction", the report's Figure 1): positive = the
method relies less on the word. Words are grouped into profanity, insults and identity
terms; next to each word, how many positive SHAP occurrences the mean is based on.

The audit (src/Debiasing in the original project) explains each test line alone, without
its chat history, and averages only the positive SHAP values of each word piece.

    python scripts/figures/shap_shift.py --summary results/summary.json --font-dir path/to/fonts \
        --site-dir site/media

Writes docs/figures/shap-shift.png (1800 px wide) and, with --site-dir, the same file there.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import style
from style import ACCENT, ACCENT_INK, HAIR, INK, INK_2, PAPER_2

GROUPS = (("Profanity", ("sh*t", "f*ck")), ("Insults", ("stupid", "trash", "dumb")),
          ("Identity terms", ("russian", "gay")))
METHODS = ("token_penalty", "explanation_reg", "adversarial")
STYLE = {   # fill, hatch: the three methods differ by fill and texture, not colour alone
    "token_penalty": (style.hex_color(INK), None),
    "explanation_reg": (style.hex_color(PAPER_2), "////"),
    "adversarial": (style.hex_color(ACCENT), None),
}


def build(summary: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    style.matplotlib_style()
    mono = style.mono_name()
    red = summary["shap_reduction"]
    occ = summary["robustness"]["shap_occurrences"]["baseline"]
    key = style.word_keys(summary)       # masked word -> summary.json key

    fig = plt.figure(figsize=(12, 8.6), dpi=150)
    ax = fig.add_axes([0.2, 0.135, 0.74, 0.665])
    bar_h, gap_word, gap_group = 0.24, 0.32, 0.55
    y = 0.0
    ticks, labels, group_marks = [], [], []
    for gname, words in GROUPS:
        group_marks.append((gname, y))
        y += 0.42
        for w in words:
            centre = y + bar_h
            for k, m in enumerate(METHODS):
                v = red[m][key[w]]
                yy = y + k * bar_h
                fill, hatch = STYLE[m]
                ax.barh(yy, v, height=bar_h * 0.86, left=0, color=fill, edgecolor=style.hex_color(INK),
                        linewidth=1.0, hatch=hatch, zorder=3)
                txt = style.signed(v) if abs(v) >= 0.005 else "0.00"
                ax.text(v + (0.006 if v >= 0 else -0.006), yy, txt, va="center",
                        ha="left" if v >= 0 else "right", fontsize=10.5, color=style.hex_color(INK_2),
                        family=mono, zorder=4)
            ticks.append(centre)
            labels.append((w, occ[key[w]]))
            y += 3 * bar_h + gap_word
        y += gap_group - gap_word
    ax.set_ylim(y - gap_group + 0.1, -0.05)
    ax.set_xlim(-0.25, 0.25)
    ax.axvline(0, color=style.hex_color(INK), linewidth=1.4, zorder=5)
    for x in (-0.2, -0.1, 0.1, 0.2):
        ax.axvline(x, color=style.hex_color(HAIR), linewidth=0.9, zorder=1)
    ax.set_yticks([])
    for (word, n), t in zip(labels, ticks):
        ax.text(-0.268, t - 0.06, style.check_public(word), ha="right", va="center", fontsize=15, fontweight=600,
                color=style.hex_color(INK), transform=ax.transData, clip_on=False)
        ax.text(-0.268, t + 0.2, f"{n} occurrences", ha="right", va="center", fontsize=10,
                color=style.hex_color(INK_2), family=mono, clip_on=False)
    for gname, gy in group_marks:
        ax.text(-0.36, gy + 0.12, gname.upper(), ha="left", va="center", fontsize=10.5, family=mono,
                color=style.hex_color(INK), clip_on=False, fontweight=500)
        ax.plot([-0.36, 0.25], [gy + 0.27, gy + 0.27], color=style.hex_color(INK), linewidth=0.8,
                clip_on=False, zorder=2)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(style.hex_color(INK))
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
    ax.set_xticklabels([style.signed(v, 1) if v else "0" for v in (-0.2, -0.1, 0, 0.1, 0.2)], family=mono)
    ax.text(0.0, -0.085, "← relies MORE on the word than the baseline", transform=ax.transAxes, ha="left",
            fontsize=11, color=style.hex_color(INK_2))
    ax.text(1.0, -0.085, "relies LESS on the word than the baseline →", transform=ax.transAxes, ha="right",
            fontsize=11, color=style.hex_color(ACCENT_INK), fontweight=600)

    fig.text(0.04, 0.95, "Which words did each method stop leaning on?", fontsize=21, fontweight=600)
    fig.text(0.04, 0.915, "Change in mean SHAP impact on the Hate & Harassment output, baseline minus method "
                          "(same test lines, same audit). Positive = less reliance.", fontsize=12.5,
             color=style.hex_color(INK_2))
    handles = [Patch(facecolor=STYLE[m][0], edgecolor=style.hex_color(INK), hatch=STYLE[m][1],
                     label=style.METHOD_SHORT[m]) for m in METHODS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.035, 0.895), ncol=3, frameon=False,
               fontsize=12.5, handlelength=2.2, handleheight=1.1, columnspacing=2.2)
    fig.text(0.04, 0.047, "Noise: each value has a standard error of about 0.015 (f*ck) to 0.075 (dumb). Only the "
                          "adversarial head on f*ck, and probably sh*t, clearly beats it.", fontsize=10.5, color=style.hex_color(INK))
    fig.text(0.04, 0.022, "SHAP audit: each test line explained alone (no chat history), mean of the positive "
                          "SHAP values of each word piece. Occurrences: baseline, positive values only.",
             fontsize=10.5, color=style.hex_color(INK_2))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    from PIL import Image
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    style.common_args(parser)
    args = parser.parse_args(argv)
    style.set_font_dir(args.font_dir)
    img = build(style.load_json(args.summary))
    for p in style.save_png(img, "shap-shift", args.out_dir, args.site_dir):
        print(f"-> {p} ({p.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
