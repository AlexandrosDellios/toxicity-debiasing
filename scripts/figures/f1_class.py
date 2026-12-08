"""F1 per class (and macro F1) of the four models, on the same held-out test lines.

One panel per class plus macro F1. Every panel spans the same 0.10 of F1, so a step of the
same height means the same change everywhere. The dashed line is the baseline (ToxBuster
recorded as trained on the same data, scored on the same 12,088 lines); a stick and a signed label give
each method's change. A hollow ring marks the baseline number printed in the report's
Table 1, which came from an earlier run scored on a different test split: the gap between
the ring and the dashed line is how much of the reported gain was the split, not the method.

Numbers: summary.json -> robustness.per_class_f1 / robustness.macro_f1 (matched lines) and
per_class_f1.baseline (the report's baseline row).

    python scripts/figures/f1_class.py --summary results/summary.json --font-dir path/to/fonts \
        --site-dir site/media

Writes docs/figures/f1-class.png (1800 px wide) and, with --site-dir, the same file there.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import style
from style import ACCENT, ACCENT_INK, HAIR, HATE_INK, INK, INK_2, PAPER_2

METHODS = ("baseline", "token_penalty", "explanation_reg", "adversarial")
TICKS = {"baseline": "Baseline", "token_penalty": "Token\npenalty", "explanation_reg": "Explanation\nreg.",
         "adversarial": "Adversarial\nhead"}
MARK = {   # marker, size, face: shape tells the models apart as well as colour
    "baseline": ("o", 120, INK_2),
    "token_penalty": ("s", 110, INK),
    "explanation_reg": ("D", 95, PAPER_2),
    "adversarial": ("o", 190, ACCENT),
}
SPAN = 0.10


def build(summary: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style.matplotlib_style()
    mono = style.mono_name()
    hx = style.hex_color
    r = summary["robustness"]
    panels = [(c["name"], {m: r["per_class_f1"][m][c["key"]] for m in METHODS},
               summary["per_class_f1"]["baseline"][c["key"]]) for c in summary["classes"]]
    panels.append(("Macro F1", dict(r["macro_f1"]), None))

    fig = plt.figure(figsize=(12, 9.0), dpi=150)
    pw, ph = 0.4, 0.265
    origins = [(0.075, 0.52), (0.575, 0.52), (0.075, 0.135), (0.575, 0.135)]
    for i, (name, vals, report) in enumerate(panels):
        ax = fig.add_axes([origins[i][0], origins[i][1], pw, ph])
        pool = list(vals.values()) + ([report] if report is not None else [])
        mid = (min(pool) + max(pool)) / 2
        lo = round((mid - SPAN / 2) * 100) / 100
        ax.set_ylim(lo, lo + SPAN)
        ax.set_xlim(-0.5, 3.75)
        ticks = [lo + k * 0.02 for k in range(6)]
        for t in ticks:
            ax.axhline(t, color=hx(HAIR), linewidth=0.8, zorder=0)
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:.2f}" for t in ticks], family=mono, fontsize=10)
        base = vals["baseline"]
        ax.axhline(base, color=hx(INK_2), linewidth=1.3, linestyle=(0, (5, 4)), zorder=1)
        for x, m in enumerate(METHODS):
            v = vals[m]
            mk, size, face = MARK[m]
            if m == "baseline":   # label on the side away from the report's ring
                above = report is None or report < base
            else:
                ax.plot([x, x], [base, v], color=hx(INK), linewidth=1.6, zorder=2)
                above = v >= base
            ax.scatter([x], [v], marker=mk, s=size, facecolor=hx(face), edgecolor=hx(INK), linewidth=1.3,
                       zorder=3)
            sgn = 1 if above else -1
            ax.text(x, v + sgn * 0.0075, f"{v:.3f}", ha="center", va="bottom" if above else "top",
                    fontsize=11, fontweight=600, color=hx(INK), zorder=4)
            if m != "baseline":
                d = v - base
                dtxt = style.signed(d, 3) if abs(d) >= 0.0005 else "\u00b10.000"
                col = ACCENT_INK if d >= 0.0005 else (HATE_INK if d <= -0.0005 else INK_2)
                ax.text(x, v + sgn * 0.0155, dtxt, fontsize=10.5, family=mono, ha="center",
                        va="bottom" if above else "top", color=hx(col), zorder=4)
        if report is not None:
            ax.scatter([0], [report], marker="o", s=150, facecolor="none", edgecolor=hx(INK),
                       linewidth=1.3, linestyle=(0, (2, 2)), zorder=3)
            up = report > base
            ax.annotate(f"report\u2019s baseline {report:.3f} (other test split)", xy=(0.08, report),
                        xytext=(0.3, report + 0.017 if up else max(lo + 0.006, report - 0.03)), fontsize=10.5,
                        color=hx(INK_2), ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=hx(INK_2), linewidth=0.9, relpos=(0, 0.5)))
        ax.set_xticks(range(4))
        ax.set_xticklabels([TICKS[m] for m in METHODS], fontsize=11.5, linespacing=1.15)
        ax.tick_params(axis="x", length=0, pad=8)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(hx(INK))
        ax.set_title(name, loc="left", fontsize=15.5, fontweight=600, pad=10)

    n = r["matched_n_lines"]
    fig.text(0.04, 0.947, "F1 per class: the debiasing moves F1 by two points at most", fontsize=21,
             fontweight=600)
    fig.text(0.04, 0.913, f"All four models on the same {n:,} held-out test lines. Dashed line = baseline; "
                          "every panel spans 0.10 of F1, so equal steps mean equal changes.", fontsize=12.5,
             color=hx(INK_2))
    fig.text(0.04, 0.89, "Dashed ring = the baseline value printed in the report, which came from an earlier "
                         "run scored on a different test split.", fontsize=12.5, color=hx(INK_2))
    fig.text(0.04, 0.025, "Baseline: ToxBuster (BERT-base-uncased), the run recorded as trained on the methods' "
                          "80% split. Class names as in the report.", fontsize=10.5, color=hx(INK_2))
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
    for p in style.save_png(img, "f1-class", args.out_dir, args.site_dir):
        print(f"-> {p} ({p.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
