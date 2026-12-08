"""Pipeline diagram: the classifier, where the three debiasing terms act, and the SHAP audit.

Top row, the forward pass used in training and at test time: the chat window (segment A =
all earlier lines of the match, segment B = the line to judge) goes through BERT-base-uncased
(ToxBuster's sentence classifier) and a 768 -> 3 head to a verdict. Middle row, the three
training-only terms, each drawn where it acts: (1) the token penalty scales the loss,
(2) explanation regularisation penalises the Input x Gradient attribution of trigger tokens
at the word embeddings, (3) the adversarial head reads [CLS] through a gradient-reversal
layer. Bottom row, the trigger list that all three use, picked by the SHAP audit.

    python scripts/figures/pipeline.py --font-dir path/to/fonts --site-dir site/media

Writes docs/figures/pipeline.png (README, 1800 px wide) and, with --site-dir, pipeline.svg
(1400 x 640 viewBox, fonts by name with fallbacks) and the same pipeline.png. Both come
from one list of shapes, so they always match.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Tuple
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageDraw

import style
from style import ACCENT, ACCENT_INK, INK, INK_2, PAPER, PAPER_2

VW, VH = 1400, 640
SANS = "'Geist', 'Geist Variable', ui-sans-serif, system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif"
MONO = "'Geist Mono', 'Geist Mono Variable', ui-monospace, 'SF Mono', Menlo, Consolas, monospace"

# Text styles: (family, weight, size, colour, letter-spacing)
TEXT = {
    "h1": ("sans", 600, 21, INK, 0),
    "sub": ("sans", 400, 13, INK_2, 0),
    "ttl": ("sans", 600, 15.5, INK, 0),
    "ttl-accent": ("sans", 600, 15.5, ACCENT_INK, 0),
    "txt": ("sans", 400, 12.5, INK_2, 0),
    "txt-ink": ("sans", 500, 12.5, INK, 0),
    "math": ("mono", 500, 12, INK, 0),
    "stage": ("mono", 500, 11, INK, 1.4),
    "tag": ("mono", 500, 10.5, INK_2, 1.0),
    "tag-accent": ("mono", 600, 10.5, ACCENT_INK, 1.0),
    "chip": ("mono", 500, 12, INK, 0.4),
    "tok": ("mono", 500, 10, INK, 0),
    "badge": ("mono", 600, 13, INK, 0),
}


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float
    fill: Optional[tuple] = PAPER
    stroke: Optional[tuple] = INK
    sw: float = 1.5
    dash: bool = False
    rx: float = 3


@dataclass
class Text:
    x: float
    y: float
    s: str
    cls: str = "txt"
    anchor: str = "start"      # start | middle | end
    upper: bool = False


@dataclass
class Path_:
    pts: Sequence[Tuple[float, float]]
    stroke: tuple = INK
    sw: float = 1.5
    dash: bool = False
    arrow: bool = True


@dataclass
class Circle:
    cx: float
    cy: float
    r: float
    fill: tuple = INK
    stroke: Optional[tuple] = None


@dataclass
class Scene:
    items: list = field(default_factory=list)

    def box(self, x, y, w, h, shadow=INK, fill=PAPER, stroke=INK, sw=1.5, dash=False):
        if shadow is not None:
            self.items.append(Rect(x - 4, y + 4, w, h, fill=shadow, stroke=None))
        self.items.append(Rect(x, y, w, h, fill=fill, stroke=stroke, sw=sw, dash=dash))

    def text(self, x, y, s, cls="txt", anchor="start"):
        style.check_public(s)
        self.items.append(Text(x, y, s, cls, anchor, upper=cls in ("stage", "tag", "tag-accent")))

    def lines(self, x, y, rows, cls="txt", step=19):
        for i, r in enumerate(rows):
            self.text(x, y + i * step, r, cls)

    def path(self, pts, stroke=INK, dash=False, arrow=True, sw=1.5):
        self.items.append(Path_(pts, stroke, sw, dash, arrow))

    def badge(self, x, y, n):
        """A numbered square badge in the accent, for the three methods."""
        self.items.append(Rect(x, y, 24, 24, fill=ACCENT, stroke=INK, sw=1.5, rx=2))
        self.text(x + 12, y + 17, str(n), "badge", "middle")

    def chip(self, x, y, s, fill=PAPER, cls="chip", pad=7, h=22):
        st = TEXT[cls]
        w = style.face(st[0], st[1], st[2]).width(s, st[4]) + 2 * pad
        self.items.append(Rect(x, y, w, h, fill=fill, stroke=INK, sw=1.2, rx=2))
        self.text(x + w / 2, y + h / 2 + st[2] * 0.36, s, cls, "middle")
        return w


def build(summary: dict) -> Scene:
    sc = Scene()
    words = [summary["display_words"][w] for w in summary["targeted_words"]]

    sc.text(50, 50, "How the debiasing works: one classifier, three ways to stop leaning on a word", "h1")
    sc.text(50, 76, "ToxBuster's sentence classifier reads the chat window; each method adds one term to the "
                    "training loss; a SHAP audit picks the words and measures the result.", "sub")

    # ---------------------------------------------------------- row 1: forward pass
    sc.text(50, 110, "Forward pass · training and test", "stage")
    y0, h = 122, 140
    # A: chat window as one input
    sc.box(50, y0, 290, h)
    sc.text(66, y0 + 28, "Chat window", "ttl")
    tx = 66
    for s, seg in (("[CLS]", None), ("history", "A"), ("[SEP]", None), ("target line", "B"), ("[SEP]", None)):
        st = TEXT["tok"]
        w = style.face(st[0], st[1], st[2]).width(s) + 12
        fill = PAPER_2 if seg == "A" else (PAPER if seg is None else (232, 239, 218))
        sc.items.append(Rect(tx, y0 + 44, w, 20, fill=fill, stroke=INK, sw=1.0, rx=2))
        sc.text(tx + w / 2, y0 + 58, s, "tok", "middle")
        if seg:
            sc.text(tx + w / 2, y0 + 80, f"segment {seg}", "tag" if seg == "A" else "tag-accent", "middle")
        tx += w + 4
    sc.lines(66, y0 + 102, ["A = all earlier lines of the match", "B = the line to judge · ≤ 512 tokens"], step=18)

    # B: encoder
    sc.box(390, y0, 260, h)
    sc.text(406, y0 + 28, "BERT-base-uncased", "ttl")
    sc.lines(406, y0 + 50, ["12 layers · 768-d · fine-tuned", "AdamW, lr 1e-5, batch 8", "segment ids mark A and B"],
             step=18)
    sc.items.append(Rect(402, y0 + h - 30, 150, 20, fill=PAPER_2, stroke=INK, sw=1.0, rx=2))
    sc.text(477, y0 + h - 16, "word embeddings e", "tag", "middle")

    # C: class head
    sc.box(700, y0, 210, h)
    sc.text(716, y0 + 28, "Class head", "ttl")
    sc.lines(716, y0 + 50, ["[CLS] → pooler (tanh)", "→ Linear 768 → 3", "→ softmax p"], step=18)

    # D: verdict (the accent output)
    sc.items.append(Rect(956 - 4, y0 + 4, 190, h, fill=ACCENT, stroke=None))
    sc.items.append(Rect(956, y0, 190, h, fill=PAPER, stroke=ACCENT_INK, sw=2))
    sc.text(972, y0 + 28, "Verdict", "ttl-accent")
    sc.lines(972, y0 + 50, ["Hate & Harassment", "Flaming", "Non-toxic"], "txt-ink", step=19)
    sc.text(972, y0 + 116, "argmax of p", "tag")

    # E: loss
    sc.box(1196, y0, 164, h)
    sc.text(1212, y0 + 28, "Training loss", "ttl")
    sc.lines(1212, y0 + 50, ["cross-entropy", "vs the gold label"], step=18)

    ym = y0 + 52
    sc.path([(340, ym), (386, ym)])
    sc.path([(650, ym), (696, ym)])
    sc.items.append(Circle(673, ym, 4.5, fill=INK))
    sc.text(673, ym - 12, "[CLS]", "tag", "middle")
    sc.path([(910, ym), (952, ym)], stroke=ACCENT_INK)
    sc.path([(1146, ym), (1192, ym)])

    # ---------------------------------------------------------- row 2: the three terms
    y2, h2 = 334, 140
    sc.text(50, y2 - 14, "Three debiasing terms · training only", "stage")
    # (2) explanation regularisation, acting on the word embeddings
    sc.box(50, y2, 380, h2, shadow=ACCENT)
    sc.badge(64, y2 + 12, 2)
    sc.text(98, y2 + 30, "Explanation regularization", "ttl")
    sc.lines(66, y2 + 56, ["Input × Gradient of the Hate logit, per trigger token:"], step=19)
    sc.lines(66, y2 + 78, ["φ = Σ over 768 dims of |e · ∂z_hate/∂e|", "loss += 10 · (1 − p_true) · Σ φ²"], "math",
             step=19)
    sc.text(66, y2 + 124, "weighted by the error, not only false positives", "txt")
    sc.path([(410, y2), (410, y0 + h + 2)], stroke=ACCENT_INK)
    sc.text(402, y2 - 38, "attribution", "tag-accent", "end")

    # (3) adversarial head on [CLS]
    sc.box(480, y2, 340, h2, shadow=ACCENT)
    sc.badge(494, y2 + 12, 3)
    sc.text(528, y2 + 30, "Adversarial head", "ttl")
    sc.lines(496, y2 + 56, ["[CLS] → gradient reversal → Linear 768 → 2",
                            "guesses: is a trigger in the window?",
                            "loss += 1 · CE; the encoder gets × −1 of",
                            "its gradient (α = 1), so it learns to hide it"], step=19)
    sc.path([(673, ym + 5), (673, y2 - 2)])
    sc.path([(600, y2), (600, y0 + h + 2)], stroke=ACCENT_INK, dash=True)
    sc.text(592, y2 - 38, "× −1 gradient", "tag-accent", "end")

    # SHAP audit (measurement), fed by the trained model
    sc.box(868, y2, 196, h2, shadow=INK, fill=PAPER_2)
    sc.text(884, y2 + 30, "SHAP audit", "ttl")
    sc.lines(884, y2 + 54, ["each test line alone,", "no history; Hate output;", "mean positive impact",
                            "per word, per model"], step=18)
    sc.path([(1010, y0 + h + 2), (1010, y2 - 4)], dash=True)
    sc.text(1018, y2 - 38, "audit", "tag")

    # (1) token penalty on the loss
    sc.box(1112, y2, 248, h2, shadow=ACCENT)
    sc.badge(1126, y2 + 12, 1)
    sc.text(1160, y2 + 30, "Token penalty", "ttl")
    sc.lines(1128, y2 + 56, ["cross-entropy × 5 when a", "trigger token is anywhere in", "the input (history too),",
                             "× 1 otherwise"], step=19)
    sc.path([(1278, y2), (1278, y0 + h + 2)], stroke=ACCENT_INK)

    # ---------------------------------------------------------- row 3: trigger words
    y3, h3 = 522, 84
    sc.box(50, y3, 770, h3, shadow=INK, fill=PAPER_2)
    sc.text(66, y3 + 27, "The 7 targeted words", "ttl")
    sc.text(236, y3 + 27, "· picked from a SHAP audit of the baseline (Hate class)", "txt")
    x = 66
    for w in words:
        x += sc.chip(x, y3 + 42, w) + 8
    sc.text(x + 8, y3 + 52, "matched by exact BERT token id,", "txt")
    sc.text(x + 8, y3 + 69, "anywhere in the input", "txt")
    sc.path([(240, y3), (240, y2 + h2 + 4)], stroke=ACCENT_INK)
    sc.path([(650, y3), (650, y2 + h2 + 4)], stroke=ACCENT_INK)
    # S -> T: the audit picks the words
    sc.path([(966, y2 + h2 + 4), (966, y3 + 30), (824, y3 + 30)], dash=True)
    sc.text(978, y3 + 34, "picks the words", "tag")
    # T -> (1): a bus under everything
    sc.path([(780, y3 + h3), (780, y3 + h3 + 16), (1236, y3 + h3 + 16), (1236, y2 + h2 + 4)], stroke=ACCENT_INK)
    return sc


# ------------------------------------------------------------------ writers

def to_svg(sc: Scene, summary: dict) -> str:
    words = ", ".join(summary["display_words"][w] for w in summary["targeted_words"])
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {VW} {VH}" width="{VW}" height="{VH}" '
        'role="img" aria-labelledby="t d">',
        "  <!-- Made by scripts/figures/pipeline.py (Lab Poster style). Profanity masked. -->",
        '  <title id="t">Debiasing a toxicity classifier: where the three methods act</title>',
        '  <desc id="d">A chat window (all earlier lines of the match as segment A, the line to judge as '
        "segment B) goes through BERT-base-uncased and a 768 to 3 class head to a verdict: Hate and "
        "Harassment, Flaming or Non-toxic, trained with cross-entropy. Three training-only terms: (1) token "
        "penalty, the loss of any input containing a trigger token is multiplied by 5; (2) explanation "
        "regularization, the Input times Gradient attribution of the Hate logit on trigger tokens is "
        "squared and penalised in proportion to the error, lambda 10; (3) an adversarial linear head "
        "on [CLS] guesses whether a trigger is present, behind a gradient-reversal layer (alpha 1, "
        f"lambda 1). A SHAP audit picks the seven trigger words ({escape(words)}) and measures how much "
        "each trained model relies on them.</desc>",
        "  <defs>",
        '    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#151412"/></marker>',
        '    <marker id="arr-accent" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#456A13"/></marker>',
        "    <style>",
        f"      .sans {{ font-family: {SANS}; }}",
        f"      .mono {{ font-family: {MONO}; }}",
        "    </style>",
        "  </defs>",
        f'  <rect width="{VW}" height="{VH}" fill="{style.hex_color(PAPER)}"/>',
    ]
    for it in sc.items:
        if isinstance(it, Rect):
            attrs = [f'x="{it.x:g}" y="{it.y:g}" width="{it.w:g}" height="{it.h:g}"']
            if it.rx:
                attrs.append(f'rx="{it.rx:g}"')
            attrs.append(f'fill="{style.hex_color(it.fill)}"' if it.fill else 'fill="none"')
            if it.stroke:
                attrs.append(f'stroke="{style.hex_color(it.stroke)}" stroke-width="{it.sw:g}"')
                if it.dash:
                    attrs.append('stroke-dasharray="5 4"')
            out.append(f"  <rect {' '.join(attrs)}/>")
        elif isinstance(it, Circle):
            out.append(f'  <circle cx="{it.cx:g}" cy="{it.cy:g}" r="{it.r:g}" fill="{style.hex_color(it.fill)}"/>')
        elif isinstance(it, Path_):
            d = "M" + " L".join(f"{x:g} {y:g}" for x, y in it.pts)
            accent = it.stroke == ACCENT_INK
            attrs = [f'd="{d}"', f'stroke="{style.hex_color(it.stroke)}"', f'stroke-width="{it.sw:g}"', 'fill="none"']
            if it.dash:
                attrs.append('stroke-dasharray="5 4"')
            if it.arrow:
                attrs.append(f'marker-end="url(#{"arr-accent" if accent else "arr"})"')
            out.append(f"  <path {' '.join(attrs)}/>")
        elif isinstance(it, Text):
            fam, wt, size, col, ls = TEXT[it.cls]
            s = it.s.upper() if it.upper else it.s
            if not s:
                continue
            attrs = [f'x="{it.x:g}" y="{it.y:g}"', f'class="{"mono" if fam == "mono" else "sans"}"',
                     f'font-size="{size:g}"', f'font-weight="{wt}"', f'fill="{style.hex_color(col)}"']
            if ls:
                attrs.append(f'letter-spacing="{ls:g}"')
            if it.anchor != "start":
                attrs.append(f'text-anchor="{it.anchor}"')
            out.append(f"  <text {' '.join(attrs)}>{escape(s)}</text>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


def to_png(sc: Scene, width: int) -> Image.Image:
    k = 2 * width / VW                  # draw at 2x the output size, then downsample
    img = Image.new("RGB", (round(VW * k), round(VH * k)), PAPER)
    d = ImageDraw.Draw(img)
    for it in sc.items:
        if isinstance(it, Rect):
            box = [it.x * k, it.y * k, (it.x + it.w) * k, (it.y + it.h) * k]
            r = it.rx * k
            if it.fill:
                d.rounded_rectangle(box, r, fill=it.fill)
            if it.stroke:
                if it.dash:
                    style.dashed_rect(d, box, it.stroke, round(it.sw * k), 5 * k, 4 * k)
                else:
                    d.rounded_rectangle(box, r, outline=it.stroke, width=max(1, round(it.sw * k)))
        elif isinstance(it, Circle):
            d.ellipse([(it.cx - it.r) * k, (it.cy - it.r) * k, (it.cx + it.r) * k, (it.cy + it.r) * k], fill=it.fill)
        elif isinstance(it, Path_):
            pts = [(x * k, y * k) for x, y in it.pts]
            w = max(1, round(it.sw * k))
            head = 7 * 1.5 * k * 0.95
            if it.arrow:          # stop the line where the head starts
                (xa, ya), (xb, yb) = pts[-2], pts[-1]
                n = ((xb - xa) ** 2 + (yb - ya) ** 2) ** 0.5 or 1
                pts = pts[:-1] + [(xb - (xb - xa) / n * head * 0.8, yb - (yb - ya) / n * head * 0.8)]
            for a, b in zip(pts, pts[1:]):
                if it.dash:
                    style.dashed_line(d, a, b, it.stroke, w, 5 * k, 4 * k)
                else:
                    d.line([a, b], fill=it.stroke, width=w)
            if len(pts) > 2 and not it.dash:
                for p in pts[1:-1]:
                    d.ellipse([p[0] - w / 2, p[1] - w / 2, p[0] + w / 2, p[1] + w / 2], fill=it.stroke)
            if it.arrow:
                (xa, ya), (xb, yb) = it.pts[-2], it.pts[-1]
                style.arrow_head(d, (xb * k, yb * k), (xb - xa, yb - ya), head, it.stroke)
        elif isinstance(it, Text):
            fam, wt, size, col, ls = TEXT[it.cls]
            s = it.s.upper() if it.upper else it.s
            if not s:
                continue
            fc = style.face(fam, wt, size * k)
            anchor = {"start": "ls", "middle": "ms", "end": "rs"}[it.anchor]
            style.draw_text(d, (it.x * k, it.y * k), s, fc, col, anchor, ls * k)
    return style.downsample(img, 2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    style.common_args(parser)
    parser.add_argument("--width", type=int, default=1800, help="PNG width in px")
    args = parser.parse_args(argv)
    style.set_font_dir(args.font_dir)
    summary = style.load_json(args.summary)
    sc = build(summary)
    png = to_png(sc, args.width)
    written = style.save_png(png, "pipeline", args.out_dir, args.site_dir)
    if args.site_dir:
        p = args.site_dir / "pipeline.svg"
        p.write_text(to_svg(sc, summary), encoding="utf-8")
        written.append(p)
    for p in written:
        print(f"-> {p} ({p.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
