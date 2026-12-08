"""Explainer clip: three ways to make a model unlearn a word (an illustration, not model output).

One benign held-out line, "stop trash talking" (true label Non-toxic; the saved baseline
verdict, Hate & Harassment, comes from examples.json), then the three training-time terms
light up one after the other, each with a schematic animation:

  1  token penalty          the loss of a line with a trigger token counts five times;
  2  explanation reg.       the trigger's attribution to the Hate output is squared and
                            penalised, scaled by the error (lambda = 10);
  3  adversarial head       a linear head guesses from [CLS] whether a trigger is there; its
                            reversed gradient teaches the encoder to hide the word.

Bars, vectors and the head's answers are drawn by hand to show the mechanism; the clip says
so on screen. It holds the final state (all three panels) and fades back to the start.

    python scripts/figures/methods.py --examples results/examples.json --font-dir path/to/fonts \
        --site-dir site/media

Writes docs/figures/methods.gif (640 px wide) and, with --site-dir, methods.mp4, methods.webm
and methods-poster.jpg (the full final state). 1280 x 720 frames, 24 fps; needs ffmpeg.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageDraw

import style
from style import ACCENT, ACCENT_INK, FAINT, HATE, HATE_INK, INK, INK_2, PAPER, PAPER_2

W, H, FPS = 1280, 720, 24
LINE = "stop trash talking"
PANELS = [(40, 186, 413, 616), (453, 186, 826, 616), (866, 186, 1240, 616)]
T_LINE, T_P = 0.4, (2.0, 5.0, 8.4)
T_HOLD_END = 13.9
T_FADE = 0.7
DURATION = T_HOLD_END + T_FADE + 0.3
TITLES = ("Token penalty", "Explanation regularization", "Adversarial head")
CAPTIONS = (
    "Lines with a trigger token anywhere in the window count five times in the loss, right or wrong.",
    "The trigger's Input × Gradient attribution to the Hate output is squared and penalised, "
    "more when the model is wrong (λ = 10).",
    "A linear head guesses from [CLS] whether a trigger is there. Its reversed gradient (× −1) "
    "teaches the encoder to hide the word.",
)


def ease(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def ramp(t: float, start: float, dur: float = 0.35) -> float:
    return ease((t - start) / dur) if dur else float(t >= start)


def col(c, a: float, bg=PAPER):
    """Colour c faded in by a (0 = background, 1 = full)."""
    return style.mix(bg, c, a)


class Painter:
    def __init__(self, example: dict):
        self.ex = example
        self.msg = style.face("sans", 500, 30)
        self.chip_fc = style.face("mono", 600, 15)
        self.cap_fc = style.face("sans", 400, 16.5)

    def text(self, d, xy, s, fc, c, a, anchor="ls", bg=PAPER, tracking=0.0):
        if a <= 0.01:
            return 0
        return style.draw_text(d, xy, s, fc, col(c, a, bg), anchor, tracking)

    def label(self, d, xy, s, a, size=12, c=INK, anchor="ls", bg=PAPER, weight=500):
        fc = style.face("mono", weight, size)
        return self.text(d, xy, s.upper(), fc, c, a, anchor, bg, size * 0.12)

    # ------------------------------------------------------------ pieces

    def header(self, d):
        self.label(d, (40, 46), "Three ways to make a model unlearn a word", 1, size=14, weight=600)
        self.label(d, (1240, 46), "Illustration of the training terms · not model output", 1, size=12,
                   c=INK_2, anchor="rs")

    def chat_strip(self, d, t):
        a = ramp(t, T_LINE, 0.4)
        if a <= 0:
            return
        box = (40, 78, 1240, 146)
        d.rectangle(box, fill=col(PAPER_2, a), outline=col(INK, a), width=2)
        bg = col(PAPER_2, a)
        spk = self.ex["speaker"]
        self.label(d, (62, 118), f"{'ALLY' if spk['team'] == 0 else 'ENEMY'} {spk['slot'] % 5 + 1}", a, c=INK_2,
                   bg=PAPER_2)
        x = 160
        self.text(d, (x, 122), LINE, self.msg, INK, a, bg=PAPER_2)
        u = ramp(t, T_LINE + 0.4, 0.4)
        a0 = x + self.msg.width("stop ")
        a1 = x + self.msg.width("stop trash")
        if u > 0:
            d.rectangle((a0, 129, a0 + (a1 - a0) * u, 134), fill=ACCENT)
        v = ramp(t, T_LINE + 0.8, 0.3)
        if v > 0:
            pred = self.ex["predictions"]["baseline"]["label"]
            word = {"hate": "HATE", "flaming": "FLAMING", "ok": "OK"}[pred]
            cx1, cy0 = 1218, 95
            cx0 = cx1 - 118
            d.rectangle((cx0 - 3, cy0 + 3, cx1 - 3, cy0 + 34 + 3), fill=col(INK, v, bg))
            d.rectangle((cx0, cy0, cx1, cy0 + 34), fill=col(HATE if pred == "hate" else PAPER, v, bg),
                        outline=col(INK, v, bg), width=2)
            self.text(d, ((cx0 + cx1) / 2, cy0 + 17), word, self.chip_fc, PAPER if pred == "hate" else INK, v,
                      "mm", bg=col(HATE, v, bg), tracking=1.6)
            gold = {"hate": "HATE & HARASSMENT", "flaming": "FLAMING", "ok": "NON-TOXIC"}[self.ex["gold"]]
            self.label(d, (cx0 - 16, 108), "saved baseline verdict", v, size=11, c=INK_2, anchor="rs", bg=PAPER_2)
            self.label(d, (cx0 - 16, 128), f"true label: {gold}", v, size=11, c=INK_2, anchor="rs", bg=PAPER_2)

    def panel(self, d, k, t):
        x0, y0, x1, y1 = PANELS[k]
        a = ramp(t, T_P[k], 0.4)
        sh = 5
        if a > 0:
            d.rectangle((x0 - sh, y0 + sh, x1 - sh, y1 + sh), fill=col(ACCENT, a))
        d.rectangle((x0, y0, x1, y1), fill=PAPER, outline=style.mix(FAINT, INK, a), width=2)
        d.rectangle((x0 + 18, y0 + 18, x0 + 48, y0 + 48), fill=col(ACCENT, a), outline=style.mix(FAINT, INK, a),
                    width=2)
        self.text(d, (x0 + 33, y0 + 33), str(k + 1), style.face("mono", 600, 17), INK, max(0.35, a), "mm",
                  bg=col(ACCENT, a))
        self.text(d, (x0 + 62, y0 + 41), TITLES[k], style.face("sans", 600, 21), INK, max(0.35, a))
        c = ramp(t, T_P[k] + 2.0, 0.5)
        lines = style.wrap(CAPTIONS[k], self.cap_fc, x1 - x0 - 40)
        for i, ln in enumerate(lines):
            self.text(d, (x0 + 20, y1 - 92 + i * 23), ln, self.cap_fc, INK_2, c)
        [self.token_penalty, self.exp_reg, self.adversary][k](d, x0, y0, x1, t - T_P[k])

    def token_penalty(self, d, x0, y0, x1, s):
        a = ramp(s, 0.3)
        self.label(d, (x0 + 20, y0 + 92), "loss of a line", a, c=INK_2)
        unit = 48
        # row 1: no trigger
        self.text(d, (x0 + 20, y0 + 128), "no trigger in the window", style.face("sans", 400, 15.5), INK_2, a)
        if a > 0:
            d.rectangle((x0 + 20, y0 + 140, x0 + 20 + unit, y0 + 166), fill=col(INK_2, a))
        self.text(d, (x0 + 30 + unit, y0 + 159), "× 1", style.face("mono", 600, 15), INK_2, a)
        # row 2: trigger present, the bar grows to five units
        b = ramp(s, 0.7)
        self.text(d, (x0 + 20, y0 + 206), "“trash” in the window", style.face("sans", 400, 15.5), INK, b)
        g = ramp(s, 1.0, 0.9)
        if b > 0:
            w = unit * (1 + 4 * g)
            d.rectangle((x0 + 20, y0 + 218, x0 + 20 + w, y0 + 244), fill=col(INK, b))
            for i in range(1, 5):
                xi = x0 + 20 + unit * i
                if xi < x0 + 20 + w - 1:
                    d.line((xi, y0 + 218, xi, y0 + 244), fill=PAPER, width=2)
        p = ramp(s, 1.9, 0.3)
        self.text(d, (x0 + 30 + unit * 5, y0 + 241), "× 5", style.face("sans", 600, 26), ACCENT_INK, p)

    def exp_reg(self, d, x0, y0, x1, s):
        a = ramp(s, 0.3)
        self.label(d, (x0 + 20, y0 + 92), "attribution to the Hate output", a, c=INK_2)
        toks = ["stop", "trash", "talking"]
        fc = style.face("mono", 500, 16)
        widths = [fc.width(t) + 18 for t in toks]
        total = sum(widths) + 14 * 2
        x = (x0 + x1) / 2 - total / 2
        base_y = y0 + 268
        rise = ramp(s, 0.6, 0.6)
        shrink = ramp(s, 2.0, 0.9)
        heights = {"stop": 0.16, "trash": 0.9 - 0.62 * shrink, "talking": 0.2}
        for t_, w in zip(toks, widths):
            if a > 0:
                trig = t_ == "trash"
                d.rectangle((x, base_y, x + w, base_y + 30), fill=col(ACCENT if trig else PAPER_2, a),
                            outline=col(INK, a), width=2)
                self.text(d, (x + w / 2, base_y + 15), t_, fc, INK, a, "mm", bg=col(ACCENT if trig else PAPER_2, a))
                hgt = 120 * heights[t_] * rise
                if hgt > 0:
                    bx0, bx1 = x + w / 2 - 14, x + w / 2 + 14
                    d.rectangle((bx0, base_y - 8 - hgt, bx1, base_y - 8), fill=col(HATE, a))
                if trig and shrink > 0:
                    top = base_y - 8 - 120 * 0.9
                    d.rectangle((x + w / 2 - 14, top, x + w / 2 + 14, base_y - 8 - 120 * heights[t_]),
                                outline=col(HATE_INK, shrink), width=1)
                    style.arrow_head(d, (x + w + 18, base_y - 30), (0, 1), 11, col(HATE_INK, shrink))
                    d.line((x + w + 18, top + 4, x + w + 18, base_y - 40), fill=col(HATE_INK, shrink), width=2)
            x += w + 14
        p = ramp(s, 1.6, 0.4)
        self.text(d, (x1 - 20, y0 + 124), "penalty ∝ (1 − p_true) · φ²", style.face("mono", 500, 14),
                  HATE_INK, p, "rs")

    def adversary(self, d, x0, y0, x1, s):
        a = ramp(s, 0.3)
        self.label(d, (x0 + 20, y0 + 92), "[CLS] vector (768-d, drawn as 10)", a, c=INK_2)
        hide = ramp(s, 2.0, 0.9)
        signal = {1, 4, 7}
        cx, cy = x0 + 20, y0 + 106
        for i in range(10):
            on = i in signal
            c = style.mix(ACCENT, PAPER_2, hide) if on else PAPER_2
            if a > 0:
                d.rectangle((cx + i * 30, cy, cx + i * 30 + 24, cy + 24), fill=col(c, a), outline=col(INK, a), width=1)
        # forward arrow to the head
        f = ramp(s, 0.8)
        hx0, hy0, hx1, hy1 = x0 + 60, y0 + 178, x1 - 60, y0 + 248
        if f > 0:
            d.line((x0 + 120, cy + 30, x0 + 120, hy0 - 10), fill=col(INK, f), width=2)
            style.arrow_head(d, (x0 + 120, hy0 - 2), (0, 1), 11, col(INK, f))
            d.rectangle((hx0 - 4, hy0 + 4, hx1 - 4, hy1 + 4), fill=col(INK, f))
            d.rectangle((hx0, hy0, hx1, hy1), fill=PAPER, outline=col(INK, f), width=2)
            self.label(d, (hx0 + 14, hy0 + 24), "head: trigger in the window?", f, size=11, c=INK_2)
            ans_yes = 1 - hide
            self.text(d, (hx0 + 14, hy0 + 55), "yes, easy", style.face("sans", 600, 20), INK, f * ans_yes)
            self.text(d, (hx0 + 14, hy0 + 55), "can’t tell", style.face("sans", 600, 20), ACCENT_INK, f * hide)
        # reversed gradient back into the encoder
        r = ramp(s, 1.6, 0.4)
        if r > 0:
            xr = x1 - 110
            style.dashed_line(d, (xr, hy0 - 2), (xr, cy + 38), col(ACCENT_INK, r), 2, 7, 5)
            style.arrow_head(d, (xr, cy + 30), (0, -1), 11, col(ACCENT_INK, r))
            self.label(d, (xr + 10, (hy0 + cy + 30) / 2 + 4), "× −1", r, size=13, c=ACCENT_INK, weight=600)

    def frame(self, t: float) -> Image.Image:
        img = Image.new("RGB", (W, H), PAPER)
        d = ImageDraw.Draw(img)
        self.header(d)
        self.chat_strip(d, t)
        for k in range(3):
            self.panel(d, k, t)
        self.text(d, (40, 680), "Line from the CONDA test set (Weld et al., 2021; chat logs CC BY-SA 4.0). Bars, vectors and the head’s "
                                "answers are schematic.", style.face("sans", 400, 14.5), INK_2, 1)
        return img


def render(painter: Painter, out: Path):
    n = round(DURATION * FPS)
    start = painter.frame(0.0)
    poster = None
    for k in range(n):
        t = k / FPS
        if t <= T_HOLD_END:
            f = painter.frame(t)
        else:
            f = Image.blend(painter.frame(T_HOLD_END), start, ease((t - T_HOLD_END) / T_FADE))
        if poster is None and t >= T_HOLD_END - 1.0:
            poster = f
        f.save(out / f"{k:04d}.png", compress_level=1)
    return n, poster


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    style.common_args(parser, examples=True)
    parser.add_argument("--gif-width", type=int, default=640)
    parser.add_argument("--preview", type=float, nargs="+", default=None,
                        help="only save the frames at these times (s) to --out-dir as methods-t<time>.png")
    args = parser.parse_args(argv)
    style.set_font_dir(args.font_dir)
    painter = Painter(style.example_by_text(style.load_json(args.examples), LINE))
    if args.preview:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for t in args.preview:
            painter.frame(t).save(args.out_dir / f"methods-t{t:05.2f}.png")
        return
    style.need_ffmpeg()
    tmp = Path(tempfile.mkdtemp(prefix="methods_"))
    try:
        n, poster = render(painter, tmp)
        pattern = str(tmp / "%04d.png")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        style.encode_gif(pattern, FPS, args.out_dir / "methods.gif", args.gif_width, 12)
        written = [args.out_dir / "methods.gif"]
        if args.site_dir:
            args.site_dir.mkdir(parents=True, exist_ok=True)
            style.encode_mp4(pattern, FPS, args.site_dir / "methods.mp4", crf=22)
            style.encode_webm(pattern, FPS, args.site_dir / "methods.webm", crf=36)
            poster.save(args.site_dir / "methods-poster.jpg", quality=88, optimize=True, progressive=True)
            written += [args.site_dir / f for f in ("methods.mp4", "methods.webm", "methods-poster.jpg")]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{n} frames, {DURATION:.2f} s at {FPS} fps")
    for p in written:
        print(f"-> {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
