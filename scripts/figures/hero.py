"""Hero loop: real held-out chat lines and the verdicts of two saved models.

Eight CONDA test lines (from examples.json, profanity masked) appear one by one in a plain
chat panel. Targeted words are underlined in green. Next to each line: its true label, then
the saved prediction of the baseline (ToxBuster trained on the same data) and of the
adversarial head, each with a tick or a cross. Rows where the two models disagree are
tinted: green when the adversarial head fixes the line, red when it breaks it. The lines
are picked to be honest about the result: two false "hate" flags the adversarial head
removes, two new errors it makes, three lines that both models get wrong and one that both
get right. None of the four lines it changes holds a targeted token, in the line or its
history: those flips are side effects. It ends on three numbers from summary.json (same
held-out test set for both models), holds, and fades back to the empty panel so it loops.

    python scripts/figures/hero.py --summary results/summary.json --examples results/examples.json \
        --font-dir path/to/fonts --site-dir site/media

Writes docs/figures/hero.gif (720 px wide) and, with --site-dir, hero.mp4 (H.264), hero.webm
(VP9), hero-first.jpg (first frame) and hero-last.png (full final state, the poster).
1200 x 900 frames, 24 fps; ffmpeg must be on the PATH.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageDraw

import style
from style import ACCENT, ACCENT_INK, ACCENT_TINT, HAIR, HATE, HATE_INK, INK, INK_2, PAPER, PAPER_2

W, H, FPS = 1200, 900, 24

# The lines, in the order they appear (text as stored in examples.json, already masked).
# CONDA test lines (Weld et al., 2021; Kaggle "Dota 2 Matches" chat logs, CC BY-SA 4.0).
LINES = [
    "stupid mid!",          # true Hate, both models agree (an insult the word should flag)
    "ez ez f*cking ez",     # true Flaming: baseline says Hate, adversarial head fixes it
    "im russian",           # true Non-toxic: both flag it as Hate
    "NO WARD",              # true Non-toxic: baseline says Hate, adversarial head fixes it
    "ez f*cking invo",      # true Hate: adversarial head now misses it (Flaming)
    "stop trash talking",   # true Non-toxic: both flag it as Hate
    "oh sorry",             # true Non-toxic: adversarial head adds a false Hate flag
    "that was dumb",        # true Non-toxic: both flag it as Hate
]

# Layout (pixels in the 1200 x 900 frame). The bottom ~19% stays empty for the site tile.
PANEL = (60, 74, 1140, 584)
HEAD_BOTTOM = 118
ROW_TOP, ROW_PITCH = 120, 57
X_SPEAKER, X_MESSAGE = 84, 186
X_GOLD, X_BASE, X_ADV = 694, 846, 1016
CHIP_W, CHIP_H = 132, 34
MARK_DX = 82
BAND_LABEL_Y, BAND_TOP, BAND_BOTTOM = 614, 626, 726
BOXES = [(60, 400), (430, 770), (800, 1140)]

# Timeline (seconds).
T_FIRST, T_PITCH = 0.6, 1.05
D_TEXT, D_LINE, D_GOLD, D_BASE, D_ADV = 0.0, 0.25, 0.32, 0.48, 0.82
T_BAND = T_FIRST + 7 * T_PITCH + 1.3
T_HOLD_END = T_BAND + 0.85 + 2.2
T_FADE = 0.7
DURATION = T_HOLD_END + T_FADE + 0.35

CLASS_WORD = {"hate": "HATE", "flaming": "FLAMING", "ok": "OK"}
GOLD_WORD = {"hate": "HATE", "flaming": "FLAMING", "ok": "NON-TOXIC"}


def ease(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def ease_back(t: float) -> float:
    """Overshoots a little, for chips that pop in."""
    t = min(1.0, max(0.0, t))
    c = 1.6
    return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2


# ------------------------------------------------------------------ sprites

@dataclass
class Sprite:
    image: Image.Image            # RGBA
    pos: Tuple[int, int]          # top-left in the frame
    start: float                  # appears at
    fade: float = 0.25
    rise: int = 0                 # px it slides up while fading in
    pop: bool = False             # scale in from the centre
    wipe: bool = False            # reveal left to right (underlines)

    def __post_init__(self):
        self.pos = (round(self.pos[0]), round(self.pos[1]))

    def draw(self, frame: Image.Image, t: float) -> None:
        if t < self.start:
            return
        p = (t - self.start) / self.fade if self.fade else 1.0
        if p >= 1.0:
            frame.paste(self.image, self.pos, self.image)
            return
        img, (x, y) = self.image, self.pos
        if self.wipe:
            w = max(1, round(img.width * ease(p)))
            img = img.crop((0, 0, w, img.height))
            frame.paste(img, (x, y), img)
            return
        a = ease(p)
        if self.pop:
            s = 0.6 + 0.4 * ease_back(p)
            nw, nh = max(1, round(img.width * s)), max(1, round(img.height * s))
            img = img.resize((nw, nh), Image.Resampling.BICUBIC)
            x += (self.image.width - nw) // 2
            y += (self.image.height - nh) // 2
        if self.rise:
            y += round((1 - a) * self.rise)
        alpha = img.getchannel("A").point(lambda v: round(v * a))
        frame.paste(img, (x, y), alpha)


def text_sprite(text: str, fc: style.Face, color, tracking: float = 0.0, pad: int = 4):
    """RGBA sprite of one line of text; returns (image, dx, baseline_dy)."""
    w = int(fc.width(text, tracking)) + 2 * pad
    asc = round(fc.size * 1.1)
    h = int(fc.size * 1.5) + 2 * pad
    mask = Image.new("L", (w, h), 0)
    style.draw_text(ImageDraw.Draw(mask), (pad, pad + asc), text, fc, fill=255, tracking=tracking)
    img = Image.new("RGBA", (w, h), color + (0,))
    img.putalpha(mask)
    return img, -pad, -(pad + asc)


def mark_sprite(ok: bool, size: int = 18) -> Image.Image:
    s = 4
    mask = Image.new("L", (size * s + 8 * s, size * s + 8 * s), 0)
    d = ImageDraw.Draw(mask)
    c = (mask.width / 2, mask.height / 2)
    if ok:
        style.check_mark(d, c, size * s, 255, width=3 * s)
    else:
        style.cross_mark(d, (c[0], c[1]), size * s * 0.78, 255, width=3 * s)
    mask = mask.resize((mask.width // s, mask.height // s), Image.Resampling.LANCZOS)
    img = Image.new("RGBA", mask.size, (ACCENT_INK if ok else HATE_INK) + (0,))
    img.putalpha(mask)
    return img


def chip_sprite(cls: str) -> Image.Image:
    """Verdict chip with a hard ink shadow down-left: red = Hate, grey = Flaming, paper = OK."""
    sh = 3
    img = Image.new("RGBA", (CHIP_W + sh + 1, CHIP_H + sh + 1), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    fill, fg = {"hate": (HATE, PAPER), "flaming": (INK_2, PAPER), "ok": (PAPER, INK)}[cls]
    d.rectangle([0, sh, CHIP_W - 1, CHIP_H - 1 + sh], fill=INK + (255,))
    d.rectangle([sh, 0, CHIP_W - 1 + sh, CHIP_H - 1], fill=fill + (255,), outline=INK + (255,), width=2)
    fc = style.face("mono", 600, 15)
    style.draw_text(d, (sh + CHIP_W / 2, CHIP_H / 2), CLASS_WORD[cls], fc, fill=fg, anchor="mm", tracking=1.6)
    return img


FIXED_TINT = ACCENT_TINT                                  # the adversarial head fixed the line
BROKE_TINT = style.mix(HATE, PAPER_2, 0.84)               # the adversarial head got it wrong


def tint_sprite(y0: int, y1: int, color) -> Image.Image:
    return Image.new("RGBA", (PANEL[2] - PANEL[0] - 4, y1 - y0), color + (255,))


def box_sprite(lbl: str, big: List[Tuple[str, tuple]], sub: str) -> Image.Image:
    """Stat box: mono label, big value (coloured runs), small note; hard shadow down-left."""
    x1 = BOXES[0][1] - BOXES[0][0]
    h = BAND_BOTTOM - BAND_TOP
    sh = 4
    img = Image.new("RGBA", (x1 + sh + 1, h + sh + 1), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([0, sh, x1 - 1, h - 1 + sh], fill=INK + (255,))
    d.rectangle([sh, 0, x1 - 1 + sh, h - 1], fill=PAPER + (255,), outline=INK + (255,), width=2)
    style.label(d, (sh + 16, 27), lbl, size=12, fill=INK)
    fc = style.face("sans", 600, 30)
    x = sh + 16
    for txt, col in big:
        x += style.draw_text(d, (x, 66), txt, fc, fill=col)
    style.draw_text(d, (sh + 16, 88), sub, style.face("sans", 400, 14.5), fill=INK_2)
    return img


# ------------------------------------------------------------------ scene

def speaker_tag(spk: dict) -> str:
    side = "ALLY" if spk["team"] == 0 else "ENEMY"
    return f"{side} {spk['slot'] % 5 + 1}"


def word_spans(text: str, targets: List[str]) -> List[Tuple[int, int]]:
    """Character spans of the words that are a targeted word, punctuation aside.

    examples.json lists targeted words by substring ("f*cking" contains "f*ck"), but the
    methods match token ids, and "f*cking" is its own vocabulary entry: it is not underlined.
    """
    spans, pos = [], 0
    wanted = {t.lower() for t in targets}
    for word in text.split(" "):
        start, end = pos, pos + len(word)
        if word.lower().strip(".,!?;:'\"") in wanted:
            spans.append((start, end))
        pos = end + 1
    return spans


def build(summary: dict, examples: dict):
    base = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(base)

    # Header above the panel.
    style.label(d, (PANEL[0], 50), "Held-out test lines · saved predictions", size=13, fill=INK)
    style.label(d, (PANEL[2], 50), "8 lines, different matches · profanity masked", size=12, fill=INK_2,
                anchor="rs")

    # Panel with a hard shadow, column heads and faint row rules.
    style.shadow_box(d, PANEL, fill=PAPER_2, width=2, shadow=6)
    head_y = (PANEL[1] + HEAD_BOTTOM) // 2
    style.label(d, (X_SPEAKER, head_y), "Player", size=11.5, fill=INK_2, anchor="lm")
    style.label(d, (X_MESSAGE, head_y), "Message", size=11.5, fill=INK_2, anchor="lm")
    # "targeted word" key: a short green underline sample
    kx = X_MESSAGE + 86
    d.rectangle([kx, head_y + 3, kx + 26, head_y + 6], fill=ACCENT)
    style.label(d, (kx + 34, head_y), "= targeted word", size=11.5, fill=INK_2, anchor="lm")
    style.label(d, (X_GOLD, head_y), "True label", size=11.5, fill=INK_2, anchor="mm")
    style.label(d, (X_BASE, head_y), "Baseline", size=11.5, fill=INK, anchor="mm", weight=600)
    style.label(d, (X_ADV, head_y), "Adv. head", size=11.5, fill=INK, anchor="mm", weight=600)
    d.line([PANEL[0] + 2, HEAD_BOTTOM, PANEL[2] - 2, HEAD_BOTTOM], fill=INK, width=2)
    for i in range(1, len(LINES)):
        y = ROW_TOP + i * ROW_PITCH - 1
        d.line([PANEL[0] + 14, y, PANEL[2] - 14, y], fill=HAIR, width=1)

    sprites: List[Sprite] = []
    msg_fc = style.face("sans", 500, 30)
    spk_fc = style.face("mono", 500, 13)
    gold_fc = style.face("mono", 500, 13)
    for i, text in enumerate(LINES):
        ex = style.example_by_text(examples, text)
        t0 = T_FIRST + i * T_PITCH
        top = ROW_TOP + i * ROW_PITCH
        cy = top + ROW_PITCH // 2 - 1
        base_cls = ex["predictions"]["baseline"]["label"]
        adv_cls = ex["predictions"]["adversarial"]["label"]
        gold = ex["gold"]

        if base_cls != adv_cls:   # the models disagree: green if the head fixed it, red if it broke it
            color = FIXED_TINT if adv_cls == gold else BROKE_TINT
            sprites.append(Sprite(tint_sprite(top, top + ROW_PITCH - 1, color), (PANEL[0] + 2, top), t0 + D_ADV, 0.35))

        img, dx, dy = text_sprite(speaker_tag(ex["speaker"]), spk_fc, INK_2, tracking=1.2)
        sprites.append(Sprite(img, (X_SPEAKER + dx, round(cy + spk_fc.cap / 2 + dy)), t0 + D_TEXT, 0.3, rise=10))
        base_y = round(cy + msg_fc.cap / 2)
        img, dx, dy = text_sprite(text, msg_fc, INK)
        sprites.append(Sprite(img, (X_MESSAGE + dx, base_y + dy), t0 + D_TEXT, 0.3, rise=10))
        for a, b in word_spans(text, ex["targeted_words"]):
            x0 = X_MESSAGE + msg_fc.width(text[:a])
            x1 = X_MESSAGE + msg_fc.width(text[:b])
            ul = Image.new("RGBA", (round(x1 - x0), 5), ACCENT + (255,))
            sprites.append(Sprite(ul, (round(x0), base_y + 7), t0 + D_LINE, 0.3, wipe=True))
        img, dx, dy = text_sprite(GOLD_WORD[gold], gold_fc, INK_2, tracking=1.2)
        gx = X_GOLD - (img.width + 2 * dx) // 2
        sprites.append(Sprite(img, (gx + dx, round(cy + gold_fc.cap / 2 + dy)), t0 + D_GOLD, 0.3, rise=6))
        for cls, xc, delay in ((base_cls, X_BASE, D_BASE), (adv_cls, X_ADV, D_ADV)):
            chip = chip_sprite(cls)
            sprites.append(Sprite(chip, (xc - CHIP_W // 2 - 3, cy - CHIP_H // 2), t0 + delay, 0.28, pop=True))
            mk = mark_sprite(cls == gold)
            sprites.append(Sprite(mk, (xc + MARK_DX - mk.width // 2, cy - mk.height // 2), t0 + delay + 0.15, 0.2,
                                  pop=True))

    # Summary band: the adversarial head against the baseline on the same test lines.
    r = summary["robustness"]
    shap = summary["shap_mean_impact"]
    key = style.word_keys(summary)       # masked word -> summary.json key
    f1c, macro = r["per_class_f1"], r["macro_f1"]
    flags = r["wrong_hate_flags_on_nontoxic_lines"]
    chg = r["changes_vs_baseline"]["adversarial"]
    arrow = " → "
    img, dx, dy = text_sprite("Adversarial head vs baseline · same held-out test set".upper(),
                              style.face("mono", 500, 13), INK, tracking=1.56)
    sprites.append(Sprite(img, (BOXES[0][0] + dx, BAND_LABEL_Y + dy), T_BAND, 0.3, rise=8))
    boxes = [
        ("SHAP reliance on f*ck",
         [(style.f2(shap['baseline'][key['f*ck']]), INK), (arrow, INK),
          (style.f2(shap['adversarial'][key['f*ck']]), ACCENT_INK)],
         f"sh*t {style.f2(shap['baseline'][key['sh*t']])}{arrow}{style.f2(shap['adversarial'][key['sh*t']])}"
         f" · lower = less reliance"),
        ("Non-toxic lines flagged hate",
         [(f"{flags['baseline']}", INK), (arrow, INK), (f"{flags['adversarial']}", HATE_INK)],
         f"of {chg['changed']} changed lines: {chg['fixed']} fixed, {chg['broke']} broken"),
        ("Flaming F1 (taunts)",
         [(style.f2(f1c['baseline']['flaming']), INK), (arrow, INK),
          (style.f2(f1c['adversarial']['flaming']), ACCENT_INK)],
         f"macro F1 {style.f2(macro['baseline'])}{arrow}{style.f2(macro['adversarial'])}"),
    ]
    for k, ((x0, _), (lbl, big, sub)) in enumerate(zip(BOXES, boxes)):
        sprites.append(Sprite(box_sprite(lbl, big, sub), (x0 - 4, BAND_TOP), T_BAND + 0.15 + 0.2 * k, 0.32, rise=12))
    return base, sprites


def render_frames(base: Image.Image, sprites: List[Sprite]):
    n = round(DURATION * FPS)
    full_end = T_HOLD_END
    for k in range(n):
        t = k / FPS
        frame = base.copy()
        if t < full_end + T_FADE:
            for s in sprites:
                s.draw(frame, min(t, full_end))
            if t > full_end:
                frame = Image.blend(frame, base, ease((t - full_end) / T_FADE))
        yield k, t, frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    style.common_args(parser, examples=True)
    parser.add_argument("--gif-width", type=int, default=720)
    parser.add_argument("--gif-fps", type=int, default=12)
    parser.add_argument("--frames-dir", type=Path, default=None, help="keep the PNG frames here")
    parser.add_argument("--preview", type=float, nargs="+", default=None,
                        help="only save the frames at these times (s) to --out-dir as hero-t<time>.png")
    args = parser.parse_args(argv)
    style.need_ffmpeg()
    style.set_font_dir(args.font_dir)
    summary, examples = style.load_json(args.summary), style.load_json(args.examples)

    base, sprites = build(summary, examples)
    if args.preview:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        want = {round(t * FPS) for t in args.preview}
        for k, t, frame in render_frames(base, sprites):
            if k in want:
                frame.save(args.out_dir / f"hero-t{t:05.2f}.png")
        return
    tmp = Path(tempfile.mkdtemp(prefix="hero_")) if args.frames_dir is None else args.frames_dir
    tmp.mkdir(parents=True, exist_ok=True)
    poster_t = (T_BAND + 0.85 + T_HOLD_END) / 2
    first = last = None
    try:
        for k, t, frame in render_frames(base, sprites):
            frame.save(tmp / f"{k:04d}.png", compress_level=1)
            if k == 0:
                first = frame
            if last is None and t >= poster_t:
                last = frame
        pattern = str(tmp / "%04d.png")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        style.encode_gif(pattern, FPS, args.out_dir / "hero.gif", args.gif_width, args.gif_fps)
        written = [args.out_dir / "hero.gif"]
        if args.site_dir:
            args.site_dir.mkdir(parents=True, exist_ok=True)
            style.encode_mp4(pattern, FPS, args.site_dir / "hero.mp4", crf=22)
            style.encode_webm(pattern, FPS, args.site_dir / "hero.webm", crf=36)
            first.save(args.site_dir / "hero-first.jpg", quality=88, optimize=True, progressive=True)
            last.save(args.site_dir / "hero-last.png", optimize=True)
            written += [args.site_dir / f for f in ("hero.mp4", "hero.webm", "hero-first.jpg", "hero-last.png")]
    finally:
        if args.frames_dir is None:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"{round(DURATION * FPS)} frames, {DURATION:.2f} s at {FPS} fps")
    for p in written:
        print(f"-> {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
