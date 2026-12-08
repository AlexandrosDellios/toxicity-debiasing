"""Shared look and helpers for the figures in docs/figures ("Lab Poster" style).

Warm paper, ink lines, hard offset shadows (down-left), one toxic-green accent, Geist for
text and Geist Mono for small uppercase labels. Every script in this folder imports it.

Inputs, shared by all scripts:
    --summary    results/summary.json   (numbers: F1 tables, SHAP means, dataset counts)
    --examples   results/examples.json  (a few masked CONDA test lines with saved predictions)
    --font-dir   folder with Geist-{400,500,600}.ttf, GeistMono-{400,500,600}.ttf,
                 InstrumentSerif-Italic.ttf (default: $FIG_FONT_DIR, else scripts/figures/fonts).
                 Missing files fall back to DejaVu (ships with matplotlib), so the scripts
                 always run; the published figures use the Geist files.

Profanity is masked everywhere ("sh*t", "f*ck"); check_public() refuses a string that
looks unmasked, and every drawing helper calls it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "docs" / "figures"
DEFAULT_SUMMARY = REPO / "results" / "summary.json"
DEFAULT_EXAMPLES = REPO / "results" / "examples.json"
DEFAULT_FONT_DIR = Path(os.environ.get("FIG_FONT_DIR", str(Path(__file__).resolve().parent / "fonts")))

# ------------------------------------------------------------------ palette

PAPER = (244, 239, 230)       # #F4EFE6
PAPER_2 = (235, 228, 216)     # #EBE4D8
INK = (21, 20, 18)            # #151412
INK_2 = (94, 88, 80)          # #5E5850
HAIR = (214, 205, 190)        # hairlines on paper-2
FAINT = (178, 170, 158)       # ghost marks, things to come
ACCENT = (123, 174, 47)       # #7BAE2F toxic green: fills, underlines
ACCENT_INK = (69, 106, 19)    # #456A13 green dark enough for text on paper
ACCENT_TINT = (224, 233, 204) # very light green: rows that changed
HATE = (200, 69, 58)          # #C8453A muted red: "flagged as Hate & Harassment"
HATE_INK = (160, 46, 37)      # the same red for text on paper

METHOD_COLORS = {             # one colour per model in the charts
    "baseline": INK_2,
    "token_penalty": INK,
    "explanation_reg": (170, 160, 146),
    "adversarial": ACCENT,
}
METHOD_SHORT = {
    "baseline": "Baseline",
    "token_penalty": "Token penalty",
    "explanation_reg": "Explanation reg.",
    "adversarial": "Adversarial head",
}


def hex_color(rgb) -> str:
    return "#%02X%02X%02X" % tuple(rgb[:3])


def mix(a, b, t: float):
    """Blend colour a toward b by t (0 = a, 1 = b)."""
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


# ------------------------------------------------------------------ inputs

def load_json(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        sys.exit(f"error: {path} not found (pass the right file with --summary / --examples)")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def common_args(parser, examples: bool = False, site: bool = True) -> None:
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="summary.json (numbers)")
    if examples:
        parser.add_argument("--examples", type=Path, default=DEFAULT_EXAMPLES, help="examples.json (chat lines)")
    parser.add_argument("--font-dir", type=Path, default=DEFAULT_FONT_DIR, help="folder with the Geist .ttf files")
    parser.add_argument("--out-dir", type=Path, default=FIGURES, help="README copy (default docs/figures)")
    if site:
        parser.add_argument("--site-dir", type=Path, default=None, help="also write the site versions here")


def example_by_text(examples: dict, text: str) -> dict:
    for ex in examples["examples"]:
        if ex["text"] == text:
            return ex
    sys.exit(f"error: no example with text {text!r} in examples.json")


def word_keys(summary: dict) -> dict:
    """Masked display word ("sh*t") -> the key summary.json uses for it. The published file is
    keyed by the masked words; a local file written with `--plain-keys` maps plain keys to the
    masked forms in `display_words`. Scripts name words by their masked form only."""
    return {shown: key for key, shown in summary["display_words"].items()}


def f2(x: float) -> str:
    """0.6190 -> '0.62'."""
    return f"{x:.2f}"


def signed(x: float, digits: int = 2) -> str:
    s = f"{x:+.{digits}f}"
    return s.replace("-", "−")


def thousands(n: int) -> str:
    return f"{n:,}"


# ------------------------------------------------------------------ masking guard

# Common profanity, stored ROT13-encoded so this file holds none in plain text. A figure
# string that contains one of these unmasked (as a substring, any case) is refused.
_BLOCKLIST_ROT13 = ("shpx", "fuvg", "ovgpu", "phag", "nffubyr", "juber", "qvpxurnq", "onfgneq", "chffl")


@lru_cache(maxsize=1)
def _blocklist() -> Tuple[str, ...]:
    import codecs
    return tuple(codecs.decode(w, "rot13") for w in _BLOCKLIST_ROT13)


def check_public(text: str) -> str:
    """Raise if text contains unmasked profanity; return it unchanged otherwise."""
    low = (text or "").lower()
    for w in _blocklist():
        if w in low:
            raise ValueError("unmasked profanity in figure text (mask it, e.g. 'sh*t')")
    return text


# ------------------------------------------------------------------ fonts

_DEJAVU = None


def _dejavu_dir() -> Path:
    global _DEJAVU
    if _DEJAVU is None:
        import matplotlib
        _DEJAVU = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return _DEJAVU


FONT_FILES = {
    ("sans", 400): "Geist-400.ttf", ("sans", 500): "Geist-500.ttf", ("sans", 600): "Geist-600.ttf",
    ("mono", 400): "GeistMono-400.ttf", ("mono", 500): "GeistMono-500.ttf", ("mono", 600): "GeistMono-600.ttf",
    ("serif", 400): "InstrumentSerif-Italic.ttf",
}
FALLBACK_FILES = {
    "sans": ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
    "mono": ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf"),
    "serif": ("DejaVuSerif-Italic.ttf", "DejaVuSerif-BoldItalic.ttf"),
}

_font_dir: Path = DEFAULT_FONT_DIR
_warned = False


def set_font_dir(path: Optional[Path]) -> None:
    global _font_dir
    if path:
        _font_dir = Path(path)


def font_file(family: str, weight: int) -> Path:
    """The site font file, or a DejaVu fallback (with one warning) if it is missing."""
    global _warned
    p = _font_dir / FONT_FILES[(family, weight)]
    if p.exists():
        return p
    if not _warned:
        print(f"warning: {p} not found; using DejaVu (pass --font-dir)", file=sys.stderr)
        _warned = True
    regular, bold = FALLBACK_FILES[family]
    return _dejavu_dir() / (bold if weight >= 600 else regular)


@lru_cache(maxsize=None)
def _cmap(path: str) -> frozenset:
    from fontTools.ttLib import TTFont
    return frozenset(TTFont(path, lazy=True).getBestCmap().keys())


class Face:
    """A font at one size, with a per-glyph fallback to DejaVu for arrows, Greek, ticks."""

    def __init__(self, family: str, weight: int, size: float):
        self.family, self.weight, self.size = family, weight, size
        path = font_file(family, weight)
        self.font = ImageFont.truetype(str(path), round(size))
        self.cmap = _cmap(str(path))
        fb = _dejavu_dir() / ("DejaVuSans-Bold.ttf" if weight >= 600 else "DejaVuSans.ttf")
        self.fallback = ImageFont.truetype(str(fb), round(size * 0.92))
        top, bottom = self.font.getbbox("H")[1], self.font.getbbox("H")[3]
        self.cap = bottom - top

    def runs(self, text: str) -> List[Tuple[str, ImageFont.FreeTypeFont]]:
        out: List[Tuple[str, ImageFont.FreeTypeFont]] = []
        for ch in text:
            f = self.font if (ord(ch) in self.cmap or ch == " ") else self.fallback
            if out and out[-1][1] is f:
                out[-1] = (out[-1][0] + ch, f)
            else:
                out.append((ch, f))
        return out

    def width(self, text: str, tracking: float = 0.0) -> float:
        if tracking:
            return sum(self._glyph_len(c) for c in text) + tracking * max(0, len(text) - 1)
        return sum(f.getlength(s) for s, f in self.runs(text))

    def _glyph_len(self, ch: str) -> float:
        f = self.font if (ord(ch) in self.cmap or ch == " ") else self.fallback
        return f.getlength(ch)


@lru_cache(maxsize=None)
def face(family: str, weight: int, size: float) -> Face:
    return Face(family, weight, size)


def draw_text(draw: ImageDraw.ImageDraw, xy, text: str, fc: Face, fill=INK, anchor: str = "ls",
              tracking: float = 0.0) -> float:
    """Draw one line. anchor: [l|m|r] + [s (baseline) | m (middle of capitals) | t (cap top)].
    Returns the drawn width."""
    check_public(text)
    x, y = xy
    w = fc.width(text, tracking)
    h, v = anchor[0], anchor[1]
    if h == "m":
        x -= w / 2
    elif h == "r":
        x -= w
    if v == "m":
        y += fc.cap / 2
    elif v == "t":
        y += fc.cap
    if tracking:
        for ch in text:
            f = fc.font if (ord(ch) in fc.cmap or ch == " ") else fc.fallback
            draw.text((x, y), ch, font=f, fill=fill, anchor="ls")
            x += f.getlength(ch) + tracking
    else:
        for s, f in fc.runs(text):
            draw.text((x, y), s, font=f, fill=fill, anchor="ls")
            x += f.getlength(s)
    return w


def label(draw, xy, text: str, size: float = 13, fill=INK, anchor: str = "ls", weight: int = 500,
          tracking: Optional[float] = None) -> float:
    """Mono uppercase label with letter-spacing (the site's small caps style)."""
    fc = face("mono", weight, size)
    return draw_text(draw, xy, text.upper(), fc, fill, anchor, size * 0.12 if tracking is None else tracking)


def wrap(text: str, fc: Face, max_w: float) -> List[str]:
    words, lines, cur = [w for w in text.split(" ") if w], [], ""   # keeps no-break spaces
    for w in words:
        trial = (cur + " " + w).strip()
        if fc.width(trial) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


# ------------------------------------------------------------------ boxes

def shadow_box(draw, box, fill=PAPER, outline=INK, width: int = 2, shadow: int = 4, shadow_fill=INK,
               dash: bool = False) -> None:
    """A box with a hard ink shadow offset down-left (the site's print shadow)."""
    x0, y0, x1, y1 = box
    if shadow:
        draw.rectangle([x0 - shadow, y0 + shadow, x1 - shadow, y1 + shadow], fill=shadow_fill)
    draw.rectangle([x0, y0, x1, y1], fill=fill)
    if dash:
        dashed_rect(draw, box, outline, width)
    elif outline is not None:
        draw.rectangle([x0, y0, x1, y1], outline=outline, width=width)


def dashed_line(draw, p0, p1, fill=INK, width: int = 2, dash: float = 8, gap: float = 6) -> None:
    import math
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length == 0:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    pos = 0.0
    while pos < length:
        end = min(length, pos + dash)
        draw.line([x0 + ux * pos, y0 + uy * pos, x0 + ux * end, y0 + uy * end], fill=fill, width=width)
        pos = end + gap


def dashed_rect(draw, box, fill=INK, width: int = 2, dash: float = 8, gap: float = 6) -> None:
    x0, y0, x1, y1 = box
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        dashed_line(draw, a, b, fill, width, dash, gap)


def arrow_head(draw, tip, direction, size: float = 10, fill=INK) -> None:
    """Filled triangular head at tip pointing along direction (dx, dy)."""
    import math
    dx, dy = direction
    n = math.hypot(dx, dy) or 1.0
    dx, dy = dx / n, dy / n
    px, py = -dy, dx
    x, y = tip
    base = (x - dx * size, y - dy * size)
    draw.polygon([(x, y), (base[0] + px * size * 0.5, base[1] + py * size * 0.5),
                  (base[0] - px * size * 0.5, base[1] - py * size * 0.5)], fill=fill)


def check_mark(draw, center, size: float, fill, width: int = 3) -> None:
    x, y = center
    s = size / 2
    draw.line([(x - s, y), (x - s * 0.3, y + s * 0.7), (x + s, y - s * 0.75)], fill=fill, width=width, joint="curve")


def cross_mark(draw, center, size: float, fill, width: int = 3) -> None:
    x, y = center
    s = size / 2
    draw.line([(x - s, y - s), (x + s, y + s)], fill=fill, width=width)
    draw.line([(x - s, y + s), (x + s, y - s)], fill=fill, width=width)


def supersample(width: int, height: int, scale: int = 2, color=PAPER) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (width * scale, height * scale), color)
    return img, ImageDraw.Draw(img)


def downsample(img: Image.Image, scale: int) -> Image.Image:
    if scale == 1:
        return img
    return img.resize((img.width // scale, img.height // scale), Image.Resampling.LANCZOS)


# ------------------------------------------------------------------ matplotlib

def matplotlib_style() -> None:
    """Charts on paper, ink axes, Geist text (DejaVu fills in missing glyphs)."""
    import logging
    import matplotlib
    from matplotlib import font_manager
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # DejaVu has no 600 weight
    names = []
    for fam, w in (("sans", 400), ("sans", 500), ("sans", 600), ("mono", 400), ("mono", 500), ("mono", 600)):
        p = font_file(fam, w)
        font_manager.fontManager.addfont(str(p))
        names.append(font_manager.FontProperties(fname=str(p)).get_name())
    matplotlib.rcParams.update({
        "font.family": [names[0], "DejaVu Sans"],
        "font.size": 12,
        "figure.facecolor": hex_color(PAPER), "axes.facecolor": hex_color(PAPER),
        "savefig.facecolor": hex_color(PAPER),
        "axes.edgecolor": hex_color(INK), "axes.labelcolor": hex_color(INK),
        "axes.linewidth": 1.2,
        "xtick.color": hex_color(INK), "ytick.color": hex_color(INK), "text.color": hex_color(INK),
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": hex_color(PAPER_2), "grid.linewidth": 1.0,
        "svg.fonttype": "none",
    })


def mono_name() -> str:
    from matplotlib import font_manager
    p = font_file("mono", 500)
    font_manager.fontManager.addfont(str(p))
    return font_manager.FontProperties(fname=str(p)).get_name()


# ------------------------------------------------------------------ output

def save_png(img: Image.Image, name: str, out_dir: Path, site_dir: Optional[Path]) -> List[Path]:
    """Write name.png to the README folder and, if given, the site folder."""
    written = []
    for d in [out_dir] + ([site_dir] if site_dir else []):
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{name}.png"
        img.save(p, optimize=True)
        written.append(p)
    return written


def need_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        sys.exit("error: ffmpeg is needed to encode the animation (brew install ffmpeg)")
    return exe


def ffmpeg(*args: str) -> None:
    subprocess.run([need_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


# 4:2:0 YUV tagged BT.709 throughout (PNG frames carry no colour tags of their own).
TO_YUV = ("scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
          "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709")
BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]


def encode_mp4(pattern: str, fps: int, out: Path, crf: int = 22) -> None:
    ffmpeg("-framerate", str(fps), "-i", pattern, "-vf", TO_YUV, "-c:v", "libx264", "-preset", "slow",
           "-crf", str(crf), "-profile:v", "high", *BT709, "-movflags", "+faststart", "-an", str(out))


def encode_webm(pattern: str, fps: int, out: Path, crf: int = 36) -> None:
    log = str(out.with_suffix("")) + "-vp9pass"
    common = ["-framerate", str(fps), "-i", pattern, "-vf", TO_YUV, "-c:v", "libvpx-vp9", "-b:v", "0",
              "-crf", str(crf), "-row-mt", "1", "-deadline", "good", *BT709, "-an", "-passlogfile", log]
    ffmpeg(*common, "-pass", "1", "-cpu-used", "4", "-f", "null", "-")
    ffmpeg(*common, "-pass", "2", "-cpu-used", "1", str(out))
    for p in Path(log).parent.glob(Path(log).name + "*"):
        p.unlink()


def encode_gif(pattern: str, fps: int, out: Path, width: int = 720, gif_fps: int = 12,
               colors: int = 128) -> None:
    graph = (f"fps={gif_fps},scale={width}:-2:flags=lanczos,split[a][b];"
             f"[a]palettegen=max_colors={colors}:stats_mode=full[p];"
             "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle")
    ffmpeg("-framerate", str(fps), "-i", pattern, "-vf", graph, "-loop", "0", str(out))


# ------------------------------------------------------------------ 2x canvas for PIL figures

class Canvas:
    """Draw in design pixels on a k-times larger image, then downsample (clean diagonals)."""

    def __init__(self, width: int, height: int, k: int = 2, bg=PAPER):
        self.w, self.h, self.k = width, height, k
        self.img = Image.new("RGB", (width * k, height * k), bg)
        self.d = ImageDraw.Draw(self.img)

    def _b(self, box):
        return [v * self.k for v in box]

    def rect(self, box, fill=None, outline=None, width: float = 1.5, radius: float = 0) -> None:
        b = self._b(box)
        if radius:
            self.d.rounded_rectangle(b, radius * self.k, fill=fill, outline=outline,
                                     width=max(1, round(width * self.k)) if outline else 0)
        else:
            self.d.rectangle(b, fill=fill, outline=outline, width=max(1, round(width * self.k)) if outline else 0)

    def box(self, box, fill=PAPER, outline=INK, width: float = 1.5, shadow: float = 4, shadow_fill=INK,
            dash: bool = False) -> None:
        x0, y0, x1, y1 = box
        if shadow:
            self.rect((x0 - shadow, y0 + shadow, x1 - shadow, y1 + shadow), fill=shadow_fill)
        self.rect(box, fill=fill)
        if dash:
            dashed_rect(self.d, self._b(box), outline, round(width * self.k), 7 * self.k, 5 * self.k)
        elif outline is not None:
            self.rect(box, outline=outline, width=width)

    def face(self, family: str, weight: int, size: float) -> Face:
        return face(family, weight, size * self.k)

    def width(self, s: str, family="sans", weight=400, size=16, tracking: float = 0) -> float:
        return self.face(family, weight, size).width(s, tracking * self.k) / self.k

    def text(self, xy, s: str, family="sans", weight=400, size=16, fill=INK, anchor="ls", tracking: float = 0) -> float:
        fc = self.face(family, weight, size)
        return draw_text(self.d, (xy[0] * self.k, xy[1] * self.k), s, fc, fill, anchor, tracking * self.k) / self.k

    def label(self, xy, s: str, size=13, fill=INK, anchor="ls", weight=500, tracking: Optional[float] = None) -> float:
        tr = size * 0.12 if tracking is None else tracking
        return self.text(xy, s.upper(), "mono", weight, size, fill, anchor, tr)

    def lines(self, xy, rows: Sequence[str], step: float, **kw) -> float:
        x, y = xy
        for i, r in enumerate(rows):
            self.text((x, y + i * step), r, **kw)
        return y + (len(rows) - 1) * step

    def wrap(self, s: str, max_w: float, family="sans", weight=400, size=16) -> List[str]:
        return wrap(s, self.face(family, weight, size), max_w * self.k)

    def line(self, pts, fill=INK, width: float = 1.5, dash: Optional[Tuple[float, float]] = None) -> None:
        p = [(x * self.k, y * self.k) for x, y in pts]
        w = max(1, round(width * self.k))
        for a, b in zip(p, p[1:]):
            if dash:
                dashed_line(self.d, a, b, fill, w, dash[0] * self.k, dash[1] * self.k)
            else:
                self.d.line([a, b], fill=fill, width=w)

    def arrow(self, pts, fill=INK, width: float = 1.5, head: float = 10, dash=None) -> None:
        (xa, ya), (xb, yb) = pts[-2], pts[-1]
        n = ((xb - xa) ** 2 + (yb - ya) ** 2) ** 0.5 or 1
        short = list(pts[:-1]) + [(xb - (xb - xa) / n * head * 0.8, yb - (yb - ya) / n * head * 0.8)]
        self.line(short, fill, width, dash)
        arrow_head(self.d, (xb * self.k, yb * self.k), (xb - xa, yb - ya), head * self.k, fill)

    def check(self, center, size: float, fill=ACCENT_INK, width: float = 3) -> None:
        check_mark(self.d, (center[0] * self.k, center[1] * self.k), size * self.k, fill, round(width * self.k))

    def cross(self, center, size: float, fill=HATE_INK, width: float = 3) -> None:
        cross_mark(self.d, (center[0] * self.k, center[1] * self.k), size * self.k, fill, round(width * self.k))

    def image(self) -> Image.Image:
        return downsample(self.img, self.k)
