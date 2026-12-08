# Figure scripts

Every figure and animation in `docs/figures/` is made by a script in this folder:

| script | output | what it shows |
|---|---|---|
| `hero.py` | `hero.gif` (+ `hero.mp4`, `hero.webm`, `hero-first.jpg`, `hero-last.png` with `--site-dir`) | eight held-out chat lines with the saved verdicts of the baseline and the adversarial head, then three summary numbers |
| `pipeline.py` | `pipeline.png` (+ `pipeline.svg`) | the classifier and where each debiasing term acts |
| `explainer.py` | `explainer.png` | which training lines each method pushes on: right or wrong, with or without a trigger word |
| `shap_shift.py` | `shap-shift.png` | change in SHAP reliance on each targeted word |
| `f1_class.py` | `f1-class.png` | F1 per class, all models on the same test lines |
| `f1_word.py` | `f1-word.png` | macro F1 on the lines that contain each word |
| `dataset.py` | `dataset.png` | CONDA at a glance, and one model input |
| `methods.py` | `methods.gif` (+ `methods.mp4`, `methods.webm`, `methods-poster.jpg`) | schematic animation of the three training terms |

`scripts/figures/make_all.sh [site-dir]` runs them all.

## Inputs

- **Numbers:** they come from `results/summary.json`.
- **Chat lines:** they come from `results/examples.json`. Each is a short CONDA line, and the scripts find them by their text.
- **Profanity:** it is masked in the inputs. `style.check_public()` refuses to draw any string that looks unmasked.

## Requirements

- **Python 3.9+** with matplotlib, Pillow, numpy and fontTools.
- **`dataset.py`** draws real WordPiece tokens when `transformers` and the bert-base-uncased tokenizer files are available offline. Without them it shows whole words.
- **ffmpeg** is needed for the animations.

## Fonts

The figures use the portfolio's fonts: Geist and Geist Mono (400/500/600) and Instrument Serif Italic. All are under the SIL Open Font License.

- **Where to get them:** Geist and Geist Mono from [vercel/geist-font](https://github.com/vercel/geist-font), Instrument Serif from [Google Fonts](https://fonts.google.com/specimen/Instrument+Serif). The scripts want one static file per weight: rename the static Regular / Medium / SemiBold files to `-400` / `-500` / `-600`, or cut them from the variable font with `fonttools varLib.instancer <variable Geist .ttf> wght=500 -o Geist-500.ttf` (fontTools comes with matplotlib). The figures in `docs/figures` were drawn with Geist 1.800 and Geist Mono 1.701; other versions can shift a few pixels.
- **Where to put them:** pass `--font-dir` or set `FIG_FONT_DIR` to a folder holding `Geist-{400,500,600}.ttf`, `GeistMono-{400,500,600}.ttf` and `InstrumentSerif-Italic.ttf`.
- **If they are missing:** the scripts fall back to DejaVu, which ships with matplotlib, and print a warning.

## Licences of the quoted chat lines

Chat lines are quoted from the CONDA dataset (Weld et al., 2021), built on the Kaggle "Dota 2 Matches" logs (CC BY-SA 4.0). Profanity is masked. The quoted lines remain under CC BY-SA 4.0.
