# Debiasing toxicity detection in gaming chat

**Can a toxicity classifier stop over-reacting to single words if we only change how it is trained?**
An EPFL EE-559 Deep Learning project (spring 2026) by a team of 3, on Ubisoft La Forge's
[ToxBuster](https://github.com/ubisoft/ubisoft-laforge-toxbuster) and the CONDA Dota 2 chat
dataset. This repository holds my part: training the ToxBuster baseline, the three debiasing
methods, and the SHAP audit that measures what the models rely on.

![Overview](docs/figures/hero.gif)

*Held-out chat lines from the CONDA dataset (Weld et al., 2021), built on the Kaggle "Dota 2
Matches" logs (CC BY-SA 4.0); profanity masked.*

> Content note: this project is about toxic language. In this repository profanity is masked
> (sh\*t, f\*ck); identity terms and mild insults are written out because they are the subject.

## The question

ToxBuster is a BERT model that reads a line of in-game chat together with the chat history
before it and labels the line **Hate & Harassment**, **Flaming** or **Non-toxic**. A SHAP audit
of the trained baseline shows that a handful of words push a line towards Hate & Harassment
almost on their own: profanity ("sh\*t", "f\*ck"), mild insults ("stupid", "dumb", "trash") and
identity terms ("russian", "gay"). That is lexical bias: "yep, i'm gay" or "stop trash talking"
get flagged as hate because of one word (in the two models whose weights survive, swapping that
word removes the flag).

The fix people reach for first is the data (relabel, rebalance, augment). We asked the opposite
question: **can the bias be removed by model-level changes alone**, same data, same labels, only
a different training objective? I implemented three, each aimed at the seven words above:

1. **Token penalty**: samples containing a targeted word count 5x in the loss, right or wrong.
2. **Explanation regularisation**: penalise the attribution the Hate logit puts on the targeted
   words, weighted by how wrong the model is.
3. **Adversarial head**: a probe tries to detect targeted words from BERT's sentence vector
   while a gradient reversal layer trains BERT to hide them.

## The result in one paragraph

Not really. In predictions the methods barely move: compared with a baseline trained on the
same data and scored on the same 12,088 test lines, per-class F1 changes by at most 0.02
(Flaming 0.601 to 0.606 / 0.613 / 0.621, macro F1 0.729 to 0.733 at most), non-toxic lines
flagged as hate rise (231 to 264-308), and only 13 of the 543 test lines that contain a targeted
word change prediction under any method. On the SHAP audit, the adversarial head lowers the
baseline's reliance on the two profanity tokens (f\*ck by 0.068 and sh\*t by 0.052 of mean
impact; the f\*ck drop, and probably the sh\*t one, is clearly larger than the audit's sampling
noise); its other shifts, "gay" and "dumb" upwards included, are within that noise. The token penalty, if anything,
raises reliance on most words. The report's headline numbers (Flaming +0.05, "gay" F1 0.81 to
0.41) partly come from a baseline scored on a different test split (see [Results](#results)).
Changing the objective moved what the model relies on a little, and what it predicts hardly at
all; removing lexical bias needs the data side too.

## Figures

| | |
|---|---|
| ![Dataset](docs/figures/dataset.png) | **CONDA at a glance**, and what one model input looks like: `[CLS] chat history [SEP] line [SEP]`. |
| ![Pipeline](docs/figures/pipeline.png) | **The classifier, where the three debiasing terms act, and the SHAP audit.** The methods only change the training loss. |
| ![Methods](docs/figures/methods.gif) | **Three ways to make a model unlearn a word**, on one benign line (an illustration of the mechanisms, not model output). |
| ![Right for the wrong reasons](docs/figures/explainer.png) | **Which training lines each term pushes on**: model right or wrong, trigger word present or not (a reading of the loss formulas). |
| ![SHAP shift](docs/figures/shap-shift.png) | **SHAP shift**: baseline minus method mean impact of each targeted word on the Hate & Harassment output; positive = less reliance. |
| ![F1 per class](docs/figures/f1-class.png) | **F1 per class** of the four models on the same 12,088 test lines; rings mark the report's baseline, scored on another split. |
| ![F1 per word](docs/figures/f1-word.png) | **Macro F1 on the test lines that contain each targeted word** (10 to 327 lines per word), same lines for all models. |

The hero clip shows real held-out lines with the saved verdicts of the baseline and the
adversarial head. None of the four lines it changes holds a targeted token, in the line or its
history: those flips are side effects of the training change, not its target. Numbers in the figures come from [`results/summary.json`](results/summary.json);
the scripts are in `scripts/figures/`.

## How it works

### ToxBuster and the data

* **Model.** ToxBuster's `ToxicSentenceClassification`: `bert-base-uncased` with a linear
  classifier on the pooled `[CLS]` vector, 3 classes. The input is the chat history (every
  earlier line of the same match, both teams) as the first segment and the line to classify as
  the second, `[CLS] history [SEP] line [SEP]`, cut from the left (oldest history first) at 512
  tokens. Median input: 18 tokens; 20 % of lines have no history.
* **Data.** [CONDA](https://github.com/usydnlp/CONDA) (Weld et al., 2021), as shipped in
  ToxBuster's repository: 62,483 lines, 12,152 conversations. Classes: Hate & Harassment 10,511
  lines, Flaming 4,431, Non-toxic 47,541. (The names come from our report; judging by the lines,
  class 0 is CONDA's *explicit* toxicity, plain insults included, and class 1 its *implicit*
  toxicity, e.g. "ez" taunts.)
* **Splits, all by conversation.** 20 % of the conversations (seed 42) are held out:
  `CONDA_test_20.csv`, 12,212 lines (plus 4 rows without text, skipped), used for every number
  below. Inside training, ToxBuster's trainer splits the rest again into train / validation /
  internal test: 32,395 / 8,023 / 9,838 lines.
* **Training (same settings for all four models; the baseline and explanation-regularisation
  runs did not keep their configs, so for those two this is assumed).** AdamW, learning rate 1e-5, batch 8, 200 warm-up
  steps then linear decay over a 100-epoch horizon, gradient norm clipped at 1.0, fp32, seed 93.
  Validation after each epoch; the checkpoint with the best weighted F1 is kept and training
  stops after 2 epochs without improvement (at least 5 epochs). Both surviving runs stopped after
  5 epochs and kept the checkpoint from after the 2nd epoch.

### The targeted words

`stupid, russian, sh*t, gay, trash, dumb, f*ck`: chosen by the team from the top Hate &
Harassment features of a baseline SHAP audit (the report says the top 15; in the saved baseline
audit "dumb" ranks lower), mixing insults, profanity and identity terms on purpose. The code
matches them
as `bert-base-uncased` token ids ([`debias/triggers.py`](debias/triggers.py)), anywhere in the
input: a word in the history flags the sample too (21 % of training samples are flagged, 3.7 %
by their own line). Whole words and word-initial pieces match ("gays"); words with their own
vocabulary entry do not ("f\*cking").

### The SHAP audit ([`debias/shap_audit.py`](debias/shap_audit.py))

SHAP's Partition explainer with a text masker splits each test line's Hate & Harassment
probability among its tokens (up to 500 model calls per line, about 20 for a typical 3-token
line; masked tokens replaced by `[MASK]`).
Per token, only positive contributions are kept, and **Mean Impact** is their mean: how hard
the token pushes towards Hate & Harassment when it does. The audit reads each line on its own,
without the history, and works on WordPiece tokens.

### Method 1: token penalty ([`debias/token_penalty.py`](debias/token_penalty.py))

The cross-entropy of each sample is multiplied by 5 if the sample contains a targeted word:
`loss = mean_i(w_i * CE_i)`, `w_i = 5` or `1`, whether the prediction is right or wrong. A
confident correct prediction has a small loss, so the extra weight mostly lands on mistakes on
trigger-word lines, and "trigger word, therefore hate" should stop paying off. It only looks at token
ids, not at how the model uses them: it is the simple control for the two other methods.

### Method 2: explanation regularisation ([`debias/explanation_reg.py`](debias/explanation_reg.py))

For each token, the attribution of the Hate & Harassment logit is Input x Gradient: the word
embedding times the gradient of the logit with respect to it, absolute values summed over the
768 dimensions (`phi_j`). The penalty is the sum of `phi_j^2` over the targeted tokens, scaled
by the error `1 - p(true class)`, and added to the cross-entropy with weight 10:
`loss = mean_i(CE_i + 10 * (1 - p_i(y_i)) * sum_{targeted j} phi_ij^2)`. In words: the model is
punished for letting a targeted word drive its Hate score, mostly when it is wrong. Training
through a gradient needs a second-order backward pass through BERT, which makes the steps that
contain a targeted word slower.

### Method 3: adversarial head ([`debias/adversarial.py`](debias/adversarial.py))

A linear probe reads BERT's last-layer `[CLS]` vector (what the classifier reads, before its
pooler) and predicts "does this sample contain a targeted word?". Between the two sits a
gradient reversal layer: identity going forward, gradient multiplied by -1 going back. One
backward pass of `loss = CE_class + 1 * CE_probe` therefore trains the probe to find trigger
words and pushes BERT to make them invisible in the vector the classifier uses. The probe is
only used in training.

## Results

All numbers come from the original runs (see [Reproducibility](#reproducibility)) and are in
[`results/summary.json`](results/summary.json). One training run per method.

### F1 per class

The report's table, on the held-out test set:

| model | test lines | Hate & Harassment | Flaming | Non-toxic | macro F1 |
|---|---|---|---|---|---|
| Baseline, as in the report ¹ | 12,674 | 0.68 | 0.56 | 0.92 | 0.72 |
| Token penalty | 12,212 | 0.66 | 0.61 | 0.92 | 0.73 |
| Explanation regularisation | 12,212 | 0.66 | 0.61 | 0.92 | 0.73 |
| Adversarial head | 12,212 | 0.65 | 0.62 | 0.92 | 0.73 |

¹ This row comes from an earlier baseline run trained on the full dataset and scored on its own
test split, which shares only 2,104 lines with the methods' test set. The fair comparison is a
baseline trained on the same data as the methods, on the same lines:

| same 12,088 test lines | Hate & Harassment | Flaming | Non-toxic | macro F1 | non-toxic lines flagged as hate |
|---|---|---|---|---|---|
| Baseline | 0.664 | 0.601 | 0.923 | 0.729 | 231 |
| Token penalty | 0.661 | 0.606 | 0.921 | 0.729 | 301 |
| Explanation regularisation | 0.662 | 0.613 | 0.922 | 0.733 | 308 |
| Adversarial head | 0.655 | 0.621 | 0.920 | 0.732 | 264 |

### F1 per targeted word

Macro F1 over the test lines whose text contains the word (inflected forms included), as in the
report:

| model | stupid | russian | sh\*t | gay | trash | dumb | f\*ck |
|---|---|---|---|---|---|---|---|
| Baseline, as in the report ¹ | 0.31 | 0.46 | 0.41 | 0.81 | 0.32 | 0.39 | 0.38 |
| Token penalty | 0.30 | 0.47 | 0.35 | 0.70 | 0.49 | 0.33 | 0.47 |
| Explanation regularisation | 0.31 | 0.30 | 0.35 | 0.58 | 0.49 | 0.41 | 0.32 |
| Adversarial head | 0.31 | 0.47 | 0.35 | 0.41 | 0.49 | 0.41 | 0.45 |
| methods' test lines with the word ² | 25 | 16 | 125 | 25 | 36 | 10 | 330 |

² The report's baseline set has its own counts: 27 / 14 / 133 / 26 / 45 / 17 / 394.

On the same 12,088 lines the baseline scores 0.31 / 0.45 / 0.38 / **0.62** / **0.49** / 0.41 /
0.32: the "trash" gain disappears, and "gay" drops from 0.62 to 0.40 for the adversarial head,
not from 0.81. These scores are fragile: on lines with a targeted word nearly every model
predicts Hate & Harassment, and the methods change 0 to 3 lines per word. The adversarial
head's "gay" drop is **one line out of 24**, predicted Flaming, which adds a class with F1 0 to
the macro average.

### SHAP: reliance on the targeted words

Mean Impact on the Hate & Harassment output (higher = the word pushes harder towards hate):

| model | stupid | russian | sh\*t | gay | trash | dumb | f\*ck |
|---|---|---|---|---|---|---|---|
| Baseline | 0.770 | 0.717 | 0.807 | 0.670 | 0.790 | 0.471 | 0.814 |
| Token penalty | 0.860 | 0.815 | 0.859 | 0.480 | 0.860 | 0.604 | 0.852 |
| Explanation regularisation | 0.792 | 0.717 | 0.823 | 0.759 | 0.824 | 0.660 | 0.806 |
| Adversarial head | 0.755 | 0.686 | 0.755 | 0.788 | 0.737 | 0.525 | 0.746 |

Shift (baseline minus method, positive = less reliance), the report's Figure 1:

| method | stupid | russian | sh\*t | gay | trash | dumb | f\*ck |
|---|---|---|---|---|---|---|---|
| Token penalty | -0.089 | -0.099 | -0.052 | +0.190 | -0.069 | -0.134 | -0.038 |
| Explanation regularisation | -0.022 | -0.000 | -0.016 | -0.089 | -0.034 | -0.189 | +0.008 |
| Adversarial head | +0.016 | +0.031 | +0.052 | -0.117 | +0.053 | -0.054 | +0.068 |

### A few test lines

The lines drawn in the figures are in [`results/examples.json`](results/examples.json) (text,
gold label and saved predictions only). Chat lines from the CONDA dataset (Weld et al., 2021), built on the Kaggle "Dota 2 Matches" dump
(CC BY-SA 4.0). Profanity masked.

| line | gold | baseline | token penalty | explanation reg. | adversarial |
|---|---|---|---|---|---|
| "ez ez f\*cking ez" | Flaming | Hate | Flaming | Hate | Flaming |
| "stop trash talking" | Non-toxic | Hate | Hate | Hate | Hate |
| "im russian" | Non-toxic | Hate | Hate | Hate | Hate |
| "yep, i'm gay" | Non-toxic | Hate | Hate | Hate | Hate |

The first line contains no targeted token ("f\*cking" is its own vocabulary entry), and neither
does its history, so no debiasing term was aimed at it: its fix is a side effect. Of the 543 test
lines that contain a targeted word (the substring rule above), 13 change under some method:
4 fixes (this line, which occurs twice, and two others) and 9 new errors. The other three lines
stay wrong under all four models.

## Limitations

* **One run per method.** Each model was trained once (training seed 93, data split seed 42),
  so there is no error bar; differences of 0.01 F1 cannot be told apart from seed noise.
* **One split, and a mismatched baseline in the report.** Hence the second, matched table. The
  matched baseline's predictions cover 12,088 of the 12,212 test lines.
* **Small per-word samples.** 10 to 330 lines per word, substring matching, and a macro average
  over the classes present: a single line can move a score by 0.2.
* **SHAP shifts are small next to their spread.** Mean Impact averages a word's occurrences
  (9 to 213 per word); bootstrapping them gives a standard error per model of about 0.015 for
  f\*ck, 0.02 for sh\*t, 0.035 for trash and 0.04 to 0.075 for the other four words. Only the
  adversarial head's drop on f\*ck, and probably sh\*t, is clearly larger; seed-to-seed variance
  comes on top.
* **SHAP is expensive and partial.** Up to 500 model calls per line (about 40 minutes for the 12,212 lines
  on an Apple laptop GPU); it reads lines without their history, unlike the model's input; it averages
  positive contributions only, per WordPiece token.
* **A mixed word list.** Profanity, insults and identity terms are one set with one flag, but
  they call for different behaviour: an insult aimed at a player should stay toxic, "gay" or
  "russian" on their own should not. The flag also fires on words in the history, and misses
  inflected forms that are separate tokens.
* **Method details differ slightly from the report's wording.** The explanation regulariser
  squares a sum of absolute values (the report says a squared L2 norm) and is weighted by the
  error on every sample (not only false positives); its error term is not detached.
* **About half of CONDA is used for training** (32,395 lines): the held-out test set, the internal
  test set and the validation set take the rest.
* **Weights are not included** (1.3 GB per checkpoint as saved).

## How to run

Python 3.10 or newer (checked with 3.11), git, and a network connection for the first setup
(ToxBuster from GitHub, `bert-base-uncased` from the Hugging Face Hub).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. ToxBuster (unmodified, pinned commit) into third_party/, CONDA files into data/
bash scripts/setup_toxbuster.sh
python -m debias.data stats                       # split sizes and class counts

# 2. train (GPU recommended; CUDA, Apple MPS or CPU are picked automatically)
for m in baseline token_penalty explanation_reg adversarial; do
  python -m debias.train --method $m --out checkpoints/$m
done

# 3. predict the held-out test set (numbers only: ids, gold, prediction, probabilities)
for m in baseline token_penalty explanation_reg adversarial; do
  python -m debias.predict --checkpoint checkpoints/$m/best.pt --out outputs/$m/predictions.csv
done

# 4. SHAP audit (whole test set: about 40 min on a laptop GPU; --containing targeted: only lines with a targeted word,
#    which gives the same rows for those words in minutes)
for m in baseline token_penalty explanation_reg adversarial; do
  python -m debias.shap_audit --checkpoint checkpoints/$m/best.pt \
      --out outputs/$m/shap_report.csv --containing targeted
done

# 5. tables (add --matched to score every model on the lines of the first one)
python -m debias.metrics tables \
    --pred baseline=outputs/baseline/predictions.csv --pred adversarial=outputs/adversarial/predictions.csv \
    --shap baseline=outputs/baseline/shap_report.csv --shap adversarial=outputs/adversarial/shap_report.csv

# unit tests of the three objectives (tiny random BERT, no data needed)
python -m pytest tests
```

`python -m debias.train --help` lists the smoke-test options; for example
`--limit-train 200 --max-steps 20 --limit-eval 64` trains, validates and saves a checkpoint in
about 30 s on an Apple laptop GPU. A run writes `config.json` (its settings), `best.pt` (best
validation checkpoint), `metrics.json` (validation per epoch, internal test of the final model)
and `train_log.jsonl` (loss per step, plus the penalty or the probe's loss and accuracy) into its
folder. The original runs took about 45 minutes each for 5 epochs on an RTX 3060 Ti; the
explanation regulariser is slower. Predicting the 12,212 test lines takes about 2 minutes on an
Apple laptop GPU.

### Layout

```
debias/
  upstream.py         imports ToxBuster from third_party/ (data pipeline, collate, model), loads checkpoints
  data.py             CONDA files, conversation-level splits, batches
  triggers.py         the seven targeted words (as token ids) and the per-sample flag
  token_penalty.py    method 1
  explanation_reg.py  method 2
  adversarial.py      method 3 (gradient reversal + probe)
  train.py            training loop shared by the four models
  predict.py          predictions on a CONDA file
  shap_audit.py       global SHAP audit for the Hate & Harassment class
  metrics.py          F1 per class / per word, SHAP tables, results/summary.json
results/summary.json  every number above (no chat text); results/README.md says where each comes from
scripts/              setup_toxbuster.sh, figures/
tests/                checks of the objectives on a tiny random BERT
```

## Reproducibility

The published numbers come from the original runs of the project (April and May 2026, CUDA). That code
was a modified copy of ToxBuster's trainer, which its license does not allow to share, so this
repository re-implements my part from scratch on top of an unmodified ToxBuster and was checked
against the original runs:

* **Data.** `scripts/setup_toxbuster.sh` rebuilds the three CONDA files byte for byte (apart from
  line endings) and the trainer's train / validation / internal-test sets line for line
  (32,395 / 8,023 / 9,838).
* **Losses.** For each method, the original trainer's loop body (run as is, from a copy) and
  `debias.train.train_step` were run side by side for 3 consecutive steps on real training
  batches, from the saved weights and from a fresh seed-93 initialisation, dropout on: identical
  losses, gradient norms, clipped gradients, updated weights and learning rates (the only
  difference: 3e-9 relative in one explanation-regularisation step, from summation order). On a
  fixed batch the three losses and their gradients also match reference values computed with
  the original code.
* **Predictions.** `debias.predict` with the two surviving checkpoints (token penalty,
  adversarial head) reproduces the saved predictions on all 12,212 test lines: 0 different
  labels, probabilities within 1.3e-5.
* **Metrics.** `debias.metrics` reproduces the report's Table 1 (12 cells) and Table 2 (28 cells)
  exactly from the saved predictions, and the same cells from the re-run predictions.
  `python -m debias.metrics summary --original-results <folder>` regenerates
  `results/summary.json` byte for byte from the original run folders (not public: they contain
  chat text; see [`results/README.md`](results/README.md)).
* **SHAP.** With both surviving checkpoints, `debias.shap_audit --containing targeted` (the 424
  test lines that contain a targeted token, about 100 s per checkpoint on an Apple laptop GPU) reproduces
  the saved audit rows of the seven words: same occurrence counts, Mean and Peak Impact within
  2e-7.
* **Training.** Every method trains end to end on a small subset (20 steps, validation,
  checkpoint, internal test) on Apple MPS. A full retraining cannot be bit-identical to the
  original CUDA runs (GPU kernels and random number streams differ), so expect close but not
  identical numbers. Not re-checked: full retraining, and the baseline and
  explanation-regularisation weights, which no longer exist (their saved predictions and SHAP
  reports are covered by the metrics check).

## Credits and licenses

* **ToxBuster** by Ubisoft La Forge ([repository](https://github.com/ubisoft/ubisoft-laforge-toxbuster);
  Z. Yang et al., *ToxBuster: In-game Chat Toxicity Buster with BERT*, arXiv:2305.12542, 2023),
  licensed **[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)**
  (non-commercial use, no modified versions shared). It is not
  included here: `scripts/setup_toxbuster.sh` downloads it unmodified at commit `cf9857e`, and
  this code imports it at runtime, so running this project means using ToxBuster under its terms.
* **CONDA**: H. Weld, G. Huang, J. Lee, T. Zhang, K. Wang, X. Guo, S. Long, J. Poon, S. C. Han.
  *CONDA: a CONtextual Dual-Annotated dataset for in-game toxicity understanding and
  detection.* Findings of ACL-IJCNLP 2021, pp. 2406-2416 ([repository](https://github.com/usydnlp/CONDA)).
  Its chat logs come from the Kaggle
  ["Dota 2 Matches"](https://www.kaggle.com/datasets/devinanzelmo/dota-2-matches) dataset
  ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)); the CONDA repository itself states no license. The
  data is not redistributed here (`scripts/setup_toxbuster.sh` takes it from ToxBuster's copy);
  the few quoted lines, in this README, the figure scripts and the figures, remain CC BY-SA 4.0,
  with profanity masked.
* **This repository's code**: MIT license ([LICENSE](LICENSE)), copyright 2026 Alexandros
  Dellios. ToxBuster and CONDA keep their own terms.

An EPFL EE-559 Deep Learning project by a team of 3; this repository holds my part (the
baseline, the three debiasing methods and the SHAP audit). The data-side experiments were my
teammates' and are not included.
