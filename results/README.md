# results/

`summary.json` holds every number shown in the main README and in the figures. It contains
scores and counts only, no chat text. It is written by

    python -m debias.metrics summary --original-results <folder of the original runs>

from the original runs' output folders, which are not public because they contain chat text
(folder names: `OG` = baseline, `LOSS` = token penalty, `LOSSEXPREG` = explanation
regularisation, `ADVERSARIAL` = adversarial head). Running that command on those folders gives
this file byte for byte.

## What each block is

| key | content | computed from |
|---|---|---|
| `per_class_f1` | report Table 1: F1 for Hate & Harassment / Flaming / Non-toxic | baseline: `OG/real_predictions.csv` (an earlier full-data baseline, 12,674 lines of its own test split); methods: `<run>/bias_script_predictions.csv` (12,212 held-out lines) |
| `per_word_f1` | report Table 2: macro F1 on the lines containing each word (substring, case-insensitive; classes present only) | same files |
| `shap_mean_impact`, `shap_reduction` | SHAP Mean Impact on class 0 per word, and baseline minus method (report Figure 1) | `<run>/class_0_complete_bias_report.csv` (the audit in `debias/shap_audit.py`) |
| `word_test_counts` | held-out lines containing each word | held-out test file |
| `dataset` | CONDA sizes, class counts, split sizes, input lengths | `data/` as written by `scripts/setup_toxbuster.sh` |
| `robustness` | all four models on the same 12,088 lines, with the baseline run recorded as trained on the same 80 % file as the methods (`OG_on80` in the original audit script; `OG/bias_script_predictions.csv`): per-class and macro F1, per-word F1 (also whole-word with fixed labels), wrong Hate flags, lines changed / fixed / broken vs the baseline, SHAP occurrences | prediction files above |
| `provenance` | one line per block | |

`examples.json` holds the nine test lines the figures draw: masked text, gold label, which
targeted words the line contains (substring rule), the speaker's team and slot, and the four
models' saved predictions. Only "stop trash talking" keeps its chat history (three short lines),
because the explainer figure shows it. The quoted lines are CONDA chat (CC BY-SA 4.0).

Word keys are masked (`sh*t`, `f*ck`); the code matches the plain words, decoded at runtime from
their token ids.

## Inputs (sha256 of the original files)

| file | sha256 |
|---|---|
| `OG/real_predictions.csv` | `6fc3c9fd2e9b3fc27951245b22779fe0b3d74288613b3cf7ad05c4c927c743ae` |
| `OG/bias_script_predictions.csv` | `76c3b89ce12fa5ef2025d14a7969360af55b7e4eab3e51df49027ffb82357c23` |
| `LOSS/bias_script_predictions.csv` | `3c409a6b14b4030110971107c4cf48e488db51c8cb16589846eaaadc3e12eecb` |
| `LOSSEXPREG/bias_script_predictions.csv` | `98fbe47a8e19f3b5777c14f310cad161fa351e0f28d91947e963bb091a1de579` |
| `ADVERSARIAL/bias_script_predictions.csv` | `870bf191bf581b07db876da36aa31e8b55a5045f1c568c1c85163f178eedb39e` |
| `OG/class_0_complete_bias_report.csv` | `77af4c55311e2abf6aa6eef323c14b9cc3070c72a804203e195bf951cad9b8c5` |
| `LOSS/class_0_complete_bias_report.csv` | `7efc3bc518c4c8ea1d1c338acd45fbd6e2068b0a6eae1d3f2626203686243b61` |
| `LOSSEXPREG/class_0_complete_bias_report.csv` | `1e15189bb3d849161dc890db85e11f540ee847226e721f9d0760cf0c2486bc61` |
| `ADVERSARIAL/class_0_complete_bias_report.csv` | `ef361f8882c5970a1c8e5f00e74798532596d21a99ec8c6955b56000ef367154` |

The prediction files are pandas pickles despite their `.csv` name (`debias.metrics` reads
both). Their `true_labels` column is a placeholder; the gold label is the line's class id.

## The original training runs

Only the token-penalty and adversarial checkpoints survive; the baseline and
explanation-regularisation runs left their predictions and SHAP reports only. Both surviving
runs stopped after 5 epochs; the kept checkpoint is the one after the 2nd epoch.

| run | best validation weighted F1 (epoch 2) | validation, epoch 5 | internal test, final model: F1 H&H / Flaming / Non-toxic | macro F1 |
|---|---|---|---|---|
| token penalty | 0.8509 | 0.8335 | 0.657 / 0.600 / 0.910 | 0.722 |
| adversarial head | 0.8471 | 0.8450 | 0.679 / 0.635 / 0.923 | 0.746 |

Validation: 8,023 lines (supports 1,379 / 659 / 5,985); internal test: 9,838 lines (1,684 /
677 / 7,477). These internal-test scores use the last epoch's model and a split that is part of
`CONDA_full_separated.csv`, so they are not comparable with the held-out tables.
