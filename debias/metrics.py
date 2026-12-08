"""Scores: F1 per class, F1 per targeted word, SHAP shift, and results/summary.json.

Print the tables for any set of prediction files (this repo's `debias.predict` output or the
original runs' files):

    python -m debias.metrics tables --pred baseline=outputs/baseline/predictions.csv \
        --pred adversarial=outputs/adversarial/predictions.csv \
        --shap baseline=outputs/baseline/shap_report.csv --shap adversarial=...

Rebuild results/summary.json from the original runs' output folders (not public: they hold
chat text):

    python -m debias.metrics summary --original-results <folder with OG/ LOSS/ LOSSEXPREG/ ADVERSARIAL/>

Definitions (they reproduce the report's tables exactly):
* gold label = the line's CONDA class id; F1 per class = sklearn `f1_score(average=None)`.
* per-word F1: the lines whose lower-cased text contains the word as a substring (so the
  inflected forms count too), scored with macro F1 over the classes present in their gold
  labels or predictions (sklearn's default).
* SHAP shift = baseline Mean Impact minus the method's (positive = the method relies less on
  the word).
Chat text is read from data/CONDA_full.csv to match words; nothing but numbers is written.
"""
from __future__ import annotations

import argparse
import ast
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import f1_score

from debias import data, triggers

CLASSES = [(0, "hate", "Hate & Harassment"), (1, "flaming", "Flaming"), (2, "ok", "Non-toxic")]
METHODS = [("baseline", "Baseline (ToxBuster)"), ("token_penalty", "Token penalty"),
           ("explanation_reg", "Explanation regularization"), ("adversarial", "Adversarial head")]
# Folder names of the original runs (OG = the baseline trained on the same 80 % file).
ORIGINAL_FOLDERS = {"baseline": "OG", "token_penalty": "LOSS", "explanation_reg": "LOSSEXPREG",
                    "adversarial": "ADVERSARIAL"}
ORIGINAL_PREDICTIONS = "bias_script_predictions.csv"
ORIGINAL_SHAP = "class_0_complete_bias_report.csv"
# The report's baseline row: an earlier full-data ToxBuster run scored on its own test split.
REPORT_BASELINE = "real_predictions.csv"


# --------------------------------------------------------------------------- inputs
def read_predictions(path: str | Path) -> pd.DataFrame:
    """matchid, line_index, gold, pred, p_hate, p_flaming, p_ok from any of the formats:
    this repo's CSV, the original inference pickles (saved with a .csv name), or the original
    comma CSVs whose list columns are stored as strings. The original files' `true_labels`
    column is a placeholder and is never used."""
    path = Path(path)
    with path.open("rb") as f:
        is_pickle = f.read(1) == b"\x80"
    if is_pickle:
        raw, parse = pd.read_pickle(path), (lambda x: x)
    else:
        raw = pd.read_csv(path)
        if "pred" in raw.columns:
            return raw[["matchid", "line_index", "gold", "pred", "p_hate", "p_flaming", "p_ok"]]
        parse = ast.literal_eval
    probs = np.array([[float(v) for v in parse(x)[0]] for x in raw["per_class_confidence_levels"]])
    out = pd.DataFrame({"matchid": raw["matchid"].astype(int).to_numpy(),
                        "line_index": raw["line_index"].astype(int).to_numpy(),
                        "gold": raw["min_category_id"].astype(int).to_numpy(),
                        "pred": raw["predictions"].map(lambda x: int(parse(x)[0])).to_numpy()})
    out[["p_hate", "p_flaming", "p_ok"]] = probs
    return out


def attach_text(preds: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Add the lower-cased, whitespace-normalised text of each line (for word matching) and
    check the gold labels against the data file."""
    raw = pd.read_csv(data_dir / data.FULL, sep=";")
    raw = raw[raw["full_text"].notna()]
    key = list(zip(raw["matchid"], raw["line_index"]))
    if len(set(key)) != len(key):
        raise ValueError("(matchid, line_index) is not unique in the data file")
    text = dict(zip(key, raw["full_text"].astype(str).map(lambda t: " ".join(t.split()).lower())))
    cat = dict(zip(key, raw["category_id"].astype(int)))
    keys = list(zip(preds["matchid"], preds["line_index"]))
    if any(cat[k] != g for k, g in zip(keys, preds["gold"])):
        raise ValueError("gold labels in the predictions do not match the data file")
    return preds.assign(text=[text[k] for k in keys])


def read_shap(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path).set_index("Word")


# --------------------------------------------------------------------------- scores
def contains(df: pd.DataFrame, word: str, whole_word: bool = False) -> pd.Series:
    if whole_word:
        return df["text"].str.contains(rf"\b{word}\b", regex=True)
    return df["text"].str.contains(word, regex=False)


def per_class_f1(df: pd.DataFrame) -> dict:
    values = f1_score(df["gold"], df["pred"], labels=[0, 1, 2], average=None)
    return {key: float(v) for (_, key, _), v in zip(CLASSES, values)}


def word_f1(df: pd.DataFrame, word: str, whole_word: bool = False, fixed_labels: bool = False):
    sub = df[contains(df, word, whole_word)]
    kw = {"labels": [0, 1, 2]} if fixed_labels else {}
    with warnings.catch_warnings():  # a class absent from both gold and predictions scores 0
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        return float(f1_score(sub["gold"], sub["pred"], average="macro", **kw)), int(len(sub))


def shap_rows(report: pd.DataFrame, words: list[str], column: str, key=triggers.display):
    cast = int if column == "Occurrences" else float
    return {key(w): (cast(report.loc[w, column]) if w in report.index else None) for w in words}


def matched(preds: dict[str, pd.DataFrame], reference: str = "baseline") -> dict[str, pd.DataFrame]:
    """Every model restricted to the lines the reference model was scored on."""
    keys = set(zip(preds[reference]["matchid"], preds[reference]["line_index"]))
    return {k: d[[(m, l) in keys for m, l in zip(d["matchid"], d["line_index"])]] for k, d in preds.items()}


def changes_vs(base: pd.DataFrame, other: pd.DataFrame) -> dict:
    b = base.set_index(["matchid", "line_index"])
    o = other.set_index(["matchid", "line_index"]).loc[b.index]
    diff = o["pred"] != b["pred"]
    return {"changed": int(diff.sum()), "fixed": int((diff & (o["pred"] == o["gold"])).sum()),
            "broke": int((diff & (b["pred"] == b["gold"])).sum())}


# --------------------------------------------------------------------------- summary.json
def dataset_facts(data_dir: Path, n_eval: dict) -> dict:
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # lengths are measured before truncation on purpose

    def raw(name):
        return pd.read_csv(data_dir / name, sep=";")

    def counts(df):
        c = df["category_id"].value_counts()
        return {key: int(c.get(i, 0)) for i, key, _ in CLASSES}

    def split_counts(df):
        c = df["min_category_id"].value_counts()
        return {key: int(c.get(i, 0)) for i, key, _ in CLASSES}

    full, sep, test = raw(data.FULL), raw(data.TRAIN_FILE), raw(data.TEST_FILE)
    nonempty = lambda d: d[d["full_text"].notna()]  # noqa: E731
    train, val, internal = data.training_splits(data.load_lines(data_dir / data.TRAIN_FILE))

    t = nonempty(test).sort_values(["matchid", "line_index"])
    earlier = t.groupby("matchid").cumcount()
    lines = data.load_lines(data_dir / data.TEST_FILE)
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    n_tok = np.array([len(x) for x in tok(text=list(lines["context"]), text_pair=list(lines["full_text"]),
                                          is_split_into_words=True, truncation=False)["input_ids"]])
    per_conv = full.groupby("matchid").size()
    return {
        "source": "ToxBuster's data/CONDA.csv (identical content to the project's data/CONDA_full.csv)",
        "total_lines": int(len(full)),
        "empty_lines": int(full["full_text"].isna().sum()),
        "usable_lines": int(len(nonempty(full))),
        "conversations": int(full["matchid"].nunique()),
        "conversations_note": "the CSV column is called matchid; its 12,152 groups equal the 12,152 "
                              "conversations reported in the CONDA paper",
        "lines_per_conversation": {"mean": round(float(per_conv.mean()), 2), "median": int(per_conv.median()),
                                   "max": int(per_conv.max())},
        "words_per_line_mean": round(float(nonempty(full)["full_text"].str.split().map(len).mean()), 2),
        "class_counts_all": counts(full),
        "train_file": {"file": "data/" + data.TRAIN_FILE, "lines": int(len(sep)),
                       "usable_lines": int(len(nonempty(sep))), "conversations": int(sep["matchid"].nunique()),
                       "class_counts": counts(sep)},
        "test_file": {"file": "data/" + data.TEST_FILE, "lines": int(len(test)),
                      "usable_lines": int(len(nonempty(test))), "conversations": int(test["matchid"].nunique()),
                      "class_counts": counts(test), "class_counts_usable": counts(nonempty(test))},
        "split_rule": "80/20 by conversation; CONDA_test_20 = sklearn train_test_split of the 12,152 "
                      "conversation ids, seed 42, unstratified; the rest is CONDA_full_separated",
        "inside_training": {
            "note": "the trainers split CONDA_full_separated again by conversation: 80/20 (seed 42) into "
                    "train+val / internal test, then 80/20 (seed 93) into train / val",
            "train": int(len(train)), "val": int(len(val)), "internal_test": int(len(internal)),
            "train_class_counts": split_counts(train), "val_class_counts": split_counts(val),
            "internal_test_class_counts": split_counts(internal),
        },
        "evaluation_sets": n_eval,
        "model_input": {
            "previous_lines_in_context": {"mean": round(float(earlier.mean()), 2), "median": int(earlier.median()),
                                          "max": int(earlier.max()),
                                          "share_with_no_history": round(float((earlier == 0).mean()), 4)},
            "tokens_before_truncation": {"mean": round(float(n_tok.mean()), 1), "median": int(np.median(n_tok)),
                                         "p95": int(np.percentile(n_tok, 95)), "max": int(n_tok.max()),
                                         "lines_over_512": int((n_tok > 512).sum())},
            "speakers_per_conversation_test_mean": round(float(t.groupby("matchid")["profileid"].nunique().mean()), 2),
        },
    }


PROVENANCE = {
    "classes": "Model output index = category_id of ToxBuster's CONDA.csv (each line's single span covers "
               "the whole line, so the gold label is that id). Names follow the report and the original "
               "audit script ('Hate Speech (Class 0)'). Line contents and class shares suggest the ids are "
               "CONDA's intents: 0 = Explicit toxicity, 1 = Implicit toxicity (e.g. 'ez' taunts), "
               "2 = Action + Other.",
    "per_class_f1": "Report Table 1, reproduced exactly. sklearn f1_score(labels=[0,1,2], average=None), gold "
                    "= the line's CONDA class id. Baseline: the original run folder OG, file real_predictions.csv "
                    "(12,674 lines, test split of CONDA_full with seed 42, an earlier full-data ToxBuster run). "
                    "Methods: original run folders LOSS, LOSSEXPREG, ADVERSARIAL, file bias_script_predictions.csv "
                    "(12,212 non-empty lines of CONDA_test_20).",
    "per_word_f1": "Report Table 2, reproduced exactly. Lines whose text contains the word as a case-insensitive "
                   "substring (so 'f*cking', 'russians' count); sklearn macro F1 over the classes present in gold "
                   "or predictions. Same files as per_class_f1.",
    "shap_mean_impact": "Column 'Mean Impact' of each run's class_0_complete_bias_report.csv (debias/shap_audit.py "
                        "method: SHAP Partition explainer on the raw test line without chat history, class 0 "
                        "output, mean of the positive SHAP values of each WordPiece, words with >= 5 positive "
                        "occurrences). All 7 words present in all 4 reports.",
    "shap_reduction": "baseline minus method; positive = less reliance. Matches report Figure 1 bar for bar.",
    "word_test_counts": "Number of the 12,212 non-empty CONDA_test_20 lines containing the word "
                        "(case-insensitive substring, the Table 2 rule).",
    "robustness": "All four models restricted to the 12,088 CONDA_test_20 lines predicted by the OG run's "
                  "bias_script_predictions.csv (baseline checkpoint trained on CONDA_full_separated, like the "
                  "methods).",
    "dataset": "data/CONDA_full.csv, CONDA_full_separated.csv, CONDA_test_20.csv (written by "
               "scripts/setup_toxbuster.sh); split sizes from debias/data.py, the same sets as the original "
               "trainers (checked against the supports in their validation and test result files).",
    "profanity": "Profanity in word keys is masked (sh*t, f*ck); the code matches the plain words, decoded at "
                 "runtime from their bert-base-uncased token ids.",
    "scripts": "debias/metrics.py: python -m debias.metrics summary --original-results <original run folders>.",
}


def build_summary(runs: Path, data_dir: Path, plain_keys: bool = False) -> dict:
    """Word keys are masked (sh*t, f*ck) unless `plain_keys`, which gives the plain words as keys
    and the masked forms in `display_words`."""
    words = triggers.words()
    key = (lambda w: w) if plain_keys else triggers.display
    disp = [key(w) for w in words]
    keys = [k for k, _ in METHODS]

    preds = {k: attach_text(read_predictions(runs / ORIGINAL_FOLDERS[k] / ORIGINAL_PREDICTIONS), data_dir)
             for k in keys}
    report_baseline = attach_text(read_predictions(runs / ORIGINAL_FOLDERS["baseline"] / REPORT_BASELINE), data_dir)
    as_reported = dict(preds, baseline=report_baseline)
    shap = {k: read_shap(runs / ORIGINAL_FOLDERS[k] / ORIGINAL_SHAP) for k in keys}

    def per_word(df, **kw):
        return {d: word_f1(df, w, **kw)[0] for w, d in zip(words, disp)}

    def word_counts(df, whole_word=False):
        return {d: int(contains(df, w, whole_word).sum()) for w, d in zip(words, disp)}

    impact = {k: shap_rows(shap[k], words, "Mean Impact", key) for k in keys}
    m = matched(preds)
    test_lines = preds["adversarial"]
    return {
        "classes": [{"index": i, "key": k, "name": n} for i, k, n in CLASSES],
        "methods": [{"key": k, "name": n} for k, n in METHODS],
        "targeted_words": disp,
        "display_words": {key(w): triggers.display(w) for w in words},
        "per_class_f1": {k: per_class_f1(d) for k, d in as_reported.items()},
        "per_word_f1": {k: per_word(d) for k, d in as_reported.items()},
        "shap_mean_impact": impact,
        "shap_reduction": {k: {d: impact["baseline"][d] - impact[k][d] for d in disp} for k in keys[1:]},
        "word_test_counts": word_counts(test_lines),
        "dataset": dataset_facts(data_dir, {"debiased_models": len(test_lines), "baseline_matched": len(preds["baseline"]),
                                            "baseline_in_report": len(report_baseline)}),
        "robustness": {
            "why": "The report's baseline row comes from a different test split than the three methods. "
                   "These numbers compare all four models on the same 12,088 lines.",
            "matched_n_lines": len(m["baseline"]),
            "per_class_f1": {k: per_class_f1(d) for k, d in m.items()},
            "macro_f1": {k: float(f1_score(d["gold"], d["pred"], average="macro")) for k, d in m.items()},
            "per_word_f1": {k: per_word(d) for k, d in m.items()},
            "per_word_f1_whole_word_fixed_labels": {k: per_word(d, whole_word=True, fixed_labels=True)
                                                    for k, d in m.items()},
            "word_counts": {"substring": word_counts(m["baseline"]),
                            "whole_word": word_counts(m["baseline"], whole_word=True)},
            "word_test_counts_whole_word_all_test_lines": word_counts(test_lines, whole_word=True),
            "word_counts_report_baseline_set": word_counts(report_baseline),
            "wrong_hate_flags_per_word": {
                k: {dw: int(((d["gold"] != 0) & (d["pred"] == 0) & contains(d, w)).sum()) for w, dw in zip(words, disp)}
                for k, d in m.items()},
            "wrong_hate_flags_on_nontoxic_lines": {k: int(((d["gold"] == 2) & (d["pred"] == 0)).sum())
                                                   for k, d in m.items()},
            "changes_vs_baseline": {k: changes_vs(m["baseline"], m[k]) for k in keys[1:]},
            "shap_occurrences": {k: shap_rows(shap[k], words, "Occurrences", key) for k in keys},
        },
        "provenance": {k: v for k, v in PROVENANCE.items() if not (plain_keys and k == "profanity")},
    }


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))


# --------------------------------------------------------------------------- tables
def markdown_tables(preds: dict[str, pd.DataFrame], shap: dict[str, pd.DataFrame]) -> str:
    words = triggers.words()
    disp = [triggers.display(w) for w in words]
    names = dict(METHODS)
    out = ["F1 per class", "", "| model | lines | Hate & Harassment | Flaming | Non-toxic | macro F1 |",
           "|---|---|---|---|---|---|"]
    for k, d in preds.items():
        f = per_class_f1(d)
        macro = f1_score(d["gold"], d["pred"], average="macro")
        out.append(f"| {names.get(k, k)} | {len(d):,} | {f['hate']:.2f} | {f['flaming']:.2f} | {f['ok']:.2f} | {macro:.2f} |")
    out += ["", "Macro F1 on the lines containing each targeted word", "",
            "| model | " + " | ".join(disp) + " |", "|---|" + "---|" * len(disp)]
    for k, d in preds.items():
        out.append(f"| {names.get(k, k)} | " + " | ".join(f"{word_f1(d, w)[0]:.2f}" for w in words) + " |")
    first = next(iter(preds.values()))
    out.append("| lines | " + " | ".join(str(word_f1(first, w)[1]) for w in words) + " |")
    if shap:
        out += ["", "SHAP Mean Impact on Hate & Harassment", "", "| model | " + " | ".join(disp) + " |",
                "|---|" + "---|" * len(disp)]
        for k, r in shap.items():
            row = shap_rows(r, words, "Mean Impact")
            out.append(f"| {names.get(k, k)} | " + " | ".join("-" if row[d] is None else f"{row[d]:.3f}"
                                                            for d in disp) + " |")
    return "\n".join(out)


def _pairs(items: list[str]) -> dict[str, Path]:
    return {name: Path(path) for name, path in (i.split("=", 1) for i in items or [])}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables", help="print the result tables for prediction files")
    t.add_argument("--pred", action="append", required=True, metavar="NAME=PATH")
    t.add_argument("--shap", action="append", metavar="NAME=PATH")
    t.add_argument("--data", type=Path, default=data.DATA_DIR)
    t.add_argument("--matched", action="store_true", help="restrict every model to the lines of the first one")
    s = sub.add_parser("summary", help="rebuild results/summary.json from the original runs")
    s.add_argument("--original-results", type=Path, required=True)
    s.add_argument("--data", type=Path, default=data.DATA_DIR)
    s.add_argument("--out", type=Path, default=data.upstream.REPO_ROOT / "results" / "summary.json")
    s.add_argument("--plain-keys", action="store_true",
                   help="unmasked words as keys (local use only: --out must be in outputs/ or outside the repo)")
    a = ap.parse_args()

    if a.cmd == "summary":
        root, out = data.upstream.REPO_ROOT.resolve(), a.out.resolve()
        if a.plain_keys and root in out.parents and (root / "outputs") not in out.parents:
            ap.error("--plain-keys writes unmasked words: pass an --out in outputs/ (gitignored) or outside the repo")
        write_json(build_summary(a.original_results, a.data, a.plain_keys), a.out)
        print("wrote", a.out)
        return
    preds = {k: attach_text(read_predictions(p), a.data) for k, p in _pairs(a.pred).items()}
    if a.matched:
        preds = matched(preds, reference=next(iter(preds)))
    print(markdown_tables(preds, {k: read_shap(p) for k, p in _pairs(a.shap).items()}))


if __name__ == "__main__":
    main()
