"""Per-label and overall precision / recall / F1 of each model against Human labels.

Human is treated as the gold standard. Each cell is a comma-separated label set;
"None" / "Error" / empty mean no labels. For every (item, label) pair:
  TP = human and model both used the label
  FP = model used it, human did not
  FN = human used it, model did not

Outputs (prefix from out_prefix, default "label_agreement"):
  <prefix>_per_label.csv  - one row per (model, label), plus model "ALL MODELS"
  <prefix>_overall.csv    - one row per model, plus "ALL MODELS":
        micro P/R/F1 - TP/FP/FN pooled over all labels (dominated by frequent labels)
        macro P/R/F1 - unweighted mean of per-label scores (each label counts equally;
                       labels with no TP+FP (P) or TP+FN (R) are skipped)

Usage: python label_agreement_metrics.py <csv_path> [out_prefix]
"""
import sys

import pandas as pd

CSV = sys.argv[1]
PREFIX = sys.argv[2] if len(sys.argv) > 2 else "label_agreement"
HUMAN = "Human"
EMPTY = {"None", "Error", ""}


def to_set(cell) -> frozenset:
    return frozenset({s.strip() for s in str(cell).split(",")} - EMPTY)


def prf(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    return p, r, f


df = pd.read_csv(CSV, keep_default_na=False)  # keep literal "None" cells
sets = df.apply(lambda col: col.map(to_set))  # works on old and new pandas
models = [c for c in df.columns if c != HUMAN]
labels = sorted(set().union(*sets.values.ravel()))
gold = sets[HUMAN]

# Count TP/FP/FN for every (model, label)
rows = []
for m in models:
    for label in labels:
        h = gold.map(lambda s: label in s)
        p = sets[m].map(lambda s: label in s)
        rows.append({"Model": m, "Label": label,
                     "TP": int((h & p).sum()), "FP": int((~h & p).sum()),
                     "FN": int((h & ~p).sum()), "Support": int(h.sum())})
counts = pd.DataFrame(rows)

# Pool across models as an extra "ALL MODELS" entry
pooled = counts.groupby("Label", as_index=False)[["TP", "FP", "FN"]].sum()
pooled["Support"] = pooled["Label"].map(lambda l: int(gold.map(lambda s: l in s).sum()))
pooled.insert(0, "Model", "ALL MODELS")
counts = pd.concat([counts, pooled], ignore_index=True)

counts[["Precision", "Recall", "F1"]] = counts.apply(
    lambda r: pd.Series(prf(r.TP, r.FP, r.FN)), axis=1)

# Overall per model: micro (pooled counts) and macro (mean of per-label scores)
overall = []
for m, g in counts.groupby("Model", sort=False):
    tp, fp, fn = g.TP.sum(), g.FP.sum(), g.FN.sum()
    mp, mr, mf = prf(tp, fp, fn)
    overall.append({"Model": m, "TP": tp, "FP": fp, "FN": fn,
                    "Micro P": mp, "Micro R": mr, "Micro F1": mf,
                    "Macro P": g.Precision.mean(), "Macro R": g.Recall.mean(),
                    "Macro F1": g.F1.mean()})
overall = pd.DataFrame(overall)

counts.round(3).to_csv(f"{PREFIX}_per_label.csv", index=False)
overall.round(3).to_csv(f"{PREFIX}_overall.csv", index=False)

pd.set_option("display.width", 200)
print("F1 by label and model:")
print(counts.pivot(index="Label", columns="Model", values="F1")
      [models + ["ALL MODELS"]].round(2).to_string())
print("\nOverall:")
print(overall.round(3).to_string(index=False))
print(f"\nSaved {PREFIX}_per_label.csv and {PREFIX}_overall.csv")
