"""100% stacked bar chart of label distributions per rater (Human + models).

Each cell in the CSV is a comma-separated list of labels. Every label mention
counts once, and each rater's bar shows each label's share of that rater's
total mentions.

Pass one or more CSVs; each becomes a panel, side by side, with one shared
legend. Panels have no titles; each CSV's name after "results_summary_" is
used only to name its counts file (e.g. results_summary_baseline.csv -> baseline).

Usage: python plot_results_summary.py <csv_path> [<csv_path> ...] [-o out_path]
"""
import argparse
import os
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd

# Fixed category order, so each label keeps its color in every chart.
CATEGORIES = [
    ("Belief", "#257de0"),
    ("Knowledge", "#f47230"),
    ("Intention", "#00b894"),
    ("Desire", "#f2a600"),
    ("Emotion", "#ee7fac"),
    ("Non-literal meaning", "#008a17"),
    ("Other", "#8a54c8"),
    ("None / Error", "#d4d4d4"),
]
# White labels are hard to read on these fills, so they get dark text.
DARK_TEXT = {"#f2a600", "#d4d4d4", "#00b894", "#ee7fac"}
ALIASES = {"None": "None / Error", "Error": "None / Error"}
NAMES = [n for n, _ in CATEGORIES]


def tally(series: pd.Series) -> Counter:
    c = Counter()
    for cell in series.dropna():
        for label in str(cell).split(","):
            label = label.strip()
            if label:
                c[ALIASES.get(label, label)] += 1
    return c


def load_counts(csv: str) -> pd.DataFrame:
    df = pd.read_csv(csv, keep_default_na=False)  # keep literal "None" cells
    counts = pd.DataFrame({rater: tally(df[rater]) for rater in df.columns}).T
    unknown = set(counts.columns) - set(NAMES)
    if unknown:
        raise ValueError(f"{csv}: unmapped labels: {unknown}")
    return counts.reindex(columns=NAMES).fillna(0)


def panel_title(csv: str) -> str:
    stem = os.path.splitext(os.path.basename(csv))[0]
    return stem.removeprefix("results_summary_").replace("_", " ").capitalize()


def draw(ax, shares: pd.DataFrame):
    raters = list(shares.index)[::-1]  # Human on top
    left = pd.Series(0.0, index=raters)
    for name, color in CATEGORIES:
        vals = shares.loc[raters, name]
        ax.barh(range(len(raters)), vals, left=left, height=0.62, color=color,
                edgecolor="white", linewidth=1.5, label=name)  # 2px-ish surface gap
        for y, (v, l) in enumerate(zip(vals, left)):
            if v >= 7:  # label only segments wide enough to hold it
                ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center",
                        fontsize=18, color="black" if color in DARK_TEXT else "white")
        left += vals

    ax.set_yticks(range(len(raters)), raters)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
    ax.tick_params(length=0, labelsize=15)
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csvs", nargs="+")
    p.add_argument("-o", "--out", default="results_summary_stacked.png")
    args = p.parse_args()

    all_counts = [load_counts(c) for c in args.csvs]
    n_raters = max(len(c) for c in all_counts)
    fig, axes = plt.subplots(
        1, len(all_counts), figsize=(8 * len(all_counts) + 2, 0.55 * n_raters + 2),
        dpi=200, sharey=True, squeeze=False,
    )
    # Rows are matched by position (column order), and labels come from the first CSV.
    for ax, csv, counts in zip(axes[0], args.csvs, all_counts):
        shares = counts.div(counts.sum(axis=1), axis=0) * 100
        draw(ax, shares)

    fig.tight_layout()

    # One legend for all panels, below the charts, in stack order (left to right)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(CATEGORIES), loc="upper center",
               bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=18,
               handlelength=1, handleheight=1)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"Saved {args.out}")

    for csv, counts in zip(args.csvs, all_counts):
        counts_out = (args.out.rsplit(".", 1)[0] + "_"
                      + panel_title(csv).lower().replace(" ", "_") + "_counts.csv")
        counts.astype(int).to_csv(counts_out, index_label="Rater")
        print(f"Saved {counts_out}")


if __name__ == "__main__":
    main()
