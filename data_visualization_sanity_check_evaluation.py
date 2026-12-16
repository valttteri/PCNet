import argparse
import json
from collections import Counter
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
 
MAX_TOTAL = 120   # 12 models x 10 iterations
BIN_WIDTH = 10    # bins 0-9, 10-19, ..., 110-119; 120 is its own bar
MIN_SCORE, MAX_SCORE = 0, 12

 
# One series -> one hue. Text uses text colours, never the data colour.
BAR = "#257de0"
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
SURFACE = "#ffffff"

### Tools for visualizing total correct annotations

def load_total_correct_annotations(path):
    """
    Combined total correct annotations for each QA-pair
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    totals = [v["total_correct_labels"] for k, v in data.items() if k.startswith("QA_pair_")]
    if not totals:
        raise ValueError(f"No QA_pair_* entries found in {path}")
    outside = sorted({t for t in totals if not 0 <= t <= MAX_TOTAL})
    if outside:
        raise ValueError(f"Totals outside 0..{MAX_TOTAL} found: {outside}")
    return totals

def load_annotation_scores_over6(path):
    """
    Annotation scores of 7/10 or better
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    scores = [v["annotation_score"] for k, v in data.items() if k.startswith("QA_pair_")]
    if not scores:
        raise ValueError(f"No QA_pair_* entries found in {path}")
    outside = sorted({s for s in scores if not MIN_SCORE <= s <= MAX_SCORE})
    if outside:
        raise ValueError(f"Scores outside {MIN_SCORE}..{MAX_SCORE} found: {outside}")
    return scores
 
 
def bin_totals(totals):
    """
    Count bin values for total correct annotations
    """
    n_bins = MAX_TOTAL // BIN_WIDTH
    counts = Counter(min(t // BIN_WIDTH, n_bins) for t in totals)  # index n_bins = exactly MAX_TOTAL
    names = [f"{i * BIN_WIDTH}-{i * BIN_WIDTH + BIN_WIDTH - 1}" for i in range(n_bins)] + [str(MAX_TOTAL)]
    xs = list(range(n_bins + 1))  # equal spacing, the perfect-total bar included
    return names, xs, [counts.get(i, 0) for i in range(n_bins + 1)]
 
 
def build_chart_for_total_correct_annotations(totals, labels=True):
    names, xs, ys = bin_totals(totals)
 
    fig, ax = plt.subplots(figsize=(8, 6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
 
    bars = ax.bar(xs, ys, width=0.72, color=BAR, zorder=3)  # the gap between bars is plain background
    if labels:
        ax.bar_label(bars, padding=3, fontsize=10, color=MUTED)
 
    # quiet chrome: light horizontal grid, only a baseline
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
 
    ax.set_xticks(xs)
    ax.set_xticklabels(names)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))  # round tick steps
    ax.tick_params(axis="x", colors=INK, length=0, labelsize=9, pad=6)
    ax.tick_params(axis="y", colors=INK, length=0, labelsize=10)
    ax.set_xlim(xs[0] - 0.7, xs[-1] + 0.7)
    ax.set_ylim(0, max(ys) * 1.12)  # headroom so the tallest label is not clipped
 
    ax.set_xlabel(
        f"Number of total correct annotations for a specific QA-pair (maximum {MAX_TOTAL} = 12 models x 10 iterations)",
        color=INK, fontsize=8, labelpad=10,
    )
    ax.set_ylabel("Number of QA-pairs", color=INK, fontsize=8, labelpad=10)
    ax.set_title("Sanity check data, total correct annotations", loc="left", color=INK, fontsize=13, fontweight="bold", pad=24)
    ax.text(0, 1.02, f"Total QA-pairs = {sum(ys)}", transform=ax.transAxes, color=INK, fontsize=8, va="bottom")
    ax.text(0, 0.97, f"Average score = 95.6", transform=ax.transAxes, color=INK, fontsize=8, va="bottom")
    return fig, ax

def build_chart_for_good_enough_annotations(scores, labels=True):
    counts = Counter(scores)
    xs = list(range(MIN_SCORE, MAX_SCORE + 1))
    ys = [counts.get(x, 0) for x in xs]
 
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
 
    bars = ax.bar(xs, ys, width=0.72, color=BAR, zorder=3)  # the gap between bars is plain background
    if labels:
        ax.bar_label(bars, padding=3, fontsize=10, color=MUTED)
 
    # quiet chrome: light horizontal grid, only a baseline
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
 
    ax.set_xticks(xs)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(axis="x", colors=INK, length=0, labelsize=10, pad=6)
    ax.tick_params(axis="y", colors=INK, length=0, labelsize=10)
    ax.set_xlim(MIN_SCORE - 0.7, MAX_SCORE + 0.7)
    ax.set_ylim(0, max(ys) * 1.12)  # headroom so the tallest label is not clipped
 
    ax.set_xlabel(
        f"Number of models, that correctly annotated a specific QA-pair at least 7/10 times.",
        color=INK, fontsize=8, labelpad=10,
    )
    ax.set_ylabel("Number of QA-pairs", color=INK, fontsize=8, labelpad=10)
    ax.set_title("Sanity check data, annotation scores ≥ 7/10", loc="left", color=INK, fontsize=13, fontweight="bold", pad=24)
    ax.text(0, 1.02, f"Total QA-pairs = {sum(ys)}", transform=ax.transAxes, color=INK, fontsize=8, va="bottom")
    ax.text(0, 0.97, f"Average score = 9.46", transform=ax.transAxes, color=INK, fontsize=8, va="bottom")
    
    return fig, ax
 
def visualize_good_enough_annotations(input_path="qa_pair_ranking.json", labels=True, show=True):
    """
    Visualize annotation scores of 7/10 or better
    
    input_path:  ranked JSON file
    output_path: where the chart image is saved (.png, .jpg, .pdf, .svg ...)
    labels:      print the count above each bar
    show:        also open the chart in a window
    """
    scores = load_annotation_scores_over6(input_path)
 
    fig, _ = build_chart_for_good_enough_annotations(scores, labels=labels)
    if show:
        plt.show()

def visualize_total_correct_annotations(input_path="correct_labels_ranking.json", labels=True, show=False):
    """
    Visualize combined total correct annotations for each QA-pair

    input_path:  ranked JSON file with total_correct_labels per QA-pair
    output_path: where the chart image is saved (.png, .jpg, .pdf, .svg ...)
    labels:      print the count above each bar
    show:        also open the chart in a window
    """
    totals = load_total_correct_annotations(input_path)
 
    fig, _ = build_chart_for_total_correct_annotations(totals, labels=labels)
    if show:
        plt.show()
 
 
if __name__ == "__main__":
    # Annotations that were at least 7/10 times correct
    #visualize_good_enough_annotations(
    #    input_path="datasets/sanity_check/evaluation_results/qa_pair_annotation_scores_n_over_6.json",
    #    labels=True,
    #    show=True
    #)

    # Total correct annotations
    visualize_total_correct_annotations(
        input_path="datasets/sanity_check/evaluation_results/qa_pair_annotation_scores_total.json",
        labels=True,
        show=True
    )