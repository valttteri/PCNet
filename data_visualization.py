import os
import json
import argparse
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
import numpy as np
from collections import Counter

"""
Tools for visualizing data.

sanity_check_evaluation_specs: function created for visualizing sanity check evaluation results that are in json format
"""

def sanity_check_evaluation_specs(
    data_path:str,
    model_name:str
):
    """
    Generate tables, to visualize the sanity check data evaluation results
    """
    
    pos_label_names = [f"pos{i}" for i in range(1, 10)]
    neg_label_names = [f"neg{i}" for i in range(1, 9)]
    label_names = pos_label_names + neg_label_names

    label_dict = {label: {"valid": 0, "invalid": 0} for label in label_names}

    # Load the data
    with open(data_path) as f:
        data = json.load(f)

    correct_label_counts = []

    for key, value in data.items():
        if not key.startswith("QA"):
            continue
        human_label = value["human_label"]
        annotation_info = value["annotation"]

        correct_labels = annotation_info["correct_labels"]
        correct_label_counts.append(correct_labels)

        if annotation_info["correct_labels"] < 7:
            label_dict[human_label]["invalid"] += 1
        else:
            label_dict[human_label]["valid"] += 1

    valid_counts = [label_dict[lbl]['valid'] for lbl in label_names]
    invalid_counts = [label_dict[lbl]['invalid'] for lbl in label_names]

    fig, axes = plt.subplots(nrows=2, figsize=(8, 12))

    ### Plot 1
    bins = [x - 0.5 for x in range(0, 12)]
    counts, bin_edges, patches = axes[0].hist(correct_label_counts, bins=bins, edgecolor='black', log=True, zorder=3, rwidth=0.9)

    red_total = 0
    green_total = 0
    for count, left_edge, patch in zip(counts, bin_edges[:-1], patches):
        bin_value = left_edge + 0.5  # center of bin = the integer it represents
        if bin_value <= 6:
            patch.set_facecolor('tab:red')
            red_total += count
        else:
            patch.set_facecolor('tab:green')
            green_total += count

    axes[0].set_xticks(range(0, 11))
    axes[0].set_yticks([1, 2, 3, 4, 5, 10, 50, 100, 150, 200])
    axes[0].set_yticklabels([1, 2, 3, 4, 5, 10, 50, 100, 150, 200])
    axes[0].grid(axis='y', linestyle='--', color='gray', alpha=0.7, zorder=0)

    axes[0].set_xlabel('N')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title(f'N = Number of Correct Labels in 10 Iterations ({model_name})')

    red_patch = mpatches.Patch(color='tab:red', label=f'N<7 (double check needed): {int(red_total)} QA-pairs')
    green_patch = mpatches.Patch(color='tab:green', label=f'N≥7 (valid): {int(green_total)} QA-pairs')
    axes[0].legend(handles=[red_patch, green_patch])

    ### Plot 2
    axes[1].bar(label_names, invalid_counts, label='N<7 (double check needed)', color='tab:red', edgecolor='black')
    axes[1].bar(label_names, valid_counts, bottom=invalid_counts, label='N≥7 (valid)', color='tab:green', edgecolor='black')
    axes[1].set_xlabel('Label Name')
    axes[1].set_ylabel('Count')
    axes[1].set_title(f'Number of Valid and Invalid Entries by Label ({model_name})')
    axes[1].legend(loc='upper left')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.show()
    #plt.savefig("output.png")
    print("done")

if __name__ == "__main__":
    data_path = "datasets/sanity_check/evaluation_results/sanity_check_evaluation_microsoft_microsoft-decision-1.1.json"
    #sanity_check_evaluation_specs(
    #    data_path=data_path,
    #    model_name="Microsoft-Decision-1.1"
    #)