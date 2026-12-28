"""Validate a complete M3DM grid and summarize paired changes per dataset."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = ("image_rocauc", "pixel_rocauc", "au_pro")


def aggregate(plan, rows):
    if plan["mode"] != "run" or plan["issues"]:
        raise ValueError("Only complete model runs can be summarized.")
    categories = plan["args"]["classes"]
    expected = {(c, r, s) for c in categories for r, s in plan["conditions"]}
    found = {(r.category, r.ratio, None if pd.isna(r.seed) else r.seed)
             for r in rows.itertuples()}
    if expected != found or len(expected) != len(rows):
        raise ValueError("Missing, extra or duplicate conditions.")
    for row in rows.itertuples():
        counts = plan["data"][row.category]
        if row.samples != counts["good"] + counts["bad"]:
            raise ValueError(f"Incomplete test set: {row.category}")
    values = rows[list(METRICS)].to_numpy()
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1.000001:
        raise ValueError("Invalid metric")
    summary = []
    # Average categories within each seed first, then compute variability across seeds.
    macro = rows.groupby(["ratio", "seed"], dropna=False)[list(METRICS)].mean().reset_index()
    for category in [*categories, "macro"]:
        block = macro if category == "macro" else rows.loc[rows.category == category]
        baseline = block.loc[block.ratio == 0].iloc[0]
        for ratio, part in block.groupby("ratio"):
            record = dict(category=category, ratio=ratio, n=len(part))
            for metric in METRICS:
                mean = part[metric].mean()
                record[metric] = mean
                record[metric+"_sd"] = part[metric].std() if len(part) > 1 else np.nan
                record[metric+"_delta_pp"] = 100 * (mean - baseline[metric])
            summary.append(record)
    return pd.DataFrame(summary)


def summarize(folder):
    plan = json.loads((folder/"plan.json").read_text(encoding="utf8"))
    table = aggregate(plan, pd.read_csv(folder/"metrics.csv"))
    table.to_csv(folder/"summary.csv", index=False)
    subset = table[table.category == "macro"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, name, title, color in zip(axes, METRICS, ("I-AUROC", "P-AUROC", "AUPRO"),
                                      ("#15619b", "#097f69", "#bd551b")):
        x = subset.ratio.to_numpy()*100
        ax.errorbar(x, subset[name], yerr=subset[name+"_sd"].fillna(0), capsize=3,
                    color=color, marker="o", linewidth=2)
        ax.set(title=title, xlabel="Dropped valid XYZ points (%)", xticks=x)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(f"{plan['args']['dataset']}  |  {', '.join(plan['args']['classes'])}  "
                 "|  class mean and seed SD", wrap=True)
    fig.savefig(folder/"scores.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
