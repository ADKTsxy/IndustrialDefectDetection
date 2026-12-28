"""Plot two real input examples at the model grid resolution, without inference."""
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "M3DM"))
from dataset import TestDataset, GlobalDropoutTestDataset


def example(fig, row, folder, category, sample):
    args = category, 224, str(ROOT / "datasets" / folder)
    clean = TestDataset(*args)
    sparse = GlobalDropoutTestDataset(*args, .7, 42)
    i = next(i for i, pair in enumerate(clean.img_paths) if Path(pair[0]).as_posix().endswith(sample))
    (_, points, _), mask, _, path = clean[i]
    removed = sparse[i][0][1]
    rgb = np.asarray(Image.open(path).convert("RGB").resize((224, 224), Image.Resampling.BICUBIC))
    xyz = points.numpy()
    valid = (xyz != 0).all(0)
    kept = (removed.numpy() != 0).all(0)
    gt = mask[0].numpy() > 0
    low, high = np.percentile(xyz[2][valid], [1, 99])
    y, x = np.where(valid | gt)
    center = np.array([(x.min()+x.max())/2, (y.min()+y.max())/2])
    span = max(np.ptp(x), np.ptp(y)) * .57
    labels = ["RGB", "Z coordinate", "XYZ points", "Defect label", "70% dropout"]
    for j, title in enumerate(labels):
        ax = fig.add_subplot(2, 5, 5 * row + j + 1, projection="3d" if j == 2 else None)
        ax.set_facecolor("#101d2d")
        ax.set_axis_off()
        if row == 0:
            ax.set_title(title, color="#143345", fontsize=13, fontweight="bold", pad=10)
        if j == 2:
            arr = xyz[:, valid]
            ax.scatter(*arr, c=arr[2], s=1.2, cmap="viridis", vmin=low, vmax=high, linewidths=0)
            ax.set_box_aspect(np.ptp(arr, axis=1), zoom=1.32 if row == 0 else 1.11)
            ax.view_init(elev=42, azim=-68)
        else:
            if j == 0:
                ax.imshow(rgb)
                ax.text(-.06, .5, category, rotation=90, color="#143345", fontsize=12,
                        fontweight="bold", ha="right", va="center", transform=ax.transAxes)
            elif j == 3:
                ax.imshow(valid, cmap="gray", vmin=0, vmax=3)
                ax.contourf(gt.astype(int), levels=[.5, 1.5], colors=["#ff6946"])
            else:
                cmap = matplotlib.colormaps["viridis"].with_extremes(bad="#101d2d")
                grid = valid if j == 1 else kept
                ax.imshow(np.ma.masked_where(~grid, xyz[2]), cmap=cmap, vmin=low, vmax=high,
                          interpolation="nearest")
                ax.text(.035, .04, f"{grid.sum():,} points", color="white", fontsize=10,
                        transform=ax.transAxes, bbox=dict(facecolor="#101d2d", edgecolor="none", pad=2))
            ax.set_xlim(center[0]-span, center[0]+span)
            ax.set_ylim(center[1]+span, center[1]-span)


if __name__ == "__main__":
    torch.set_num_threads(1)
    fig = plt.figure(figsize=(14, 6.4), facecolor="white")
    fig.subplots_adjust(left=.05, right=.99, top=.90, bottom=.07, wspace=.05, hspace=.05)
    example(fig, 0, "mvtec3d_bagel", "bagel", "crack/rgb/017.png")
    example(fig, 1, "eyecandies_candycane", "CandyCane", "bad/rgb/32.png")
    fig.text(.05, .023, "Input grids 224 × 224   /   Seed 42   /   Orange = ground truth   /   "
             "bagel crack 017 and CandyCane 32   /   Cropped for display", color="#314f67")
    out = ROOT / "results/checks/input_examples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=135)
    print(out)
