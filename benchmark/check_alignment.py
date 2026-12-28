"""Check processed files and quantify the test loader's resize conventions."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import tifffile
import torch
from torch.nn.functional import interpolate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "M3DM"))
from dataset import TestDataset
from utils.dataset_layout import check_aligned, paired_sample_paths, read_image


def audit(root, category):
    base = root / category
    test = TestDataset(category, 224, str(root))
    indices = {Path(pair[0]): i for i, pair in enumerate(test.img_paths)}
    if not indices:
        raise ValueError(f"No test files under {base}")
    for split in ("train", "val", "validation", "test"):
        for group in sorted((base / split).glob("*")):
            if not group.is_dir():
                continue
            anomaly = split == "test" and group.name != "good"
            for rgb, xyz, gt in paired_sample_paths(group, require_gt=anomaly):
                points = tifffile.imread(xyz)
                mask = read_image(gt, "L") if gt else np.zeros(points.shape[:2], dtype="uint8")
                check_aligned(read_image(rgb, "RGB"), points, mask, xyz)
                if not np.isfinite(points).all():
                    raise ValueError(f"Nonfinite coordinates: {xyz}")
                valid = (points != 0).all(-1)
                defect = mask > 127
                if split == "test" and bool(defect.any()) != anomaly:
                    raise ValueError(f"Unexpected GT for {rgb}")
                row = dict(sample=rgb.relative_to(base).as_posix(), valid=int(valid.sum()),
                           partial_zero=int(((points != 0).any(-1) & ~valid).sum()),
                           gt=int(defect.sum()), gt_valid=int((defect & valid).sum()),
                           valid224="", gt224="", gt_valid224="", gt_on_xyz_grid="", xor_pixels="")
                if split == "test":
                    (img, grid, _), target, label, path = test[indices[rgb]]
                    if (Path(path) != rgb or label != int(anomaly)
                            or img.shape != grid.shape or grid.shape != (3, 224, 224)
                            or target.shape != (1, 224, 224)):
                        raise ValueError(f"Unexpected loader output for {rgb}")
                    # Apply the actual XYZ nearest-neighbor convention to the same
                    # GT for comparison only. Never replace the evaluation labels.
                    counterfactual = interpolate(torch.from_numpy(defect)[None, None].float(),
                                                 size=224, mode="nearest")[0, 0].bool()
                    actual = target[0].bool()
                    kept = (grid != 0).all(0)
                    row.update(valid224=int(kept.sum()), gt224=int(actual.sum()),
                               gt_valid224=int((actual & kept).sum()),
                               gt_on_xyz_grid=int(counterfactual.sum()),
                               xor_pixels=int((actual ^ counterfactual).sum()))
                yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT / "samples/eyecandies_preprocessed")
    parser.add_argument("--category", default="CandyCane")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = list(audit(args.root, args.category))
    csv_out = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    csv_out.writeheader()
    csv_out.writerows(rows)
