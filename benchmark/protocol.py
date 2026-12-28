"""Data and experiment plan shared by the CPU audit and the GPU runner."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "M3DM"
sys.path.insert(0, str(WORK))
from dataset import TrainDataset, TestDataset, eyecandies_classes, mvtec3d_classes


def options(parser):
    parser.add_argument("--dataset", choices=("mvtec3d", "eyecandies"), default="mvtec3d")
    parser.add_argument("--root", type=Path, help="Processed data root containing category directories")
    parser.add_argument("--classes", nargs="+", help="Explicit names or 'all' (requires all ten)")
    parser.add_argument("--ratios", type=float, nargs="+", default=[0, .1, .3, .5, .7, .9])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    return parser


def resolve(parser):
    args = parser.parse_args()
    mv = args.dataset == "mvtec3d"
    allowed = mvtec3d_classes() if mv else eyecandies_classes()
    default = "mvtec3d_bagel" if mv else "eyecandies_candycane"
    args.root = (args.root or ROOT / "datasets" / default).resolve()
    args.out = args.out.resolve()
    args.classes = allowed if args.classes == ["all"] else args.classes or [allowed[0]]
    if not set(args.classes) <= set(allowed) or len(set(args.classes)) != len(args.classes):
        parser.error(f"Select distinct classes from {allowed}")
    if not all(0 <= r < 1 for r in args.ratios):
        parser.error("Use ratios in [0,1). Total dropout is a loader-only boundary test.")
    args.ratios = sorted({0., *args.ratios})
    args.seeds = sorted(set(args.seeds))
    return args


def conditions(args):
    yield 0., None
    for ratio in args.ratios:
        if ratio:
            for seed in args.seeds:
                yield ratio, seed


def splits(root, category):
    train = TrainDataset(category, 224, str(root))
    test = TestDataset(category, 224, str(root))
    if not len(train) or set(test.labels) != {0, 1}:
        raise ValueError(f"{category}: require normal training data and both test labels.")
    return train, test


def mask_id(mask):
    return sha256(np.packbits(mask.cpu().numpy()).tobytes()).hexdigest()


def save_rows(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=first.keys())
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def audit(args):
    from verify_category import verify_dropout
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    for category in args.classes:
        train, test = splits(args.root, category)
        records = []
        for i in range(len(train)):
            (rgb, xyz, depth), label = train[i]
            valid = (xyz != 0).all(0)
            n = int(valid.sum())
            if (label or not all(t.shape == (3, 224, 224) and torch.isfinite(t).all()
                                 for t in (rgb, xyz, depth)) or n < 128):
                raise ValueError(f"Invalid training input: {train.img_paths[i]}")
            records.append(dict(sample=Path(train.img_paths[i][0]).relative_to(train.img_path).as_posix(),
                                valid=n, mask_sha256=mask_id(valid)))
            if (i+1) % 100 == 0:
                print(f"{category} train {i+1}/{len(train)}", flush=True)
        save_rows(args.out / f"{category}_train.csv", records)
        rows = []
        for i, seed in enumerate(args.seeds):
            ratios = args.ratios if i == 0 else args.ratios[1:]
            if ratios:
                rows.extend(verify_dropout(args.root, category, ratios, seed, include_mask=True))
                print(f"{category}: {len(rows)} test input checks", flush=True)
        if len(rows) != len(test) * len(list(conditions(args))):
            raise ValueError("Incomplete condition grid")
        for row in rows:
            if row["ratio"] == 0:
                row["seed"] = None
        save_rows(args.out / f"{category}_test.csv", rows)
        print(f"{category}: train={len(train)}, test={len(test)}, "
              f"below FPS={sum(r['retained'] < 1024 for r in rows)}, "
              f"below KNN={sum(r['retained'] < 128 for r in rows)}")


if __name__ == "__main__":
    audit(resolve(options(argparse.ArgumentParser(description=__doc__))))
