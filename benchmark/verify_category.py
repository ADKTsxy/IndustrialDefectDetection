"""Compare a processed category with its raw files, then exercise test-time dropout."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import tifffile
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "M3DM"))
from dataset import TestDataset, GlobalDropoutTestDataset
from utils.dataset_layout import check_aligned, paired_sample_paths, read_image


def require(condition, path, message):
    if not condition:
        raise ValueError(f"{path}: {message}")


def compare_eye(folder, key, rgb, xyz, gt):
    def path(suffix):
        return folder / "data" / f"{key}_{suffix}"

    require(np.array_equal(rgb, read_image(path("image_4.png"), "RGB")), folder, "RGB mismatch")
    if gt is not None:
        raw_gt = read_image(path("mask.png"), "L")
        require(np.array_equal(gt > 127, raw_gt != 0), path("mask.png"), "GT mismatch")
    # Undo the output axis convention and project retained points back to pixels.
    v, u = np.nonzero((xyz != 0).any(-1))
    require(len(v) > 0, path("depth.png"), "empty foreground")
    world = xyz[v, u][:, [0, 2, 1]] * [10., 10., -10.]
    pose = np.loadtxt(path("pose.txt"))
    camera = world @ pose[:3, :3].T + pose[:3, 3]
    bounds = yaml.safe_load(path("info_depth.yaml").read_text(encoding="utf8"))["normalization"]
    scale = (float(bounds["max"]) - float(bounds["min"])) / 65535
    depth = read_image(path("depth.png"))[v, u] * scale + float(bounds["min"])
    require(np.max(np.abs(camera[:, 2] - depth)) < 2e-6, path("depth.png"), "depth mismatch")
    uv = camera[:, :2] / camera[:, 2:] * 711.11 + np.array(xyz.shape[1::-1]) / 2
    error = np.linalg.norm(uv - np.column_stack([u, v]), axis=1).max()
    require(error < .001, path("depth.png"), f"reprojection error {error} px")
    return float(error)


def compare_mvtec(group, key, rgb, xyz, gt):
    raw = tifffile.imread(group / "xyz" / f"{key}.tiff")
    color = read_image(group / "rgb" / f"{key}.png", "RGB")
    h, w = raw.shape[:2]
    side = ((max(h, w) + 99) // 100) * 100
    require(xyz.shape[:2] == (side, side), group, "padding size")
    top, left = (side - h)//2, (side - w)//2
    region = np.s_[top:top+h, left:left+w]
    valid = (xyz[region] != 0).any(-1)
    require(np.array_equal(xyz[region][valid], raw[valid]), group, f"{key} XYZ shifted")
    require(np.array_equal(rgb[region][valid], color[valid]), group, f"{key} RGB shifted")
    for image in (xyz, rgb):
        require(np.count_nonzero(image) == np.count_nonzero(image[region]), group, "nonzero padding")
    if gt is not None:
        expected = np.zeros_like(gt)
        expected[region] = read_image(group / "gt" / f"{key}.png", "L")
        require(np.array_equal(gt, expected), group, f"{key} GT shifted")


def compare_files(raw, output, eye):
    expected = set()
    for split in (("train", "val", "test_public") if eye else ("train", "validation", "test")):
        if eye:
            expected.update(("test" if split == "test_public" else split, p.name[:-10])
                            for p in (raw/split/"data").glob("*_depth.png"))
        else:
            expected.update((split, p.parents[1].name, p.stem)
                            for p in (raw/split).glob("*/xyz/*.tiff"))
    seen = set()
    errors = []
    for group in sorted(p for p in output.glob("*/*") if p.is_dir()):
        split = group.parent.name
        for color, points, mask in paired_sample_paths(group, require_gt=split == "test" and
                                                      (eye or group.name != "good")):
            key = color.stem
            ident = (split, key) if eye else (split, group.name, key)
            require(ident in expected and ident not in seen, color, "extra or duplicate output")
            seen.add(ident)
            rgb, xyz = read_image(color, "RGB"), tifffile.imread(points)
            gt = read_image(mask, "L") if mask else None
            check_aligned(rgb, xyz, gt, points)
            require(np.isfinite(xyz).all() and (xyz != 0).all(-1).any(), points, "invalid cloud")
            if split == "test":
                require(bool(gt is not None and (gt > 127).any()) == (group.name != "good"),
                        color, "inconsistent label")
            if eye:
                folder = raw / ("test_public" if split == "test" else split)
                errors.append(compare_eye(folder, key, rgb, xyz, gt))
            else:
                compare_mvtec(raw / split / group.name, key, rgb, xyz, gt)
            if len(seen) % 100 == 0:
                print(f"Verified {len(seen)}/{len(expected)} files", flush=True)
    require(seen and seen == expected, output, f"missing outputs: {sorted(expected - seen)[:3]}")
    print(f"PASS: {len(seen)} matched samples", flush=True)
    if errors:
        print(f"Max reprojection error: {max(errors):.8f} px")


def verify_dropout(root, category, ratios, seed, include_mask=False):
    if include_mask:
        from protocol import mask_id
    args = (category, 224, str(root))
    baseline = TestDataset(*args)
    require(len(baseline) > 0, root, "empty test set")
    variants = [GlobalDropoutTestDataset(*args, ratio, seed) for ratio in ratios]
    for ds in variants:
        require(ds.img_paths == baseline.img_paths, root, "sample order changed")
    for i in range(len(baseline)):
        (rgb, xyz, depth), gt, label, path = baseline[i]
        valid = (xyz != 0).all(0)
        require(bool(torch.isfinite(xyz).all()), path, "nonfinite test coordinates")
        n = int(valid.sum())
        require(bool(gt.any()) == bool(label), path, "empty or inconsistent resized label")
        for ds in variants:
            (img, out, z), mask, target, key = ds[i]
            require((path, label) == (key, target) and torch.equal(img, rgb)
                    and torch.equal(mask, gt), path, "metadata, RGB or GT changed")
            gone = valid & (out == 0).all(0)
            require(int(gone.sum()) == int(n * ds.dropout_ratio)
                    and torch.equal(out, xyz.masked_fill(gone, 0))
                    and torch.equal(z, depth.masked_fill(gone, 0)), path, "unexpected dropout")
            kept = valid & ~gone
            row = dict(category=category, sample=Path(path).relative_to(baseline.img_path).as_posix(),
                       label=label, ratio=ds.dropout_ratio, seed=seed, valid=n, retained=int(kept.sum()),
                       gt_pixels=int(gt.sum()), gt_retained=int((gt[0].bool() & kept).sum()))
            if include_mask:
                row["mask_sha256"] = mask_id(kept)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["mvtec3d", "eyecandies"])
    parser.add_argument("raw", type=Path)
    parser.add_argument("processed", type=Path)
    parser.add_argument("category")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--ratios", type=float, nargs="+", default=[0, .1, .3, .5, .7, .9])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    compare_files(args.raw / args.category, args.processed / args.category, args.dataset == "eyecandies")
    rows = list(verify_dropout(args.processed, args.category, args.ratios, args.seed))
    args.csv.parent.mkdir(exist_ok=True, parents=True)
    with args.csv.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"PASS: {len(rows)} test input checks")


if __name__ == "__main__":
    main()
