"""CPU-only input audit for M3DM. No model inference or training."""
import argparse
import csv
import sys
from hashlib import blake2b
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "M3DM"))
from utils.dataset_layout import check_aligned, paired_sample_paths, read_image
import tifffile


def read_grid(rgb, xyz, gt, size=224):
    points = tifffile.imread(xyz)
    mask = read_image(gt, 'L') if gt else None
    check_aligned(read_image(rgb, 'RGB'), points, mask, xyz)
    h, w = points.shape[:2]
    # Match torch interpolate(mode='nearest') for XYZ and PIL nearest for GT.
    v, u = np.arange(size) * h // size, np.arange(size) * w // size
    grid = points[v[:, None], u]
    defect = np.zeros((size, size), dtype=bool)
    if mask is not None:
        defect = np.asarray(Image.fromarray(mask).resize((size, size), Image.NEAREST)) > 127
    valid = (np.isfinite(grid) & (grid != 0)).all(axis=-1)
    return grid[valid], defect[valid], int(defect.sum())


def audit(category, rgb, xyz, gt, ratios, seeds, k=128, groups=1024):
    points, defect, gt_pixels = read_grid(rgb, xyz, gt)
    n = len(points)
    relative = rgb.relative_to(category / 'test').as_posix()
    if n < k:
        raise ValueError(f'{rgb}: only {n} valid points on the clean grid')
    # At each retained point compare the same query location in both clouds.
    # This is a geometric diagnostic, not the actual CUDA FPS center selection.
    original = cKDTree(points).query(points, k=[k])[0][:, 0]
    for ratio in ratios:
        for seed in (seeds if ratio else [None]):
            keep = np.ones(n, dtype=bool)
            count = int(ratio * n)
            if count:
                identity = f'{seed}/{category.name}/{relative}'.encode('utf-8')
                key = int.from_bytes(blake2b(identity, digest_size=16).digest(), 'little')
                rng = np.random.default_rng(key)
                keep[rng.choice(n, size=count, replace=False)] = False
            retained = points[keep]
            status = 'ok'
            factor = ''
            if len(retained) < k:
                status = 'insufficient_knn'
            else:
                if len(retained) < groups:
                    status = 'below_fps_groups'
                before = original[keep]
                after = cKDTree(retained).query(retained, k=[k])[0][:, 0]
                if np.any(before > 0):
                    factor = round(float(np.median(after[before > 0] / before[before > 0])), 5)
            yield dict(category=category.name, sample=relative, ratio=ratio, seed=seed,
                       valid=n, dropped=count, retained=len(retained), gt_pixels=gt_pixels,
                       gt_valid=int(defect.sum()), gt_retained=int(defect[keep].sum()),
                       median_knn128_radius_ratio=factor, status=status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Preprocessed dataset directory containing class folders')
    parser.add_argument('--category', help='Optionally select one class')
    parser.add_argument('--ratios', nargs='+', type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    args = parser.parse_args()
    if any(not 0 <= r <= 1 for r in args.ratios):
        parser.error('Ratios must be in [0, 1]')
    ratios = sorted({0.0, *args.ratios})
    writer = None
    for split in sorted(args.root.glob('*/test')):
        if args.category and args.category != split.parent.name:
            continue
        for group in sorted(p for p in split.iterdir() if p.is_dir()):
            for paths in paired_sample_paths(group, require_gt=group.name != 'good'):
                for row in audit(split.parent, *paths, ratios, sorted(set(args.seeds))):
                    if writer is None:
                        writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
    if writer is None:
        parser.error('No paired test samples found for the requested dataset and category')


if __name__ == '__main__':
    main()
