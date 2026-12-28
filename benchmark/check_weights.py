"""Small real-data CPU integration check. Never produces benchmark scores."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from protocol import ROOT, splits
from run_m3dm import digest, settings, run_class
from m3dm_runner import M3DM
from models import models


def cpu_fps(xyz, count):
    # Test-only greedy FPS, starting at index 0. Ties can differ from CUDA.
    assert xyz.device.type == "cpu" and xyz.size(0) == 1
    points = xyz[0]
    nearest = torch.full((len(points),), torch.inf)
    ids = torch.zeros(count, dtype=torch.long)
    for i in range(1, count):
        distance = (points - points[ids[i-1]]).square().sum(1)
        torch.minimum(nearest, distance, out=nearest)
        ids[i] = nearest.argmax()
    return points[ids].unsqueeze(0), ids.unsqueeze(0)


def cpu_model(config):
    model = M3DM(config)
    divider = model.methods[config.method_name].deep_feature_extractor.xyz_backbone.group_divider

    def cpu_knn(points, centers):
        distances = torch.cdist(centers, points, compute_mode="donot_use_mm_for_euclid_dist")
        return distances.topk(config.group_size, largest=False)

    divider.knn = cpu_knn
    return model


def check(args):
    config = settings(args)
    info = {"mode": "cpu_integration_only", "checkpoints": {
        Path(path).name: digest(Path(path)) for path in (
            config.point_checkpoint, config.rgb_checkpoint, config.fusion_module_path)}}
    for name, value in info["checkpoints"].items():
        print(name, value)
    if args.weights_only:
        M3DM(config)
        print("PASS: loaded DINO, Point-MAE and UFF")
        return
    train, test = splits(args.root, args.category)
    if len(train) < 3:
        raise ValueError("Require three normal training examples")
    info["category"] = args.category
    info["test_size"] = len(test)
    info["operators"] = "CPU FPS and KNN substitutes, not CUDA"
    info["inputs"] = []
    with TemporaryDirectory() as tmp, patch.object(models, "fps", cpu_fps), \
            patch("m3dm_runner.get_data_loader", return_value=DataLoader(train)):
        args.out = Path(tmp)
        folder = args.out / args.category
        for result in run_class(args, config, args.category, cpu_model):
            tag = "baseline" if not result["ratio"] else "r0.9_s42"
            with (folder / f"{tag}.csv").open(encoding="utf8") as f:
                for row in csv.DictReader(f):
                    del row["score"]
                    info["inputs"].append(dict(condition=tag, **row))
            print(f"{tag}: {result['samples']} predictions and three metric checks passed")
        info["fit"] = json.loads((folder/"fit.json").read_text(encoding="utf8"))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf8") as f:
            json.dump(info, f, indent=2)
    print("PASS: real CPU pipeline with substitute operators. No performance claim.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["mvtec3d", "eyecandies"], default="mvtec3d")
    parser.add_argument("--weights", type=Path, default=ROOT/"checkpoints")
    parser.add_argument("--weights-only", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--audit", type=Path, help="Directory with the CPU protocol CSVs")
    opt = parser.parse_args()
    mv = opt.dataset == "mvtec3d"
    args = SimpleNamespace(**vars(opt), root=ROOT/"datasets"/("mvtec3d_bagel" if mv else "eyecandies_candycane"),
                           category="bagel" if mv else "CandyCane", timm_pretrained=False,
                           mode="smoke", ratios=[0., .9], seeds=[42])
    torch.set_num_threads(2)
    with patch("torch.cuda.is_available", return_value=False):
        check(args)
