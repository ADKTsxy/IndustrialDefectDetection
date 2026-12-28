"""One M3DM fit per class, with paired test conditions and a single clean baseline."""
import argparse
import csv
from hashlib import sha256
from importlib import metadata, util
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from protocol import ROOT, conditions, mask_id, options, resolve, save_rows, splits
from dataset import GlobalDropoutTestDataset, TestDataset
from main import build_parser

METRICS = ("image_rocauc", "pixel_rocauc", "au_pro")
OUTPUTS = ("image_preds", "image_labels", "pixel_preds", "pixel_labels", "predictions", "gts")


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def settings(args):
    # Reuse the upstream defaults, including coreset and fusion coefficients.
    config = build_parser().parse_args(["--use_uff", "--dataset_type", args.dataset,
                                        "--dataset_path", str(args.root)])
    config.point_checkpoint = str(args.weights / "pointmae_pretrain.pth")
    config.fusion_module_path = str(args.weights / "uff_pretrain.pth")
    config.rgb_checkpoint = "" if args.timm_pretrained else str(args.weights / "dino_vitbase8_pretrain.pth")
    if args.mode == "smoke":
        config.max_sample = 2  # The upstream loop stops after count > max_sample.
    return config


def preflight(args, config):
    issues, weights, data = [], {}, {}
    versions = {}
    for name in ("torch", "torchvision", "numpy", "scipy", "timm", "pandas", "scikit-learn",
                 "tifffile", "Pillow", "tqdm", "matplotlib"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            issues.append(f"Missing package: {name}")
    for module in ("pointnet2_ops", "knn_cuda"):
        if util.find_spec(module) is None:
            issues.append(f"Missing extension: {module}")
    gpu = torch.cuda.is_available()
    if not gpu:
        issues.append("CUDA unavailable")
    for name in (config.point_checkpoint, config.fusion_module_path, config.rgb_checkpoint):
        if not name:
            weights["DINO"] = "timm pretrained (cache or network)"
            continue
        path = Path(name)
        if not path.is_file() or path.stat().st_size < 1024:
            issues.append(f"Missing or invalid checkpoint: {name}")
            continue
        with path.open("rb") as f:
            prefix = f.read(200).lower().lstrip()
        if prefix.startswith((b"<", b"version https://git-lfs")):
            issues.append(f"Not a checkpoint: {path}")
        else:
            weights[path.name] = digest(path)
    for name in args.classes:
        try:
            train, test = splits(args.root, name)
            read_audit(args.audit, name, test, args)
            data[name] = dict(train=len(train), fit_count=min(len(train), config.max_sample+1),
                              good=test.labels.count(0), bad=test.labels.count(1))
        except (OSError, ValueError) as exc:
            issues.append(f"{name}: {exc}")
    report = dict(mode=args.mode, args=vars(args), config=vars(config), data=data,
                  conditions=list(conditions(args)), checkpoints=weights, versions=versions,
                  python=sys.version, cuda=torch.version.cuda,
                  device=torch.cuda.get_device_name(0) if gpu else None, issues=issues,
                  patch_sha256=digest(ROOT / "patches/m3dm.patch"))
    (args.out/"plan.json").write_text(json.dumps(report, default=str, indent=2), encoding="utf8")
    print(f"{args.dataset}: {data}, {len(report['conditions'])} conditions per class", flush=True)
    if issues:
        print("\n".join(issues))
    return issues


class PairedState:
    """Preserve upstream training/eval flags, replay RNG and BatchNorm buffers."""
    def __init__(self, method):
        self.method = method
        self.buffers = [(b, b.detach().clone()) for b in method.buffers()]
        self.py, self.np = random.getstate(), np.random.get_state()
        self.cpu = torch.get_rng_state()
        self.cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() else None

    def restore(self):
        random.setstate(self.py)
        np.random.set_state(self.np)
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state(self.cuda)
        with torch.no_grad():
            for current, saved in self.buffers:
                current.copy_(saved)
        for name in OUTPUTS:
            setattr(self.method, name, [])


def read_audit(path, category, test, args):
    """Require the same test identities, masks and labels as the CPU audit."""
    if path is None:
        return None
    expected = {}
    with (path/f"{category}_test.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = (float(row["ratio"]), int(row["seed"]) if row["seed"] else None, row["sample"])
            if row["category"] != category or key in expected:
                raise ValueError(f"Wrong category or duplicate audit input: {key}")
            expected[key] = (int(row["label"]), int(row["retained"]), row["mask_sha256"])
    for ratio, seed in conditions(args):
        names = {name for r, s, name in expected if (r, s) == (ratio, seed)}
        if names != {Path(p[0]).relative_to(test.img_path).as_posix() for p in test.img_paths}:
            raise ValueError(f"CPU audit and test split disagree: {category}, {ratio}, {seed}")
    return expected


def evaluate(method, config, category, indices, ratio, seed, state, folder, probe=False, audit=None):
    params = (category, config.img_size, config.dataset_path)
    ds = GlobalDropoutTestDataset(*params, ratio, seed) if ratio else TestDataset(*params)
    state.restore()
    loader = DataLoader(Subset(ds, indices), batch_size=1, shuffle=False, num_workers=0)
    divider = method.deep_feature_extractor.xyz_backbone.group_divider
    fps = []

    def capture(module, inputs, output):
        fps.append(int(output[3].unique().numel()))

    handle = divider.register_forward_hook(capture)
    records = []
    try:
        with torch.no_grad():
            for idx, (sample, mask, label, paths) in zip(indices, loader):
                relative = Path(paths[0]).relative_to(ds.img_path).as_posix()
                xyz = sample[1][0]
                valid = xyz.ne(0).all(0)
                n = int(valid.sum())
                if not torch.isfinite(xyz).all() or n < config.group_size:
                    raise ValueError(f"{relative}: {n} points or nonfinite coordinates")
                if ds.img_paths[idx][0] != paths[0] or int(label.item()) != ds.labels[idx]:
                    raise ValueError(f"Unexpected sample order at {relative}")
                mask_hash = mask_id(valid)
                if audit is not None and audit[ratio, seed, relative] != (int(label.item()), n, mask_hash):
                    raise ValueError(f"CPU audit mismatch: {relative}, ratio={ratio}, seed={seed}")
                try:
                    method.predict(sample, mask, label)
                except Exception as exc:
                    raise RuntimeError(f"Prediction failed: {relative}, N={n}, ratio={ratio}, seed={seed}") from exc
                if len(fps) != len(records)+1 or not 0 < fps[-1] <= min(n, config.num_group):
                    raise RuntimeError(f"Invalid FPS diagnostics: {relative}")
                score = float(np.asarray(method.image_preds[-1]).item())
                prediction = method.predictions[-1]
                if not np.isfinite(score) or not np.isfinite(prediction).all():
                    raise ValueError(f"Nonfinite prediction: {relative}")
                records.append(dict(sample=relative, label=int(label.item()), score=score, valid=n,
                                    mask_sha256=mask_hash, unique_fps=fps[-1]))
                if probe:
                    return score, prediction.copy()
    finally:
        handle.remove()
    if len(records) != len(indices):
        raise RuntimeError("Incomplete condition. No partial metrics will be reported.")
    method.calculate_metrics()
    result = {name: float(getattr(method, name)) for name in METRICS}
    if not all(np.isfinite(x) and 0 <= x <= 1.000001 for x in result.values()):
        raise ValueError(f"Invalid metrics: {result}")
    tag = "baseline" if not ratio else f"r{ratio}_s{seed}"
    save_rows(folder/f"{tag}.csv", records)
    return dict(category=category, ratio=ratio, seed=seed, samples=len(records),
                below_fps=sum(r["valid"] < config.num_group for r in records),
                min_unique_fps=min(fps), **result)


def run_class(args, config, name, factory):
    folder = args.out / name
    folder.mkdir()
    train, test = splits(args.root, name)
    audit = read_audit(getattr(args, "audit", None), name, test, args)
    indices = list(range(len(test)))
    if args.mode == "smoke":
        indices = [test.labels.index(0), test.labels.index(1)]
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    model = factory(config)
    method = model.methods[config.method_name]
    # No parameter updates during M3DM feature extraction. Keep the source's
    # module modes, normalization, fit limit, coreset sizes and DLF unchanged.
    model.fit(name)
    state = PairedState(method)
    info = dict(train_used=min(len(train), config.max_sample+1),
                banks={m: list(getattr(method, f"patch_{m}_lib").shape) for m in ("xyz", "rgb", "fusion")},
                backbone_training=method.deep_feature_extractor.training, uff_training=method.fusion.training)
    (folder/"fit.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    probe = evaluate(method, config, name, indices[:1], 0, None, state, folder, probe=True)
    for ratio, seed in conditions(args):
        start = time.monotonic()
        row = evaluate(method, config, name, indices, ratio, seed, state, folder, audit=audit)
        if not ratio:
            np.testing.assert_allclose(method.image_preds[0], probe[0], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(method.predictions[0], probe[1], rtol=1e-5, atol=1e-6)
        row.update(seconds=round(time.monotonic()-start, 2))
        if args.mode == "run":
            print(name, ratio, seed, {k: row[k] for k in METRICS}, flush=True)
        else:
            print(f"Smoke only: {name} ratio={ratio} seed={seed} OK", flush=True)
        yield row


def main():
    parser = options(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--mode", choices=["check", "smoke", "run"], default="check")
    parser.add_argument("--weights", type=Path, default=ROOT/"checkpoints")
    parser.add_argument("--audit", type=Path, help="Compare each input with the CPU protocol CSVs")
    parser.add_argument("--timm-pretrained", action="store_true", help="Allow timm cache/download for DINO")
    args = resolve(parser)
    args.weights = args.weights.resolve()
    if args.mode == "smoke":
        args.ratios, args.seeds = [0., .9], [42]
    subprocess.run([sys.executable, "-B", str(ROOT/"scripts/m3dm.py"), "check"], check=True)
    args.out.mkdir(parents=True, exist_ok=False)
    config = settings(args)
    if preflight(args, config):
        raise SystemExit(2)
    if args.mode == "check":
        print("Files and packages found. Run smoke to test model loading and CUDA kernels.")
        return
    try:
        from m3dm_runner import M3DM
        with (args.out/"metrics.csv").open("x", newline="", encoding="utf8") as stream:
            writer = None
            for category in args.classes:
                for row in run_class(args, config, category, M3DM):
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
        if args.mode == "run":
            from summarize import summarize
            summarize(args.out)
        (args.out/"COMPLETE").write_text(args.mode, encoding="utf8")
    except Exception:
        (args.out/"FAILED.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise


if __name__ == "__main__":
    main()
