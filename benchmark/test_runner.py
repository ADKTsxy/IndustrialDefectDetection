"""Offline tests. Synthetic features and scores are never saved as model results."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

from protocol import conditions, save_rows
from run_m3dm import run_class, settings, read_audit
from summarize import aggregate, summarize
from m3dm_runner import M3DM
from feature_extractors import features
from models.feature_fusion import FeatureFusionBlock
from models.models import load_checkpoint
from utils.dataset_layout import write_sample
from utils.au_pro_util import calculate_au_pro


class Divider(nn.Module):
    def forward(self, points):
        ids = torch.arange(12).view(1, -1)
        return None, points[:, :, :12].transpose(1, 2), None, ids


class TinyExtractor(nn.Module):
    """Small CPU fixture with RNG and mutable buffers for paired replay tests."""
    def __init__(self, **kwargs):
        super().__init__()
        self.xyz_backbone = nn.Module()
        self.xyz_backbone.group_divider = Divider()
        self.register_buffer("calls", torch.zeros(1))

    def forward(self, rgb, points):
        self.calls.add_(1)
        _, centers, _, ids = self.xyz_backbone.group_divider(points)
        image = nn.functional.adaptive_avg_pool2d(rgb, 8)
        return image + torch.rand(1)*.01 + self.calls*.01, points[:, :, :12], centers, None, ids


class TestRunner(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_audit(self):
        args = SimpleNamespace(ratios=[0, .9], seeds=[42])
        test = SimpleNamespace(img_path=self.root, img_paths=[(self.root/"a.png", None)])
        rows = [dict(category="bagel", sample="a.png", ratio=r, seed=s, label=0,
                     retained=10, mask_sha256="abcd") for r, s in conditions(args)]
        save_rows(self.root/"bagel_test.csv", rows)
        audit = read_audit(self.root, "bagel", test, args)
        self.assertEqual(audit[.9, 42, "a.png"], (0, 10, "abcd"))
        args.seeds.append(43)
        with self.assertRaises(ValueError):
            read_audit(self.root, "bagel", test, args)

    def test_metric_direction(self):
        gt = np.zeros((16, 16), dtype=np.float32)
        gt[3:6, 4:8] = 1
        pred = np.arange(256).reshape(16, 16)/1000 + gt
        self.assertAlmostEqual(calculate_au_pro([gt], [pred])[0], 1.)
        self.assertAlmostEqual(calculate_au_pro([gt], [-pred])[0], 0.)

    def test_aggregate(self):
        plan = dict(mode="run", issues=[], args=dict(dataset="fixture", classes=["a", "b"]),
                    data={c: dict(good=1, bad=1) for c in "ab"},
                    conditions=[[0, None], [.5, 42], [.5, 43]])
        rows = []
        for category, scores in [("a", [.9, .7, .8]), ("b", [.8, .6, .5])]:
            for (ratio, seed), score in zip(plan["conditions"], scores):
                rows.append(dict(category=category, ratio=ratio, seed=seed, samples=2,
                                 image_rocauc=score, pixel_rocauc=score, au_pro=score))
        df = pd.DataFrame(rows)
        for invalid in [df[:-1], pd.concat([df, df[:1]]), df.assign(samples=1)]:
            with self.assertRaises(ValueError):
                aggregate(plan, invalid)
        with self.assertRaises(ValueError):
            aggregate(dict(plan, mode="smoke"), df)
        (self.root/"plan.json").write_text(json.dumps(plan))
        save_rows(self.root/"metrics.csv", rows)
        summarize(self.root)
        macro = pd.read_csv(self.root/"summary.csv").query("category == 'macro'").iloc[1]
        self.assertAlmostEqual(macro.image_rocauc, .65)
        self.assertAlmostEqual(macro.image_rocauc_sd, 0.)
        self.assertAlmostEqual(macro.image_rocauc_delta_pp, -20.)
        self.assertTrue((self.root/"scores.png").stat().st_size > 1000)

    @patch("torch.cuda.is_available", return_value=False)
    @patch.object(features, "Model", TinyExtractor)
    def test_fit_once_and_replay(self, _cuda):
        from torch.utils.data import DataLoader
        from dataset import TrainDataset
        args = SimpleNamespace(root=self.root, dataset="mvtec3d", mode="run", weights=self.root,
                               timm_pretrained=False, ratios=[0, .3, .9], seeds=[42, 43], out=self.root/"output")
        args.out.mkdir()
        config = settings(args)
        config.f_coreset = .04
        rng = np.random.default_rng(42)
        for i, group in enumerate(("train/good", "train/good", "test/good", "test/crack")):
            rgb = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
            xyz = rng.uniform(.1, .8, (32, 32, 3)).astype("f")
            xyz[7:] = 0
            gt = np.zeros((32, 32), dtype=np.uint8)
            gt[2:5, 18:25] = 255
            write_sample(self.root/"bagel"/group, str(i), rgb, xyz, gt if i == 3 else None)
        # This synthetic checkpoint is created before run_class seeds the model.
        torch.manual_seed(0)
        fusion = FeatureFusionBlock(3, 3)
        torch.save({"model": fusion.state_dict()}, config.fusion_module_path)
        self.assertIn("model", load_checkpoint(config.fusion_module_path))
        train = TrainDataset("bagel", 224, str(self.root))
        with patch.object(features, "FeatureFusionBlock", return_value=fusion), \
             patch("m3dm_runner.get_data_loader", return_value=DataLoader(train)) as make_train:
            rows = list(run_class(args, config, "bagel", M3DM))
        make_train.assert_called_once()
        self.assertEqual([(r["ratio"], r["seed"]) for r in rows], list(conditions(args)))
        self.assertTrue(all(r["samples"] == 2 and r["min_unique_fps"] == 12 for r in rows))
        self.assertEqual(len(list((args.out/"bagel").glob("*.csv"))), len(rows))
        for path in (args.out/"bagel").glob("*.csv"):
            with path.open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
