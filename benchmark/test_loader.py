"""Run from the project root with a CPU build of PyTorch."""
import sys
from pathlib import Path
from hashlib import blake2b
import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "M3DM"))
from dataset import TestDataset, GlobalDropoutTestDataset


def main():
    torch.set_num_threads(1)
    args = ("CandyCane", 224, str(root / "samples/eyecandies_preprocessed"))
    clean = TestDataset(*args)
    assert len(clean) == 4
    cases = 0
    for ratio in (0, .1, .3, .5, .7, .9, 1):
        for seed in (42, 43, 44):
            ds = GlobalDropoutTestDataset(*args, dropout_ratio=ratio, seed=seed)
            assert ds.img_paths == clean.img_paths
            for i in range(len(ds)):
                (rgb, xyz, depth), gt, label, path = clean[i]
                (img, out, z), mask, target, key = ds[i]
                assert (label, path) == (target, key)
                assert torch.equal(rgb, img) and torch.equal(gt, mask)
                valid = ((xyz != 0) & torch.isfinite(xyz)).all(0)
                ids = np.flatnonzero(valid.numpy())
                rel = Path(path).relative_to(clean.img_path).as_posix()
                digest = blake2b(f"{seed}/CandyCane/{rel}".encode(), digest_size=16)
                rng = np.random.default_rng(int.from_bytes(digest.digest(), "little"))
                drop = torch.zeros_like(valid)
                drop.view(-1)[rng.choice(ids, int(len(ids)*ratio), replace=False)] = True
                assert torch.equal(out, xyz.masked_fill(drop, 0))
                assert torch.equal(z, depth.masked_fill(drop, 0))
                assert torch.equal(out, ds[i][0][1])
                cases += 1
    print(f"PASS: {cases} CPU dataset cases")


if __name__ == "__main__":
    main()
