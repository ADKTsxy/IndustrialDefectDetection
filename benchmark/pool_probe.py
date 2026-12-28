"""R3 diagnostic using XYZ as fixed proxy features, without model weights."""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'M3DM'))
from dataset import GlobalDropoutTestDataset, TestDataset


def pool(x, mask, normalize):
    avg = F.avg_pool2d(x * mask, 3, 1)
    if normalize:
        avg = avg / F.avg_pool2d(mask.float(), 3, 1).clamp_min(1e-7)
    return F.adaptive_avg_pool2d(avg, 56)


def main():
    torch.set_num_threads(1)
    args = ('CandyCane', 224, str(root / 'samples/eyecandies_preprocessed'))
    clean = TestDataset(*args)
    inputs = [item[0][1] for item in clean]
    assert len(inputs) == 4
    print('ratio,ordinary_pct,masked_pct,masked_lower_cases,total')
    for ratio in (0, .1, .3, .5, .7, .9):
        rows = []
        for seed in (42, 43, 44):
            ds = GlobalDropoutTestDataset(*args, dropout_ratio=ratio, seed=seed)
            for i, x in enumerate(inputs):
                y = ds[i][0][1]
                full, kept = [(v.isfinite() & v.ne(0)).all(0, keepdim=True) for v in (x, y)]
                errors = []
                for normalize in (False, True):
                    ref = pool(x, full, normalize)
                    delta = pool(x, kept, normalize) - ref
                    errors.append(100 * delta.norm() / ref.norm())
                rows.append(torch.stack(errors))
        e = torch.stack(rows)
        assert torch.isfinite(e).all() and (ratio or not e.any())
        a, b = e.mean(0)
        print(f'{ratio},{a:.3f},{b:.3f},{int((e[:,1]<e[:,0]).sum())},{len(e)}')


if __name__ == '__main__':
    main()
