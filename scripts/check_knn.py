"""Compare installed CUDA KNN and M3DM grouping with an independent CPU reference."""
import sys
from pathlib import Path
from unittest.mock import patch

from build_knn import VERSION
from check_pointnet2 import require_idle, select_gpu


def reference(xyz, centers, k):
    # Small integer coordinates give exact squared distances, including equal-distance ties.
    delta = centers[:, :, None, :].cpu() - xyz[:, None, :, :].cpu()
    squared = delta.square().sum(-1)
    ids = squared.argsort(dim=-1, stable=True)[..., :k]
    return squared.gather(-1, ids).sqrt(), ids


def check_values(KNN, Group, device):
    import torch

    def exact(actual, expected):
        if actual.device != device:
            raise RuntimeError("Unexpected output device")
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    # Cover both insertion phases, incomplete 16-wide blocks, ties and the k=N boundary.
    t = torch.arange(133, dtype=torch.float32)
    base = torch.stack([t + 1, t % 7, t % 11], dim=1)
    xyz = torch.stack([base, base.flip(0) + 5])
    with torch.no_grad():
        for n, k in ((133, 128), (128, 128), (17, 1)):
            points = xyz[:, :n].contiguous()
            centers = points[:, :17].contiguous()
            dist, ids = KNN(k=k, transpose_mode=True)(points.to(device), centers.to(device))
            expected_dist, expected_ids = reference(points, centers, k)
            exact(ids, expected_ids)
            if dist.device != device:
                raise RuntimeError("Unexpected distance device")
            torch.testing.assert_close(dist.cpu(), expected_dist, rtol=1e-6, atol=1e-6)
            print(f"KNN N={n} Q=17 k={k} passed")

        points = xyz[:1]
        groups, centers, ids, fps_ids = Group(5, 128)(points.to(device))
        selected = points[:, fps_ids.cpu()[0].long()]
        exact(centers, selected)
        _, expected_ids = reference(points, selected, 128)
        exact(ids, expected_ids)
        exact(groups, points[0, expected_ids] - selected.unsqueeze(2))
        print("M3DM Group indices and centered coordinates match exactly.")


def main():
    gpu, uuid = select_gpu(__doc__)
    import torch
    from models.models import Group

    with patch("torch.utils.cpp_extension.load", side_effect=RuntimeError("Unexpected JIT")):
        import knn_cuda
        from pointnet2_ops import pointnet2_utils  # Import both extensions before using the GPU.

        binary = Path(knn_cuda._knn.__file__).resolve()
        if (knn_cuda.__version__ != VERSION or binary.suffix != ".so"
                or not binary.is_relative_to(Path(sys.prefix).resolve())):
            raise SystemExit("Expected the pinned KNN wheel in the active environment.")
        require_idle(uuid)
        if torch.cuda.device_count() != 1:
            raise SystemExit("Expected exactly one visible CUDA device.")
        print(f"Physical GPU {gpu} -> cuda:0 ({torch.cuda.get_device_name(0)})")
        print("Extension:", binary)
        check_values(knn_cuda.KNN, Group, torch.device("cuda:0"))
    print("KNN_CUDA AND M3DM GROUP PASSED")


if __name__ == "__main__":
    main()
