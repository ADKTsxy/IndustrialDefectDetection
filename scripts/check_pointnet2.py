"""Check M3DM's FPS indices and gathered coordinates on one idle GPU."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


def query(gpu, fields):
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-" + fields, "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).strip()


def require_idle(uuid):
    usage = query(uuid, "gpu=utilization.gpu")
    if usage != "0" or query(uuid, "compute-apps=pid"):
        raise SystemExit("SKIPPED: GPU is busy or idle status is unknown. Retry when available.")


def check_fps(fps, device):
    import torch

    # Point 5 starts far from point 0 but is only one unit from selected point 3.
    xyz = torch.tensor([[[1, 2, 3], [2, 2, 3], [1, 5, 3], [1, 2, 10],
                         [6, 2, 3], [1, 2, 9], [1, 2, 5], [3, 3, 3]]], dtype=torch.float32)
    expected = torch.tensor([[0, 3, 4, 2, 7, 6]], dtype=torch.int32)
    with torch.no_grad():
        centers, indices = fps(xyz.to(device), expected.shape[1])
    if centers.device != device or indices.device != device:
        raise RuntimeError("FPS and gather must both return tensors on the selected device.")
    torch.testing.assert_close(indices.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(centers.cpu(), xyz[:, expected[0].long()], rtol=0, atol=0)
    print("FPS indices:", indices.cpu().tolist())
    print("Gather coordinates match exactly.")


def select_gpu(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--gpu", type=int, required=True, help="Physical index shown by nvidia-smi")
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("GPU index must be nonnegative")
    uuid = query(args.gpu, "gpu=uuid")
    if not uuid.startswith("GPU-") or len(uuid.splitlines()) != 1:
        raise SystemExit("Cannot identify a single physical GPU.")
    if os.environ.get("CUDA_VISIBLE_DEVICES", uuid) != uuid:
        raise SystemExit("CUDA_VISIBLE_DEVICES is already set. Check the existing GPU assignment.")
    require_idle(uuid)
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "M3DM"))
    return args.gpu, uuid


def main():
    gpu, uuid = select_gpu(__doc__)
    import torch
    from models.models import fps

    with patch("torch.utils.cpp_extension.load", side_effect=RuntimeError("Unexpected JIT fallback")):
        from pointnet2_ops import _ext, pointnet2_utils

        if pointnet2_utils._ext is not _ext:
            raise RuntimeError("PointNet2 did not load the installed extension.")
        require_idle(uuid)
        if torch.cuda.device_count() != 1:
            raise SystemExit("Expected exactly one visible CUDA device.")
        print(f"Physical GPU {gpu} -> cuda:0 ({torch.cuda.get_device_name(0)})")
        print("Extension:", _ext.__file__)
        check_fps(fps, torch.device("cuda:0"))
    print("POINTNET2 GPU FPS AND GATHER PASSED")


if __name__ == "__main__":
    main()
