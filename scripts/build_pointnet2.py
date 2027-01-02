"""Build and load-test the pinned PointNet2 wheel for RTX 4080 without installing it."""
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch
import zipfile


REVISION = "b5ceb6d9ca0467ea34beb81023f96ee82228f626"
ARCH_LINE = 'os.environ["TORCH_CUDA_ARCH_LIST"] = "3.7+PTX;5.0;6.0;6.1;6.2;7.0;7.5"'
SETUP = Path.home() / "m3dm_setup"
SOURCE = SETUP / "Pointnet2_PyTorch"


def prepare(source, dest):
    # Export committed files only. Ignore local edits and untracked build products.
    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=source)

    if git("rev-parse", "HEAD").decode().strip() != REVISION:
        raise SystemExit(f"Expected Pointnet2_PyTorch at {REVISION}")
    archive = git("archive", "--format=zip", REVISION + ":pointnet2_ops_lib")
    with zipfile.ZipFile(io.BytesIO(archive)) as files:
        files.extractall(dest)
    for name in ("setup.py", "pointnet2_ops/pointnet2_utils.py"):
        path = dest / name
        text = path.read_text(encoding="utf-8")
        if text.count(ARCH_LINE) != 1:
            raise SystemExit(f"Unexpected architecture setting in {name}")
        path.write_text(text.replace(ARCH_LINE, 'os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")'),
                        encoding="utf-8")


def check_wheel(wheel, unpacked):
    with zipfile.ZipFile(wheel) as files:
        files.extractall(unpacked)
    sys.path.insert(0, str(unpacked))
    try:
        # Fail on an import error instead of letting upstream JIT mask a broken wheel.
        with patch("torch.utils.cpp_extension.load", side_effect=RuntimeError("Unexpected JIT fallback")):
            from pointnet2_ops import _ext, pointnet2_utils

        binary = Path(_ext.__file__).resolve()
        if binary.parent != unpacked.resolve() / "pointnet2_ops" or binary.suffix != ".so":
            raise SystemExit(f"Unexpected extension path: {binary}")
        for name in ("furthest_point_sample", "gather_operation"):
            if not callable(getattr(pointnet2_utils, name, None)):
                raise SystemExit(f"Missing PointNet2 operation: {name}")
    finally:
        sys.path.pop(0)


def configure_headers(cuda, nvidia):
    # nvcc knows its target directory, but plain C++ files include CUDA headers too.
    roots = [cuda / "include", cuda / "targets/x86_64-linux/include"]
    includes = roots + [root / "cccl" for root in roots]
    # Minimal toolkit installs may rely on PyTorch's NVIDIA packages for math headers.
    includes.extend(nvidia / lib / "include" for lib in ("cublas", "cusparse", "cusolver", "curand"))
    paths = [str(p) for p in includes if p.is_dir()]
    if os.environ.get("CPATH"):
        paths.append(os.environ["CPATH"])
    if paths:
        os.environ["CPATH"] = os.pathsep.join(paths)

    headers = ("cuda_runtime_api.h", "cuda_runtime.h", "crt/host_config.h", "cusparse.h",
               "cublas_v2.h", "cublasLt.h", "cusolverDn.h")
    probe = "".join(f"#if !__has_include(<{h}>)\n#error Missing {h}\n#endif\n" for h in headers)
    compiler = os.environ.get("CXX", "c++")
    result = subprocess.run([compiler, "-std=c++20", "-E", "-x", "c++", "-"],
                            input=probe, text=True, stdout=subprocess.DEVNULL)
    if result.returncode:
        print("Checked include directories:", *includes, sep="\n  ", file=sys.stderr)
        raise SystemExit("CUDA header check failed before building the wheel.")
    print("CUDA header check passed:", *paths, sep="\n  ", flush=True)


def configure_build(label):
    os.environ.update(CUDA_VISIBLE_DEVICES="", TORCH_CUDA_ARCH_LIST="8.9", MAX_JOBS="1",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cuda = Path(os.environ.get("CUDA_HOME") or Path.home() / "miniconda3/envs/m3dm-cuda126")
    os.environ["CUDA_HOME"] = str(cuda)
    os.environ["PATH"] = str(cuda / "bin") + os.pathsep + os.environ["PATH"]
    import torch
    from torch.utils.cpp_extension import is_ninja_available

    if torch.version.cuda != "12.6" or not (cuda / "bin/nvcc").is_file() or not is_ninja_available():
        raise SystemExit("Check PyTorch cu126, CUDA_HOME/bin/nvcc and Ninja in the m3dm environment.")
    print(f"{label}, torch {torch.__version__}, CUDA_HOME={cuda}, sm_89", flush=True)
    configure_headers(cuda, Path(torch.__file__).resolve().parent.parent / "nvidia")


def main():
    configure_build(f"PointNet2 {REVISION}")
    with tempfile.TemporaryDirectory(dir=SETUP, prefix="pointnet2-build-") as tmp:
        work = Path(tmp)
        prepare(SOURCE, work / "src")
        subprocess.run([
            sys.executable, "-m", "pip", "--isolated", "wheel", "--no-index", "--no-deps",
            "--no-build-isolation", "--no-cache-dir", "-v", "--wheel-dir", str(work / "dist"), ".",
        ], cwd=work / "src", check=True)
        wheel, = (work / "dist").glob("pointnet2_ops-*.whl")
        check_wheel(wheel, work / "unpacked")
        output = Path(tempfile.mkdtemp(dir=SETUP, prefix="pointnet2-wheel-")) / wheel.name
        shutil.copyfile(wheel, output)
        print("POINTNET2 WHEEL BUILD AND LOAD PASSED")
        print("Wheel:", output)


if __name__ == "__main__":
    main()
