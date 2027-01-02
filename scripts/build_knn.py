"""Build the reviewed Linux KNN_CUDA sources offline, without JIT or installation."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch
import zipfile

from build_pointnet2 import SETUP, configure_build


REVISION = "8b21dbfc86988f56588a5ed8ca3cc354122c5656"
VERSION = "0.2+m3dm.8b21dbf.1"
# Git blob IDs from the reviewed snapshot. Never check out or run its ninja or setup.py.
BLOBS = {
    "__init__.py": "31dabeff95462b9055a5a8cd2bb9e0cd5bf372d0",
    "version.py": "1068a6f95225bcae179e38178356227435793aa6",
    "csrc/cuda/knn.cpp": "4becb820abcc77e0e299dd02edfbe1a38a316e33",
    "csrc/cuda/knn.cu": "5cd29951a27d0325cf04ecfbd8865a2ef14b46e1",
}

BUILD = """\
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(name="KNN_CUDA", version="{version}", packages=["knn_cuda"], install_requires=["torch"],
      ext_modules=[CUDAExtension("knn_cuda._knn", ["knn_bindings.cpp", "knn.cu"],
                                 extra_compile_args={{"cxx": ["-O2"], "nvcc": ["-DCUDA_HAS_FP16=1"]}})],
      cmdclass={{"build_ext": BuildExtension}})
"""

# The kernel uses signed int offsets, 16-wide tiles and Linux long indices.
GUARDS = """\
    static_assert(sizeof(long) == 8, "KNN needs 64-bit long");
    TORCH_CHECK(ref.dim() == 2 && query.dim() == 2 && ref.size(0) == query.size(0),
                "KNN expects matching D x N and D x Q inputs");
    TORCH_CHECK(ref.device() == query.device(), "KNN device mismatch");
    TORCH_CHECK(k > 0 && k <= ref.size(1), "KNN requires 1 <= k <= N");
    TORCH_CHECK(ref.size(0) > 0 && query.size(1) > 0, "Empty KNN input");
    TORCH_CHECK(ref.size(1) <= 65535 * 16 && ref.size(1) <= INT_MAX / query.size(1) &&
                ref.size(0) + 16 <= INT_MAX / ref.size(1) &&
                ref.size(0) + 16 <= INT_MAX / query.size(1), "KNN size exceeds kernel limits");
    const c10::cuda::CUDAGuard guard(ref.device());
"""


def read_blob(repo, name):
    data = subprocess.check_output(
        ["git", "--no-replace-objects", "cat-file", "blob", f"{REVISION}:knn_cuda/{name}"], cwd=repo)
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != BLOBS[name]:
        raise SystemExit(f"Unexpected Git blob for {name}")
    return data


def prepare(repo, dest):
    files = {name: read_blob(repo, name) for name in BLOBS}
    package = dest / "knn_cuda"
    package.mkdir(parents=True)
    # Retain upstream knn(), the 1-to-0 index conversion and KNN.forward verbatim.
    init = files["__init__.py"].decode()
    init = init[:init.index("def load_cpp_ext")] + "from . import _knn\n\n" + init[init.index("def knn("):]
    (package / "__init__.py").write_text(init, encoding="utf-8")
    (package / "version.py").write_text(f'__version__ = "{VERSION}"\n', encoding="ascii")
    cpp = files["csrc/cuda/knn.cpp"].decode()
    cpp = "#include <climits>\n#include <c10/cuda/CUDAGuard.h>\n#include <c10/cuda/CUDAException.h>\n" + cpp
    cpp = cpp.replace("AT_ASSERTM(", "TORCH_CHECK(").replace(".data<", ".data_ptr<")
    cpp = cpp.replace("    int dim = ref.size(0);", GUARDS + "    int dim = ref.size(0);")
    cpp = cpp.replace("at::cuda::getCurrentCUDAStream()", "c10::cuda::getCurrentCUDAStream()")
    cpp = cpp.replace("    return {dist.slice", "    C10_CUDA_KERNEL_LAUNCH_CHECK();\n    return {dist.slice")
    if GUARDS not in cpp or "C10_CUDA_KERNEL_LAUNCH_CHECK();" not in cpp:
        raise SystemExit("KNN binding adaptation failed")
    # BuildExtension strips both source suffixes when naming Ninja objects.
    (dest / "knn_bindings.cpp").write_text(cpp, encoding="utf-8")
    (dest / "knn.cu").write_bytes(files["csrc/cuda/knn.cu"])
    (dest / "setup.py").write_text(BUILD.format(version=VERSION), encoding="ascii")


def check_wheel(wheel, unpacked):
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(unpacked)
    sys.path.insert(0, str(unpacked))
    try:
        with patch("torch.utils.cpp_extension.load", side_effect=RuntimeError("Unexpected JIT")):
            import knn_cuda
        binary = Path(knn_cuda._knn.__file__).resolve()
        if (binary.parent != unpacked.resolve() / "knn_cuda" or binary.suffix != ".so"
                or knn_cuda.__version__ != VERSION or not callable(knn_cuda._knn.knn)):
            raise SystemExit("Unexpected KNN extension or version")
        knn_cuda.KNN(k=128, transpose_mode=True)
    finally:
        sys.path.pop(0)


def main():
    if sys.platform != "linux":
        raise SystemExit("Run this build in the Linux m3dm environment.")
    repo = SETUP / "KNN_CUDA"
    # Use the same installed Ninja as the PointNet2 build, never a checkout binary.
    ninja = Path(sys.prefix) / "bin/ninja"
    if not ninja.is_file() or ninja.resolve().is_relative_to(repo.resolve()):
        raise SystemExit("Expected Ninja in the active Python environment.")
    os.environ["PATH"] = str(ninja.parent) + os.pathsep + os.environ["PATH"]
    with tempfile.TemporaryDirectory(dir=SETUP, prefix="knn-build-") as tmp:
        work = Path(tmp)
        prepare(repo, work / "src")
        print("KNN SOURCE CHECK PASSED (4 Git blobs)", flush=True)
        configure_build(f"KNN_CUDA {REVISION}")
        subprocess.run([
            sys.executable, "-m", "pip", "--isolated", "wheel", "--no-index", "--no-deps",
            "--no-build-isolation", "--no-cache-dir", "-v", "--wheel-dir", str(work / "dist"), ".",
        ], cwd=work / "src", check=True)
        wheel, = (work / "dist").glob("*.whl")
        check_wheel(wheel, work / "unpacked")
        output = Path(tempfile.mkdtemp(dir=SETUP, prefix="knn-wheel-")) / wheel.name
        shutil.copyfile(wheel, output)
        print("KNN_CUDA WHEEL BUILD AND LOAD PASSED")
        print("Wheel:", output)
        print("SHA256:", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
