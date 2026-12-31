"""Check PyTorch's CUDA extension build and load path without running a GPU kernel."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MAX_JOBS"] = "1"
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available, load

    if not torch.version.cuda or not CUDA_HOME or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
        raise SystemExit("Check CUDA-enabled PyTorch and CUDA_HOME/bin/nvcc.")
    if not is_ninja_available():
        raise SystemExit("Ninja is missing from PATH.")

    with TemporaryDirectory(prefix="m3dm-build-", dir=Path.home()) as tmp:
        cpp = Path(tmp) / "bindings.cpp"
        cu = Path(tmp) / "probe.cu"
        cpp.write_text(
            "#include <pybind11/pybind11.h>\n"
            "int header_version();\n"
            'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("version", &header_version); }\n',
            encoding="ascii",
        )
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void probe(float* x) { x[0] = 1.0f; }\n"
            "int header_version() { return CUDART_VERSION; }\n",
            encoding="ascii",
        )
        module = load(name="m3dm_cuda_probe", sources=[str(cpp), str(cu)],
                      build_directory=tmp, verbose=True)
        version = module.version()
        headers = f"{version // 1000}.{version % 1000 // 10}"
        if headers != torch.version.cuda:
            raise SystemExit(f"CUDA headers {headers} differ from PyTorch {torch.version.cuda}")
        print(f"CUDA EXTENSION BUILD AND LOAD PASSED (CUDA {headers})")


if __name__ == "__main__":
    main()
