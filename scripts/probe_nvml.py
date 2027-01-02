"""Test matching Jammy NVIDIA libraries in a child process, without installing packages."""
import argparse
import hashlib
import lzma
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


DRIVER = "595.112.07"
VERSION = DRIVER + "-0ubuntu0.22.04.1"
PACKAGE = "libnvidia-compute-595"
SNAPSHOT = "https://snapshot.ubuntu.com/ubuntu/20261215T120000Z/"
DIST = "dists/jammy-updates/"
INDEX = "multiverse/binary-amd64/Packages.xz"
KEYRING = "/usr/share/keyrings/ubuntu-archive-keyring.gpg"
SMI = "/usr/bin/nvidia-smi"
SYSTEM = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}


def fetch(relative, dest, limit):
    print("Fetching", relative, flush=True)
    subprocess.run(["/usr/bin/curl", "-q", "-fsSL", "--proto", "=https", "--retry", "2",
                    "--connect-timeout", "15", "--max-time", "300", "--max-filesize", str(limit),
                    "-o", str(dest), SNAPSHOT + relative], env=SYSTEM, check=True)
    if dest.stat().st_size > limit:
        raise SystemExit("Unexpected download size")


def verify(path, size, digest):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise SystemExit(f"Unexpected type or size for {path.name}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise SystemExit(f"SHA256 mismatch for {path.name}")


def index_info(release):
    for field in ("Origin: Ubuntu", "Suite: jammy-updates", "Codename: jammy"):
        if field not in release.splitlines():
            raise SystemExit("Unexpected Ubuntu archive")
    _, header, sha256 = release.partition("\nSHA256:\n")
    if not header:
        raise SystemExit("Ubuntu archive has no SHA256 section")
    for row in sha256.splitlines():
        if not row.startswith(" "):
            break
        digest, size, name = row.split()
        if name == INDEX and re.fullmatch("[0-9a-f]{64}", digest):
            return int(size), digest
    raise SystemExit("No signed SHA256 for the amd64 multiverse index")


def package_info(index):
    for paragraph in index.split("\n\n"):
        if not paragraph.startswith(f"Package: {PACKAGE}\n"):
            continue
        fields = dict(line.split(": ", 1) for line in paragraph.splitlines()
                      if not line.startswith(" ") and ": " in line)
        if fields.get("Version") != VERSION or fields.get("Architecture") != "amd64":
            continue
        path = fields["Filename"]
        if not re.fullmatch(r"pool/multiverse/n/nvidia-graphics-drivers-595/"
                            + re.escape(f"{PACKAGE}_{VERSION}_amd64.deb"), path):
            raise SystemExit("Unexpected package path")
        return path, int(fields["Size"]), fields["SHA256"]
    raise SystemExit(f"Snapshot does not list {PACKAGE} {VERSION}. No library loaded.")


def verified_package(work, cache):
    release = work / "InRelease"
    fetch(DIST + release.name, release, 4 << 20)
    signed = subprocess.check_output(["/usr/bin/gpgv", "--homedir", str(work), "--keyring",
                                      KEYRING, "--output", "-", str(release)], env=SYSTEM)
    size, digest = index_info(signed.decode())
    index = work / "Packages.xz"
    fetch(DIST + INDEX, index, 32 << 20)
    verify(index, size, digest)
    with lzma.open(index, "rt", encoding="utf-8") as f:
        name, size, digest = package_info(f.read())
    print("Ubuntu signature and index verified:", name, flush=True)
    deb = cache / Path(name).name
    if not deb.exists():
        download = work / "download.deb"
        fetch(name, download, 256 << 20)
        verify(download, size, digest)
        download.replace(deb)
    verify(deb, size, digest)
    print("Verified package SHA256:", digest, flush=True)
    return deb


def private_libs(deb, work):
    # Extract package data only. No maintainer scripts or changes to the system linker.
    root = work / "extracted"
    subprocess.run(["/usr/bin/dpkg-deb", "-x", str(deb), str(root)], env=SYSTEM, check=True)
    libs = work / "lib"
    libs.mkdir()
    for stem in ("libnvidia-ml", "libcuda"):
        source = root / "usr/lib/x86_64-linux-gnu" / f"{stem}.so.{DRIVER}"
        if source.is_symlink() or not source.is_file() or not source.resolve().is_relative_to(root):
            raise SystemExit(f"Expected {source.name} missing from verified package")
        source.rename(libs / f"{stem}.so.1")
    return libs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-knn", type=int, metavar="GPU",
                        help="Also run the existing idle-GPU KNN test on this physical index")
    args = parser.parse_args()
    if sys.platform != "linux" or os.geteuid() == 0:
        raise SystemExit("Run as an ordinary Linux user without sudo.")
    current = subprocess.run([SMI, "-L"], env=SYSTEM, capture_output=True, text=True, timeout=15)
    if current.returncode == 0:
        print("System nvidia-smi works. Use the normal GPU checks without a private driver.")
        return
    if "Driver/library version mismatch" not in current.stdout + current.stderr:
        raise SystemExit(current.stdout + current.stderr or "Unexpected nvidia-smi error")
    kernel = Path("/proc/driver/nvidia/version")
    if DRIVER not in kernel.read_text().splitlines()[0].split():
        raise SystemExit("Loaded kernel module changed. Recheck the server before continuing.")
    cache = Path.home() / "m3dm_setup" / "nvml-jammy-595.112.07"
    cache.mkdir(mode=0o700, exist_ok=True)
    if cache.is_symlink() or cache.stat().st_uid != os.getuid() or cache.stat().st_mode & 0o077:
        raise SystemExit("Expected a private cache directory owned by the current user")
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp).resolve()
        libs = private_libs(verified_package(work, cache), work)
        if DRIVER not in kernel.read_text().splitlines()[0].split():
            raise SystemExit("Kernel module changed during download")
        env = dict(SYSTEM, LD_LIBRARY_PATH=str(libs))
        subprocess.run([SMI], env=env, check=True, timeout=20)
        print("PRIVATE NVML PROBE PASSED (temporary child environment only)", flush=True)
        if args.check_knn is not None:
            child = dict(os.environ, LD_LIBRARY_PATH=str(libs), PATH=SYSTEM["PATH"],
                         PYTHONNOUSERSITE="1")
            child.pop("LD_PRELOAD", None)
            check = Path(__file__).resolve().with_name("check_knn.py")
            subprocess.run([sys.executable, "-B", str(check), "--gpu", str(args.check_knn)],
                           env=child, check=True)


if __name__ == "__main__":
    main()
