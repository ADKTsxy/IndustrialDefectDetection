"""Rebuild or record the project's local M3DM changes without editing the submodule."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "M3DM"
WORK = ROOT / "M3DM"
PATCH = ROOT / "patches" / "m3dm.patch"
EXTRA = ("utils/dataset_layout.py", "utils/low_memory_dbscan.py")


def git(*args, cwd=ROOT, env=None):
    return subprocess.check_output(["git", *args], cwd=cwd, env=env)


def check_base():
    if not (UPSTREAM / ".git").exists():
        raise SystemExit("Run git submodule update --init --recursive first.")
    base = git("rev-parse", ":third_party/M3DM").strip()
    if git("rev-parse", "HEAD", cwd=UPSTREAM).strip() != base or git(
        "status", "--porcelain", cwd=UPSTREAM
    ):
        raise SystemExit("Expected a clean, pinned third_party/M3DM checkout.")


def changes(work, tmp):
    # A private index compares only upstream files and explicitly listed additions.
    # Never stage samples, checkpoints or credentials from the working directory.
    env = dict(os.environ, GIT_INDEX_FILE=str(tmp / "index"))
    args = ("--work-tree=" + str(work), "-c", "core.autocrlf=input",
            "-c", "core.safecrlf=false", "-c", "core.filemode=false")
    files = git("ls-files", "-z", cwd=UPSTREAM).decode().split("\0")[:-1]
    for name in [*files, *EXTRA]:
        if not (work / name).is_file():
            raise SystemExit(f"Missing {work / name}, refusing to record a deletion.")
    git(*args, "read-tree", "HEAD", cwd=UPSTREAM, env=env)
    git(*args, "add", "-N", "--", *EXTRA, cwd=UPSTREAM, env=env)
    return git(*args, "diff", "--binary", "--full-index", "--no-ext-diff", "--no-color",
               "--no-renames", "--diff-algorithm=myers", "--unified=3",
               "--src-prefix=a/", "--dst-prefix=b/", "HEAD", cwd=UPSTREAM, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "save"), nargs="?", default="prepare")
    action = parser.parse_args().action
    check_base()
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".m3dm-") as name:
        tmp = Path(name)
        if action == "prepare" and not WORK.exists():
            stage = tmp / "source"
            # Match the exact mixed LF/CRLF blobs even when clone settings differ.
            git("-c", "core.autocrlf=false", "checkout-index", "--all",
                f"--prefix={stage.as_posix()}/", cwd=UPSTREAM)
            git("-c", "core.autocrlf=false", "apply", "--whitespace=nowarn",
                "--directory=" + stage.relative_to(ROOT).as_posix(),
                "patches/m3dm.patch")
            if changes(stage, tmp) != PATCH.read_bytes():
                raise SystemExit("Restored files differ from the recorded changes.")
            stage.rename(WORK)
        else:
            diff = changes(WORK, tmp)
            if action == "save":
                if not diff:
                    raise SystemExit("Refusing to replace the patch with an empty file.")
                pending = tmp / "new.patch"
                pending.write_bytes(diff)
                pending.replace(PATCH)
                print("Updated patches/m3dm.patch. Review git diff before committing.")
                return
            if diff != PATCH.read_bytes():
                raise SystemExit("Local M3DM differs from the patch. No files overwritten.")
    print("OK: M3DM matches the pinned submodule plus patches/m3dm.patch")


if __name__ == "__main__":
    main()
