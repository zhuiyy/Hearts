"""Build the local rollout library shared by both Hongrui models."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SUFFIX = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
DLL = HERE / "results" / ("search" + SUFFIX)


def main():
    compiler = os.environ.get("CXX", "g++")
    flags = ["-std=c++17", "-O3"]
    if sys.platform == "win32":
        flags += ["-shared", "-static"]
    else:
        flags += ["-fPIC", "-dynamiclib" if sys.platform == "darwin" else "-shared"]
    DLL.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DLL.parent) as build:
        target = Path(build) / DLL.name
        subprocess.run([compiler, *flags, str(HERE / "search.cpp"), "-o", str(target)], check=True)
        target.replace(DLL)

    from .API import kernel

    kernel()
    print(f"Loaded Hongrui search kernel from {DLL}")


if __name__ == "__main__":
    main()
