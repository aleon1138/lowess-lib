import os
import platform
import shutil
import subprocess
import sys
import warnings

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup


def _brew_libomp():
    """Homebrew's libomp prefix, if Homebrew is installed and has it."""
    brew = shutil.which("brew")
    if brew:
        try:
            out = subprocess.run([brew, "--prefix", "libomp"], capture_output=True,
                                 text=True, timeout=30, check=True)
            yield out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    yield "/opt/homebrew/opt/libomp"
    yield "/usr/local/opt/libomp"


def _find_libomp():
    """
    Apple clang ships without an OpenMP runtime. Prefer the libomp of the
    Python environment being built for (e.g. conda's llvm-openmp), so the
    extension shares one runtime with numpy & co, then Homebrew's.
    """
    def candidates():
        yield os.environ.get("LIBOMP_PREFIX")
        yield sys.prefix
        yield os.environ.get("CONDA_PREFIX")
        yield from _brew_libomp()

    for prefix in candidates():
        if prefix and os.path.isfile(os.path.join(prefix, "include", "omp.h")) \
                  and os.path.isfile(os.path.join(prefix, "lib", "libomp.dylib")):
            return prefix
    return None


def _build_flags():
    # See Makefile for why -ffp-contract=off
    compile_args = ["-O3", "-ffp-contract=off"]
    link_args = []

    # SIMD backend (see simd.cc). AVX2+FMA must be enabled explicitly on
    # x86_64; NEON is part of the baseline arm64/aarch64 ISA.
    if platform.machine().lower() in ("x86_64", "amd64"):
        compile_args += ["-mavx2", "-mfma"]

    if sys.platform == "darwin":
        prefix = _find_libomp()
        if prefix:
            compile_args += ["-Xpreprocessor", "-fopenmp", f"-I{prefix}/include"]
            # Link libomp by path: `-L{prefix}/lib` would also capture whatever
            # else lives there, e.g. conda's own libc++.
            link_args += [f"{prefix}/lib/libomp.dylib", f"-Wl,-rpath,{prefix}/lib"]
        else:
            warnings.warn("libomp not found, building lowesslib without OpenMP: "
                          "`conda install llvm-openmp` or `brew install libomp`, "
                          "or set LIBOMP_PREFIX")
    else:
        compile_args += ["-fopenmp"]
        link_args += ["-fopenmp"]

    return compile_args, link_args


compile_args, link_args = _build_flags()

ext_modules = [
    Pybind11Extension(
        "lowesslib",
        sources=["lowess.cc", "lowesslib.cc", "expectile.cc", "forecast.cc", "simd.cc"],
        depends=["inc/kernel.h", "inc/simd.h"],
        extra_compile_args=compile_args,
        extra_link_args=link_args,
        cxx_std=17,
    ),
]

setup(ext_modules=ext_modules)
