# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with
code in this repository.

## Project Overview

**lowesslib** is a high-performance Python library for LOWESS (Locally Weighted
Scatterplot Smoothing) implemented in C++17 with SIMD (AVX2/FMA on x86_64, NEON
on arm64) and OpenMP parallelization. It exposes `smooth()`, `histogram()`, `interact()`, and
`expectile()` to Python via pybind11.

## Build

Requires: C++17 compiler with OpenMP support, pybind11. Builds on Linux and
macOS, x86_64 and arm64. Both `Makefile` and `setup.py` choose the SIMD flags from
the CPU architecture (`-mavx2 -mfma` on x86_64; none on arm64, where NEON is
baseline). On macOS they also locate libomp: the active Python env first
(`conda install llvm-openmp`), then Homebrew. Override with
`make OMP_PREFIX=...` or `LIBOMP_PREFIX=... pip install .`. `make NO_SIMD=1`
builds the scalar fallback.

```bash
git clone https://github.com/aleon1138/lowess-lib.git

# Install (builds the C++ extension in-place)
pip install .

# Or build directly via Make
make
```

## Testing

```bash
# Build the extension and run the test suite
make test

# Python tests only (requires lowesslib.so in the repo root, i.e. `make`)
python -m pytest tests/ -v

# Run a single test
python -m pytest tests/test_lowess.py::TestLowess::test_smooth_avx -v
```

Tests compare the C++ extension against a Numba reference implementation
(`ext/lowesslib_numba.py`) and SciPy for expectile regression.

`tests/test_lowess.py` also defines a `benchmark()` helper, which is not
collected by pytest — import and call it directly to time `smooth()` against
the Numba reference across a range of input sizes.

## C++ Formatting

```bash
make format   # runs astyle with project flags (-A4 -S -z2 -n -j)
```

## Architecture

The library has four C++ source files. All intrinsics are in `simd.cc`;
`lowess.cc` and `expectile.cc` are platform-neutral and have no `#ifdef`s.

- **`simd.cc`** / **`inc/simd.h`** — Every platform-specific line. `inc/simd.h`
  declares the accumulator structs (`coeff_t`, `covar_t`, `wsum_t`) and one
  function per hot loop (`intercept_sums()`, `histogram_sum()`,
  `interact_sums()`, `expectile_sums()`). Each function covers the whole array:
  a vector loop over the largest multiple of the SIMD width, then a scalar tail
  using the exact `gauss_kernel()`. The backend is chosen at compile time:
  AVX2+FMA (8 lanes), NEON (4 lanes), or scalar (`-DLOWESSLIB_NO_SIMD`, or
  any other CPU). The module attribute `lowesslib._simd_backend` reports which.

  Both vector backends approximate `exp()` with the same bit trick and the same
  `FAST_EXP_SCALE`/`FAST_EXP_BIAS` constants. NEON's `vcvtnq_s32_f32` rounds
  the same way as `_mm256_cvtps_epi32`, so AVX2 and NEON produce bit-identical
  kernel weights. Any new backend must keep that, and must honour
  `GAUSS_CUTOFF` the same way.
- **`lowess.cc`** — `solve_intercept()` (local linear fit), `histogram_kernel()`
  and `interact_kernel()`. These turn the sums from `simd.cc` into estimates.

  The weights are computed in float but the normal-equation sums **must** be
  accumulated in double. `solve_intercept()` divides by
  `x00*x11 - x01*x01`, which nearly cancels whenever the local window sits off
  to one side of the data; float accumulation over a large `n` does not leave
  enough significant digits to survive it, and the tails of the fit degenerate
  into noise.

  Three guards decide when a fit is refused (returning NaN, never 0):
  `GAUSS_CUTOFF` truncates the kernel to compact support, so a window with no
  nearby data is genuinely empty rather than sharing one floor weight;
  `MAX_EXTRAPOLATION` bounds `|x01/x00|`, the distance in bandwidths to the
  supporting data's centre of mass, which is also the factor amplifying any
  slope error; and `COND_TOL` bounds the cancellation in the denominator.
  `ext/lowesslib_numba.py` mirrors all three and the tests compare against it,
  so the constants must be kept in sync.
- **`expectile.cc`** — Expectile regression by IRLS. The loss is convex and
  piecewise quadratic, so `expectile_sums()` fixes the asymmetric weights from
  the current residuals and `solve_normal_equations()` solves the resulting
  weighted least squares problem; it converges in ~5 passes. `tau = 0.5` makes
  the weights constant, so it is the same system `solve_intercept()` solves and
  is returned directly from the seed pass.

  The convergence test **must** stay relative — it is measured against the
  weighted RMS of `y` in the window. An absolute tolerance is really a
  tolerance on the scale of `y` and on how much kernel weight the window
  carries, which is what made the previous Nelder-Mead solver quit early on
  sparse windows and return fits that were not scale-equivariant.

- **`inc/kernel.h`** — `GAUSS_CUTOFF`, `MAX_EXTRAPOLATION`, `COND_TOL` and
  `gauss_kernel()`, shared by `lowess.cc`, `expectile.cc` and `simd.cc`. Every estimator
  has to agree on where the kernel stops and on when a fit is refused.
- **`lowesslib.cc`** — Pybind11 bindings. All public API lives here: input
  validation, NaN handling, bin generation, and `parallel_apply()` which
  dispatches kernel calls across OpenMP threads.

The key performance techniques:
- SIMD evaluates the kernel on 8 (AVX2) or 4 (NEON) floats at a time; the
  tail of each array goes through scalar code, so tests that need the exact
  scalar path (e.g. `test_smooth_avx_tail`) use fewer than 4 points
- OpenMP parallelizes across the output interpolation points
- Arrays larger than `MAX_SIZE` (100,000) are sub-sampled before sorting to
  avoid the O(n log n) bottleneck

