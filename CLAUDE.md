# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with
code in this repository.

## Project Overview

**lowesslib** is a high-performance Python library for LOWESS (Locally Weighted
Scatterplot Smoothing) implemented in C++17 with SIMD (AVX2/FMA on x86_64, NEON
on arm64) and OpenMP parallelization. It exposes `smooth()`, `histogram()`, `interact()`,
`expectile()` and `forecast()` to Python via pybind11.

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
(`ext/lowesslib_numba.py`) and SciPy for expectile regression. Both references
reproduce the library's kernel weights bit for bit (`lowesslib_numba.kernel()`), so the
tolerances are at the level of float32 round-off (~1e-5 or tighter), not of
the `exp()` approximation. If a test needs loosening, suspect a kernel
mismatch first.

`tests/test_lowess.py` also defines a `benchmark()` helper, which is not
collected by pytest — import and call it directly to time `smooth()` against
the Numba reference across a range of input sizes.

## C++ Formatting

```bash
make format   # runs astyle with project flags (-A4 -S -z2 -n -j)
```

## Architecture

The library has five C++ source files. All intrinsics are in `simd.cc`;
`lowess.cc`, `expectile.cc` and `forecast.cc` are platform-neutral and have no
`#ifdef`s.

- **`simd.cc`** / **`inc/simd.h`** — Every platform-specific line. `inc/simd.h`
  declares the accumulator structs (`coeff_t`, `covar_t`, `wsum_t`,
  `wmoment_t`) and one function per hot loop (`intercept_sums()`,
  `histogram_sum()`, `interact_sums()`, `kernel_weights()`,
  `expectile_sums()`, `forecast_weights()`, `weighted_dot()`). Each function
  covers the whole array: a vector loop over the largest multiple of the SIMD
  width, then a scalar tail. The backend
  is chosen at compile time: AVX2+FMA (8 lanes), NEON (4 lanes), or scalar
  (`-DLOWESSLIB_NO_SIMD`, or any other CPU). The module attribute
  `lowesslib._simd_backend` reports which.

  There is **one** Gaussian kernel, written on the squared radius
  (`kernel_sq_f32()` / `kernel_sq_ps()` / `kernel_sq_f32x4()`): the 1-D
  kernels pass `u*u`, `forecast_weights()` the sum of squares over columns.
  It has a fast `exp()` that builds the IEEE-754 bit pattern of the result
  directly (`FAST_EXP_SCALE`/`FAST_EXP_BIAS`; error
  -2.4%..+3.6%). `kernel_ps()` (AVX2), `kernel_f32x4()` (NEON) and the scalar
  `kernel_f32()` perform the same float operations in the same order, so the
  weights are **bit-identical** on every backend and in the scalar tail: no
  result depends on the CPU or on `n % SIMD_WIDTH`. That holds only because
  the build passes `-ffp-contract=off` (the compiler must not fuse the scalar
  kernel's multiply-adds on its own) and because `nearbyint()`,
  `_mm256_cvtps_epi32` and `vcvtnq_s32_f32` all round to nearest, ties to
  even. A new backend must keep this, and must honour `GAUSS_CUTOFF` the same
  way. A more accurate polynomial `exp()` was benchmarked and rejected: it is
  1.6-2.6x slower in `smooth`, `histogram` and `interact`, and the fast
  kernel's error is well below the statistical noise.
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
  `ext/lowesslib_numba.py` mirrors all three, and the kernel itself bit for bit
  (`_kernel()` for Numba, `kernel()` for NumPy). The tests compare against it
  at float32 round-off, so the constants and the kernel must be kept in sync.

  `histogram_kernel()` divides by `KERNEL_MASS` as well as `sqrt(2*pi)`: the
  fast `exp()` overestimates on average, and the kernel holds 0.88% more mass
  than a Gaussian. `test_histogram` checks that the density integrates to 1.
- **`expectile.cc`** — Expectile regression by IRLS. The loss is convex and
  piecewise quadratic, so `expectile_sums()` fixes the asymmetric weights from
  the current residuals and `solve_normal_equations()` solves the resulting
  weighted least squares problem; it converges in ~5 passes. `tau = 0.5` makes
  the weights constant, so it is the same system `solve_intercept()` solves,
  with the same kernel weights (from `kernel_weights()`), and agrees with
  `smooth()` to round-off. It is returned directly from the seed pass.

  The convergence test **must** stay relative — it is measured against the
  weighted RMS of `y` in the window. An absolute tolerance is really a
  tolerance on the scale of `y` and on how much kernel weight the window
  carries, which is what made the previous Nelder-Mead solver quit early on
  sparse windows and return fits that were not scale-equivariant.

- **`forecast.cc`** — `solve_forecast()`, multivariate local linear
  regression for `forecast()`. `x` is column-major (the bindings take
  Fortran-ordered arrays), and the kernel uses the Euclidean radius after each
  column is divided by its own bandwidth. Rows go in blocks of
  `FORECAST_BLOCK`, so the per-thread scratch space does not grow with `n`.
  `forecast_weights()` writes `u` and `w*w` for a block, `weighted_dot()`
  builds the Gram matrix of `[1, u, y]` in double, and the system is solved
  in centred form by Cholesky. The guards generalize `solve_intercept()`:
  `|ubar| > MAX_EXTRAPOLATION`, and every Cholesky pivot is checked against
  `COND_TOL` times its uncentred second moment. With one column this is the
  same test as `solve_intercept()`, so `forecast(x[:,None], ...)` matches
  `smooth()` to round-off (`test_forecast_1d_matches_smooth`). The default
  bandwidth is `regression_bandwidth()` per column at the rate
  `n^(-1/(m+4))`, so with one column it is `smooth()`'s default exactly.
- **`inc/kernel.h`** — `GAUSS_CUTOFF`, `MAX_EXTRAPOLATION`, `COND_TOL` and
  `KERNEL_MASS`, shared by `lowess.cc`, `expectile.cc`, `forecast.cc` and
  `simd.cc`. Every estimator has to agree on where the kernel stops and on
  when a fit is refused.
- **`lowesslib.cc`** — Pybind11 bindings. All public API lives here: input
  validation, NaN handling, bin generation, and `parallel_apply()` which
  dispatches kernel calls across OpenMP threads.

  Default bandwidths: `regression_bandwidth()` is shared by `smooth()`,
  `expectile()` and `interact()`, so `expectile(tau=0.5)` matches `smooth()`
  with defaults too. It is `0.45*sqrt(2) * robust_scale() * n^(-1/5)`, and
  the `sqrt(2)` is there because those estimators square the kernel weights.
  `histogram()` uses Silverman's `0.9 * robust_scale() * n^(-1/5)`, where
  `robust_scale()` is `min(std, IQR/1.349)`. The constant 0.45 was chosen
  against oracle-best bandwidths on curved test functions. The old fixed
  `1.414*IQR` (smooth) and `0.2*IQR` (expectile and interact) did not shrink
  with `n`, and the former was close to a global linear fit.
  `ext/lowesslib_numba.py` mirrors the rule in `_regression_bandwidth()`.

The key performance techniques:
- SIMD evaluates the kernel on 8 (AVX2) or 4 (NEON) floats at a time; the
  tail of each array goes through the scalar twin of the same kernel.
  `test_smooth_avx_tail` uses fewer than 4 points to cover the scalar-only path
- `expectile()` computes its kernel weights once per bin with
  `kernel_weights()`, then reuses them for every IRLS pass
- OpenMP parallelizes across the output interpolation points
- Arrays larger than `MAX_SIZE` (100,000) are sub-sampled before sorting to
  avoid the O(n log n) bottleneck

