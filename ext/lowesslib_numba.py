"""
LOWESS: Locally Weighted Scatter plot Smoothing
"""

import math

import numpy as np
import numba


def _subsample_sort(x):
    step = max(1, len(x) // 100_000)
    return np.sort(x[::step])


def _interquartile_range(x):
    x = _subsample_sort(x)
    n = len(x)
    return x[n * 3 // 4] - x[n // 4]


def _regression_bandwidth(x, dims=1):
    """Mirrors regression_bandwidth() in lowesslib.cc."""
    xs = _subsample_sort(x)
    sd = np.sqrt(np.mean((xs.astype("f8") - xs.astype("f8").mean()) ** 2))
    a = min(sd, float(_interquartile_range(x)) / 1.349)
    a = a if a > 0 else sd
    return np.float32(0.45 * np.sqrt(2) * a * len(x) ** (-1.0 / (dims + 4)))


def _process_bins_array(x, bins):
    if hasattr(bins, "__len__"):
        return np.array(bins, dtype="f").squeeze()
    x = _subsample_sort(x)
    if bins < len(x):
        idx = np.arange(1, bins + 1) * float(len(x) - 1) / float(bins + 1)
        return x[np.around(idx).astype("l")]
    return x


# Must match inc/kernel.h
GAUSS_CUTOFF = 30.0
MAX_EXTRAPOLATION = 3.0
COND_TOL = 1e-12
KERNEL_MASS = 1.008816093

# Must match the fast exp() in simd.cc
_FAST_EXP_SCALE = np.float32(12102203.1615614)  # (1 << 23) / log(2)
_FAST_EXP_BIAS = (127 << 23) - 298765
_F32_NEG_HALF = np.float32(-0.5)
_F32_CUTOFF = np.float32(-GAUSS_CUTOFF)


@numba.njit
def _kernel(u):
    """
    Scalar twin of kernel_f32() in simd.cc, bit for bit. `u` must be a
    float32. Returns the float32 weight as a float64 (exactly).

    The fast exp() builds the IEEE-754 bit pattern of the result directly.
    The pattern is decoded here with ldexp rather than reinterpreted: for
    0 < -x <= GAUSS_CUTOFF it always encodes a normal float32.
    """
    x = _F32_NEG_HALF * (u * u)
    if not x > _F32_CUTOFF:
        return 0.0
    bits = np.int64(np.rint(_FAST_EXP_SCALE * x)) + _FAST_EXP_BIAS
    mantissa = 1.0 + (bits & 0x7FFFFF) / 8388608.0
    return math.ldexp(mantissa, (bits >> 23) - 127)


def kernel(u):
    """
    Array version of _kernel(): the library's kernel weights for float32 `u`,
    via a direct bit-pattern reinterpretation. For use in tests.
    """
    u = np.asarray(u, dtype=np.float32)
    return kernel_sq(u * u)


def kernel_sq(uu):
    """
    The library's kernel weights for a float32 squared radius `uu`, as
    kernel_sq_f32() in simd.cc. kernel(u) is kernel_sq(u*u); forecast() passes
    the sum of squares over its columns. For use in tests.
    """
    uu = np.asarray(uu, dtype=np.float32)
    x = _F32_NEG_HALF * uu
    keep = x > _F32_CUTOFF
    x = np.maximum(x, _F32_CUTOFF)
    bits = np.rint(_FAST_EXP_SCALE * x).astype(np.int32) + np.int32(_FAST_EXP_BIAS)
    return np.where(keep, bits.view(np.float32), np.float32(0)).astype(np.float64)


@numba.njit(parallel=True)
def _solve_intercept(x, y, x_out, h):
    assert len(x) == len(y), "input length mismatch"
    assert h > 0, "invalid bandwidth"

    # `u` is formed in float32 exactly as simd.cc does, so the weights match
    k = np.float32(1.0) / np.float32(h)

    # Bins the kernel refuses to fit stay NaN, matching the C++ kernel
    y_out = np.full(len(x_out), np.nan, dtype="f")
    for j in numba.prange(len(x_out)):
        x00, x01, x11, xy0, xy1 = 0.0, 0.0, 0.0, 0.0, 0.0
        for i in range(len(x)):
            uf = (x_out[j] - x[i]) * k
            w = np.float32(_kernel(uf))
            w2 = np.float64(w * w)  # squared in float32, as in simd.cc
            u = np.float64(uf)
            x00 += w2
            x01 += w2 * u
            x11 += w2 * u * u
            xy0 += w2 * y[i]
            xy1 += w2 * y[i] * u

        if x00 <= 0 or abs(x01 / x00) > MAX_EXTRAPOLATION:
            continue  # no data, or the window is extrapolating

        numer = x11 * xy0 - x01 * xy1
        denom = x00 * x11 - x01 * x01
        if denom > COND_TOL * x00 * x11:
            y_out[j] = numer / denom
    return y_out


def smooth(x, y, bins=100, bandwidth=None):
    """
    Perform LOWESS (Locally Weighted Scatterplot Smoothing) on one-dimensional data.

    Parameters
    ----------
    x : array_like, shape (N,)
        Independent variable.

    y : array_like, shape (N,)
        Dependent (response) variable.

    bins : int or sequence of scalars, optional
        If an integer, specifies the number of quantiles in `x` to use as
        interpolation points. If a sequence, it is treated as the exact
        interpolation point locations.

    bandwidth : float, optional
        Kernel bandwidth for smoothing, in the same units as `x`.
        Defaults to `0.45 * sqrt(2) * min(std, IQR/1.349) * N**(-1/5)`.

    Returns
    -------
    xi : ndarray
        Interpolation point locations in `x`.

    yi : ndarray
        Smoothed, interpolated values of `y` at `xi`.
    """

    # Work in float32, as the library does, so `u` and `h` round identically
    x = np.asarray(x, dtype="f")
    y = np.asarray(y, dtype="f")
    x_out = _process_bins_array(x, bins)
    if bandwidth is None:
        h = _regression_bandwidth(x)
    else:
        h = np.float32(bandwidth)
    return x_out, _solve_intercept(x, y, x_out, h)
