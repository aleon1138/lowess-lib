#ifndef LOWESSLIB_KERNEL_H
#define LOWESSLIB_KERNEL_H

#include <cmath>

/*
 * Shared between `lowess.cc` and `expectile.cc`. Every estimator in the
 * library has to agree on where the kernel stops and on when a fit is too
 * poorly supported to report, so these live in one place rather than being
 * restated per translation unit.
 */

/*
 * The Gaussian is truncated at exp(-GAUSS_CUTOFF), i.e. it has compact support
 * over |u| < sqrt(2*GAUSS_CUTOFF), about 7.75 bandwidths. Past that the weight
 * is below 1e-13 and contributes nothing to a well-posed fit, but keeping it
 * non-zero is actively harmful -- see kernel_f32() in simd.cc.
 *
 * The SIMD and scalar paths must agree on this cutoff, or results will shift
 * depending on where an input happens to fall relative to a multiple of 8.
 */
#define GAUSS_CUTOFF 30.0f


/*
 * How far, in bandwidths, the data supporting a fit may sit from the point
 * being estimated before the fit is refused. See solve_intercept() for why
 * this is the natural quantity to bound. Interior windows sit at ~0 and a
 * one-sided window at a true data boundary at 1/sqrt(pi) ~= 0.56, so 3 leaves
 * legitimate edge fits untouched.
 */
#define MAX_EXTRAPOLATION 3.0


/*
 * `s00*s11 - s01*s01` is a difference of two nearly equal products, so testing
 * it against 0 is not enough: once the local window carries no real spread in
 * `u`, what survives the subtraction is pure round-off of either sign, and
 * dividing by it yields noise. Compare against the scale of the terms instead.
 * Windows that are merely off to one side of the data still retain ~1e-5 of
 * that scale, while genuinely degenerate ones land at ~1e-16.
 */
#define COND_TOL 1e-12


/*
 * Integral of the kernel relative to that of an exact Gaussian, sqrt(2*pi),
 * for normalising histogram(). The fast exp() in simd.cc is off by
 * -2.4%..+3.6% depending on its argument and overestimates on average, so
 * the kernel holds 0.88% more mass than a Gaussian. This value comes from
 * integrating the kernel in float64 over its support while reproducing its
 * float32 arithmetic exactly (midpoint rule; 2e7 and 8e7 intervals agree to
 * every digit shown). ext/lowesslib_numba.py carries the same constant.
 */
#define KERNEL_MASS 1.008816093

#endif
