#ifndef LOWESSLIB_SIMD_H
#define LOWESSLIB_SIMD_H

/*
 * The hot loops of the library: kernel-weighted sums over the whole input.
 *
 * Every intrinsic lives behind this interface, in simd.cc, which picks a
 * backend at compile time (AVX2+FMA on x86_64, NEON on aarch64, scalar
 * otherwise) and finishes each array with a scalar tail. Callers see neither
 * the vector width nor the backend; they only turn the sums into estimates.
 */


/*
 * Accumulated in double. The intercept is recovered from
 * `(x11*xy0 - x01*xy1) / (x00*x11 - x01*x01)`, and that denominator suffers
 * heavy cancellation whenever the local window sits off to one side of the
 * data (`x01*x01` approaches `x00*x11`). Summing hundreds of thousands of
 * terms in float leaves fewer significant digits than the cancellation eats,
 * so the tails of the fit degenerate into noise.
 */
struct coeff_t {
    double x00;
    double x01;
    double x11;
    double xy0;
    double xy1;
};


struct covar_t {
    float xx;
    float xy;
};


/*
 * Weighted normal-equation sums for a local linear fit, accumulated in double
 * for the same reason as coeff_t: the solve divides by `s00*s11 - s01*s01`,
 * which cancels heavily once the window sits off to one side of the data.
 */
struct wsum_t {
    double s00;
    double s01;
    double s11;
    double sy0;
    double sy1;
    double syy;
};


/*
 * Normal-equation sums for a kernel-weighted local linear fit at `x0`, with
 * `u = (x0 - x)/h` and squared kernel weights `w*w`.
 */
coeff_t intercept_sums(const float *x, const float *y, float x0, float h, int n);


/*
 * Unnormalised kernel density sum at `x0`: sum of `w((x0 - x)/h)`.
 */
float histogram_sum(const float *x, float x0, float h, int n);


/*
 * Kernel-weighted `sum(x*x*w*w)` and `sum(x*y*w*w)` at `z0`, `u = (z0 - z)/h`.
 */
covar_t interact_sums(const float *x, const float *y, const float *z,
                      float z0, float h, int n);


/*
 * One IRLS pass for expectile regression, over precomputed `u` and kernel
 * weights `w`. The expectile weight `t` is `tau` where the residual under the
 * current fit `(a, b)` is non-negative and `1-tau` elsewhere, so the sums
 * depend on the fit and have to be rebuilt each pass.
 *
 * At `tau = 0.5` the weight is constant and this reduces to ordinary weighted
 * least squares, independent of `a` and `b`.
 */
wsum_t expectile_sums(const float *y, const float *u, const float *w, int n,
                      float tau, float a, float b);


/*
 * Kernel weights for a window at `x0`: writes `u = (x - x0)/h` and
 * `w = kernel(u)` to `u_out`/`w_out`, and returns `sum(w*w)` and
 * `sum(w*w*u)`, accumulated in double.
 */
struct wmoment_t {
    double sw2;
    double sw2u;
};

wmoment_t kernel_weights(const float *x, float x0, float h, int n,
                         float *u_out, float *w_out);


/*
 * Which backend simd.cc was compiled with: "avx2", "neon" or "scalar".
 */
const char *simd_backend();

#endif
