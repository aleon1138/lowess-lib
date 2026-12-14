#include <vector>
#include <cmath>

#include "inc/kernel.h"
#include "inc/simd.h"

/*
 * How many IRLS passes to allow. The expectile loss is convex and piecewise
 * quadratic, so the iteration is a fixed point on the sign pattern of the
 * residuals and settles in a handful of passes; this is a backstop, not an
 * expected exit.
 */
#define MAX_IRLS_ITER 50


/*
 * Solve the 2x2 normal equations for the intercept and slope. Returns false
 * when the system is too ill-conditioned to trust.
 */
static bool solve_normal_equations(const wsum_t &o, double *a, double *b)
{
    double denom = o.s00 * o.s11 - o.s01 * o.s01;
    if (!(denom > COND_TOL * o.s00 * o.s11)) {
        return false;
    }
    *a = (o.s11 * o.sy0 - o.s01 * o.sy1) / denom;
    *b = (o.s00 * o.sy1 - o.s01 * o.sy0) / denom;
    return true;
}


float solve_expectile(const float *x, const float *y, float x0,
                      float h, float tau, int n)
{
    thread_local std::vector<float> u_buf, w_buf;
    if ((int)u_buf.size() < n) {
        u_buf.resize(n);
        w_buf.resize(n);
    }

    const float k = 1.0f / h;
    double sw2 = 0.0, sw2u = 0.0;
    for (int i = 0; i < n; ++i) {
        double u = (x[i] - x0) * k;
        double w = gauss_kernel(u);
        u_buf[i] = u;
        w_buf[i] = w;
        sw2  += w * w;
        sw2u += w * w * u;
    }

    /*
     * Same reasoning as solve_intercept(): this reports the fit at `u = 0`, so
     * any error in the slope is amplified by how far the supporting data sits
     * from the point being estimated. `sw2u/sw2` measures that distance in
     * bandwidths. The kernel weights do not involve `tau`, so which bins are
     * refused is a property of `x` alone and is identical at every `tau`.
     */
    if (!(sw2 > 0) || fabs(sw2u / sw2) > MAX_EXTRAPOLATION) {
        return NAN;
    }

    /*
     * Seed with ordinary weighted least squares, which is the `tau = 0.5`
     * case. This is the same system solve_intercept() solves, so
     * `expectile(tau=0.5)` and `smooth()` agree to ~3e-4 -- they differ only
     * because solve_intercept() weights with the fast SIMD exp approximation
     * while the kernel weights here come from exp() directly.
     */
    double a, b;
    wsum_t o = expectile_sums(y, u_buf.data(), w_buf.data(), n, 0.5f, 0.0f, 0.0f);
    if (!solve_normal_equations(o, &a, &b)) {
        return NAN;
    }
    if (tau == 0.5f) {
        return a;
    }

    /*
     * Iteratively reweighted least squares. Each pass fixes the expectile
     * weights from the current residuals and solves the resulting weighted
     * least squares problem. The loss is convex and piecewise quadratic, so
     * once the sign pattern of the residuals stops changing the fit is exact.
     *
     * The convergence test is relative to the weighted RMS of `y` in the
     * window, not a fixed number. An absolute tolerance is really a tolerance
     * on the scale of `y` and on how much kernel weight the window happens to
     * carry: that is what made the previous Nelder-Mead solver quit early on
     * sparse windows and return a fit that was not scale-equivariant.
     */
    const double scale = sqrt(o.syy / o.s00);
    const double TOL = 1e-6;

    for (int iter = 0; iter < MAX_IRLS_ITER; ++iter) {
        double a_prev = a, b_prev = b;
        o = expectile_sums(y, u_buf.data(), w_buf.data(), n, tau, a, b);
        if (!solve_normal_equations(o, &a, &b)) {
            return NAN;
        }
        if (fabs(a - a_prev) + fabs(b - b_prev) <= TOL * scale) {
            break;
        }
    }
    return a;
}
