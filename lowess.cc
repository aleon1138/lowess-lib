#include <cmath>

#include "inc/kernel.h"
#include "inc/simd.h"


float solve_intercept(const float *x, const float *y, float x0, float h, int n)
{
    coeff_t o = intercept_sums(x, y, x0, h, n);

    /*
     * This is a local *linear* fit, so what gets reported is where the fitted
     * line crosses `u = 0`, and that decomposes exactly as
     *
     *     estimate = ybar - b * ubar,     ubar = x01/x00
     *
     * where `ubar` is the weighted mean of `u`: the distance, in bandwidths,
     * from the point being estimated to the centre of mass of the data that
     * supports it. It is therefore also the factor by which any error in the
     * fitted slope `b` is amplified.
     *
     * Interior windows sit at ubar ~ 0 and the linear term vanishes, leaving
     * the local weighted mean. But a window that has drifted several
     * bandwidths off has only a thin sliver of data to fit a slope to, so `b`
     * measures noise, and multiplying that noise by a long lever arm produces
     * confident-looking values many times larger than any real `y`. Refuse
     * rather than report it.
     */
    if (!(o.x00 > 0) || fabs(o.x01 / o.x00) > MAX_EXTRAPOLATION) {
        return NAN;
    }

    double numer = o.x11 * o.xy0 - o.x01 * o.xy1;
    double denom = o.x00 * o.x11 - o.x01 * o.x01;

    /*
     * See COND_TOL in inc/kernel.h for why this is a relative test. Report
     * degeneracy as NaN rather than 0 — 0 is a perfectly plausible estimate
     * and silently blends in with the rest of the curve.
     */
    return denom > COND_TOL * o.x00 * o.x11? numer / denom : NAN;
}


float histogram_kernel(const float *x, float x0, float h, int n)
{
    float s = histogram_sum(x, x0, h, n);

    // 1/sqrt(2*pi), divided by the kernel's actual mass (see KERNEL_MASS)
    const float K0 = 0.3989422804014327 / KERNEL_MASS;
    return K0 * s / (n * h);
}


float interact_kernel(const float *x, const float *y, const float *z,
                      float z0, float h, int n)
{
    covar_t o = interact_sums(x, y, z, z0, h, n);
    return o.xx > 0.0? o.xy / o.xx : NAN;  // see solve_intercept()
}
