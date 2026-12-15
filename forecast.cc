#include <algorithm>
#include <cmath>
#include <vector>

#include "inc/kernel.h"
#include "inc/simd.h"

/*
 * Rows are processed in blocks of this many, so the per-thread scratch space
 * is `FORECAST_BLOCK * (m+1)` floats however large the input is, and stays in
 * cache while the normal-equation sums are built from it. Must be a multiple
 * of every SIMD width, so only the final block has a scalar tail.
 */
#define FORECAST_BLOCK 4096


/*
 * Multivariate local linear regression at `x0`: a weighted least squares fit
 * of `y` on `[1, u]`, `u = (x0 - x)/h` per column, with the library's kernel
 * of the radius `|u|`. Reports the intercept.
 *
 * `X` is column-major with column stride `ldx`; `k` holds `1/h` per column.
 *
 * The fit is solved in centred form. With `s0 = sum(w)` and the weighted
 * means `ubar` and `ybar`,
 *
 *     estimate = ybar - ubar . beta,     C beta = c
 *
 * where `C` is the weighted covariance of `u` and `c` the weighted covariance
 * of `u` with `y`. This is the same decomposition as in solve_intercept():
 * `ubar` is the displacement, in bandwidths, from the point being estimated
 * to the centre of mass of the data supporting it, and so the lever arm on
 * any error in the slopes. With `m = 1` it is exactly the estimator of
 * smooth(), with the same weights and the same two guards:
 *
 * - `|ubar| > MAX_EXTRAPOLATION` refuses windows that are extrapolating.
 * - Each Cholesky pivot of `C` must exceed COND_TOL times the corresponding
 *   uncentred second moment. For `m = 1` the single pivot is
 *   `(x00*x11 - x01*x01) / x00^2` and this is the test in solve_intercept().
 */
float solve_forecast(const float *X, int ldx, const float *y, int n, int m,
                     const float *x0, const float *k)
{
    const int d = m + 2;    // the regressors [1, u_1..u_m], then y

    thread_local std::vector<float>  u_buf, w_buf;
    thread_local std::vector<double> G, L, z, beta;
    thread_local std::vector<const float*> col;
    u_buf.resize((size_t)FORECAST_BLOCK * m);
    w_buf.resize(FORECAST_BLOCK);
    col.resize(d);
    G.assign((size_t)d * d, 0.0);

    /*
     * Upper triangle of the weighted Gram matrix of [1, u, y], without the
     * y*y entry, which the fit does not need.
     */
    for (int i0 = 0; i0 < n; i0 += FORECAST_BLOCK) {
        const int nb = std::min(FORECAST_BLOCK, n - i0);
        double sw = forecast_weights(X + i0, ldx, nb, m, x0, k,
                                     u_buf.data(), w_buf.data());
        if (!(sw > 0)) {
            continue;   // kernel has no support in this block
        }

        // The columns of [1, u, y] in this block; null stands for the ones
        col[0] = nullptr;
        for (int j = 0; j < m; ++j) {
            col[1 + j] = u_buf.data() + (size_t)j * nb;
        }
        col[d - 1] = y + i0;

        G[0] += sw;
        for (int a = 0; a < d - 1; ++a) {
            for (int b = std::max(a, 1); b < d; ++b) {
                G[a*d + b] += weighted_dot(w_buf.data(), col[a], col[b], nb);
            }
        }
    }

    const double s0 = G[0];
    if (!(s0 > 0)) {
        return NAN;
    }

    // Weighted means. ubar lives in z for now, ybar alone.
    z.assign(m, 0.0);
    double lever = 0.0;
    for (int j = 0; j < m; ++j) {
        z[j] = G[1 + j] / s0;
        lever += z[j] * z[j];
    }
    const double ybar = G[d - 1] / s0;
    if (!(sqrt(lever) <= MAX_EXTRAPOLATION)) {
        return NAN;
    }

    /*
     * Cholesky factor of the weighted covariance C (lower triangle of L),
     * then forward and back substitution for beta.
     */
    L.assign((size_t)m * m, 0.0);
    for (int j = 0; j < m; ++j) {
        const double sjj = G[(1+j)*d + (1+j)] / s0;
        double diag = sjj - z[j] * z[j];
        for (int p = 0; p < j; ++p) {
            diag -= L[j*m + p] * L[j*m + p];
        }
        if (!(diag > COND_TOL * sjj)) {
            return NAN;
        }
        const double ljj = sqrt(diag);
        L[j*m + j] = ljj;

        for (int i = j + 1; i < m; ++i) {
            double cij = G[(1+j)*d + (1+i)] / s0 - z[i] * z[j];
            for (int p = 0; p < j; ++p) {
                cij -= L[i*m + p] * L[j*m + p];
            }
            L[i*m + j] = cij / ljj;
        }
    }

    // c = cov(u, y), then solve L L' beta = c in place
    beta.assign(m, 0.0);
    for (int j = 0; j < m; ++j) {
        double cj = G[(1+j)*d + (d-1)] / s0 - z[j] * ybar;
        for (int p = 0; p < j; ++p) {
            cj -= L[j*m + p] * beta[p];
        }
        beta[j] = cj / L[j*m + j];
    }
    for (int j = m - 1; j >= 0; --j) {
        double bj = beta[j];
        for (int p = j + 1; p < m; ++p) {
            bj -= L[p*m + j] * beta[p];
        }
        beta[j] = bj / L[j*m + j];
    }

    double estimate = ybar;
    for (int j = 0; j < m; ++j) {
        estimate -= z[j] * beta[j];
    }
    return estimate;
}
