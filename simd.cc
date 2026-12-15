/*
 * All platform-specific code in the library. See inc/simd.h for the interface.
 *
 * Each public function runs the selected backend's vector loop over the
 * largest multiple of SIMD_WIDTH, then finishes the remainder with a scalar
 * tail. The backend is chosen at compile time (AVX2+FMA, NEON or scalar).
 *
 * There is exactly one Gaussian kernel, with a fast exp() that builds the
 * IEEE-754 bit pattern of 2^(x/log 2) directly (error -2.4%..+3.6%; see
 * KERNEL_MASS in inc/kernel.h for what that means for histogram()). Every
 * backend, and the scalar tail, evaluates it with the same float operations
 * in the same order, so the kernel weights are bit-identical everywhere:
 * results do not depend on the CPU nor on where an input falls relative to a
 * multiple of SIMD_WIDTH. Only the order in which sums accumulate differs.
 * This relies on the build passing -ffp-contract=off, so the compiler does
 * not fuse the scalar kernel's multiply-adds on its own.
 *
 * ext/lowesslib_numba.py mirrors kernel_f32() exactly; keep them in sync.
 */
#include <cmath>
#include <cstdint>
#include <cstring>

#include "inc/kernel.h"
#include "inc/simd.h"

#if defined(LOWESSLIB_NO_SIMD)
#define SIMD_WIDTH 0
#elif defined(__AVX2__) && defined(__FMA__)
#define SIMD_AVX2
#define SIMD_WIDTH 8
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#define SIMD_NEON
#define SIMD_WIDTH 4
#include <arm_neon.h>
#else
#define SIMD_WIDTH 0
#endif


// Fast exp: see stackoverflow.com/q/47025373
#define FAST_EXP_SCALE 12102203.1615614f      // (1 << 23) / log(2)
#define FAST_EXP_BIAS  ((127 << 23) - 298765)


/*
 *  Scalar twin of the vector kernels below, on the squared radius `uu`:
 *    w = exp(-0.5*uu)  for 0.5*uu < GAUSS_CUTOFF, else 0
 *
 *  The one-dimensional kernels pass `uu = u*u`; forecast() passes the sum of
 *  squares over its columns. Either way `uu` is formed before the kernel, so
 *  the weights do not depend on which entry point produced them.
 *
 *  The kernel is truncated, not merely clamped: clamping alone would leave
 *  every distant point sharing one floor weight of exp(-30), which stops the
 *  kernel from being local. A window with no nearby data would degenerate
 *  into an unweighted global fit and return a confident-looking
 *  extrapolation. Truncated, such a window is empty and reports itself.
 */
static inline float kernel_sq_f32(float uu)
{
    float x  = -0.5f * uu;
    if (!(x > -GAUSS_CUTOFF)) {
        return 0.0f;
    }
    // nearbyint() rounds to nearest, ties to even, in the default rounding
    // mode, which is what _mm256_cvtps_epi32 and vcvtnq_s32_f32 do.
    float p = FAST_EXP_SCALE * x;
    int32_t bits = (int32_t)std::nearbyint(p) + FAST_EXP_BIAS;
    float w;
    std::memcpy(&w, &bits, sizeof w);
    return w;
}


static inline float kernel_f32(float u)
{
    return kernel_sq_f32(u * u);
}


#if defined(SIMD_AVX2)

static inline __m256 kernel_sq_ps(__m256 uu)
{
    const __m256 cutoff = _mm256_set1_ps(-GAUSS_CUTOFF);
    __m256 x = _mm256_mul_ps(_mm256_set1_ps(-0.5f), uu);
    __m256 keep = _mm256_cmp_ps(x, cutoff, _CMP_GT_OQ);
    x = _mm256_max_ps(x, cutoff);   // keeps the bit trick below in range

    __m256  p = _mm256_mul_ps(_mm256_set1_ps(FAST_EXP_SCALE), x);
    __m256i t = _mm256_add_epi32(_mm256_cvtps_epi32(p), _mm256_set1_epi32(FAST_EXP_BIAS));
    __m256  y = _mm256_castsi256_ps(t);
    return _mm256_and_ps(y, keep);
}


static inline __m256 kernel_ps(__m256 u)
{
    return kernel_sq_ps(_mm256_mul_ps(u, u));
}


/*
 *  Horizontal sum
 *  See: stackoverflow.com/q/6996764
 */
static inline double hsum(__m256d v)
{
    __m128d lo   = _mm256_castpd256_pd128(v);
    __m128d hi   = _mm256_extractf128_pd(v, 1);
    __m128d lohi = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(lohi, _mm_unpackhi_pd(lohi, lohi)));
}


static inline float hsum(__m256 v)
{
    __m128 lo   = _mm256_castps256_ps128(v);
    __m128 hi   = _mm256_extractf128_ps(v, 1);
    __m128 lohi = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lohi);
    __m128 sums = _mm_add_ps(lohi, shuf);
    return _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
}


static inline __m256d widen(__m256 v, int half)
{
    return _mm256_cvtps_pd(half? _mm256_extractf128_ps(v, 1) : _mm256_castps256_ps128(v));
}


static coeff_t intercept_vec(const float *x_, const float *y_, float x0_, float h, int n)
{
    __m256 x0 = _mm256_set1_ps(x0_);
    __m256 k  = _mm256_set1_ps(1.0f / h);

    __m256d x00 = _mm256_setzero_pd();
    __m256d x01 = _mm256_setzero_pd();
    __m256d x11 = _mm256_setzero_pd();
    __m256d xy0 = _mm256_setzero_pd();
    __m256d xy1 = _mm256_setzero_pd();

    for (int i = 0; i < n; i += 8) {
        __m256 x   = _mm256_loadu_ps(x_+i);
        __m256 yf  = _mm256_loadu_ps(y_+i);
        __m256 u   = _mm256_mul_ps(_mm256_sub_ps(x0, x), k);
        __m256 w   = kernel_ps(u);
        __m256 w2f = _mm256_mul_ps(w, w);

        // Widen once, then build the five sums with FMA in double
        for (int half = 0; half < 2; ++half) {
            __m256d w2  = widen(w2f, half);
            __m256d ud  = widen(u,   half);
            __m256d yd  = widen(yf,  half);
            __m256d w2u = _mm256_mul_pd(w2, ud);
            x00 = _mm256_add_pd (x00, w2);
            x01 = _mm256_add_pd (x01, w2u);
            x11 = _mm256_fmadd_pd(w2u, ud, x11);
            xy0 = _mm256_fmadd_pd(w2,  yd, xy0);
            xy1 = _mm256_fmadd_pd(w2u, yd, xy1);
        }
    }
    return coeff_t {hsum(x00), hsum(x01), hsum(x11), hsum(xy0), hsum(xy1)};
}


static float histogram_vec(const float *x_, float x0_, float h, int n)
{
    __m256 s  = _mm256_setzero_ps();
    __m256 k  = _mm256_set1_ps(1.0f / h);
    __m256 x0 = _mm256_set1_ps(x0_);

    for (int i = 0; i < n; i += 8) {
        __m256 x = _mm256_loadu_ps(x_+i);
        __m256 u = _mm256_mul_ps(_mm256_sub_ps(x0, x), k);
        s = _mm256_add_ps(kernel_ps(u), s);
    }
    return hsum(s);
}


static covar_t interact_vec(const float *x_, const float *y_, const float *z_,
                            float z0_, float h, int n)
{
    __m256 xx = _mm256_setzero_ps();
    __m256 xy = _mm256_setzero_ps();
    __m256 k  = _mm256_set1_ps(1.0f / h);
    __m256 z0 = _mm256_set1_ps(z0_);

    for (int i = 0; i < n; i += 8) {
        __m256 z = _mm256_loadu_ps(z_+i);
        __m256 u = _mm256_mul_ps(_mm256_sub_ps(z0, z), k);
        __m256 w = kernel_ps(u);
        __m256 xw = _mm256_mul_ps(_mm256_loadu_ps(x_+i), w);
        __m256 yw = _mm256_mul_ps(_mm256_loadu_ps(y_+i), w);
        xx = _mm256_fmadd_ps(xw, xw, xx);
        xy = _mm256_fmadd_ps(xw, yw, xy);
    }
    return covar_t {hsum(xx), hsum(xy)};
}


static wmoment_t weights_vec(const float *x_, float x0_, float h, int n,
                             float *u_out, float *w_out)
{
    __m256 x0 = _mm256_set1_ps(x0_);
    __m256 k  = _mm256_set1_ps(1.0f / h);
    __m256d sw2  = _mm256_setzero_pd();
    __m256d sw2u = _mm256_setzero_pd();

    for (int i = 0; i < n; i += 8) {
        __m256 u = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x_+i), x0), k);
        __m256 w = kernel_ps(u);
        _mm256_storeu_ps(u_out+i, u);
        _mm256_storeu_ps(w_out+i, w);
        __m256 w2f = _mm256_mul_ps(w, w);
        for (int half = 0; half < 2; ++half) {
            __m256d w2 = widen(w2f, half);
            sw2  = _mm256_add_pd(sw2, w2);
            sw2u = _mm256_fmadd_pd(w2, widen(u, half), sw2u);
        }
    }
    return wmoment_t {hsum(sw2), hsum(sw2u)};
}


static wsum_t expectile_vec(const float *y_, const float *u_, const float *w_,
                            int n, float tau, float a, float b)
{
    __m256d v00 = _mm256_setzero_pd();
    __m256d v01 = _mm256_setzero_pd();
    __m256d v11 = _mm256_setzero_pd();
    __m256d vy0 = _mm256_setzero_pd();
    __m256d vy1 = _mm256_setzero_pd();
    __m256d vyy = _mm256_setzero_pd();

    const __m256 va     = _mm256_set1_ps(a);
    const __m256 vb     = _mm256_set1_ps(b);
    const __m256 vtau   = _mm256_set1_ps(tau);
    const __m256 v1mtau = _mm256_set1_ps(1.0f - tau);
    const __m256 vzero  = _mm256_setzero_ps();

    for (int i = 0; i < n; i += 8) {
        __m256 u = _mm256_loadu_ps(u_+i);
        __m256 y = _mm256_loadu_ps(y_+i);
        __m256 w = _mm256_loadu_ps(w_+i);

        __m256 e    = _mm256_sub_ps(y, _mm256_fmadd_ps(vb, u, va));
        __m256 mask = _mm256_cmp_ps(e, vzero, _CMP_GE_OQ);
        __m256 t    = _mm256_blendv_ps(v1mtau, vtau, mask);
        __m256 wt   = _mm256_mul_ps(t, _mm256_mul_ps(w, w));

        // Widen once, then build the sums with FMA in double
        for (int half = 0; half < 2; ++half) {
            __m256d wd = widen(wt, half);
            __m256d ud = widen(u,  half);
            __m256d yd = widen(y,  half);
            __m256d wu = _mm256_mul_pd(wd, ud);
            v00 = _mm256_add_pd  (v00, wd);
            v01 = _mm256_add_pd  (v01, wu);
            v11 = _mm256_fmadd_pd(wu, ud, v11);
            vy0 = _mm256_fmadd_pd(wd, yd, vy0);
            vy1 = _mm256_fmadd_pd(wu, yd, vy1);
            vyy = _mm256_fmadd_pd(_mm256_mul_pd(wd, yd), yd, vyy);
        }
    }
    return wsum_t {hsum(v00), hsum(v01), hsum(v11), hsum(vy0), hsum(vy1), hsum(vyy)};
}


/*
 * Rows are the vector lanes and columns the inner loop, so every load is a
 * contiguous run of one column. `rr` sums the squares in column order, with
 * a separate multiply and add, exactly as the scalar tail does.
 */
static double fweights_vec(const float *X, int ldx, int n, int m,
                           const float *x0, const float *k,
                           float *u_out, int ldu, float *w2_out)
{
    __m256d sw2 = _mm256_setzero_pd();

    for (int i = 0; i < n; i += 8) {
        __m256 rr = _mm256_setzero_ps();
        for (int j = 0; j < m; ++j) {
            __m256 x = _mm256_loadu_ps(X + (size_t)j*ldx + i);
            __m256 u = _mm256_mul_ps(_mm256_sub_ps(_mm256_set1_ps(x0[j]), x),
                                     _mm256_set1_ps(k[j]));
            _mm256_storeu_ps(u_out + (size_t)j*ldu + i, u);
            rr = _mm256_add_ps(rr, _mm256_mul_ps(u, u));
        }
        __m256 w   = kernel_sq_ps(rr);
        __m256 w2f = _mm256_mul_ps(w, w);
        _mm256_storeu_ps(w2_out+i, w2f);
        sw2 = _mm256_add_pd(sw2, widen(w2f, 0));
        sw2 = _mm256_add_pd(sw2, widen(w2f, 1));
    }
    return hsum(sw2);
}


static double wdot_vec(const float *w_, const float *a_, const float *b_, int n)
{
    __m256d s = _mm256_setzero_pd();

    for (int i = 0; i < n; i += 8) {
        __m256 w = _mm256_loadu_ps(w_+i);
        __m256 a = a_? _mm256_loadu_ps(a_+i) : _mm256_setzero_ps();
        __m256 b = b_? _mm256_loadu_ps(b_+i) : _mm256_setzero_ps();
        for (int half = 0; half < 2; ++half) {
            __m256d t = widen(w, half);
            if (a_) {
                t = _mm256_mul_pd(t, widen(a, half));
            }
            s = b_? _mm256_fmadd_pd(t, widen(b, half), s) : _mm256_add_pd(s, t);
        }
    }
    return hsum(s);
}

#elif defined(SIMD_NEON)

static inline float32x4_t kernel_sq_f32x4(float32x4_t uu)
{
    const float32x4_t cutoff = vdupq_n_f32(-GAUSS_CUTOFF);
    float32x4_t x = vmulq_f32(vdupq_n_f32(-0.5f), uu);
    uint32x4_t keep = vcgtq_f32(x, cutoff);
    x = vmaxq_f32(x, cutoff);   // keeps the bit trick below in range

    float32x4_t p = vmulq_f32(vdupq_n_f32(FAST_EXP_SCALE), x);
    int32x4_t   t = vaddq_s32(vcvtnq_s32_f32(p), vdupq_n_s32(FAST_EXP_BIAS));
    float32x4_t y = vreinterpretq_f32_s32(t);
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(y), keep));
}


static inline float32x4_t kernel_f32x4(float32x4_t u)
{
    return kernel_sq_f32x4(vmulq_f32(u, u));
}


// Widen the low or high pair of float lanes to double
static inline float64x2_t widen(float32x4_t v, int half)
{
    return half? vcvt_high_f64_f32(v) : vcvt_f64_f32(vget_low_f32(v));
}


static coeff_t intercept_vec(const float *x_, const float *y_, float x0_, float h, int n)
{
    const float32x4_t x0 = vdupq_n_f32(x0_);
    const float32x4_t k  = vdupq_n_f32(1.0f / h);

    float64x2_t x00 = vdupq_n_f64(0.0);
    float64x2_t x01 = vdupq_n_f64(0.0);
    float64x2_t x11 = vdupq_n_f64(0.0);
    float64x2_t xy0 = vdupq_n_f64(0.0);
    float64x2_t xy1 = vdupq_n_f64(0.0);

    for (int i = 0; i < n; i += 4) {
        float32x4_t x   = vld1q_f32(x_+i);
        float32x4_t yf  = vld1q_f32(y_+i);
        float32x4_t u   = vmulq_f32(vsubq_f32(x0, x), k);
        float32x4_t w   = kernel_f32x4(u);
        float32x4_t w2f = vmulq_f32(w, w);

        // Widen once, then build the five sums with FMA in double
        for (int half = 0; half < 2; ++half) {
            float64x2_t w2  = widen(w2f, half);
            float64x2_t ud  = widen(u,   half);
            float64x2_t yd  = widen(yf,  half);
            float64x2_t w2u = vmulq_f64(w2, ud);
            x00 = vaddq_f64(x00, w2);
            x01 = vaddq_f64(x01, w2u);
            x11 = vfmaq_f64(x11, w2u, ud);
            xy0 = vfmaq_f64(xy0, w2,  yd);
            xy1 = vfmaq_f64(xy1, w2u, yd);
        }
    }
    return coeff_t {
        vaddvq_f64(x00), vaddvq_f64(x01), vaddvq_f64(x11),
        vaddvq_f64(xy0), vaddvq_f64(xy1),
    };
}


static float histogram_vec(const float *x_, float x0_, float h, int n)
{
    const float32x4_t x0 = vdupq_n_f32(x0_);
    const float32x4_t k  = vdupq_n_f32(1.0f / h);
    float32x4_t s = vdupq_n_f32(0.0f);

    for (int i = 0; i < n; i += 4) {
        float32x4_t x = vld1q_f32(x_+i);
        float32x4_t u = vmulq_f32(vsubq_f32(x0, x), k);
        s = vaddq_f32(kernel_f32x4(u), s);
    }
    return vaddvq_f32(s);
}


static covar_t interact_vec(const float *x_, const float *y_, const float *z_,
                            float z0_, float h, int n)
{
    const float32x4_t z0 = vdupq_n_f32(z0_);
    const float32x4_t k  = vdupq_n_f32(1.0f / h);
    float32x4_t xx = vdupq_n_f32(0.0f);
    float32x4_t xy = vdupq_n_f32(0.0f);

    for (int i = 0; i < n; i += 4) {
        float32x4_t z  = vld1q_f32(z_+i);
        float32x4_t u  = vmulq_f32(vsubq_f32(z0, z), k);
        float32x4_t w  = kernel_f32x4(u);
        float32x4_t xw = vmulq_f32(vld1q_f32(x_+i), w);
        float32x4_t yw = vmulq_f32(vld1q_f32(y_+i), w);
        xx = vfmaq_f32(xx, xw, xw);
        xy = vfmaq_f32(xy, xw, yw);
    }
    return covar_t {vaddvq_f32(xx), vaddvq_f32(xy)};
}


static wmoment_t weights_vec(const float *x_, float x0_, float h, int n,
                             float *u_out, float *w_out)
{
    const float32x4_t x0 = vdupq_n_f32(x0_);
    const float32x4_t k  = vdupq_n_f32(1.0f / h);
    float64x2_t sw2  = vdupq_n_f64(0.0);
    float64x2_t sw2u = vdupq_n_f64(0.0);

    for (int i = 0; i < n; i += 4) {
        float32x4_t u = vmulq_f32(vsubq_f32(vld1q_f32(x_+i), x0), k);
        float32x4_t w = kernel_f32x4(u);
        vst1q_f32(u_out+i, u);
        vst1q_f32(w_out+i, w);
        float32x4_t w2f = vmulq_f32(w, w);
        for (int half = 0; half < 2; ++half) {
            float64x2_t w2 = widen(w2f, half);
            sw2  = vaddq_f64(sw2, w2);
            sw2u = vfmaq_f64(sw2u, w2, widen(u, half));
        }
    }
    return wmoment_t {vaddvq_f64(sw2), vaddvq_f64(sw2u)};
}


static wsum_t expectile_vec(const float *y_, const float *u_, const float *w_,
                            int n, float tau, float a, float b)
{
    float64x2_t v00 = vdupq_n_f64(0.0);
    float64x2_t v01 = vdupq_n_f64(0.0);
    float64x2_t v11 = vdupq_n_f64(0.0);
    float64x2_t vy0 = vdupq_n_f64(0.0);
    float64x2_t vy1 = vdupq_n_f64(0.0);
    float64x2_t vyy = vdupq_n_f64(0.0);

    const float32x4_t va     = vdupq_n_f32(a);
    const float32x4_t vb     = vdupq_n_f32(b);
    const float32x4_t vtau   = vdupq_n_f32(tau);
    const float32x4_t v1mtau = vdupq_n_f32(1.0f - tau);
    const float32x4_t vzero  = vdupq_n_f32(0.0f);

    for (int i = 0; i < n; i += 4) {
        float32x4_t u = vld1q_f32(u_+i);
        float32x4_t y = vld1q_f32(y_+i);
        float32x4_t w = vld1q_f32(w_+i);

        float32x4_t e    = vsubq_f32(y, vfmaq_f32(va, vb, u));
        uint32x4_t  mask = vcgeq_f32(e, vzero);
        float32x4_t t    = vbslq_f32(mask, vtau, v1mtau);
        float32x4_t wt   = vmulq_f32(t, vmulq_f32(w, w));

        // Widen once, then build the sums with FMA in double
        for (int half = 0; half < 2; ++half) {
            float64x2_t wd = widen(wt, half);
            float64x2_t ud = widen(u,  half);
            float64x2_t yd = widen(y,  half);
            float64x2_t wu = vmulq_f64(wd, ud);
            v00 = vaddq_f64(v00, wd);
            v01 = vaddq_f64(v01, wu);
            v11 = vfmaq_f64(v11, wu, ud);
            vy0 = vfmaq_f64(vy0, wd, yd);
            vy1 = vfmaq_f64(vy1, wu, yd);
            vyy = vfmaq_f64(vyy, vmulq_f64(wd, yd), yd);
        }
    }
    return wsum_t {
        vaddvq_f64(v00), vaddvq_f64(v01), vaddvq_f64(v11),
        vaddvq_f64(vy0), vaddvq_f64(vy1), vaddvq_f64(vyy),
    };
}


/*
 * See fweights_vec() in the AVX2 section.
 */
static double fweights_vec(const float *X, int ldx, int n, int m,
                           const float *x0, const float *k,
                           float *u_out, int ldu, float *w2_out)
{
    float64x2_t sw2 = vdupq_n_f64(0.0);

    for (int i = 0; i < n; i += 4) {
        float32x4_t rr = vdupq_n_f32(0.0f);
        for (int j = 0; j < m; ++j) {
            float32x4_t x = vld1q_f32(X + (size_t)j*ldx + i);
            float32x4_t u = vmulq_f32(vsubq_f32(vdupq_n_f32(x0[j]), x),
                                      vdupq_n_f32(k[j]));
            vst1q_f32(u_out + (size_t)j*ldu + i, u);
            rr = vaddq_f32(rr, vmulq_f32(u, u));
        }
        float32x4_t w   = kernel_sq_f32x4(rr);
        float32x4_t w2f = vmulq_f32(w, w);
        vst1q_f32(w2_out+i, w2f);
        sw2 = vaddq_f64(sw2, widen(w2f, 0));
        sw2 = vaddq_f64(sw2, widen(w2f, 1));
    }
    return vaddvq_f64(sw2);
}


static double wdot_vec(const float *w_, const float *a_, const float *b_, int n)
{
    float64x2_t s = vdupq_n_f64(0.0);
    const float32x4_t zero = vdupq_n_f32(0.0f);

    for (int i = 0; i < n; i += 4) {
        float32x4_t w = vld1q_f32(w_+i);
        float32x4_t a = a_? vld1q_f32(a_+i) : zero;
        float32x4_t b = b_? vld1q_f32(b_+i) : zero;
        for (int half = 0; half < 2; ++half) {
            float64x2_t t = widen(w, half);
            if (a_) {
                t = vmulq_f64(t, widen(a, half));
            }
            s = b_? vfmaq_f64(s, t, widen(b, half)) : vaddq_f64(s, t);
        }
    }
    return vaddvq_f64(s);
}

#else

/*
 * No vector backend: the scalar tails below cover the whole array.
 */
static coeff_t intercept_vec(const float *, const float *, float, float, int)
{
    return coeff_t {};
}


static float histogram_vec(const float *, float, float, int)
{
    return 0.0f;
}


static covar_t interact_vec(const float *, const float *, const float *, float, float, int)
{
    return covar_t {};
}


static wmoment_t weights_vec(const float *, float, float, int, float *, float *)
{
    return wmoment_t {};
}


static wsum_t expectile_vec(const float *, const float *, const float *, int, float, float, float)
{
    return wsum_t {};
}


static double fweights_vec(const float *, int, int, int, const float *, const float *,
                           float *, int, float *)
{
    return 0.0;
}


static double wdot_vec(const float *, const float *, const float *, int)
{
    return 0.0;
}

#endif


/*
 * Number of leading elements handled by the vector loop.
 */
static inline int vector_head(int n)
{
#if SIMD_WIDTH > 0
    return n - (n % SIMD_WIDTH);
#else
    (void)n;
    return 0;
#endif
}


/*
 * The scalar tails below mirror the vector loops: same `u`, same kernel, and
 * the squared weight formed in float before it is widened.
 */
coeff_t intercept_sums(const float *x, const float *y, float x0, float h, int n)
{
    int n0 = vector_head(n);
    coeff_t o = intercept_vec(x, y, x0, h, n0);

    float k = 1.0f / h;
    for (int i = n0; i < n; ++i) {
        float  u  = (x0 - x[i]) * k;
        float  w  = kernel_f32(u);
        double w2 = w * w;
        double ud = u;
        double w2u = w2 * ud;
        o.x00 += w2;
        o.x01 += w2u;
        o.x11 = std::fma(w2u, ud, o.x11);
        o.xy0 = std::fma(w2, (double)y[i], o.xy0);
        o.xy1 = std::fma(w2u, (double)y[i], o.xy1);
    }
    return o;
}


float histogram_sum(const float *x, float x0, float h, int n)
{
    int n0 = vector_head(n);
    float s = histogram_vec(x, x0, h, n0);

    float k = 1.0f / h;
    for (int i = n0; i < n; ++i) {
        float u = (x0 - x[i]) * k;
        s += kernel_f32(u);
    }
    return s;
}


covar_t interact_sums(const float *x, const float *y, const float *z,
                      float z0, float h, int n)
{
    int n0 = vector_head(n);
    covar_t o = interact_vec(x, y, z, z0, h, n0);

    float k = 1.0f / h;
    for (int i = n0; i < n; ++i) {
        float u  = (z0 - z[i]) * k;
        float w  = kernel_f32(u);
        float xw = x[i] * w;
        float yw = y[i] * w;
        o.xx = std::fmaf(xw, xw, o.xx);
        o.xy = std::fmaf(xw, yw, o.xy);
    }
    return o;
}


wmoment_t kernel_weights(const float *x, float x0, float h, int n,
                         float *u_out, float *w_out)
{
    int n0 = vector_head(n);
    wmoment_t o = weights_vec(x, x0, h, n0, u_out, w_out);

    float k = 1.0f / h;
    for (int i = n0; i < n; ++i) {
        float u = (x[i] - x0) * k;
        float w = kernel_f32(u);
        u_out[i] = u;
        w_out[i] = w;
        double w2 = w * w;
        o.sw2 += w2;
        o.sw2u = std::fma(w2, (double)u, o.sw2u);
    }
    return o;
}


wsum_t expectile_sums(const float *y, const float *u, const float *w, int n,
                      float tau, float a, float b)
{
    int n0 = vector_head(n);
    wsum_t o = expectile_vec(y, u, w, n0, tau, a, b);

    for (int i = n0; i < n; ++i) {
        double ui = u[i];
        double yi = y[i];
        double wi = w[i];
        double e  = yi - (a + b * ui);
        double t  = e >= 0.0? tau : 1.0 - tau;
        double wt = t * wi * wi;
        o.s00 += wt;
        o.s01 += wt * ui;
        o.s11 += wt * ui * ui;
        o.sy0 += wt * yi;
        o.sy1 += wt * ui * yi;
        o.syy += wt * yi * yi;
    }
    return o;
}


double forecast_weights(const float *X, int ldx, int n, int m,
                        const float *x0, const float *k,
                        float *u_out, float *w2_out)
{
    int n0 = vector_head(n);
    // The vector loop covers only the first n0 rows, but `u_out` has n of them
    double sw2 = fweights_vec(X, ldx, n0, m, x0, k, u_out, n, w2_out);

    for (int i = n0; i < n; ++i) {
        float rr = 0.0f;
        for (int j = 0; j < m; ++j) {
            float u = (x0[j] - X[(size_t)j*ldx + i]) * k[j];
            u_out[(size_t)j*n + i] = u;
            rr += u * u;
        }
        float w  = kernel_sq_f32(rr);
        float w2 = w * w;
        w2_out[i] = w2;
        sw2 += w2;
    }
    return sw2;
}


double weighted_dot(const float *w, const float *a, const float *b, int n)
{
    int n0 = vector_head(n);
    double s = wdot_vec(w, a, b, n0);

    for (int i = n0; i < n; ++i) {
        double t = w[i];
        if (a) {
            t *= a[i];
        }
        s = b? std::fma(t, (double)b[i], s) : s + t;
    }
    return s;
}


const char *simd_backend()
{
#if defined(SIMD_AVX2)
    return "avx2";
#elif defined(SIMD_NEON)
    return "neon";
#else
    return "scalar";
#endif
}

