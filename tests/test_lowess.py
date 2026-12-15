import os
import unittest
import timeit
import scipy.optimize
import numpy as np
import sys

_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(_root, "ext"))
import lowesslib_numba as low1
import lowesslib as low2

np.random.seed(42)


def generate_data(n):
    x = np.random.randn(n).astype("f")
    z = np.abs(np.random.randn(n)).astype("f")
    y = x * z + np.random.randn(n).astype("f")
    return x, y, z


def kernel_u(x, x0, h):
    """`u = (x0 - x)/h` formed in float32, exactly as the library forms it."""
    return (np.float32(x0) - np.asarray(x, "f")) * (np.float32(1) / np.float32(h))


def lowess_quantile_1(x, y, bins, tau, h):

    def _loss(theta, u, w, y, tau):
        e = theta[0] + theta[1] * u - y
        tau = np.where(e >= 0.0, 1.0 - tau, tau)
        return (tau * np.square(e * w)).mean()

    yi = np.zeros(len(bins))
    for i in range(len(bins)):
        u = -kernel_u(x, bins[i], h)  # the slope's sign is irrelevant to the intercept
        w = low1.kernel(u)  # the library's kernel weights, bit for bit
        # SciPy's default stopping rule leaves ~5e-5 of error in the intercept
        res = scipy.optimize.minimize(
            _loss,
            x0=np.zeros(2),
            args=(u.astype("f8"), w, y, tau),
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-14, "maxiter": 4000},
        )
        yi[i] = res.x[0]
    return bins, yi


def lowess_quantile_2(x, y, bins, tau, h):
    return low2.expectile(x, y, tau, bins, h)


class TestLowess(unittest.TestCase):

    def test_smooth_avx_tail(self):
        # Fewer points than the narrowest SIMD width (4 for NEON, 8 for AVX2),
        # so everything goes through the scalar tail of simd.cc.
        x, y, z = generate_data(3)

        a = low1.smooth(x, y, bins=x, bandwidth=2.0)
        b = low2.smooth(x, y, bins=x, bandwidth=2.0)

        self.assertTrue(np.abs(a[1] - b[1]).max() < 1e-6)

    def test_smooth_avx(self):
        x, y, z = generate_data(8 * 1252)

        a = low1.smooth(x, y)
        b = low2.smooth(x, y)

        # The Numba reference reproduces the library's kernel bit for bit, so
        # only the order of summation differs
        self.assertTrue(np.array_equal(a[0], b[0]))
        self.assertTrue(np.array_equal(np.isnan(a[1]), np.isnan(b[1])))
        self.assertTrue(np.nanmax(np.abs(a[1] - b[1])) < 1e-5)

    def test_smooth_sparse_tail(self):
        """
        Bins extending past the data force the local-linear system towards
        degeneracy: `x01*x01` approaches `x00*x11` and the denominator is left
        with only a few significant digits. Accumulating the normal equations
        in float used to lose those digits, and the tail of the fit collapsed
        into noise (values several times larger than max(y), or a hard 0).
        """
        n = 200_000
        x = np.clip(np.random.beta(8, 2, n) * 0.15 + 0.85, 0, 0.962).astype("f")
        y = np.random.uniform(0, 0.989, n).astype("f")
        y[np.random.rand(n) < 0.3] = np.nan
        bins = np.linspace(0.9, 1.0, 100)
        h = 0.01

        # Same estimator, accumulated in double, with the same guards
        m = np.isfinite(x) & np.isfinite(y)
        xf, yd = x[m], y[m].astype("f8")
        ref = np.full(len(bins), np.nan)
        for i, x0 in enumerate(bins):
            uf = kernel_u(xf, x0, h)
            w = low1.kernel(uf).astype("f")
            w2 = (w * w).astype("f8")  # squared in float32, as the library does
            u = uf.astype("f8")
            x00, x01, x11 = w2.sum(), (w2 * u).sum(), (w2 * u * u).sum()
            xy0, xy1 = (w2 * yd).sum(), (w2 * u * yd).sum()
            if x00 <= 0 or abs(x01 / x00) > low1.MAX_EXTRAPOLATION:
                continue
            denom = x00 * x11 - x01 * x01
            if denom > low1.COND_TOL * x00 * x11:
                ref[i] = (x11 * xy0 - x01 * xy1) / denom

        _, yi = low2.smooth(x, y, bins, bandwidth=h)
        self.assertTrue(np.array_equal(np.isnan(yi), np.isnan(ref)))
        self.assertTrue(np.nanmax(np.abs(yi - ref)) < 1e-6)

        # A local linear fit of data bounded by [0, 0.989] has no business
        # returning 3.4 anywhere on this grid.
        yi = yi[np.isfinite(yi)]
        self.assertTrue(yi.min() > -0.1 and yi.max() < 1.1)

    def test_degenerate_fit_is_nan(self):
        """
        A local window with no spread in `x` cannot identify a slope. That has
        to come back as NaN, not 0 — 0 is a plausible estimate and would blend
        into the curve unnoticed.
        """
        y = np.random.rand(1000).astype("f")

        # Every point at the same location, so the weighted variance of u is 0
        x = np.full(1000, 0.5, dtype="f")
        _, yi = low2.smooth(x, y, np.linspace(0.4, 0.6, 5), bandwidth=0.01)
        self.assertTrue(np.isnan(yi).all())

        # `interact` uses the same sentinel: x is identically zero, so there is
        # no scale to estimate
        z = np.random.rand(1000).astype("f")
        _, bi = low2.interact(
            np.zeros(1000, "f"), y, z, np.linspace(0.2, 0.8, 4), bandwidth=0.1
        )
        self.assertTrue(np.isnan(bi).all())

        # A well-posed fit must stay finite
        x = np.random.randn(1000).astype("f")
        _, yi = low2.smooth(x, x * 2 + y, np.linspace(-1, 1, 20), bandwidth=0.5)
        self.assertTrue(np.isfinite(yi).all())

    def test_expectile_is_scale_equivariant(self):
        """
        An expectile satisfies `expectile(c*y) == c*expectile(y)`, so rescaling
        `y` must be a no-op. The previous Nelder-Mead solver stopped on the
        absolute spread of the loss, and since the loss was divided by the full
        point count rather than the weight the window carried, its magnitude
        collapsed on sparse windows and the solver quit early. Rescaling `y`
        then changed the answer, which is how that bug shows itself.
        """
        n = 100_000
        x = np.random.rand(n).astype("f")
        y = np.clip(0.3 + 0.5 * x + 0.05 * np.random.randn(n), 0, 1).astype("f")
        y[x > 0.85] = np.nan
        bins = np.linspace(0.70, 0.88, 25)

        _, base = low2.expectile(x, y, 0.1, bins, bandwidth=0.01)
        for c in (1e-3, 1e3):
            _, s = low2.expectile(x, (y * c).astype("f"), 0.1, bins, bandwidth=0.01)
            # equal_nan also asserts that which bins are refused does not
            # depend on the scale of `y`
            self.assertTrue(
                np.allclose(s / c, base, rtol=1e-4, atol=1e-6, equal_nan=True)
            )

    def test_expectile_monotone_in_tau(self):
        """
        Expectiles are non-decreasing in `tau`, by definition. Checked over
        windows that run from the interior out to the edge of the data, since
        that is where a solver that quits early goes wrong: each `tau` bails
        out at a different point and the answers come back out of order.
        """
        n = 100_000
        x = np.random.rand(n).astype("f")
        y = np.clip(0.3 + 0.5 * x + 0.05 * np.random.randn(n), 0, 1).astype("f")
        y[x > 0.85] = np.nan
        bins = np.linspace(0.70, 0.87, 25)

        taus = np.arange(0.1, 1.0, 0.1)
        e = np.array(
            [low2.expectile(x, y, t, bins, bandwidth=0.01)[1] for t in taus]
        )
        # which bins are refused must not depend on tau
        self.assertTrue((np.isnan(e) == np.isnan(e[0])).all())
        e = e[:, np.isfinite(e[0])]
        self.assertTrue(e.size > 0)
        self.assertTrue((np.diff(e, axis=0) >= -1e-5).all())

    def test_expectile_half_matches_smooth(self):
        """
        At `tau = 0.5` the asymmetric weight is constant, so the expectile is
        the ordinary local linear fit: the same system with the same kernel
        weights, solved by different code.
        """
        n = 50_000
        x = np.random.randn(n).astype("f")
        y = (x + np.random.randn(n)).astype("f")
        bins = np.linspace(-1.5, 1.5, 20)

        _, a = low2.smooth(x, y, bins, bandwidth=0.3)
        _, b = low2.expectile(x, y, 0.5, bins, bandwidth=0.3)
        self.assertTrue(np.abs(a - b).max() < 1e-6)

    def test_extrapolation_is_nan(self):
        """
        A local linear fit reports where the fitted line crosses the evaluation
        point, i.e. `ybar - b*ubar`. Once the supporting data has drifted a few
        bandwidths away, `b` is fitting noise and `ubar` amplifies it, so the
        result can be many times larger than any real `y`. Those bins must come
        back as NaN rather than as a confident-looking number.
        """
        n = 200_000
        x = np.random.rand(n).astype("f")
        y = np.clip(0.3 + 0.5 * x + 0.05 * np.random.randn(n), 0, 1).astype("f")
        y[x > 0.85] = np.nan  # no data survives above 0.85
        h = 0.01

        # Entirely past the data: nothing here is estimable
        _, yi = low2.smooth(x, y, np.linspace(0.9, 1.0, 50), bandwidth=h)
        self.assertTrue(np.isnan(yi).all())

        # Interior bins, and the one-sided window right at the data edge, must
        # still be fit normally and accurately
        bins = np.linspace(0.0, 0.85, 20)
        _, yi = low2.smooth(x, y, bins, bandwidth=h)
        self.assertTrue(np.isfinite(yi).all())
        self.assertTrue(np.abs(yi - (0.3 + 0.5 * bins)).max() < 1e-2)

    def test_expectile_extrapolation_is_nan(self):
        """
        `solve_expectile` fits `theta[0] + theta[1]*u` and reports `theta[0]`,
        the value at the evaluation point, so it has the same lever arm as
        `smooth()` and must refuse the same windows. The support test is taken
        under the symmetric kernel weights, so the decision does not depend on
        `tau` — check that it holds at strongly asymmetric levels too.
        """
        n = 200_000
        x = np.random.rand(n).astype("f")
        y = np.clip(0.3 + 0.5 * x + 0.05 * np.random.randn(n), 0, 1).astype("f")
        y[x > 0.85] = np.nan  # no data survives above 0.85
        h = 0.01

        far = np.linspace(0.9, 1.0, 20)
        near = np.linspace(0.0, 0.85, 20)
        for tau in (0.1, 0.5, 0.9):
            # Entirely past the data: nothing here is estimable
            _, yi = low2.expectile(x, y, tau, far, bandwidth=h)
            self.assertTrue(np.isnan(yi).all(), f"tau={tau}")

            # Interior bins, and the one-sided window at the data edge, must
            # still be fit -- the guard must not refuse them at any tau
            _, yi = low2.expectile(x, y, tau, near, bandwidth=h)
            self.assertTrue(np.isfinite(yi).all(), f"tau={tau}")

            # and they must stay ordered in tau, and near the conditional mean
            self.assertTrue(np.abs(yi - (0.3 + 0.5 * near)).max() < 0.1, f"tau={tau}")

    def test_interact(self):
        x, y, z = generate_data(8 * 1252 + 3)  # not a multiple of 8, exercises scalar tail
        bins = np.linspace(0.1, 2.0, 20).astype("f")
        h = 0.3

        # Python reference implementation, with the library's kernel weights
        bi_ref = np.zeros(len(bins), dtype="f")
        for i, z0 in enumerate(bins):
            w = low1.kernel(kernel_u(z, z0, h)).astype("f")
            w2 = w * w
            xx = np.sum(x * x * w2)
            xy = np.sum(x * y * w2)
            bi_ref[i] = xy / xx if xx > 0 else np.nan

        zi, bi = low2.interact(x, y, z, bins=bins, bandwidth=h)

        self.assertTrue(np.allclose(zi, bins))
        # `interact` accumulates in float, so allow for float32 round-off
        self.assertTrue(np.abs(bi - bi_ref).max() < 1e-5 * np.abs(bi_ref).max())

    def test_expectile(self):
        x = np.random.randn(8 * 1234 + 7)
        y = np.maximum(-x, 0) + np.random.randn(len(x)) * np.maximum(x / 2, 0.2)
        x = x.astype("f")
        y = y.astype("f")

        bins = np.linspace(-2, 2, 20)
        a = lowess_quantile_1(x, y, bins, 0.75, 0.1)
        b = lowess_quantile_2(x, y, bins, 0.75, 0.1)
        self.assertTrue(np.abs(a[1] - b[1]).max() < 1e-6)

    def test_default_bandwidths(self):
        """
        smooth(), expectile() and interact() share one default bandwidth,
        0.45*sqrt(2) * min(std, IQR/1.349) * n^(-1/5), which shrinks with n.
        histogram() uses Silverman's rule, 0.9 * min(std, IQR/1.349) * n^(-1/5).
        """
        x, y, z = generate_data(20_001)
        h = low1._regression_bandwidth(x)

        xs, ys = low2.smooth(x, y)
        self.assertTrue(np.array_equal(ys, low2.smooth(x, y, bandwidth=h)[1], equal_nan=True))

        # tau = 0.5 is smooth(), defaults included
        _, ye = low2.expectile(x, y, 0.5)
        self.assertTrue(np.array_equal(np.isnan(ye), np.isnan(ys)))
        self.assertTrue(np.nanmax(np.abs(ye - ys)) < 1e-5)

        hz = low1._regression_bandwidth(z)
        a = low2.interact(x, y, z)[1]
        b = low2.interact(x, y, z, bandwidth=hz)[1]
        self.assertTrue(np.array_equal(a, b, equal_nan=True))

        # The rule shrinks at the n^(-1/5) rate: 10x fewer points, ~1.58x wider
        self.assertAlmostEqual(low1._regression_bandwidth(x[:2000]) / h,
                               (len(x) / 2000) ** 0.2, delta=0.1)

        # Bimodal: the std is the smaller scale, and Silverman takes the min
        xb = (np.where(np.arange(20_000) % 2, -3, 3) + np.random.randn(20_000)).astype("f")
        sd = xb.astype("f8").std()
        self.assertTrue(sd < low1._interquartile_range(xb) / 1.349)
        hb = np.float32(0.9 * sd * len(xb) ** -0.2)
        a = low2.histogram(xb)[1]
        b = low2.histogram(xb, bandwidth=hb)[1]
        self.assertTrue(np.allclose(a, b, rtol=1e-5, atol=1e-7))

    def test_histogram(self):
        x = np.random.randn(1001).astype("f")
        h = 0.3
        step = 0.005
        grid = np.arange(-8, 8, step).astype("f")
        _, d = low2.histogram(x, grid, bandwidth=h)

        # Same kernel weights, normalised by the kernel's actual mass
        norm = len(x) * h * np.sqrt(2 * np.pi) * low1.KERNEL_MASS
        ref = np.array([low1.kernel(kernel_u(x, g, h)).sum() for g in grid]) / norm
        m = ref > 1e-6
        self.assertTrue(np.abs(d[m] / ref[m] - 1).max() < 1e-5)

        # A density integrates to 1. The fast exp() overestimates on average,
        # so without the KERNEL_MASS correction this comes out at 1.0088.
        self.assertTrue(abs(d.sum() * step - 1) < 1e-4)


def benchmark():
    ns = [
        1_000,
        2_000,
        5_000,
        10_000,
        20_000,
        50_000,
        100_000,
        200_000,
        500_000,
        1_000_000,
        2_000_000,
        5_000_000,
        10_000_000,
    ]
    x, y, z = generate_data(10_000_000)
    for n in ns:
        x_, y_ = x[:n], y[:n]
        dt1 = timeit.repeat(lambda: low1.smooth(x_, y_), number=1, repeat=10)
        dt2 = timeit.repeat(
            lambda: low2.smooth(x_, y_, dropna=False), number=1, repeat=10
        )
        print(f"{n},{min(dt1)*1e3:.2f},{min(dt2)*1e3:.2f}")


if __name__ == "__main__":
    unittest.main()
