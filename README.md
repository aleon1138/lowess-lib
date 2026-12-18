# lowesslib
Highly optimized LOWESS utilities for Python

This is a small python library for evaluating local regression, also known as
Locally Weighted Scatterplot Smoothing ([LOWESS](https://en.wikipedia.org/wiki/Local_regression)).

It uses [OpenMP](https://www.openmp.org) and SIMD instructions for best
performance: [AVX2](https://en.wikipedia.org/wiki/Advanced_Vector_Extensions)
on x86_64 and [NEON](https://en.wikipedia.org/wiki/ARM_architecture_family#Advanced_SIMD_(Neon))
on arm64 (Apple Silicon, aarch64 Linux). Other platforms fall back to scalar
code.

## Requirements

* A C++17 compiler
* [OpenMP](https://www.openmp.org)
* [pybind11](https://github.com/pybind/pybind11)

On macOS, Apple clang ships without an OpenMP runtime. Install `libomp` into the
Python environment you build for (`conda install llvm-openmp`), or with Homebrew
(`brew install libomp`). The build looks in the active environment first, then
in Homebrew. To point it elsewhere, set `LIBOMP_PREFIX` for `pip install .` or
`OMP_PREFIX` for `make`. Without libomp the library still builds, but runs
single-threaded.

## Installation

```bash
git clone <repo-url>
cd lowesslib
pip install .
```

## Performance

Here's a comparison against the `smoothers_lowess` module from
[statsmodels](https://www.statsmodels.org/dev/generated/statsmodels.nonparametric.smoothers_lowess.lowess.html#).

```python
import numpy as np
import statsmodels.api as sm
import lowesslib

x  = np.random.uniform(low = -2*np.pi, high = 2*np.pi, size=10_000)
y  = np.sin(x) + np.random.normal(size=len(x))
xi = np.linspace(-2*np.pi, 2*np.pi, 100)

%timeit sm.nonparametric.lowess(endog=y, exog=x, xvals=xi)
%timeit lowesslib.smooth(x, y, xi, bandwidth=0.4)
```

On this benchmark, `lowesslib` is over 20,000 times faster than `statsmodels`.

```
statsmodels:
2.13 s ± 7.46 ms per loop (mean ± std. dev. of 7 runs, 1 loop each)

lowesslib:
99.5 µs ± 1.37 µs per loop (mean ± std. dev. of 7 runs, 10,000 loops each)
```

## Default Bandwidth

When `bandwidth` is not given, `smooth`, `expectile` and `interact` all use the
same rule. It has the shape of Silverman's rule:

```
h = 0.45 * sqrt(2) * min(std, IQR/1.349) * n**(-1/5)
```

The factor `sqrt(2)` is there because these functions weight by the *squared*
kernel, `exp(-u*u)`. That is a Gaussian with standard deviation `h/sqrt(2)`.
The bandwidth shrinks as `n` grows, at the rate that is optimal for a local
linear fit. On smooth, curved test functions with unit noise, it comes within
about 1.2x of the best attainable mean squared error. A rule that looks only at
`x` cannot know how curved `y` is, so treat it as a starting point and tune
`bandwidth` for your data. `histogram` uses Silverman's rule itself,
`0.9 * min(std, IQR/1.349) * n**(-1/5)`.

## Dropping NaNs

By default, `lowesslib` checks for and drops NaNs and Infs. This can slow things
down for large datasets, so you can disable this with `dropna=False`.

Note that NaN can also come back *out*. A bin is returned as NaN, rather than a
number that could be mistaken for a real estimate, when its local window holds
no data at all, or holds data whose centre of mass is more than 3 bandwidths
away.

The second case is worth knowing about. `smooth()` is a local *linear* fit: it
reports where the fitted line crosses the bin, which works out to
`ybar - b*ubar`, with `ubar` the mean distance to the supporting data in
bandwidths. Interior bins have `ubar ~ 0` and reduce to a local average. But a
window that has drifted several bandwidths off has only a sliver of far-off
data to fit a slope `b` to, so `b` measures noise — and `ubar` multiplies it.
The result is a smooth, confident-looking curve that can sit far outside the
range of your `y`. Refusing those bins is deliberate.

If you are seeing more NaNs than you expect, it usually means `bins` reaches
past the range of your data, or `bandwidth` is too narrow for the local
density.

```python
n = 10_000_000
x = np.random.randn(n)
y = x + np.random.randn(n)

%time _ = lowesslib.smooth(x, y)
# CPU times: user 1.67 s, sys: 50.5 ms, total: 1.72 s
# Wall time: 257 ms

%time _ = lowesslib.smooth(x, y, dropna=False)
# CPU times: user 1.59 s, sys: 6.92 ms, total: 1.6 s
# Wall time: 162 ms
```

## Comparison with Numba

How does this compare against multi-threaded `numba`? We outperform it by an
order of magnitude. For this test we disabled checks for NaNs. There's a
visible discontinuity at 100,000 items, caused by the maximum size of the sort
used for estimating interpolation locations and bandwidth (see `MAX_SIZE` in
`subsample_sort`). This could be optimized further.

![figure_3](img/Figure_3.png)

## Examples

### Kernel Smoothing

For the `smooth` example above, here's what the output looks like:

```python
figure(figsize=(5,3.5))
plot(x, y, '.', ms=1)
plot(*lowesslib.smooth(x, y, xi, bandwidth=0.4), color='r')
tight_layout()
```
![figure_1](img/Figure_1.png)


### Kernel Density Estimation

We can use `histogram` to smooth out density histograms:

```python
x = np.random.rayleigh(scale=10, size=10_000)
figure(figsize=(5,3.5))
hist(x, bins=100, density=True, alpha=.6)
plot(*lowesslib.histogram(x, bandwidth=1.5), color='r')
tight_layout()
```
![figure_2](img/Figure_2.png)


### Calculating Expectiles

At each interpolation point we solve for expectiles by IRLS. The loss is convex
and piecewise quadratic, so each pass fixes the asymmetric weights from the
current residuals and solves a weighted least squares problem; it settles in
around five passes:

```python
x = np.random.uniform(0, 4, size=10_000)
y = np.maximum(2-x, 0) + np.random.normal(scale=x/4, size=10_000)

figure(figsize=(5,3.5))
plot(x, y, '.', ms=1)
plot(*lowesslib.expectile(x, y, bandwidth=0.3, tau=0.1), color='r')
plot(*lowesslib.expectile(x, y, bandwidth=0.3, tau=0.9), color='r')
tight_layout()
```
![figure_4](img/Figure_4.png)


### Non-parametric Forecasting

`forecast` fits a multivariate local linear regression: at each query point,
`y` is fitted by kernel-weighted least squares as a linear function of every
column of `x`. Put lagged values in the columns, and it forecasts a time
series without assuming a functional form. With a single column it is the
same estimator as `smooth`.

```python
from reservoirpy.datasets import mackey_glass
from numpy.lib.stride_tricks import sliding_window_view

# Load a chaotic time-series
mg = mackey_glass(1000).ravel()

# Create a view with lags: 0, 6, 12, 18, 24
Xy = sliding_window_view(mg, 25)[:, ::6]
X, y = Xy[:,:-1], Xy[:,-1]

n = len(X)//2 # split into in/out sample datasets
ŷ = np.full_like(y, np.nan)
ŷ[n:] = lowesslib.forecast(X[:n], y[:n], X[n:])

figure(figsize=(5,3.5))
plot(y)
plot(ŷ, color='r', alpha=.5)
tight_layout()
```
![figure_5](img/Figure_5.png)

On held-out data the RMSE of `ŷ` is about 0.0056, which is the noise level.
A linear AR(2) fit gets 0.46, and repeating the last value gets 0.49.

By default each column gets the bandwidth `smooth` would give it (see
[Default Bandwidth](#default-bandwidth)), at the rate `n**(-1/(m+4))` for `m`
columns. The fit works in
the units of each column, so pass `bandwidth` per column when the columns have
very different scales or relevance. Points too far from the data to support a
fit return NaN, in the same way as `smooth`.
