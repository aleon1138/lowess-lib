#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

// Force arrays to be Fortran-style (contiguous) and cast to float
typedef py::array_t<float, py::array::f_style | py::array::forcecast> array_t;

float solve_intercept(const float *x, const float *y, float x0, float h, int n);
float histogram_kernel(const float *x, float x0, float h, int n);
float interact_kernel(const float *x, const float *y, const float *z, float z0, float h, int n);
float solve_expectile(const float *x, const float *y, float x0, float h, float tau, int n);
float solve_forecast(const float *X, int ldx, const float *y, int n, int m,
                     const float *x0, const float *k);
const char *simd_backend();  // simd.cc


void verify(bool cond, const char *msg)
{
    if (cond == false) {
        throw std::invalid_argument(msg);
    }
}


/*
 * Create a new pybind array by copying the data. If you use the default ctor
 * it will only create a view and can not be returned as output.
 */
array_t new_array_t(int size, const float *data)
{
    array_t out(size);
    std::memcpy(out.mutable_data(), data, size * sizeof(float));
    return out;
}


array_t verify_1d_contiguous(array_t x, const char *label)
{
    char msg[120];
    x = x.squeeze();
    if (x.shape(0) == 0) {
        snprintf(msg, sizeof(msg), "`%s` is empty", label);
        throw std::invalid_argument(msg);
    }
    if (x.ndim() != 1) {
        snprintf(msg, sizeof(msg), "`%s` is not one-dimensional", label);
        throw std::invalid_argument(msg);
    }
    if (x.strides(0) != x.itemsize()) {
        snprintf(msg, sizeof(msg), "`%s` is not contiguous", label);
        throw std::invalid_argument(msg);
    }
    return x;
}


/*
 * A matrix of shape (rows, columns). A one-dimensional array is taken as a
 * single column. `array_t` is Fortran-ordered, so each column is contiguous
 * and the leading dimension is the stride between columns.
 */
array_t verify_2d(array_t x, const char *label)
{
    char msg[120];
    if (x.ndim() == 1) {
        x = array_t::ensure(x.reshape({x.shape(0), py::ssize_t(1)}));
    }
    if (x.ndim() != 2) {
        snprintf(msg, sizeof(msg), "`%s` is not one- or two-dimensional", label);
        throw std::invalid_argument(msg);
    }
    if (x.shape(0) == 0 || x.shape(1) == 0) {
        snprintf(msg, sizeof(msg), "`%s` is empty", label);
        throw std::invalid_argument(msg);
    }
    // A dimension of length 1 may carry any stride: it is never stepped along
    bool rows_ok = x.shape(0) == 1 || x.strides(0) == x.itemsize();
    bool cols_ok = x.shape(1) == 1 || x.strides(1) % x.itemsize() == 0;
    if (!rows_ok || !cols_ok) {
        snprintf(msg, sizeof(msg), "`%s` is not column-contiguous", label);
        throw std::invalid_argument(msg);
    }
    return x;
}


/*
 * Drop the rows of `x` (a matrix from verify_2d) and `y` where any value is
 * NaN or Inf. Returns copies; the matrix comes back with contiguous columns.
 */
std::pair<array_t,array_t> drop_nan_rows(const array_t &x, const array_t &y)
{
    const int n   = x.shape(0);
    const int m   = x.shape(1);
    const int ldx = x.strides(1) / x.itemsize();
    const float *px = x.data();
    const float *py = y.data();

    std::vector<int> keep;
    keep.reserve(n);
    for (int i = 0; i < n; ++i) {
        float sum = py[i];
        for (int j = 0; j < m; ++j) {
            sum += px[(size_t)j*ldx + i];
        }
        if (std::isfinite(sum)) {
            keep.push_back(i);
        }
    }

    const int r = keep.size();
    array_t x_out(std::vector<py::ssize_t> {r, m},
                  std::vector<py::ssize_t> {sizeof(float), py::ssize_t(sizeof(float)) * r});
    array_t y_out(r);
    float *qx = x_out.mutable_data();
    float *qy = y_out.mutable_data();
    for (int j = 0; j < m; ++j) {
        const float *src = px + (size_t)j*ldx;
        float *dst = qx + (size_t)j*r;
        for (int i = 0; i < r; ++i) {
            dst[i] = src[keep[i]];
        }
    }
    for (int i = 0; i < r; ++i) {
        qy[i] = py[keep[i]];
    }
    return {x_out, y_out};
}


/*
 * Sorting can be a major bottleneck for very large arrays. So the simplest
 * approach is to just sub-sample the data and sort the reduced set.
 */
std::vector<float> subsample_sort(const float *x, size_t n)
{
    const size_t MAX_SIZE = 100000;
    const size_t stride   = std::max(1ul, n / MAX_SIZE);

    std::vector<float> y;
    y.reserve((n+stride-1) / stride);

    const float *end = x+n;
    for (const float *p = x; p < end; p += stride) {
        y.push_back(*p);
    }
    std::sort(y.begin(), y.end());
    return y;
}


float iqr_from_sorted(const std::vector<float> &x_sort)
{
    const int n = x_sort.size();
    verify(n > 0, "empty vector for range");
    return x_sort[n*3/4] - x_sort[n/4];
}


/*
 * Robust estimate of the spread of `x` from its (sub-sampled) sorted values:
 * min(std, IQR/1.349), as in Silverman's rule. IQR/1.349 is the standard
 * deviation of a normal sample with that IQR; taking the smaller of the two
 * guards against both outliers (std too large) and multimodal data (IQR too
 * large). Falls back to the std when more than half the data share one value.
 */
double robust_scale(const std::vector<float> &x_sort)
{
    const int n = x_sort.size();
    verify(n > 0, "empty vector for scale");
    double mean = 0.0;
    for (float v: x_sort) {
        mean += v;
    }
    mean /= n;
    double ss = 0.0;
    for (float v: x_sort) {
        ss += (v - mean) * (v - mean);
    }
    const double sd = sqrt(ss / n);
    const double A  = std::min(sd, iqr_from_sorted(x_sort) / 1.349);
    return A > 0? A : sd;
}


/*
 * Default bandwidth for the local regressions: smooth(), expectile() and
 * interact(). Silverman's rule shape, `c * scale * n^(-1/5)`, which shrinks
 * at the rate that is optimal for a local linear fit as `n` grows.
 *
 * These estimators weight by the *squared* kernel, `exp(-u*u)`, a Gaussian of
 * standard deviation h/sqrt(2), so `h` carries a factor sqrt(2) to make the
 * effective bandwidth `0.45 * scale * n^(-1/5)`. The constant 0.45 was chosen
 * by comparing against the best attainable bandwidth on smooth, curved test
 * functions of unit noise (within ~1.2x of the optimal MSE on average, 2x at
 * worst); it is half of Silverman's 0.9 for density estimation. No rule that
 * looks only at `x` can know how curved `y` is: treat it as a starting point.
 *
 * forecast() applies it to each of its `dims` columns, with the rate
 * `n^(-1/(dims+4))` that is optimal for a local linear fit in that many
 * dimensions. With one column this is the rule above, bit for bit.
 */
float regression_bandwidth(const std::vector<float> &x_sort, int n, int dims = 1)
{
    const double C = 0.45 * 1.4142135623730951;
    return float(C * robust_scale(x_sort) * pow(double(n), -1.0 / (dims + 4)));
}


array_t generate_bins(const std::vector<float> &sorted_x, int num_bins)
{
    std::vector<float> out(num_bins);
    const float slope = float(sorted_x.size() - 1) / float(num_bins + 1);
    for (int i = 0; i < num_bins; ++i) {
        out[i] = sorted_x[std::round(float(i + 1) * slope)];
    }
    return new_array_t(out.size(), out.data());
}


array_t generate_bins(const float *x, int n, int num_bins)
{
    return generate_bins(subsample_sort(x, n), num_bins);
}


// TODO: fix divide-by-zero when num_bins == 1 (slope = (y1-y0)/0 produces NaN)
array_t generate_linear_bins(const float *x, int n, int num_bins)
{
    std::pair minmax = std::minmax_element(x, x+n);
    float y0 = *minmax.first;
    float y1 = *minmax.second;

    std::vector<float> out(num_bins);
    const float slope = (y1 - y0) / float(num_bins - 1);
    for (int i = 0; i < num_bins; ++i) {
        out[i] = y0 + slope * i;
    }
    return new_array_t(out.size(), out.data());
}

/*
 * Drop rows from all input arrays where any value is NaN or Inf
 */
std::vector<array_t> drop_any_nans(const std::vector<array_t> &xy)
{
    const int k = xy.size();
    const int n = xy[0].shape(0);
    for (const auto &v: xy) {
        verify(v.shape(0) == n, "input length mismatch");
    }

    std::vector<std::vector<float>> out;
    out.reserve(k);
    for (int j = 0; j < k; ++j) {
        out.emplace_back(n);
    }

    /*
     * TODO - use unchecked views instead of raw pointers
     */
    std::vector<const float*> p;
    for (const auto &v: xy) {
        verify(v.ndim() == 1, "data must be 1-D array");
        verify(v.strides(0) == v.itemsize(), "data not contiguous");
        p.push_back(v.data());
    }

    int row = 0;
    for (int i = 0; i < n; ++i) {
        float sum = 0.0;
        for (int j = 0; j < k; ++j) {
            const float x = p[j][i];
            out[j][row] = x;
            sum += x;
        }
        row += std::isfinite(sum);
    }

    /*
     * TODO - pre-allocate the pybind array and return a slice instead of
     *        creating and copying the data from a temporary vector.
     */
    std::vector<array_t> v_out;
    v_out.reserve(out.size());
    for (const auto &o: out) {
        v_out.emplace_back(new_array_t(row, o.data()));
    }
    return v_out;
}


/*
 * If `bins` is an integer, generate the interpolation points along `x`. Otherwise
 * simply return `bins` after performing some validation.
 *
 * TODO - we're sorting the `x` array twice, one for generating bins and again
 *        for calculating the bandwidth. We should sub-sample by 1/10 for large
 *        arrays and/or look at parallelized versions
 */
array_t process_bins_array(const array_t &x, py::object bins,
                           std::optional<std::vector<float>> *sorted_cache = nullptr,
                           bool linear = false)
{
    array_t bin_array;
    if (py::isinstance<py::int_>(bins)) {
        const float *p = x.data();
        int n = x.shape(0);
        int m = std::min(bins.cast<int>(), n);
        if (linear) {
            bin_array = generate_linear_bins(p, n, m);
        }
        else if (sorted_cache) {
            if (!*sorted_cache) {
                *sorted_cache = subsample_sort(p, n);
            }
            bin_array = generate_bins(**sorted_cache, m);
        }
        else {
            bin_array = generate_bins(p, n, m);
        }
    }
    else {
        bin_array = py::array::ensure(bins).squeeze();
        if (!bin_array) {
            throw std::invalid_argument("`bins` cannot be converted to ndarray");
        }
        verify(bin_array.ndim() == 1, "`bins` is not a vector");
    }
    return bin_array;
}


/*
 * Calling python functions from within a thread is a bit of a mess.
 * See: https://github.com/python/cpython/issues/111034
 * See: https://stackoverflow.com/q/78200321
 */
template <typename Func> void parallel_apply(int m, Func && func)
{
    bool ok = true;

    py::gil_scoped_release gil_r;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m; i++) {
        if (i % 32 == 0) {
            py::gil_scoped_acquire gil;
            ok &= (PyErr_CheckSignals() == 0);  // exit loop on CTRL-C
        }

        if (ok) {
            func(i);
        }
    }

    if (!ok) {
        throw py::error_already_set();
    }
}


template <class Bandwidth, class Func>
float unwrap(const Bandwidth& bandwidth, Func&& func)
{
    float h = bandwidth ? *bandwidth : static_cast<float>(func());
    verify(h > 0, "invalid bandwidth");
    return h;
}


std::tuple<array_t,array_t> smooth(array_t x, array_t y, py::object bins,
                                   std::optional<float> bandwidth,
                                   bool dropna)
{
    x = verify_1d_contiguous(x, "x");
    y = verify_1d_contiguous(y, "y");
    verify(x.shape(0) == y.shape(0), "`x` and `y` must have the same length");
    if (dropna) {
        auto out = drop_any_nans({x,y});
        x = std::move(out[0]);
        y = std::move(out[1]);
    }

    std::optional<std::vector<float>> sorted_x;
    array_t x_out = process_bins_array(x, bins, &sorted_x);
    const float *pxi = x_out.data(0);
    const float *px  = x.data(0);
    const float *py  = y.data(0);
    const int    m   = x_out.shape(0);
    const int    n   = x.shape(0);

    py::array_t<float> y_out = py::array_t<float>(m);
    float *pyi = y_out.mutable_data(0);

    float h = unwrap(bandwidth, [&]() {
        if (!sorted_x) {
            sorted_x = subsample_sort(px, n);
        }
        return regression_bandwidth(*sorted_x, n);
    });

    parallel_apply(m, [&](int i) {
        pyi[i] = solve_intercept(px, py, pxi[i], h, n);
    });

    return std::make_tuple(x_out, y_out);
}


std::tuple<array_t,array_t> histogram(array_t x, py::object bins,
                                      std::optional<float> bandwidth,
                                      bool dropna)
{
    x = verify_1d_contiguous(x, "x");
    if (dropna) {
        x = std::move(drop_any_nans({x})[0]);
    }

    array_t bin_array = process_bins_array(x, bins, nullptr, true);
    int n = x.shape(0);
    int m = bin_array.shape(0);
    py::array_t<float> y = py::array_t<float>(m);

    float       *p_y = y.mutable_data(0);
    const float *p_x = x.data(0);
    const float *p_b = bin_array.data(0);

    float h = unwrap(bandwidth, [&]() {
        // Silverman's rule: the histogram kernel is not squared, so `h` is
        // the standard deviation of the kernel itself
        double A = robust_scale(subsample_sort(p_x, n));  // Eq (3.3)
        return float(0.9 * A * pow(double(n), -0.2));     // Eq (3.2)
    });

    parallel_apply(m, [&](int i) {
        p_y[i] = histogram_kernel(p_x, p_b[i], h, n);
    });

    return std::make_tuple(bin_array, y);
}


std::tuple<array_t,array_t> interact(array_t x, array_t y, array_t z, py::object bins,
                                     std::optional<float> bandwidth, bool dropna)
{
    x = verify_1d_contiguous(x, "x");
    y = verify_1d_contiguous(y, "y");
    z = verify_1d_contiguous(z, "z");
    verify(x.shape(0) == y.shape(0) && y.shape(0) == z.shape(0),
           "`x`, `y`, and `z` must have the same length");
    if (dropna) {
        auto out = drop_any_nans({x,y,z});
        x = std::move(out[0]);
        y = std::move(out[1]);
        z = std::move(out[2]);
    }

    std::optional<std::vector<float>> sorted_z;
    array_t zi = process_bins_array(z, bins, &sorted_z);
    const int n = x.shape(0);
    const int m = zi.shape(0);

    float h = unwrap(bandwidth, [&]() {
        if (!sorted_z) {
            sorted_z = subsample_sort(z.data(0), z.shape(0));
        }
        return regression_bandwidth(*sorted_z, z.shape(0));
    });

    const float *p_x  = x.data(0);
    const float *p_y  = y.data(0);
    const float *p_z  = z.data(0);
    const float *p_zi = zi.data(0);

    array_t bi(m);
    float *p_bi = bi.mutable_data(0);

    parallel_apply(m, [&](int i) {
        p_bi[i] = interact_kernel(p_x, p_y, p_z, p_zi[i], h, n);
    });

    return std::make_tuple(zi, bi);
}


std::tuple<array_t,array_t> expectile(array_t x, array_t y, float tau, py::object bins,
                                      std::optional<float> bandwidth, bool dropna)
{
    x = verify_1d_contiguous(x, "x");
    y = verify_1d_contiguous(y, "y");
    verify(x.shape(0) == y.shape(0), "`x` and `y` must have the same length");
    if (dropna) {
        auto out = drop_any_nans({x,y});
        x = std::move(out[0]);
        y = std::move(out[1]);
    }
    std::optional<std::vector<float>> sorted_x;
    array_t xo = process_bins_array(x, bins, &sorted_x);

    float h = unwrap(bandwidth, [&]() {
        if (!sorted_x) {
            sorted_x = subsample_sort(x.data(0), x.shape(0));
        }
        return regression_bandwidth(*sorted_x, x.shape(0));
    });

    const int    n    = x.shape(0);
    const int    m    = xo.shape(0);
    const float *p_x  = x.data(0);
    const float *p_y  = y.data(0);
    const float *p_xo = xo.data(0);

    array_t yo(m);
    float *p_yo = yo.mutable_data(0);

    parallel_apply(m, [&](int i) {
        p_yo[i] = solve_expectile(p_x, p_y, p_xo[i], h, tau, n);
    });

    return std::make_tuple(xo, yo);
}


array_t forecast(array_t x, array_t y, array_t xi, py::object bandwidth, bool dropna)
{
    x  = verify_2d(x, "x");
    y  = verify_1d_contiguous(y, "y");
    verify(x.shape(0) == y.shape(0), "`x` and `y` must have the same number of rows");

    const int m = x.shape(1);

    // A single query point may be given as a vector of length m
    if (xi.ndim() == 1 && m > 1 && xi.shape(0) == m) {
        xi = array_t::ensure(xi.reshape({py::ssize_t(1), py::ssize_t(m)}));
    }
    xi = verify_2d(xi, "xi");
    verify(xi.shape(1) == m, "`xi` must have the same number of columns as `x`");

    if (dropna) {
        std::tie(x, y) = drop_nan_rows(x, y);
        verify(x.shape(0) > 0, "no finite rows in `x` and `y`");
    }

    const int n    = x.shape(0);
    const int k    = xi.shape(0);
    const int ldx  = x.strides(1)  / x.itemsize();
    const int ldxi = xi.strides(1) / xi.itemsize();

    // One bandwidth per column: given, broadcast from a scalar, or by default
    // the rule smooth() uses, per column (see regression_bandwidth())
    std::vector<float> h(m);
    if (bandwidth.is_none()) {
        for (int j = 0; j < m; ++j) {
            const float *col = x.data() + (size_t)j*ldx;
            h[j] = regression_bandwidth(subsample_sort(col, n), n, m);
        }
    }
    else if (py::isinstance<py::float_>(bandwidth) || py::isinstance<py::int_>(bandwidth)) {
        std::fill(h.begin(), h.end(), bandwidth.cast<float>());
    }
    else {
        array_t hb = array_t::ensure(bandwidth);
        if (!hb) {
            throw std::invalid_argument("`bandwidth` cannot be converted to ndarray");
        }
        hb = hb.squeeze();
        verify(hb.ndim() <= 1 && hb.size() == m,
               "`bandwidth` must be a scalar or have one entry per column of `x`");
        std::copy(hb.data(), hb.data() + m, h.begin());
    }

    std::vector<float> kinv(m);
    for (int j = 0; j < m; ++j) {
        verify(h[j] > 0, "invalid bandwidth");
        kinv[j] = 1.0f / h[j];
    }

    const float *p_x  = x.data();
    const float *p_y  = y.data();
    const float *p_xi = xi.data();

    array_t yo(k);
    float *p_yo = yo.mutable_data();

    parallel_apply(k, [&](int i) {
        // The query point is a row, strided across the columns of `xi`
        std::vector<float> x0(m);
        for (int j = 0; j < m; ++j) {
            x0[j] = p_xi[(size_t)j*ldxi + i];
        }
        p_yo[i] = solve_forecast(p_x, ldx, p_y, n, m, x0.data(), kinv.data());
    });

    return yo;
}


PYBIND11_MODULE(lowesslib, m)
{
    py::options options;
    options.disable_function_signatures(); // Disable auto-generated function signatures

    m.doc() = "LOWESS: Locally Weighted Scatter plot Smoothing";

    // Which SIMD backend the kernels were compiled with: "avx2", "neon" or "scalar"
    m.attr("_simd_backend") = simd_backend();

    m.def("smooth", &smooth,
          R"pbdoc(smooth(x, y, bins=100, bandwidth=None, dropna=True)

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
        Defaults to `0.45 * sqrt(2) * min(std, IQR/1.349) * N**(-1/5)` of
        `x`: Silverman's rule shape, scaled for the squared kernel weights.
        Shared by `smooth`, `expectile` and `interact`. A starting point
        only, since it cannot see how curved the fit is.

    dropna : bool, optional
        Remove all NaN's and Inf's from the data. This will make a copy.

    Returns
    -------
    xi : ndarray
        Interpolation point locations in `x`.

    yi : ndarray
        Smoothed, interpolated values of `y` at `xi`. A bin is returned as NaN
        when its local window holds no data, or holds data whose centre of mass
        is more than 3 bandwidths away. In the latter case the fit would be an
        extrapolation whose value depends on a slope estimated from a thin
        sliver of far-off points, and can land far outside the range of `y`.
        This typically means `bins` extends past the range of `x`, or that
        `bandwidth` is too narrow for the local density.)pbdoc",

          py::arg("x"), py::arg("y"), py::arg("bins") = 100,
          py::arg("bandwidth") = py::none(),
          py::arg("dropna") = true);

    //-------------------------------------------------------------------------

    m.def("histogram", &histogram,
          R"pbdoc(histogram(x, bins=100, bandwidth=None, dropna=True)

    Estimate the histogram of a dataset using kernel density estimation.

    Parameters
    ----------
    x : array_like, shape (N,)
        Input data. The histogram is computed over the entire array.

    bins : int or sequence of scalars, optional
        If an integer, specifies the number of bins to use. If a sequence, it
        should be a monotonically increasing array of bin center locations.

    bandwidth : float, optional
        Kernel bandwidth for smoothing, in the same units as `x`.
        Defaults to Silverman's rule, `0.9 * min(std, IQR/1.349) * N**(-1/5)`.

    dropna : bool, optional
        Remove all NaN's and Inf's from the data. This will make a copy.

    Returns
    -------
    bins : ndarray
        Bin center locations.

    density : ndarray
        Estimated probability *density* function values at the bin locations.

    See Also
    --------
    Chapter 3 of "Applied Regression Analysis and Generalized Linear Models")pbdoc",

          py::arg("x"), py::arg("bins") = 100, py::arg("bandwidth") = py::none(),
          py::arg("dropna") = true);

    //-------------------------------------------------------------------------

    m.def("interact", &interact,
          R"pbdoc(interact(x, y, z, bins=100, bandwidth=None, dropna=True)

    Identify the functional form of `z` in the interaction model: `y = x * f(z)`

    Parameters
    ----------
    x : array_like, shape (N,)
        Independent variable.

    y : array_like, shape (N,)
        Dependent variable, assumed to be a noisy function of the interaction
        between `x` and `z`.

    z : array_like, shape (N,)
        Nonlinear interaction term.

    bins : int or sequence of scalars, optional
        If an integer, specifies the number of quantiles in `z` to use as
        interpolation points. If a sequence, it is treated as the exact
        interpolation point locations.

    bandwidth : float, optional
        Kernel bandwidth for smoothing, in the same units as `z`.
        Defaults to `0.45 * sqrt(2) * min(std, IQR/1.349) * N**(-1/5)` of
        `z`: Silverman's rule shape, scaled for the squared kernel weights.
        Shared by `smooth`, `expectile` and `interact`. A starting point
        only, since it cannot see how curved the fit is.

    dropna : bool, optional
        Remove all NaN's and Inf's from the data. This will make a copy.

    Returns
    -------
    zi : ndarray
        Interpolation point locations in `z`.

    f(zi) : ndarray
        Estimated functional form of `f(z)` in the model `y = x * f(z)`.
        Bins whose local window holds too little data are returned as NaN.)pbdoc",
          py::arg("x"), py::arg("y"), py::arg("z"), py::arg("bins") = 100,
          py::arg("bandwidth") = py::none(),
          py::arg("dropna") = true);

    //-------------------------------------------------------------------------

    m.def("forecast", &forecast,
          R"pbdoc(forecast(x, y, xi, bandwidth=None, dropna=True)

    Non-parametric forecast by multivariate local linear regression.

    At each query point the response is fitted, by kernel-weighted least
    squares, as a linear function of all the columns of `x`, and the fit is
    evaluated at that point. The weights are the library's Gaussian kernel of
    the Euclidean distance after each column is divided by its bandwidth. For
    time series, put lagged values (and any other predictors) in the columns
    of `x`, the value to forecast in `y`, and the latest lags in `xi`.

    With a single column this is the estimator of `smooth(x, y, bins=xi)`,
    default bandwidth included, with the same weights, and agrees with it to
    rounding.

    Parameters
    ----------
    x : array_like, shape (N, M) or (N,)
        Predictors, one row per observation. A vector is one predictor.

    y : array_like, shape (N,)
        Response.

    xi : array_like, shape (K, M) or (K,)
        Points at which to evaluate the fit. When `x` has M > 1 columns, a
        vector of length M is taken as a single point.

    bandwidth : float or sequence of M floats, optional
        Kernel bandwidth per column, in the units of that column. A scalar
        applies to every column, which only makes sense when they share a
        scale. Defaults to `0.45 * sqrt(2) * min(std, IQR/1.349) *
        N**(-1/(M+4))` per column: the default of `smooth`, at the rate for M
        dimensions. It is only a starting point: tune it on held-out data.

    dropna : bool, optional
        Remove all rows of `x` and `y` holding a NaN or Inf. This will make a
        copy.

    Returns
    -------
    yi : ndarray, shape (K,)
        The fitted response at each row of `xi`. A point is returned as NaN
        when its window holds no data, when the data's centre of mass is more
        than 3 bandwidths away (the fit would be an extrapolation), when the
        data in the window do not span every column (the local slopes cannot
        be estimated), or when the point itself has a NaN or Inf.)pbdoc",
          py::arg("x"), py::arg("y"), py::arg("xi"),
          py::arg("bandwidth") = py::none(),
          py::arg("dropna") = true);

    //-------------------------------------------------------------------------

    m.def("expectile", &expectile,
          R"pbdoc(expectile(x, y, tau, bins=100, bandwidth=None, dropna=True)

    LOWESS smoothing via expectile regression.

    Fits a locally weighted expectile curve to the data, generalizing
    standard LOWESS smoothing. When `tau=0.5` this is equivalent to
    locally weighted least squares regression.

    Parameters
    ----------
    x : array_like, shape (N,)
        Independent variable.

    y : array_like, shape (N,)
        Dependent variable.

    tau : float
        Expectile level in the range (0, 1). Values below 0.5 fit the
        lower tail, values above 0.5 fit the upper tail.

    bins : int or sequence of scalars, optional
        If an integer, specifies the number of quantiles in `x` to use as
        interpolation points. If a sequence, it is treated as the exact
        interpolation point locations.

    bandwidth : float, optional
        Kernel bandwidth for smoothing, in the same units as `x`.
        Defaults to `0.45 * sqrt(2) * min(std, IQR/1.349) * N**(-1/5)` of
        `x`: Silverman's rule shape, scaled for the squared kernel weights.
        Shared by `smooth`, `expectile` and `interact`. A starting point
        only, since it cannot see how curved the fit is.

    dropna : bool, optional
        Remove all NaN's and Inf's from the data. This will make a copy.

    Returns
    -------
    xi : ndarray
        Interpolation point locations in `x`.

    yi : ndarray
        Estimated expectile curve evaluated at `xi`. A bin is returned as NaN
        when its local window holds no data, or holds data whose centre of mass
        is more than 3 bandwidths away, on the same terms as `smooth`. The test
        is taken under the kernel weights alone, so which bins are refused does
        not depend on `tau`.)pbdoc",
          py::arg("x"), py::arg("y"), py::arg("tau"),
          py::arg("bins") = 100, py::arg("bandwidth") = py::none(),
          py::arg("dropna") = true);
}
