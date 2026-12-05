#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <numpy/arrayobject.h>
#include <tuple>

namespace py = pybind11;

namespace {

auto cir(
    py::array_t<double, py::array::c_style | py::array::forcecast> xa,
    py::array_t<double, py::array::c_style | py::array::forcecast> ya,
    py::array_t<double, py::array::c_style | py::array::forcecast> wa,
    py::array_t<intptr_t, py::array::c_style | py::array::forcecast> ra,
    double ymin,
    double ymax,
) {
    // x is the design point variable.
    // y is the response variable. Its ordering is crucial.
    // Note that x and y are modified inplace and, on return, will contain the solution.
    // w is an array of case weights, modified inplace.
    // r is an array of indices such that x[r[i]:r[i+1]] contains the i-th block,
    // modified inplace.
    // ymin and ymax are the limits of allowed y values. In the original algorithm they
    // were hardcoded to 0 and 1 respectively.

    auto x = xa.mutable_unchecked<1>();
    auto y = ya.mutable_unchecked<1>();
    intptr_t n = x.shape(0);
    auto w = wa.mutable_unchecked<1>();
    auto r = ra.mutable_unchecked<1>();

    // Algorithm 2 of
    // Oron, AP; Flournoy, N (2017).
    // Centered Isotonic Regression: Point and Interval Estimation for Dose-Response Studies
    // Statistics in Biopharmaceutical Research. 9 (3): 258–267.
    // https://doi.org/10.1080/19466315.2017.1286256
    // Notes:
    //  - The exception handling for the case where the x range shrinks has been 

    r[0] = 0;  // 2: initialize index 0
    r[1] = 1;  // 3: initialize index 1
    intptr_t b = 0;  // 4: initialize block counter
    double xb_prev = x[b];  // 5: set previous block value
    double wb_prev = w[b];  // 6: set previous block weight
    for (intptr_t i = 1; i < n; ++i) {  // 7: loop over elements
        b++;  // 8: increase number of blocks
        double xb = x[i];  // 9: set current block value xb (i, not b)
        double wb = w[i];  // 10: set current block weight wb (i, not b)
        double sb = 0;
        if (xb_prev >= xb) {  // 11: check for down violation of x (>= instead of >)
            b--;  // 12: decrease number of blocks
            sb = wb_prev * xb_prev + wb * xb;  // 13: set current weighted block sum
            wb += wb_prev;  // 14: set new current block weight
            xb = sb / wb;  // 15: set new current block value
            while (i < n - 1 && xb >= x[i + 1]) {  // 16: repair up violations
                i++;
                sb += w[i] * x[i];  // 18: set new current weighted block sum
                wb += w[i];
                xb = sb / wb;
            }
            while (b > 0 && x[b - 1] >= xb) {  // 22: repair down violations (>= instead of >)
                b--;
                sb += w[b] * x[b];
                wb += w[b];
                xb = sb / wb;  // 26: set new current block value
            }
        }
        x[b] = xb_prev = xb;  // 29: save block value
        w[b] = wb_prev = wb;  // 30: save block weight
        r[b + 1] = i + 1;  // 31: save block index
    }

    intptr_t f = n - 1;  // 33: initialize "from" index
    for (intptr_t k = b; k >= 0; --k) {  // 34: loop over blocks
        intptr_t t = r[k];  // 35: set "to" index
        double xk = x[k];
        for (intptr_t i = f; i >= t; --i) {  // 37: loop "from" downto "to"
            x[i] = xk;  // 38: set all elements equal to block value
        }
        f = t - 1;  // 40: set new "from" equal to old "to" minus one
    }
    return std::make_tuple(xa, ya, wa, ra, b + 1);  // b + 1 is number of blocks
}

PYBIND11_MODULE(_cir_pybind, m, py::mod_gil_not_used()) {
    if (_import_array() != 0) {
        throw py::error_already_set();
    }
    m.def(
        "cir",
        &cir,
	"Centered isotonic regression (CIR) algorithm\n"
        "\n"
        "The routine might modify the input arguments x, y, w and r inplace.\n"
        "\n"
        "Parameters\n"
        "----------\n"
        "xa : contiguous ndarray of shape (n,) and dtype np.float64\n"
        "ya : contiguous ndarray of shape (n,) and dtype np.float64\n"
        "wa : contiguous ndarray of shape (n,) and dtype np.float64\n"
        "ra : contiguous ndarray of shape (n+1,) and dtype np.intp\n"
	"ymin : dtype np.float64\n"
	"ymax : dtype np.float64\n"
        "\n"
        "Returns\n"
        "-------\n"
        "x : ndarray\n"
        "    The isotonic solution.\n"
        "y : ndarray\n"
        "    The isotonic solution.\n"
        "w : ndarray\n"
        "    The array of weights for each block.\n"
        "r : ndarray\n"
        "    The array of indices for each block, such that ya[ra[i]:ra[i+1]]\n"
        "    is the i-th block with all elements having the same value.\n"
        "b : np.intp\n"
        "    Number of blocks.\n",
        py::arg("x"), py::arg("y"), py::arg("w"), py::arg("indices")
    );
}

}  // namespace (anonymous)
