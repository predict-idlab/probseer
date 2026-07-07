#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>

namespace py = pybind11;

py::array_t<double> pava_correct(py::array_t<double> cdf_in) {
    // Ensure input is a 2D C-contiguous array

    auto buf = cdf_in.request();
    if (buf.ndim != 2) {
        throw std::runtime_error("Input must be a 2D array");
    }

    int n = buf.shape[0];
    int m = buf.shape[1];
    double* cdf = static_cast<double*>(buf.ptr);

    // Prepare output array
    py::array_t<double> cdf_correct({n, m});
    py::buffer_info cdf_correct_buf = cdf_correct.request();
    double* cdf_correct_data = static_cast<double*>(cdf_correct_buf.ptr);

    double nw;
    for (int k = 0; k < n; ++k) {
        double* current_in = cdf + k * m;
        double* current_out = cdf_correct_data + k * m;

        std::vector<int> index(m);
        std::vector<double> weight(m);

        int ci = 0, j = 0;

        index[ci] = 0;
        weight[ci] = 1.0;
        current_out[ci] = current_in[0];

        while (j < m - 1) {
            j += 1;
            ci += 1;
            index[ci] = j;
            weight[ci] = 1.0;
            current_out[ci] = current_in[j];

            while (ci >= 1 && current_out[ci] <= current_out[ci - 1]) {
                double nw = weight[ci - 1] + weight[ci];
                current_out[ci - 1] += (weight[ci] / nw) * (current_out[ci] - current_out[ci - 1]);
                weight[ci - 1] = nw;
                ci -= 1;
            }
        }

        while (j >= 0) {
            for (int i = index[ci]; i <= j; ++i) {
                current_out[i] = current_out[ci];
            }
            j = index[ci] - 1;
            ci -= 1;
        }
    }

    return cdf_correct;
}

PYBIND11_MODULE(pava_correct, m) {
    m.def("pava_correct", &pava_correct,
        py::arg("cdf"),
        "Apply PAVA correction to rows of a 2D array");
}