// TODO: consider changing pybind with cpython as it would be faster (https://ashvardanian.com/posts/pybind11-cpython-tutorial/)

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>
#include <limits>


namespace py = pybind11;


py::tuple isocdf_sequential(
    py::array_t<double> w_in,
    py::array_t<double> W_in,
    py::array_t<double> Y_in,
    py::array_t<int> posY_in,
    py::array_t<double> y_in
) {
    // Request buffers
    auto w_buf = w_in.request();
    auto W_buf = W_in.request();
    auto Y_buf = Y_in.request();
    auto posY_buf = posY_in.request();
    auto y_buf = y_in.request();

    int m = w_buf.shape[0];
    int mY = y_buf.shape[0];

    // Copy inputs to std::vector
    std::vector<double> w(static_cast<double*>(w_buf.ptr), static_cast<double*>(w_buf.ptr) + m);
    std::vector<double> W(static_cast<double*>(W_buf.ptr), static_cast<double*>(W_buf.ptr) + W_buf.shape[0]);
    std::vector<double> Y(static_cast<double*>(Y_buf.ptr), static_cast<double*>(Y_buf.ptr) + Y_buf.shape[0]);
    std::vector<int> posY(static_cast<int*>(posY_buf.ptr), static_cast<int*>(posY_buf.ptr) + posY_buf.shape[0]);
    std::vector<double> y(static_cast<double*>(y_buf.ptr), static_cast<double*>(y_buf.ptr) + mY);

    // K is the maximal index such that Y[K] < Y[K + 1]
    double yMax = y[mY - 1];
    int K = Y.size() - 1;
    while (Y[K] == Y[K - 1]) K--;
    K--;
    if (Y[K] < yMax) yMax = Y[K];

    // yInd is used to check when to store the CDF at y[yInd]
    int yInd = 0;
    y.push_back(std::numeric_limits<double>::infinity());
    while (y[yInd] < Y[0]) ++yInd;

    // Initialize variables
    std::vector<double> z0(m);
    std::vector<int> PP(m+1, -1);
    std::vector<double> WW(m+1);
    std::vector<double> MM(m+1);
    std::vector<double> CDF(m * mY, 0.0);
    std::vector<double> tmpCDF;

    int lower = m * yInd;
    int upper, len;

    // First iteration
    int CA = m;
    int CM = m - 1;
    int d = 1;
    int j0 = posY[0];
    z0[j0] = W[0] / w[j0];
    PP[1] = j0;
    WW[1] = 0;
    for (int i = 0; i <= j0; ++i) WW[1] += w[i];
    MM[0] = std::numeric_limits<double>::infinity();
    MM[1] = W[0] / WW[1];
    if (j0 < m - 1) {
        ++d;
        PP[2] = m - 1;
        WW[2] = 0;
        for (int i = j0; i < m; ++i) WW[2] += w[i];
        --CM;
    }

    // Store results if needed; keep track of how many results have been stored
    if (Y.size() > 1 && Y[0] < Y[1]) {
        if (y[yInd] < Y[1]) {
            for (int l = 1; l <= d; ++l) {
                len = PP[l] - PP[l-1];
                upper = lower + len - 1;
                std::fill(CDF.begin()+lower, CDF.begin()+upper+1, MM[l]);
                lower = upper + 1;
            }
            ++yInd;
            tmpCDF.assign(CDF.begin()+lower-m, CDF.begin()+lower);
            while (y[yInd] < Y[1]) {
                upper = lower + m - 1;
                std::copy(tmpCDF.begin(), tmpCDF.end(), CDF.begin()+lower);
                ++yInd;
                lower = upper + 1;
            }
        }
    }

    int k = 1;
    while (k < static_cast<int>(Y.size()) && Y[k] <= yMax) {
        // Update z0
        j0 = posY[k];
        z0[j0] += W[k] / w[j0];

        // Find partition to which j0 belongs
        int s0 = 0;
        while (j0 > PP[s0]) ++s0;
        int a0 = PP[s0-1] + 1;
        int b0 = PP[s0];
        int dz = d;

        // Update number of operations
        CA += d - s0 + b0 - a0;
        CM += d;

        // Copy tail of vector
        std::vector<int> remPP;
        std::vector<double> remWW, remMM;
        if (b0 < m - 1) {
            remPP.assign(PP.begin()+s0+1, PP.begin()+dz+1);
            remWW.assign(WW.begin()+s0+1, WW.begin()+dz+1);
            remMM.assign(MM.begin()+s0+1, MM.begin()+dz+1);
        }

        // Update value on new partition
        d = s0;
        PP[s0] = j0;
        WW[s0] = 0;
        MM[s0] = 0;
        for (int i = a0; i <= j0; ++i) {
            WW[s0] += w[i];
            MM[s0] += w[i] * z0[i];
        }
        MM[s0] /= WW[s0];

        // Pooling
        while (d > 0 && MM[d-1] <= MM[d]) {
            MM[d-1] = (WW[d-1]*MM[d-1] + WW[d]*MM[d]);
            WW[d-1] += WW[d];
            MM[d-1] /= WW[d-1];
            PP[d-1] = PP[d];
            --d;
        }

        // Add new partitions, pool
        if (j0 < b0) {
            for (int i = j0+1; i <= b0; ++i) {
                ++d;
                PP[d] = i;
                WW[d] = w[i];
                MM[d] = z0[i];
                while (d > 0 && MM[d-1] <= MM[d]) {
                    MM[d-1] = (WW[d-1]*MM[d-1] + WW[d]*MM[d]);
                    WW[d-1] += WW[d];
                    MM[d-1] /= WW[d-1];
                    PP[d-1] = PP[d];
                    --d;
                }
            }
        }

        // Copy (if necessary)
        if (b0 < m - 1) {
            int l0 = dz - s0;
            for (int i = 0; i < l0; ++i) {
                PP[d+1+i] = remPP[i];
                WW[d+1+i] = remWW[i];
                MM[d+1+i] = remMM[i];
            }
            d += l0;
        }

        // Update CM, increase k
        CM += b0 - j0 + 1 - d;
        ++k;

        // Store in matrix (if necessary)
        if (k < static_cast<int>(Y.size()) && Y[k-1] < Y[k]) {
            while (y[yInd] < Y[k-1]) ++yInd;
            if (y[yInd] < Y[k]) {
                for (int l = 1; l <= d; ++l) {
                    len = PP[l] - PP[l-1];
                    upper = lower + len - 1;
                    std::fill(CDF.begin()+lower, CDF.begin()+upper+1, MM[l]);
                    lower = upper + 1;
                }
                ++yInd;
                tmpCDF.assign(CDF.begin()+lower-m, CDF.begin()+lower);
                while (y[yInd] < Y[k]) {
                    upper = lower + m - 1;
                    std::copy(tmpCDF.begin(), tmpCDF.end(), CDF.begin()+lower);
                    ++yInd;
                    lower = upper + 1;
                }
            }
        }
    }

    // Transform vector 'CDF' to matrix
    if (y[mY-1] >= Y.back()) {
        std::fill(CDF.begin()+lower, CDF.end(), 1.0);
    }

    // Convert to NumPy array
    py::array_t<double> result({m, mY});
    auto res_buf = result.mutable_unchecked<2>();
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < mY; ++j)
            res_buf(i, j) = CDF[i + j*m];

    return py::make_tuple(result, CA, CM);
}



PYBIND11_MODULE(isocdf_sequential, m) {
    m.def("isocdf_sequential", &isocdf_sequential,
          py::arg("weights_grouped"),
          py::arg("weights"),
          py::arg("y"),
          py::arg("y_pos"),
          py::arg("thresholds"),
          "Compute IDR for univariate covariates and first-order stochastic dominance");
}
