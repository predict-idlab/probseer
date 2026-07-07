#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>
#include <vector>
#include <algorithm>
#include <set>
#include <Eigen/Dense>
#include <iostream>
#include <limits>

namespace py = pybind11;
using namespace std;

using ordered_set = std::set<double>;

struct SequentialResult {
    Eigen::MatrixXd points;
    Eigen::MatrixXd cdf_crisp;
    Eigen::MatrixXd cdf_lower;
    Eigen::MatrixXd cdf_upper;
};

struct StaticResult {
    Eigen::MatrixXd points;
    Eigen::MatrixXd cdf_crisp;
    Eigen::MatrixXd cdf_lower;
    Eigen::MatrixXd cdf_upper;
};

SequentialResult cidr_sequential(
    const vector<double>& x_r,
    const vector<double>& x_out,
    vector<vector<double>>& w,
    vector<vector<vector<double>>>& W,
    vector<vector<double>>& w_out,
    vector<vector<int>>& pos_x,
    const vector<double>& y_unique_r,
    const vector<double>& y_out,
    int n_thr,
    int n_x) {

    int n = x_r.size();
    int n_out = x_out.size();
    int n_y = y_unique_r.size();
    int n_prt = 3 * (pow(n_x, 2.0 / 3.0) + 1) + 1;
    int n_psx = pos_x.size();

    vector<double> x = x_r;
    ordered_set y_unique;
    for (int i = 0; i < n_y; i++) {
        y_unique.insert(y_unique_r[i]);
    }

    int j0, s0, a0, b0, c, n_px, lwr, upr;
    int pos_new_x = 1;
    int pos_new_y;
    double w_lwr, w_upr;
    bool copy, update_pos;
    vector<int>::iterator pos_int;
    vector<double>::iterator pos_dbl;
    vector<int> psx;
    vector<vector<double>> W_tmp;
    vector<double> w_tmp, w_out_tmp, W_tmp_entries;
    vector<double> w_update, w_out_update, W_update_entries;
    vector<double> z(n_x, 0.0);
    vector<int> pp;
    pp.reserve(n_prt);
    vector<double> ww;
    ww.reserve(n_prt);
    vector<double> mm;
    mm.reserve(n_prt);
    vector<int> rem_pp;
    rem_pp.reserve(n_prt);
    vector<double> rem_ww;
    rem_ww.reserve(n_prt);
    vector<double> rem_mm;
    rem_mm.reserve(n_prt);

    pp.push_back(-1);
    ww.push_back(1.0);
    mm.push_back(10.0);

    Eigen::MatrixXd cdf = Eigen::MatrixXd::Zero(n_thr + 2, n_x);
    Eigen::MatrixXd cdf_lwr = Eigen::MatrixXd::Zero(n_thr + 2, n_out);
    Eigen::MatrixXd cdf_upr = Eigen::MatrixXd::Zero(n_thr + 2, n_out);
    Eigen::MatrixXd cdf_oos = Eigen::MatrixXd::Zero(n_thr + 2, n_out);
    Eigen::MatrixXd cdf_lcnf = Eigen::MatrixXd::Zero(n_thr + 2, n_out);
    Eigen::MatrixXd cdf_ucnf = Eigen::MatrixXd::Zero(n_thr + 2, n_out);
    Eigen::MatrixXd points(n_thr + 2, n_out);

    for (int i = 0; i < n_out; i++) {
        cdf_lwr(0, i) = 0.0;
        cdf_upr(0, i) = 0.0;
        cdf_oos(0, i) = 0.0;
        points(0, i) = -numeric_limits<double>::infinity();
        for (int j = 1; j < n_thr + 2; j++) {
            points(j, i) = numeric_limits<double>::infinity();
            cdf_lwr(j, i) = 1.0;
            cdf_upr(j, i) = 1.0;
            cdf_oos(j, i) = 1.0;
        }
    }
    for (int i = 0; i < n_x; i++) {
        cdf(0, i) = 0.0;
        for (int j = 1; j < n_thr + 2; j++) {
            cdf(j, i) = 1.0;
        }
    }

    for (int i = 0; i < n_out; i++) {
        W_tmp = W[i];
        w_tmp = w[i];
        w_out_tmp = w_out[i];
        c = 1;
        for (auto it = y_unique.begin(); it != y_unique.end(); it++) {
            points(c, i) = *it;
            c++;
        }

        update_pos = false;
        n = x.size();
        if (pp.size() > 1) {
            pp.erase(pp.begin() + 1, pp.end());
            ww.erase(ww.begin() + 1, ww.end());
            mm.erase(mm.begin() + 1, mm.end());
        }
        pp.push_back(n - 1);
        double sum_w_tmp = 0.0;
        for (double wt : w_tmp) sum_w_tmp += wt;
        ww.push_back(sum_w_tmp);
        mm.push_back(0.0);
        fill(z.begin(), z.end(), 0.0);
        n_psx = pos_x.size();

        for (int k = 0; k < n_psx; k++) {
            psx = pos_x[k];
            W_tmp_entries = W_tmp[k];
            n_px = psx.size();
            for (int j = 0; j < n_px; j++) {
                copy = false;
                j0 = psx[j];

                z[j0] += W_tmp_entries[j] / w_tmp[j0];
                pos_int = lower_bound(pp.begin(), pp.end(), j0);
                s0 = distance(pp.begin(), pos_int);
                a0 = pp[s0 - 1] + 1;
                b0 = pp[s0];

                rem_pp.clear();
                rem_ww.clear();
                rem_mm.clear();

                if (s0 < pp.size() - 1) {
                    copy = true;
                    for (int l = s0 + 1; l < pp.size(); l++) {
                        rem_pp.push_back(pp[l]);
                        rem_ww.push_back(ww[l]);
                        rem_mm.push_back(mm[l]);
                    }
                }

                pp.erase(pp.begin() + s0, pp.end());
                ww.erase(ww.begin() + s0, ww.end());
                mm.erase(mm.begin() + s0, mm.end());

                double sum_range = 0.0;
                for (int idx = a0; idx <= j0; idx++) {
                    sum_range += w_tmp[idx];
                }
                pp.push_back(j0);
                ww.push_back(sum_range);

                double wsum = 0.0;
                for (int idx = a0; idx <= j0; idx++) {
                    wsum += w_tmp[idx] * z[idx];
                }
                mm.push_back(wsum / ww.back());

                while (mm.size() > 1 && mm[mm.size() - 1] >= mm[mm.size() - 2]) {
                    pp[pp.size() - 2] = pp.back();
                    mm[mm.size() - 2] = ww.back() * mm.back() + ww[ww.size() - 2] * mm[mm.size() - 2];
                    ww[ww.size() - 2] = ww.back() + ww[ww.size() - 2];
                    pp.pop_back();
                    ww.pop_back();
                    mm.pop_back();
                    mm[mm.size() - 1] = mm[mm.size() - 1] / ww.back();
                }

                if (j0 < b0) {
                    for (int l = j0 + 1; l <= b0; l++) {
                        pp.push_back(l);
                        ww.push_back(w_tmp[l]);
                        mm.push_back(z[l]);
                        while (mm.size() > 1 && mm[mm.size() - 1] >= mm[mm.size() - 2]) {
                            pp[pp.size() - 2] = l;
                            mm[mm.size() - 2] = ww.back() * mm.back() + ww[ww.size() - 2] * mm[mm.size() - 2];
                            ww[ww.size() - 2] = ww.back() + ww[ww.size() - 2];
                            pp.pop_back();
                            ww.pop_back();
                            mm.pop_back();
                            mm[mm.size() - 1] = mm[mm.size() - 1] / ww.back();
                        }
                    }
                }

                if (copy) {
                    pp.insert(pp.end(), rem_pp.begin(), rem_pp.end());
                    ww.insert(ww.end(), rem_ww.begin(), rem_ww.end());
                    mm.insert(mm.end(), rem_mm.begin(), rem_mm.end());
                }
                rem_pp.clear();
                rem_ww.clear();
                rem_mm.clear();
            }

            for (int l = 1; l < pp.size(); l++) {
                a0 = pp[l - 1] + 1;
                b0 = pp[l];
                for (int r = a0; r <= b0; r++) {
                    cdf(k + 1, r) = mm[l];
                }
            }
        }

        pos_dbl = lower_bound(x.begin(), x.end(), x_out[i]);
        pos_new_x = distance(x.begin(), pos_dbl);
        if (pos_new_x == x.size()) {
            w_lwr = 1.0;
            w_upr = 0.0;
            lwr = x.size() - 1;
            upr = x.size() - 1;
            x.push_back(x_out[i]);
            w_tmp.push_back(w_out_tmp[i]);
            for (int r = i + 1; r < n_out; r++) {
                w_update = w[r];
                w_out_update = w_out[r];
                w_update.push_back(w_out_update[i]);
                w[r] = w_update;
            }
            update_pos = false;
        } else if (*pos_dbl == x_out[i]) {
            lwr = pos_new_x;
            upr = pos_new_x;
            w_lwr = 1.0;
            w_upr = 0.0;
            update_pos = false;
            w_tmp[pos_new_x] += w_out_tmp[i];
            for (int r = i + 1; r < n_out; r++) {
                w_update = w[r];
                w_out_update = w_out[r];
                w_update[pos_new_x] += w_out_update[i];
                w[r] = w_update;
            }
        } else if (pos_new_x == 0) {
            upr = 0;
            lwr = 0;
            w_upr = 1.0;
            w_lwr = 0.0;
            x.insert(x.begin(), x_out[i]);
            w_tmp.insert(w_tmp.begin(), w_out_tmp[i]);
            update_pos = true;
            for (int r = i + 1; r < n_out; r++) {
                w_update = w[r];
                w_out_update = w_out[r];
                w_update.insert(w_update.begin(), w_out_update[i]);
                w[r] = w_update;
            }
        } else {
            upr = pos_new_x;
            lwr = upr - 1;
            w_lwr = (x[upr] - x_out[i]) / (x[upr] - x[lwr]);
            w_upr = 1.0 - w_lwr;
            x.insert(pos_dbl, x_out[i]);
            w_tmp.insert(w_tmp.begin() + pos_new_x, w_out_tmp[i]);
            update_pos = true;
            for (int r = i + 1; r < n_out; r++) {
                w_update = w[r];
                w_out_update = w_out[r];
                w_update.insert(w_update.begin() + pos_new_x, w_out_tmp[i]);
                w[r] = w_update;
            }
        }

        for (int l = 0; l < n_thr + 2; l++) {
            cdf_lwr(l, i) = cdf(l, lwr);
            cdf_upr(l, i) = cdf(l, upr);
            cdf_oos(l, i) = w_lwr * cdf_lwr(l, i) + w_upr * cdf_upr(l, i);
        }

        if (update_pos) {
            for (int l = 0; l < pos_x.size(); l++) {
                for (int& val : pos_x[l]) {
                    if (pos_new_x <= val) {
                        val++;
                    }
                }
            }
        }

        n = x.size();
        if (pp.size() > 1) {
            pp.erase(pp.begin() + 1, pp.end());
            ww.erase(ww.begin() + 1, ww.end());
            mm.erase(mm.begin() + 1, mm.end());
        }
        fill(z.begin(), z.end(), 0.0);

        z[pos_new_x] = w_out_tmp[i] / w_tmp[pos_new_x];
        pp.push_back(pos_new_x);
        double sum_range = 0.0;
        for (int idx = 0; idx <= pos_new_x; idx++) {
            sum_range += w_tmp[idx];
        }
        ww.push_back(sum_range);
        mm.push_back(w_out_tmp[i] / ww.back());
        for (int l = 0; l <= pos_new_x; l++) {
            cdf(0, l) = mm.back();
        }
        if (pos_new_x < n - 1) {
            pp.push_back(n - 1);
            sum_range = 0.0;
            for (int idx = pos_new_x + 1; idx < n; idx++) {
                sum_range += w_tmp[idx];
            }
            ww.push_back(sum_range);
            mm.push_back(0.0);
        }

        for (int k = 0; k < n_psx; k++) {
            psx = pos_x[k];
            W_tmp_entries = W_tmp[k];
            n_px = psx.size();
            for (int j = 0; j < n_px; j++) {
                copy = false;
                j0 = psx[j];

                z[j0] += W_tmp_entries[j] / w_tmp[j0];
                pos_int = lower_bound(pp.begin(), pp.end(), j0);
                s0 = distance(pp.begin(), pos_int);
                a0 = pp[s0 - 1] + 1;
                b0 = pp[s0];

                rem_pp.clear();
                rem_ww.clear();
                rem_mm.clear();

                if (s0 < pp.size() - 1) {
                    copy = true;
                    for (int l = s0 + 1; l < pp.size(); l++) {
                        rem_pp.push_back(pp[l]);
                        rem_ww.push_back(ww[l]);
                        rem_mm.push_back(mm[l]);
                    }
                }

                pp.erase(pp.begin() + s0, pp.end());
                ww.erase(ww.begin() + s0, ww.end());
                mm.erase(mm.begin() + s0, mm.end());

                double sum_range = 0.0;
                for (int idx = a0; idx <= j0; idx++) {
                    sum_range += w_tmp[idx];
                }
                pp.push_back(j0);
                ww.push_back(sum_range);

                double wsum = 0.0;
                for (int idx = a0; idx <= j0; idx++) {
                    wsum += w_tmp[idx] * z[idx];
                }
                mm.push_back(wsum / ww.back());

                while (mm.size() > 1 && mm[mm.size() - 1] >= mm[mm.size() - 2]) {
                    pp[pp.size() - 2] = pp.back();
                    mm[mm.size() - 2] = ww.back() * mm.back() + ww[ww.size() - 2] * mm[mm.size() - 2];
                    ww[ww.size() - 2] = ww.back() + ww[ww.size() - 2];
                    pp.pop_back();
                    ww.pop_back();
                    mm.pop_back();
                    mm[mm.size() - 1] = mm[mm.size() - 1] / ww.back();
                }

                if (j0 < b0) {
                    for (int l = j0 + 1; l <= b0; l++) {
                        pp.push_back(l);
                        ww.push_back(w_tmp[l]);
                        mm.push_back(z[l]);
                        while (mm.size() > 1 && mm[mm.size() - 1] >= mm[mm.size() - 2]) {
                            pp[pp.size() - 2] = l;
                            mm[mm.size() - 2] = ww.back() * mm.back() + ww[ww.size() - 2] * mm[mm.size() - 2];
                            ww[ww.size() - 2] = ww.back() + ww[ww.size() - 2];
                            pp.pop_back();
                            ww.pop_back();
                            mm.pop_back();
                            mm[mm.size() - 1] = mm[mm.size() - 1] / ww.back();
                        }
                    }
                }

                if (copy) {
                    pp.insert(pp.end(), rem_pp.begin(), rem_pp.end());
                    ww.insert(ww.end(), rem_ww.begin(), rem_ww.end());
                    mm.insert(mm.end(), rem_mm.begin(), rem_mm.end());
                }
                rem_pp.clear();
                rem_ww.clear();
                rem_mm.clear();
            }

            for (int l = 1; l < pp.size(); l++) {
                a0 = pp[l - 1] + 1;
                b0 = pp[l];
                for (int r = a0; r <= b0; r++) {
                    cdf(k + 1, r) = mm[l];
                }
            }
        }

        for (int l = 0; l < n_thr + 2; l++) {
            cdf_lcnf(l, i) = cdf(l, pos_new_x);
        }

        for (int l = 0; l <= pos_new_x; l++) {
            cdf(0, l) = 0.0;
        }

        if (pp.size() > 1) {
            pp.erase(pp.begin() + 1, pp.end());
            ww.erase(ww.begin() + 1, ww.end());
            mm.erase(mm.begin() + 1, mm.end());
        }
        pp.push_back(n - 1);
        double sum_w_tmp_total = 0.0;
        for (double wt : w_tmp) sum_w_tmp_total += wt;
        ww.push_back(sum_w_tmp_total);
        mm.push_back(0.0);
        fill(z.begin(), z.end(), 0.0);

        for (int k = 0; k < n_psx; k++) {
            psx = pos_x[k];
            W_tmp_entries = W_tmp[k];
            n_px = psx.size();
            for (int j = 0; j < n_px; j++) {
                copy = false;
                j0 = psx[j];

                z[j0] += W_tmp_entries[j] / w_tmp[j0];
                pos_int = lower_bound(pp.begin(), pp.end(), j0);
                s0 = distance(pp.begin(), pos_int);
                a0 = pp[s0 - 1] + 1;
                b0 = pp[s0];

                rem_pp.clear();
                rem_ww.clear();
                rem_mm.clear();

                if (s0 < pp.size() - 1) {
                    copy = true;
                    for (int l = s0 + 1; l < pp.size(); l++) {
                        rem_pp.push_back(pp[l]);
                        rem_ww.push_back(ww[l]);
                        rem_mm.push_back(mm[l]);
                    }
                }

                pp.erase(pp.begin() + s0, pp.end());
                ww.erase(ww.begin() + s0, ww.end());
                mm.erase(mm.begin() + s0, mm.end());

                double sum_range = 0.0;
                for (int idx = a0; idx <= j0; idx++) {
                    sum_range += w_tmp[idx];
                }
                pp.push_back(j0);
                ww.push_back(sum_range);

                double wsum = 0.0;
                for (int idx = a0; idx <= j0; idx++) {
                    wsum += w_tmp[idx] * z[idx];
                }
                mm.push_back(wsum / ww.back());

                while (mm.size() > 1 && mm[mm.size() - 1] >= mm[mm.size() - 2]) {
                    pp[pp.size() - 2] = pp.back();
                    mm[mm.size() - 2] = ww.back() * mm.back() + ww[ww.size() - 2] * mm[mm.size() - 2];
                    ww[ww.size() - 2] = ww.back() + ww[ww.size() - 2];
                    pp.pop_back();
                    ww.pop_back();
                    mm.pop_back();
                    mm[mm.size() - 1] = mm[mm.size() - 1] / ww.back();
                }

                if (j0 < b0) {
                    for (int l = j0 + 1; l <= b0; l++) {
                        pp.push_back(l);
                        ww.push_back(w_tmp[l]);
                        mm.push_back(z[l]);
                        while (mm.size() > 1 && mm[mm.size() - 1] >= mm[mm.size() - 2]) {
                            pp[pp.size() - 2] = l;
                            mm[mm.size() - 2] = ww.back() * mm.back() + ww[ww.size() - 2] * mm[mm.size() - 2];
                            ww[ww.size() - 2] = ww.back() + ww[ww.size() - 2];
                            pp.pop_back();
                            ww.pop_back();
                            mm.pop_back();
                            mm[mm.size() - 1] = mm[mm.size() - 1] / ww.back();
                        }
                    }
                }

                if (copy) {
                    pp.insert(pp.end(), rem_pp.begin(), rem_pp.end());
                    ww.insert(ww.end(), rem_ww.begin(), rem_ww.end());
                    mm.insert(mm.end(), rem_mm.begin(), rem_mm.end());
                }
                rem_pp.clear();
                rem_ww.clear();
                rem_mm.clear();
            }

            for (int l = 1; l < pp.size(); l++) {
                a0 = pp[l - 1] + 1;
                b0 = pp[l];
                for (int r = a0; r <= b0; r++) {
                    cdf(k + 1, r) = mm[l];
                }
            }
        }

        for (int l = 0; l < n_thr + 2; l++) {
            cdf_ucnf(l, i) = cdf(l, pos_new_x);
        }

        pos_new_y = std::distance(y_unique.begin(), y_unique.lower_bound(y_out[i]));
        if (y_unique.find(y_out[i]) == y_unique.end()) {
            y_unique.insert(y_out[i]);
            vector<int> new_psx = {pos_new_x};
            pos_x.insert(pos_x.begin() + pos_new_y, new_psx);
            for (int r = i + 1; r < n_out; r++) {
                w_out_update = w_out[r];
                W[r].insert(W[r].begin() + pos_new_y, vector<double>{w_out_update[i]});
            }
        } else {
            pos_x[pos_new_y].push_back(pos_new_x);
            for (int r = i + 1; r < n_out; r++) {
                w_out_update = w_out[r];
                W[r][pos_new_y].push_back(w_out_update[i]);
            }
        }

        {
            py::gil_scoped_acquire acquire;
            if (PyErr_CheckSignals() != 0) {
                throw py::error_already_set();
            }
        }
    }

    return {points, cdf_oos, cdf_lcnf, cdf_ucnf};
}

StaticResult cidr_static(
    const vector<double>& x_r,
    const vector<double>& x_out,
    vector<double> w,
    const vector<vector<double>>& W,
    double w_out_val,
    const vector<vector<int>>& pos_x,
    const vector<double>& y_unique_r,
    const vector<double>& y_out,
    int n_thr,
    int n_x) {

    int n = x_r.size();
    int n_out = x_out.size();
    int n_y = y_unique_r.size();
    int n_prt = 3 * (pow(n_x, 2.0 / 3.0) + 1) + 1;
    int n_psx = pos_x.size();

    vector<double> x = x_r;
    ordered_set y_unique;
    for (int i = 0; i < n_y; i++) {
        y_unique.insert(y_unique_r[i]);
    }

    int j0, s0, a0, b0, c, n_px, lwr, upr;
    double w_lwr, w_upr;
    bool copy;
    vector<int> pos_new_x;
    vector<int>::iterator pos_int;
    vector<double>::iterator pos_dbl;
    vector<int> psx;
    vector<double> W_tmp;
    vector<double> z(n_x + 1, 0.0);
    vector<int> pp;
    pp.reserve(n_prt);
    vector<double> ww;
    ww.reserve(n_prt);
    vector<double> mm;
    mm.reserve(n_prt);
    vector<int> rem_pp;
    rem_pp.reserve(n_prt);
    vector<double> rem_ww;
    rem_ww.reserve(n_prt);
    vector<double> rem_mm;
    rem_mm.reserve(n_prt);

    pp.push_back(-1);
    ww.push_back(1.0);
    mm.push_back(10.0);

    Eigen::MatrixXd cdf = Eigen::MatrixXd::Zero(n_thr + 2, n_x + 1);
    Eigen::MatrixXd cdf_lwr = Eigen::MatrixXd::Zero(n_thr + 2, n_out);
    Eigen::MatrixXd cdf_upr = Eigen::MatrixXd::Zero(n_thr + 2, n_out);
    Eigen::MatrixXd cdf_oos = Eigen::MatrixXd::Zero(n_thr + 2, n_out);
    Eigen::MatrixXd cdf_lcnf = Eigen::MatrixXd::Zero(n_thr + 2, n_out);
    Eigen::MatrixXd cdf_ucnf = Eigen::MatrixXd::Zero(n_thr + 2, n_out);
    vector<double> points_vec;
    points_vec.reserve(n_y + 2);
    points_vec.push_back(-numeric_limits<double>::infinity());
    for (double y : y_unique_r) {
        points_vec.push_back(y);
    }
    points_vec.push_back(numeric_limits<double>::infinity());
    Eigen::MatrixXd points = Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 1>>(points_vec.data(), points_vec.size(), 1);

    for (int i = 0; i < n_out; i++) {
        cdf_lwr(0, i) = 0.0;
        cdf_upr(0, i) = 0.0;
        cdf_oos(0, i) = 0.0;
        for (int j = 1; j < n_thr + 2; j++) {
            cdf_lwr(j, i) = 1.0;
            cdf_upr(j, i) = 1.0;
            cdf_oos(j, i) = 1.0;
        }
    }
    for (int i = 0; i < n_x + 1; i++) {
        cdf(0, i) = 0.0;
        for (int j = 1; j < n_thr + 2; j++) {
            cdf(j, i) = 1.0;
        }
    }

    n = x.size();
    if (pp.size() > 1) {
        pp.erase(pp.begin() + 1, pp.end());
        ww.erase(ww.begin() + 1, ww.end());
        mm.erase(mm.begin() + 1, mm.end());
    }
    pp.push_back(n - 1);
    double sum_w = 0.0;
    for (double wt : w) sum_w += wt;
    ww.push_back(sum_w);
    mm.push_back(0.0);
    fill(z.begin(), z.end(), 0.0);
    n_psx = pos_x.size();

    for (int k = 0; k < n_psx; k++) {
        psx = pos_x[k];
        W_tmp = W[k];
        n_px = psx.size();
        for (int j = 0; j < n_px; j++) {
            copy = false;
            j0 = psx[j];

            z[j0] += W_tmp[j] / w[j0];
            pos_int = lower_bound(pp.begin(), pp.end(), j0);
            s0 = distance(pp.begin(), pos_int);
            a0 = pp[s0 - 1] + 1;
            b0 = pp[s0];

            rem_pp.clear();
            rem_ww.clear();
            rem_mm.clear();

            if (s0 < pp.size() - 1) {
                copy = true;
                for (int l = s0 + 1; l < pp.size(); l++) {
                    rem_pp.push_back(pp[l]);
                    rem_ww.push_back(ww[l]);
                    rem_mm.push_back(mm[l]);
                }
            }

            pp.erase(pp.begin() + s0, pp.end());
            ww.erase(ww.begin() + s0, ww.end());
            mm.erase(mm.begin() + s0, mm.end());

            double sum_range = 0.0;
            for (int idx = a0; idx <= j0; idx++) {
                sum_range += w[idx];
            }
            pp.push_back(j0);
            ww.push_back(sum_range);

            double wsum = 0.0;
            for (int idx = a0; idx <= j0; idx++) {
                wsum += w[idx] * z[idx];
            }
            mm.push_back(wsum / ww.back());

            while (mm.size() > 1 && mm[mm.size() - 1] >= mm[mm.size() - 2]) {
                pp[pp.size() - 2] = pp.back();
                mm[mm.size() - 2] = ww.back() * mm.back() + ww[ww.size() - 2] * mm[mm.size() - 2];
                ww[ww.size() - 2] = ww.back() + ww[ww.size() - 2];
                pp.pop_back();
                ww.pop_back();
                mm.pop_back();
                mm[mm.size() - 1] = mm[mm.size() - 1] / ww.back();
            }

            if (j0 < b0) {
                for (int l = j0 + 1; l <= b0; l++) {
                    pp.push_back(l);
                    ww.push_back(w[l]);
                    mm.push_back(z[l]);
                    while (mm.size() > 1 && mm[mm.size() - 1] >= mm[mm.size() - 2]) {
                        pp[pp.size() - 2] = l;
                        mm[mm.size() - 2] = ww.back() * mm.back() + ww[ww.size() - 2] * mm[mm.size() - 2];
                        ww[ww.size() - 2] = ww.back() + ww[ww.size() - 2];
                        pp.pop_back();
                        ww.pop_back();
                        mm.pop_back();
                        mm[mm.size() - 1] = mm[mm.size() - 1] / ww.back();
                    }
                }
            }

            if (copy) {
                pp.insert(pp.end(), rem_pp.begin(), rem_pp.end());
                ww.insert(ww.end(), rem_ww.begin(), rem_ww.end());
                mm.insert(mm.end(), rem_mm.begin(), rem_mm.end());
            }
            rem_pp.clear();
            rem_ww.clear();
            rem_mm.clear();
        }

        for (int l = 1; l < pp.size(); l++) {
            a0 = pp[l - 1] + 1;
            b0 = pp[l];
            for (int r = a0; r <= b0; r++) {
                cdf(k + 1, r) = mm[l];
            }
        }
    }
    vector<bool> update_pos;
    vector<bool> contained;
    update_pos.reserve(n_out);
    pos_new_x.reserve(n_out);
    contained.reserve(n_out);
    vector<double> w_tmp;
    vector<vector<int>> pos_x_tmp;

    for (int i = 0; i < n_out; i++) {
        pos_dbl = lower_bound(x.begin(), x.end(), x_out[i]);
        pos_new_x.push_back(distance(x.begin(), pos_dbl));
        if (pos_new_x.back() == x.size()) {
            w_lwr = 1.0;
            w_upr = 0.0;
            lwr = x.size() - 1;
            upr = x.size() - 1;
            contained.push_back(false);
            update_pos.push_back(false);
        } else if (*pos_dbl == x_out[i]) {
            lwr = pos_new_x.back();
            upr = pos_new_x.back();
            w_lwr = 1.0;
            w_upr = 0.0;
            contained.push_back(true);
            update_pos.push_back(false);
        } else if (pos_new_x.back() == 0) {
            upr = 0;
            lwr = 0;
            w_upr = 1.0;
            w_lwr = 0.0;
            contained.push_back(false);
            update_pos.push_back(true);
        } else {
            upr = pos_new_x.back();
            lwr = upr - 1;
            w_lwr = (x[upr] - x_out[i]) / (x[upr] - x[lwr]);
            w_upr = 1.0 - w_lwr;
            contained.push_back(false);
            update_pos.push_back(true);
        }

        for (int l = 0; l < n_thr + 2; l++) {
            cdf_lwr(l, i) = cdf(l, lwr);
            cdf_upr(l, i) = cdf(l, upr);
            cdf_oos(l, i) = w_lwr * cdf_lwr(l, i) + w_upr * cdf_upr(l, i);
        }
    }

    for (int i = 0; i < n_out; i++) {
        pos_x_tmp = pos_x;
        w_tmp = w;
        if (update_pos[i]) {
            for (int l = 0; l < pos_x_tmp.size(); l++) {
                for (int& val : pos_x_tmp[l]) {
                    if (pos_new_x[i] <= val) {
                        val++;
                    }
                }
            }
        }

        if (contained[i]) {
            w_tmp[pos_new_x[i]] += w_out_val;
        } else {
            w_tmp.insert(w_tmp.begin() + pos_new_x[i], w_out_val);
        }

        n = w_tmp.size();
        if (pp.size() > 1) {
            pp.erase(pp.begin() + 1, pp.end());
            ww.erase(ww.begin() + 1, ww.end());
            mm.erase(mm.begin() + 1, mm.end());
        }
        fill(z.begin(), z.end(), 0.0);

        z[pos_new_x[i]] = w_out_val / w_tmp[pos_new_x[i]];
        pp.push_back(pos_new_x[i]);
        double sum_range = 0.0;
        for (int idx = 0; idx <= pos_new_x[i]; idx++) {
            sum_range += w_tmp[idx];
        }
        ww.push_back(sum_range);
        mm.push_back(w_out_val / ww.back());
        for (int l = 0; l <= pos_new_x[i]; l++) {
            cdf(0, l) = mm.back();
        }
        if (pos_new_x[i] < n - 1) {
            pp.push_back(n - 1);
            sum_range = 0.0;
            for (int idx = pos_new_x[i] + 1; idx < n; idx++) {
                sum_range += w_tmp[idx];
            }
            ww.push_back(sum_range);
            mm.push_back(0.0);
        }

        for (int k = 0; k < n_psx; k++) {
            psx = pos_x_tmp[k];
            W_tmp = W[k];
            n_px = psx.size();
            for (int j = 0; j < n_px; j++) {
                copy = false;
                j0 = psx[j];

                z[j0] += W_tmp[j] / w_tmp[j0];
                pos_int = lower_bound(pp.begin(), pp.end(), j0);
                s0 = distance(pp.begin(), pos_int);
                a0 = pp[s0 - 1] + 1;
                b0 = pp[s0];

                rem_pp.clear();
                rem_ww.clear();
                rem_mm.clear();

                if (s0 < pp.size() - 1) {
                    copy = true;
                    for (int l = s0 + 1; l < pp.size(); l++) {
                        rem_pp.push_back(pp[l]);
                        rem_ww.push_back(ww[l]);
                        rem_mm.push_back(mm[l]);
                    }
                }

                pp.erase(pp.begin() + s0, pp.end());
                ww.erase(ww.begin() + s0, ww.end());
                mm.erase(mm.begin() + s0, mm.end());

                double sum_range = 0.0;
                for (int idx = a0; idx <= j0; idx++) {
                    sum_range += w_tmp[idx];
                }
                pp.push_back(j0);
                ww.push_back(sum_range);

                double wsum = 0.0;
                for (int idx = a0; idx <= j0; idx++) {
                    wsum += w_tmp[idx] * z[idx];
                }
                mm.push_back(wsum / ww.back());

                while (mm.size() > 1 && mm[mm.size() - 1] >= mm[mm.size() - 2]) {
                    pp[pp.size() - 2] = pp.back();
                    mm[mm.size() - 2] = ww.back() * mm.back() + ww[ww.size() - 2] * mm[mm.size() - 2];
                    ww[ww.size() - 2] = ww.back() + ww[ww.size() - 2];
                    pp.pop_back();
                    ww.pop_back();
                    mm.pop_back();
                    mm[mm.size() - 1] = mm[mm.size() - 1] / ww.back();
                }

                if (j0 < b0) {
                    for (int l = j0 + 1; l <= b0; l++) {
                        pp.push_back(l);
                        ww.push_back(w_tmp[l]);
                        mm.push_back(z[l]);
                        while (mm.size() > 1 && mm[mm.size() - 1] >= mm[mm.size() - 2]) {
                            pp[pp.size() - 2] = l;
                            mm[mm.size() - 2] = ww.back() * mm.back() + ww[ww.size() - 2] * mm[mm.size() - 2];
                            ww[ww.size() - 2] = ww.back() + ww[ww.size() - 2];
                            pp.pop_back();
                            ww.pop_back();
                            mm.pop_back();
                            mm[mm.size() - 1] = mm[mm.size() - 1] / ww.back();
                        }
                    }
                }

                if (copy) {
                    pp.insert(pp.end(), rem_pp.begin(), rem_pp.end());
                    ww.insert(ww.end(), rem_ww.begin(), rem_ww.end());
                    mm.insert(mm.end(), rem_mm.begin(), rem_mm.end());
                }
                rem_pp.clear();
                rem_ww.clear();
                rem_mm.clear();
            }

            for (int l = 1; l < pp.size(); l++) {
                a0 = pp[l - 1] + 1;
                b0 = pp[l];
                for (int r = a0; r <= b0; r++) {
                    cdf(k + 1, r) = mm[l];
                }
            }
        }

        for (int l = 0; l < n_thr + 2; l++) {
            cdf_lcnf(l, i) = cdf(l, pos_new_x[i]);
        }

        for (int l = 0; l <= pos_new_x[i]; l++) {
            cdf(0, l) = 0.0;
        }

        if (pp.size() > 1) {
            pp.erase(pp.begin() + 1, pp.end());
            ww.erase(ww.begin() + 1, ww.end());
            mm.erase(mm.begin() + 1, mm.end());
        }
        pp.push_back(n - 1);
        double sum_w_tmp_total = 0.0;
        for (double wt : w_tmp) sum_w_tmp_total += wt;
        ww.push_back(sum_w_tmp_total);
        mm.push_back(0.0);
        fill(z.begin(), z.end(), 0.0);

        for (int k = 0; k < n_psx; k++) {
            psx = pos_x_tmp[k];
            W_tmp = W[k];
            n_px = psx.size();
            for (int j = 0; j < n_px; j++) {
                copy = false;
                j0 = psx[j];

                z[j0] += W_tmp[j] / w_tmp[j0];
                pos_int = lower_bound(pp.begin(), pp.end(), j0);
                s0 = distance(pp.begin(), pos_int);
                a0 = pp[s0 - 1] + 1;
                b0 = pp[s0];

                rem_pp.clear();
                rem_ww.clear();
                rem_mm.clear();

                if (s0 < pp.size() - 1) {
                    copy = true;
                    for (int l = s0 + 1; l < pp.size(); l++) {
                        rem_pp.push_back(pp[l]);
                        rem_ww.push_back(ww[l]);
                        rem_mm.push_back(mm[l]);
                    }
                }

                pp.erase(pp.begin() + s0, pp.end());
                ww.erase(ww.begin() + s0, ww.end());
                mm.erase(mm.begin() + s0, mm.end());

                double sum_range = 0.0;
                for (int idx = a0; idx <= j0; idx++) {
                    sum_range += w_tmp[idx];
                }
                pp.push_back(j0);
                ww.push_back(sum_range);

                double wsum = 0.0;
                for (int idx = a0; idx <= j0; idx++) {
                    wsum += w_tmp[idx] * z[idx];
                }
                mm.push_back(wsum / ww.back());

                while (mm.size() > 1 && mm[mm.size() - 1] >= mm[mm.size() - 2]) {
                    pp[pp.size() - 2] = pp.back();
                    mm[mm.size() - 2] = ww.back() * mm.back() + ww[ww.size() - 2] * mm[mm.size() - 2];
                    ww[ww.size() - 2] = ww.back() + ww[ww.size() - 2];
                    pp.pop_back();
                    ww.pop_back();
                    mm.pop_back();
                    mm[mm.size() - 1] = mm[mm.size() - 1] / ww.back();
                }

                if (j0 < b0) {
                    for (int l = j0 + 1; l <= b0; l++) {
                        pp.push_back(l);
                        ww.push_back(w_tmp[l]);
                        mm.push_back(z[l]);
                        while (mm.size() > 1 && mm[mm.size() - 1] >= mm[mm.size() - 2]) {
                            pp[pp.size() - 2] = l;
                            mm[mm.size() - 2] = ww.back() * mm.back() + ww[ww.size() - 2] * mm[mm.size() - 2];
                            ww[ww.size() - 2] = ww.back() + ww[ww.size() - 2];
                            pp.pop_back();
                            ww.pop_back();
                            mm.pop_back();
                            mm[mm.size() - 1] = mm[mm.size() - 1] / ww.back();
                        }
                    }
                }

                if (copy) {
                    pp.insert(pp.end(), rem_pp.begin(), rem_pp.end());
                    ww.insert(ww.end(), rem_ww.begin(), rem_ww.end());
                    mm.insert(mm.end(), rem_mm.begin(), rem_mm.end());
                }
                rem_pp.clear();
                rem_ww.clear();
                rem_mm.clear();
            }

            for (int l = 1; l < pp.size(); l++) {
                a0 = pp[l - 1] + 1;
                b0 = pp[l];
                for (int r = a0; r <= b0; r++) {
                    cdf(k + 1, r) = mm[l];
                }
            }
        }

        for (int l = 0; l < n_thr + 2; l++) {
            cdf_ucnf(l, i) = cdf(l, pos_new_x[i]);
        }

        {
            py::gil_scoped_acquire acquire;
            if (PyErr_CheckSignals() != 0) {
                throw py::error_already_set();
            }
        }
    }

    return {points, cdf_oos, cdf_lcnf, cdf_ucnf};
}

PYBIND11_MODULE(cidr, m) {
    py::class_<SequentialResult>(m, "SequentialResult")
        .def_readonly("points", &SequentialResult::points)
        .def_readonly("cdf_crisp", &SequentialResult::cdf_crisp)
        .def_readonly("cdf_lower", &SequentialResult::cdf_lower)
        .def_readonly("cdf_upper", &SequentialResult::cdf_upper);

    py::class_<StaticResult>(m, "StaticResult")
        .def_readonly("points", &StaticResult::points)
        .def_readonly("cdf_crisp", &StaticResult::cdf_crisp)
        .def_readonly("cdf_lower", &StaticResult::cdf_lower)
        .def_readonly("cdf_upper", &StaticResult::cdf_upper);

    m.def("cidr_sequential", &cidr_sequential, "Conformal inference with sequential updating");
    m.def("cidr_static", &cidr_static, "Conformal inference with static training data");
}