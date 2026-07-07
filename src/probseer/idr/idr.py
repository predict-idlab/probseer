# Translated from R code/package: https://github.com/AlexanderHenzi/isodistrreg/
from typing import Union

import numpy as np
import osqp  # type: ignore
import pandas as pd  # type: ignore
from scipy.sparse import csc_matrix, diags  # type: ignore
from tqdm import tqdm  # type: ignore

from probseer.isocdf_sequential import isocdf_sequential  # type: ignore
from probseer.pava_correct import pava_correct  # type: ignore

from .partialorders import comp_order, neighboring_points  # type: ignore


class IsotonicDistributionalRegressor:
    """
    Isotonic distributional regressor (IDR)
    """

    def __init__(
        self,
        groups: list[list[int]] = [[0]],
        orders: list[str] = ["comp"],
        stoch="sd",
        verbose: bool = True,
        osqp_settings: dict = {
            "eps_abs": 1e-5,
            "eps_rel": 1e-5,
            "max_iter": 10000,
            # "check_termination": 25,
            # "adaptive_rho_interval": 0,
            # "adaptive_rho_fraction": 0.4,
        },
    ):
        """
        Initialize the IDR model.

        Args:
            groups (list[list[int]]): list of lists of group indices, e.g., [[0, 1], [2, 3]] denoting two groups
            orders (list[str]):  list of types of order for each group, e.g., ["comp", "comp"] for two groups with component-wise order.
                Possible values are "comp" (componentwise), "sd" (stochastic dominance), "icx" (increasing convex order).
            stoch (str): stochastic order constraint used for estimation. Default is "sd" for first order stochastic dominance.
                Use "hazard" for hazard rate order (experimental).
            verbose (bool, optional):. Defaults to True.
            osqp_settings (dict, optional): settings for osqp solver. Defaults to {"eps_abs": 1e-5, "eps_rel": 1e-5, "max_iter":1000}.
        """
        self.groups = groups
        self.orders = orders
        # check if all values in orders are valid
        for order in orders:
            if order not in ["comp", "sd", "icx"]:
                raise ValueError(
                    f"Invalid order '{order}'. Possible values are 'comp', 'sd', or 'icx'."
                )
        self.stoch = stoch
        assert self.stoch in ["sd", "hazard"], "stoch must be 'sd' or 'hazard'"
        self.verbose = verbose
        self.osqp_settings = osqp_settings  # settings for osqp solver

    def fit(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None):
        """
        Fit the IDR model to the data.

        Args:
            X: Input data (n_samples, n_features)
            y: Target values (n_samples,)
            weights: Weights for each sample (n_samples,). If None, equal weights are used.
        """
        self._check_input(X, y, weights)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.input_dim = X.shape[1]
        if weights is None:
            weights = np.ones(y.shape[0])
        else:
            weights = np.array(weights)
        df = self.prepare_data(X)
        self.thresholds = np.sort(np.unique(y))  # sort increasing order of unique y values

        # Aggregate equivalent input data
        y_w = pd.DataFrame({"y": y, "index": np.arange(len(y)), "weight": weights})
        df[["y", "index", "weight"]] = y_w[["y", "index", "weight"]]
        grouped = df.groupby(list(df.columns[:-3]), as_index=False).agg(
            list
        )  # Sort (increasing) also the the varibales based on X
        self.X_grouped = grouped.iloc[:, :-3].values
        self.y_grouped = grouped["y"].tolist()
        self.indices = grouped["index"].tolist()
        self.weights_grouped = grouped["weight"].apply(lambda ww: np.sum(ww)).values
        self.y_sorted_idx = np.argsort(y)
        self.y_sorted = y[self.y_sorted_idx]

        if self.input_dim == 1:
            if self.stoch == "sd":
                y_grouped_flat = [y for sublist in self.y_grouped for y in sublist]
                order = sorted(range(len(y_grouped_flat)), key=lambda k: y_grouped_flat[k])
                y_pos = np.repeat(
                    np.arange(len(self.indices)), [len(sublist) for sublist in self.indices]
                )[order]
                self.cdf, _, _ = isocdf_sequential(
                    weights_grouped=self.weights_grouped,
                    weights=weights[self.y_sorted_idx],  # type: ignore
                    y=self.y_sorted,
                    y_pos=y_pos,
                    thresholds=self.thresholds,
                )
            elif self.stoch == "hazard":
                raise NotImplementedError("Hazard rate order is not implemented yet.")
            else:
                raise ValueError("stoch must be 'sd' or 'hazard'")

        else:
            if self.stoch == "sd":
                self.cdf = np.zeros((self.X_grouped.shape[0], len(self.thresholds)))
                self.cdf[:, -1] = 1  # last column is 1
                self.X_paths, self.X_col_order, self.X_tr_paths = comp_order(self.X_grouped)  # type: ignore
                A_edges = self.X_tr_paths
                n_constraints = len(A_edges)
                if n_constraints == 0:
                    A = csc_matrix(
                        (0, self.X_grouped.shape[0])
                    )  # linear constraint matrix (no constraints)
                else:
                    rows_csc = np.repeat(np.arange(n_constraints), 2)
                    cols_csc = A_edges.flatten()
                    data_csc = np.tile([1, -1], n_constraints)
                    A = csc_matrix(
                        (data_csc, (rows_csc, cols_csc)),
                        shape=(n_constraints, self.X_grouped.shape[0]),
                    )  # linear constraint matrix
                P = diags(self.weights_grouped, format="csc")  # diagonal matrix of weights
                lower = np.zeros(len(A_edges))  # lower bound for the linear constraints
                upper = np.full(len(A_edges), 1)  # upper bound for the linear constraints
                conv = np.ones(len(self.thresholds) - 1, dtype=bool)

                # OSQP setup
                m = osqp.OSQP()
                m.setup(P=P, q=None, A=A, l=lower, u=upper, verbose=False, **self.osqp_settings)
                for i in tqdm(range(len(self.thresholds) - 1), disable=not self.verbose):
                    q = -self.weights_grouped * np.array(  # type: ignore
                        [np.mean(self.thresholds[i] >= np.array(yy)) for yy in self.y_grouped]
                    )
                    m.update(q=q)
                    solution = m.solve()
                    if solution.info.status_val == osqp.constant("OSQP_MAX_ITER_REACHED"):
                        conv[i] = False
                    self.cdf[:, i] = np.clip(solution.x, 0, 1)
                    # if i < len(self.thresholds) - 2:
                    #     m.warm_start(x=self.cdf[:, i])
                self.convergence = np.mean(conv)
            elif self.stoch == "hazard":
                raise NotImplementedError("Hazard rate order is not implemented yet.")
            # Apply pava to estimated CDF to ensure monotonicity
            self.cdf = pava_correct(self.cdf)
        return self

    def _check_input(self, X, y, weights):
        if not isinstance(X, np.ndarray):
            raise ValueError("X must be a numpy array.")
        if not isinstance(y, np.ndarray):
            raise ValueError("y must be a numpy array.")
        if weights is not None and not isinstance(weights, np.ndarray):
            raise ValueError("weights must be a numpy array.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples.")
        if weights is not None and X.shape[0] != weights.shape[0]:
            raise ValueError("X and weights must have the same number of samples.")

    def predict(self, X=None, linear_ip=False):
        """
        Predict the CDF values for the input data.

        Args:
            X: Input data (n_samples, n_features) or None to use the training data.
            linear_ip: If True, use linear interpolation for CDF values. Defaults to False. Only used for 1D input data.

        Return:
            CDF values (n_samples, n_thresholds, 2) where the last dimension contains the thresholds and the corresponding CDF values.
        """
        if not hasattr(self, "cdf"):
            raise ValueError("Model is not fitted yet. Call fit() before predict().")
        if X is None:
            return self._in_sample_predict()
        return self._out_of_sample_predict(X, linear_ip)

    def _in_sample_predict(self):
        """
        Predict the CDF values for the training data.
        :return: CDF values (n_samples, n_thresholds)
        """
        pred_cdf = np.zeros((self.y_sorted.shape[0], len(self.thresholds), 2))
        pred_cdf[:, :, 0] = self.thresholds
        for i, idxs in enumerate(self.indices):
            for j in idxs:
                pred_cdf[j, :, 1] = self.cdf[i, :]
        pred_cdf[:, :, 1] = np.clip(pred_cdf[:, :, 1], 0, 1)
        return pred_cdf

    def _out_of_sample_predict(self, X, linear_ip=False):
        """
        Predict the CDF values for out-of-sample data.
        :param X: Input data (n_samples, n_features)
        :param linear_ip: If True, use linear interpolation for CDF values. Defaults to False.
        :return: CDF values (n_samples, n_thresholds)
        """
        if X.shape[1] != self.input_dim:
            raise ValueError(
                f"Input data must have {self.input_dim} features, but got {X.shape[1]}."
            )
        X = self.prepare_data(X)
        if self.input_dim == 1:
            return self._univariate_predict(X, linear_ip)
        return self._multivariate_predict(X)

    def _univariate_predict(self, X, linear_ip):
        pred_cdf = np.zeros((X.shape[0], len(self.thresholds), 2))
        pred_cdf[:, :, 0] = self.thresholds
        upper_cdf = np.zeros((X.shape[0], len(self.thresholds), 2))
        upper_cdf[:, :, 0] = self.thresholds
        lower_cdf = np.zeros((X.shape[0], len(self.thresholds), 2))
        lower_cdf[:, :, 0] = self.thresholds
        X_sorted = self.X_grouped.reshape(-1)
        idxs = np.searchsorted(X_sorted, X.values.reshape(-1), side="right")
        smaller = np.maximum(idxs - 1, 0)
        greater = np.minimum(idxs, len(X_sorted) - 1)
        cdf_l = self.cdf[smaller]
        cdf_u = self.cdf[greater]
        lower_cdf[:, :, 1] = cdf_l
        upper_cdf[:, :, 1] = cdf_u
        if linear_ip:
            w = (X[:, 0] - X_sorted[smaller]) / (X_sorted[greater] - X_sorted[smaller])
            pred_cdf[:, :, 1] = cdf_l + w * (cdf_u - cdf_l)
        else:
            cdf_mid = (cdf_l + cdf_u) / 2
            pred_cdf[:, :, 1] = cdf_mid
        return pred_cdf, lower_cdf, upper_cdf

    def _multivariate_predict(self, X):
        pred_cdf = np.zeros((X.shape[0], len(self.thresholds), 2))
        pred_cdf[:, :, 0] = self.thresholds
        upper_cdf = np.zeros((X.shape[0], len(self.thresholds), 2))
        upper_cdf[:, :, 0] = self.thresholds
        lower_cdf = np.zeros((X.shape[0], len(self.thresholds), 2))
        lower_cdf[:, :, 0] = self.thresholds
        # For multi-dimensional input
        predecessors, successors = neighboring_points(
            x=X, X=self.X_grouped, X_paths=self.X_paths, X_col_order=self.X_col_order
        )
        self.predecessors = predecessors
        self.successors = successors
        # Check for incomparables
        incomparables = np.array([len(p) == 0 for p in predecessors]) & np.array(
            [len(s) == 0 for s in successors]
        )
        if any(incomparables):
            counts = np.array([np.sum(self.y_sorted == t) for t in self.thresholds])
            ecdf = np.cumsum(counts) / np.sum(counts)
        for i in range(len(X)):
            if incomparables[i]:
                pred_cdf[i, :, 1] = ecdf
                lower_cdf[i, :, 1] = ecdf
                upper_cdf[i, :, 1] = ecdf
            elif predecessors[i] and not successors[i]:
                upper_cdf[i, :, 1] = np.min(self.cdf[predecessors[i], :], axis=0)
                pred_cdf[i, :, 1] = upper_cdf[i, :, 1]
                lower_cdf[i, :, 1] = np.zeros(len(self.thresholds))
            elif successors[i] and not predecessors[i]:
                lower_cdf[i, :, 1] = np.max(self.cdf[successors[i], :], axis=0)
                upper_cdf[i, :, 1] = np.ones(len(self.thresholds))
                pred_cdf[i, :, 1] = lower_cdf[i, :, 1]
            else:
                lower_cdf[i, :, 1] = np.max(self.cdf[successors[i], :], axis=0)
                upper_cdf[i, :, 1] = np.min(self.cdf[predecessors[i], :], axis=0)
                pred_cdf[i, :, 1] = (upper_cdf[i, :, 1] + lower_cdf[i, :, 1]) / 2
        return pred_cdf, lower_cdf, upper_cdf

    def prepare_data(self, X: Union[np.ndarray, pd.DataFrame]) -> pd.DataFrame:
        result = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        for group_cols, order in zip(self.groups, self.orders):
            if len(group_cols) <= 1 or order == "comp":
                continue

            df_group = result.iloc[:, group_cols]

            # Numeric check (sd and icx only works for numeric data)
            for col in df_group.columns:
                if not np.issubdtype(df_group[col].dtype, np.number):  # type: ignore
                    raise ValueError(f"Column {col} must be numeric for order '{order}'")

            # Sort each row descending
            sorted_group = np.sort(df_group.values, axis=1)[:, ::-1]

            if order == "sd":
                # just the sorted values
                result.iloc[:, group_cols] = sorted_group
            elif order == "icx":
                # Cumulative sum of the sorted values
                result.iloc[:, group_cols] = np.cumsum(sorted_group, axis=1)
        return result
