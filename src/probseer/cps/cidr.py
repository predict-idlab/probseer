from typing import Any

import numpy as np
import pandas as pd  # type: ignore
import scipy  # type: ignore
from joblib import Parallel, delayed  # type: ignore
from tqdm import tqdm  # type: ignore

from probseer.cps.ps import PredictiveSystem
from probseer.cps.weighting import WeightFunction
from probseer.idr.idr import IsotonicDistributionalRegressor
from probseer.utils.utils import tqdm_joblib


class ConformalIDR(PredictiveSystem):
    """
    Conformal isotonic distributional regregression (CIDR) model.

    References:
        [1] S. Allen, G. Gavrilopoulos, A. Henzi, G.-R. Kleger, and J. Ziegel, “In-sample calibration yields conformal calibration guarantees,” Mar. 05, 2025, arXiv: arXiv:2503.03841. doi: 10.48550/arXiv.2503.03841.
        [2] A. Henzi, J. F. Ziegel, and T. Gneiting, “Isotonic Distributional Regression,” Journal of the Royal Statistical Society Series B: Statistical Methodology, vol. 83, no. 5, pp. 963-993, Nov. 2021, doi: 10.1111/rssb.12450.
        [3] A. Henzi, Kleger ,Gian-Reto, and J. F. and Ziegel, “Distributional (Single) Index Models,” Journal of the American Statistical Association, vol. 118, no. 541, pp. 489-503, Jan. 2023, doi: 10.1080/01621459.2021.1938582.
        [4] Jonkers, J., Ziegel, J. Generalized Conformal Predictive Systems Under Distributional Shifts (2026).
    """

    def __init__(
        self,
        model: Any | None = None,
        y_min: float | None = None,
        y_max: float | None = None,
        C: float = 0.0,
        verbose: bool = True,
        n_jobs: int = 1,
        accelerated: bool = False,
        weight_func: WeightFunction | None = None,
    ):
        """
        Initialize the conformal IDR model optionally with a base model.

        If a model is provided, it will be used as a base model to compute an "index" for the isotonic regression (see Henzi et al. (2023)). If no model is provided, the isotonic regression will be performed directly on the input features.

        Args:
            model (Any | None): A fitted model that supports the `fit` and `predict` methods. Defaults to None.
            y_min (float | None): The minimum value for the target variable. Defaults to None.
            y_max (float | None): The maximum value for the target variable. Defaults to None.
            C (float): A constant for adjusting the calibration bounds. Defaults to 0.0. See Allen et al. (2025) for details.
            verbose (bool): Whether to print verbose output. Defaults to True.
            n_jobs (int): The number of parallel jobs to run. Defaults to 1.
            accelerated (bool): Whether to use the accelerated version of the Pool-Adjacent-Violators algorithm for isotonic regression (see Henzi et al., 2022). Defaults to False. Not available when using interval weights (see Jonkers et al., 2026).
            weight_func (WeightFunction | None): A function to compute weights for each sample (optional).
        """
        self.model = model
        self.y_min = y_min
        self.y_max = y_max
        self.C = C
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.accelerated = accelerated
        self.weight_func = weight_func

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ):
        """
        Fit the model to the data.

        Args:
            X (np.ndarray | pd.DataFrame): Input features (n_samples, n_features).
            y (np.ndarray | pd.Series | pd.DataFrame): Target values (n_samples,).
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Sample weights (n_samples,). Defaults to None.
        """
        assert len(X) == len(y), "X and y must have the same number of samples"
        assert self.model is not None, "Model must be provided"
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series) or isinstance(y, pd.DataFrame):
            y = y.to_numpy()
        if isinstance(weights, pd.Series) or isinstance(weights, pd.DataFrame):
            weights = weights.to_numpy()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if weights is not None:
            self.model.fit(X, y, sample_weight=weights)
        else:
            self.model.fit(X, y)

    def calibrate(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ):
        """
        Calibrate the model using the provided data.

        If no model was provided during initialization, the isotonic regression will be performed directly on the input features. Otherwise, the model will be used to compute an "index" for the isotonic regression (see Henzi et al. (2023)).

        Args:
            X (np.ndarray | pd.DataFrame): Input features (n_samples, n_features).
            y (np.ndarray | pd.Series | pd.DataFrame): Target values (n_samples,).
            weights (np.ndarray | pd.Series | pd.DataFrame | None, optional): Sample weights (n_samples,). Optionally, the weighs can be 2D array of shape (n_samples, 2) representing lower and upper weights for each sample, which can be used to compute lower and upper cumulative probabilities accounting for this uncertainty (see Jonkers et al., 2026).
        """
        assert len(X) == len(y), "X and y must have the same number of samples"
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series) or isinstance(y, pd.DataFrame):
            y = y.to_numpy()
        if isinstance(weights, pd.Series) or isinstance(weights, pd.DataFrame):
            weights = weights.to_numpy()
        self.y = y.reshape(-1)
        if self.model is None:
            self.X_ord = X
        else:
            self.X_ord = self.model.predict(X)
        if self.y_min is None:
            self.y_min = np.min(y) - self.C
        if self.y_max is None:
            self.y_max = np.max(y) + self.C
        if weights is not None and self.weight_func is not None:
            raise ValueError("Cannot use both weights and weight_func at the same time")
        if self.weight_func is not None:
            weights = self.weight_func(X, y)
        if weights is None:
            self.weights = np.ones(y.shape[0])
        else:
            self.weights = np.array(weights)
        # sort all according to order
        if len(self.X_ord.shape) > 1:
            self.thresholds = np.unique(
                np.concatenate(([self.y_min], np.sort(self.y), [self.y_max]))
            )
        else:
            self.sort_idx = np.argsort(self.X_ord)
            self.X_ord = self.X_ord[self.sort_idx]
            self.weights = self.weights[self.sort_idx]
            self.y = self.y[self.sort_idx]
            self.thresholds = np.unique(
                np.concatenate(([self.y_min], np.sort(self.y), [self.y_max]))
            )
        if self.weights.ndim == 1:
            self.interval_weights = False
        else:
            self.interval_weights = True

    def predict(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame | None = None,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """
        Predict CDF bands, optionally accounting for interval weights (see Jonkers et al., 2026).

        Args:
            X (np.ndarray | pd.DataFrame): Input features for prediction (should be 1D array of bin categories).
            y (np.ndarray | pd.Series | pd.DataFrame | None): Target values for prediction (optional, not used in this function).
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Weights for calibration (optional). (n_samples,). Optionally, the weighs can be 2D array of shape (n_samples, 2) representing lower and upper weights for each sample, which can be used to compute lower and upper cumulative probabilities accounting for this uncertainty (see Jonkers et al., 2026).

        Returns:
            np.ndarray | tuple[np.ndarray, np.ndarray]: Predicted CDF band(s).
                If interval weights are not used, returns cdf_band with shape
                (n_samples, n_thresholds, 3), where the last dimension is
                (threshold, lower_cdf, upper_cdf). If interval weights are used,
                returns (cdf_band, cdf_band_hat), where cdf_band_hat is computed
                using the midpoint of the lower and upper weights.
        """
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series) or isinstance(y, pd.DataFrame):
            y = y.to_numpy()
        if isinstance(weights, pd.Series) or isinstance(weights, pd.DataFrame):
            weights = weights.to_numpy()
        if weights is not None and self.weight_func is not None:
            raise ValueError("Cannot use both weights and weight_func at the same time")
        if self.weight_func is not None:
            weights = self.weight_func(X, y)
        if weights is None:
            if self.weights.ndim == 1:
                weights = np.ones(len(X))
            elif self.weights.ndim == 2:
                weights = np.ones((len(X), 2))
            else:
                raise ValueError("self.weights must be either 1D or 2D array")
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.model is None:
            X_ord = X.reshape(-1) if self.X_ord.ndim == 1 else X
        else:
            X_ord = self.model.predict(X)

        y_lower = np.concatenate((self.y, np.asarray([self.y_max])))
        y_upper = np.concatenate((self.y, np.asarray([self.y_min])))

        def process_single_sample(i):
            X_ord_extended = np.concatenate((self.X_ord, [X_ord[i]]))
            sorted_idx = np.argsort(X_ord_extended)
            new_test_idx = np.where(sorted_idx == (len(sorted_idx) - 1))[0][0]
            X_ord_extended = X_ord_extended[sorted_idx]
            weights_extended = np.concatenate((self.weights, [weights[i]]))[sorted_idx]
            y_upper_extended = y_upper[sorted_idx]
            y_lower_extended = y_lower[sorted_idx]
            cdf_upper_i = np.zeros((len(self.thresholds)))
            cdf_lower_i = np.zeros((len(self.thresholds)))
            for j, t in enumerate(self.thresholds):
                t_extended = y_upper_extended <= t
                cdf_upper_i[j] = scipy.optimize.isotonic_regression(
                    t_extended, weights=weights_extended, increasing=False
                ).x[new_test_idx]
                t_extended = y_lower_extended <= t
                cdf_lower_i[j] = scipy.optimize.isotonic_regression(
                    t_extended, weights=weights_extended, increasing=False
                ).x[new_test_idx]
            return cdf_lower_i, cdf_upper_i

        def process_single_sample_accelerated(i):
            """
            References:
                [1] S. Allen, G. Gavrilopoulos, A. Henzi, G.-R. Kleger, and J. Ziegel, “In-sample calibration yields conformal calibration guarantees,” Mar. 05, 2025, arXiv: arXiv:2503.03841. doi: 10.48550/arXiv.2503.03841.
                [2] A. Henzi, J. F. Ziegel, and T. Gneiting, “Isotonic Distributional Regression,” Journal of the Royal Statistical Society Series B: Statistical Methodology, vol. 83, no. 5, pp. 963-993, Nov. 2021, doi: 10.1111/rssb.12450.
                [3] Henzi, A., Mösching, A. & Dümbgen, L. Accelerating the Pool-Adjacent-Violators Algorithm for Isotonic Distributional Regression. Methodol Comput Appl Probab 24, 2633-2645 (2022).
            """
            X_ord_extended = np.concatenate((self.X_ord, [X_ord[i]]))
            weights_extended = np.concatenate((self.weights, [weights[i]]))
            cdf_upper_i = (
                IsotonicDistributionalRegressor(verbose=False)
                .fit(X_ord_extended.reshape(-1, 1), y_upper, weights_extended)
                .predict()[-1]
            )
            cdf_lower_i = (
                IsotonicDistributionalRegressor(verbose=False)
                .fit(X_ord_extended.reshape(-1, 1), y_lower, weights_extended)
                .predict()[-1]
            )
            return cdf_lower_i[:, :, 1], cdf_upper_i[:, :, 1]

        def process_single_sample_ci_weights(i):
            X_ord_extended = np.concatenate((self.X_ord, [X_ord[i]]))
            sorted_idx = np.argsort(X_ord_extended)
            new_test_idx = np.where(sorted_idx == (len(sorted_idx) - 1))[0][0]
            X_ord_extended = X_ord_extended[sorted_idx]
            weights_extended = np.concatenate((self.weights, [weights[i]]))[sorted_idx]
            y_upper_extended = y_upper[sorted_idx]
            y_lower_extended = y_lower[sorted_idx]
            cdf_upper_i = np.zeros((len(self.thresholds)))
            cdf_lower_i = np.zeros((len(self.thresholds)))
            for j, t in enumerate(self.thresholds):
                t_extended = y_upper_extended <= t
                t_weights = np.zeros(weights_extended.shape[0], dtype=weights_extended.dtype)
                t_weights[t_extended] = weights_extended[t_extended, 1]  # upper weight for T_i = 1
                t_weights[~t_extended] = weights_extended[
                    ~t_extended, 0
                ]  # lower weight for T_i = 0
                cdf_upper_i[j] = scipy.optimize.isotonic_regression(
                    t_extended, weights=t_weights, increasing=False
                ).x[new_test_idx]

                t_extended = y_lower_extended <= t
                t_weights = np.zeros(weights_extended.shape[0], dtype=weights_extended.dtype)
                t_weights[t_extended] = weights_extended[t_extended, 0]  # lower weight for T_i = 1
                t_weights[~t_extended] = weights_extended[
                    ~t_extended, 1
                ]  # upper weight for T_i = 0
                cdf_lower_i[j] = scipy.optimize.isotonic_regression(
                    t_extended, weights=t_weights, increasing=False
                ).x[new_test_idx]
            return cdf_lower_i, cdf_upper_i

        def process_single_sample_hat_weights(i):
            X_ord_extended = np.concatenate((self.X_ord, [X_ord[i]]))
            sorted_idx = np.argsort(X_ord_extended)
            new_test_idx = np.where(sorted_idx == (len(sorted_idx) - 1))[0][0]
            X_ord_extended = X_ord_extended[sorted_idx]
            weights_extended = np.concatenate((self.weights, [weights[i]]))[sorted_idx]
            y_upper_extended = y_upper[sorted_idx]
            y_lower_extended = y_lower[sorted_idx]
            cdf_upper_i = np.zeros((len(self.thresholds)))
            cdf_lower_i = np.zeros((len(self.thresholds)))
            for j, t in enumerate(self.thresholds):
                t_extended = y_upper_extended <= t
                cdf_upper_i[j] = scipy.optimize.isotonic_regression(
                    t_extended, weights=weights_extended.mean(axis=-1), increasing=False
                ).x[new_test_idx]
                t_extended = y_lower_extended <= t
                cdf_lower_i[j] = scipy.optimize.isotonic_regression(
                    t_extended, weights=weights_extended.mean(axis=-1), increasing=False
                ).x[new_test_idx]
            return cdf_lower_i, cdf_upper_i

        def process_single_sample_multivariate(i):
            X_ord_extended = np.concatenate((self.X_ord, [X_ord[i]]))
            weights_extended = np.concatenate((self.weights, [weights[i]]))
            cdf_upper_i = (
                IsotonicDistributionalRegressor(verbose=False)
                .fit(X_ord_extended, y_upper, weights_extended)
                .predict()[-1]
            )
            cdf_lower_i = (
                IsotonicDistributionalRegressor(verbose=False)
                .fit(X_ord_extended, y_lower, weights_extended)
                .predict()[-1]
            )
            return cdf_lower_i[:, :, 1], cdf_upper_i[:, :, 1]

        def process_single_sample_hat_weights_accelerated(i):
            X_ord_extended = np.concatenate((self.X_ord, [X_ord[i]]))
            weights_extended = np.concatenate((self.weights, [weights[i]]))
            cdf_upper_i = (
                IsotonicDistributionalRegressor(verbose=False)
                .fit(X_ord_extended.reshape(-1, 1), y_upper, weights_extended.mean(axis=-1))
                .predict()[-1]
            )
            cdf_lower_i = (
                IsotonicDistributionalRegressor(verbose=False)
                .fit(X_ord_extended.reshape(-1, 1), y_lower, weights_extended.mean(axis=-1))
                .predict()[-1]
            )
            return cdf_lower_i[:, :, 1], cdf_upper_i[:, :, 1]

        if self.n_jobs == 1:
            if self.weights.ndim == 1:
                if self.X_ord.ndim > 1:
                    results = [
                        process_single_sample_multivariate(i)
                        for i in tqdm(range(len(X)), disable=not self.verbose)
                    ]
                else:
                    if self.accelerated:
                        results = [
                            process_single_sample_accelerated(i)
                            for i in tqdm(range(len(X)), disable=not self.verbose)
                        ]
                    else:
                        results = [
                            process_single_sample(i)
                            for i in tqdm(range(len(X)), disable=not self.verbose)
                        ]
            else:
                results = [
                    process_single_sample_ci_weights(i)
                    for i in tqdm(range(len(X)), disable=not self.verbose)
                ]
                if self.accelerated:
                    results_hat = [
                        process_single_sample_hat_weights_accelerated(i)
                        for i in tqdm(range(len(X)), disable=not self.verbose)
                    ]
                else:
                    results_hat = [
                        process_single_sample_hat_weights(i)
                        for i in tqdm(range(len(X)), disable=not self.verbose)
                    ]
        else:
            if self.weights.ndim == 1:
                if self.X_ord.ndim > 1:
                    results = [
                        process_single_sample_multivariate(i)
                        for i in tqdm(range(len(X)), disable=not self.verbose)
                    ]
                else:
                    if self.accelerated:
                        with tqdm_joblib(
                            tqdm(desc="Constructing CDFs", total=len(X), disable=not self.verbose)
                        ):
                            results = Parallel(n_jobs=self.n_jobs)(
                                delayed(process_single_sample_accelerated)(i) for i in range(len(X))
                            )
                    else:
                        with tqdm_joblib(
                            tqdm(desc="Constructing CDFs", total=len(X), disable=not self.verbose)
                        ):
                            results = Parallel(n_jobs=self.n_jobs)(
                                delayed(process_single_sample)(i) for i in range(len(X))
                            )
            else:
                with tqdm_joblib(
                    tqdm(desc="Constructing CDFs", total=len(X), disable=not self.verbose)
                ):
                    results = Parallel(n_jobs=self.n_jobs)(
                        delayed(process_single_sample_ci_weights)(i) for i in range(len(X))
                    )
                if self.accelerated:
                    with tqdm_joblib(
                        tqdm(desc="Constructing CDFs", total=len(X), disable=not self.verbose)
                    ):
                        results_hat = Parallel(n_jobs=self.n_jobs)(
                            delayed(process_single_sample_hat_weights_accelerated)(i)
                            for i in range(len(X))
                        )
                else:
                    with tqdm_joblib(
                        tqdm(desc="Constructing CDFs", total=len(X), disable=not self.verbose)
                    ):
                        results_hat = Parallel(n_jobs=self.n_jobs)(
                            delayed(process_single_sample_hat_weights)(i) for i in range(len(X))
                        )
        cdf_lower_list, cdf_upper_list = zip(*results)
        cdf_upper: np.ndarray = np.stack(cdf_upper_list, axis=0)
        cdf_lower: np.ndarray = np.stack(cdf_lower_list, axis=0)
        if self.weights.ndim == 2:
            cdf_lower_hat_list, cdf_upper_hat_list = zip(*results_hat)
            cdf_upper_hat = np.stack(cdf_upper_hat_list, axis=0)
            cdf_lower_hat = np.stack(cdf_lower_hat_list, axis=0)

        grid_points = self.thresholds

        if self.thresholds[-1] != self.y_max:
            grid_points = np.concatenate((grid_points, np.asarray([self.y_max])))
            cdf_upper = np.concatenate(
                (
                    cdf_upper,
                    np.repeat(np.asarray([[1.0]]), repeats=len(cdf_upper), axis=0),
                ),
                axis=-1,
            )
            if self.weights.ndim == 2:
                cdf_upper_hat = np.concatenate(
                    (
                        cdf_upper_hat,
                        np.repeat(np.asarray([[1.0]]), repeats=len(cdf_upper_hat), axis=0),
                    ),
                    axis=-1,
                )
        if self.thresholds[0] != self.y_min:
            grid_points = np.concatenate((np.asarray([self.y_min]), grid_points))
            cdf_lower = np.concatenate(
                (
                    np.repeat(np.array([[0.0]]), repeats=len(cdf_lower), axis=0),
                    cdf_lower,
                ),
                axis=-1,
            )
            if self.weights.ndim == 2:
                cdf_lower_hat = np.concatenate(
                    (
                        np.repeat(np.asarray([[0.0]]), repeats=len(cdf_lower_hat), axis=0),
                        cdf_lower_hat,
                    ),
                    axis=-1,
                )

        cdf_band = np.stack(
            (
                np.repeat(grid_points.reshape(1, -1), cdf_lower.shape[0], axis=0),
                cdf_lower,
                cdf_upper,
            ),
            axis=-1,
        )

        if self.weights.ndim == 2:
            cdf_band_hat = np.stack(
                (
                    np.repeat(grid_points.reshape(1, -1), cdf_lower_hat.shape[0], axis=0),
                    cdf_lower_hat,
                    cdf_upper_hat,
                ),
                axis=-1,
            )
            return cdf_band, cdf_band_hat
        return cdf_band
