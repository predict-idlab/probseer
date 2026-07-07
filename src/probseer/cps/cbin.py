from typing import Any

import numpy as np
import pandas as pd  # type: ignore

from probseer.cps.ps import PredictiveSystem  # type: ignore
from probseer.cps.weighting import WeightFunction


class ConformalBinning(PredictiveSystem):
    """
    Conformal binning approach, which stastisfies autocalibration buy constructing a (weighted) empirical distribution for each bin.

    References:
        [1] S. Allen, G. Gavrilopoulos, A. Henzi, G.-R. Kleger, and J. Ziegel, “In-sample calibration yields conformal calibration guarantees,” Mar. 05, 2025, arXiv: arXiv:2503.03841. doi: 10.48550/arXiv.2503.03841.
        [2] Jonkers, J., Ziegel, J. Generalized Conformal Predictive Systems Under Distributional Shifts (2026).
    """

    def __init__(
        self,
        nb_bins: int,
        y_min: float | None = None,
        y_max: float | None = None,
        verbose: bool = False,
        weight_func: WeightFunction | None = None,
    ):
        """
        Initialize the Conformal binning predictive system.

        Args:
            nb_bins (int): Number of bins to create.
            y_min (float | None): Minimum value for target variable (optional, used for calibration).
            y_max (float | None): Maximum value for target variable (optional, used for calibration).
            verbose (bool): If True, print progress messages.
            weight_func (WeightFunction | None): A function to compute weights for each sample (optional).
        """
        self.nb_bins = nb_bins
        self.y_min = y_min
        self.y_max = y_max
        self.verbose = verbose
        self.weight_func = weight_func
        # create dictionary to store empty lists for each bin
        self.bins: dict[int, Any] = {i: [] for i in range(nb_bins)}
        self.weights: dict[int, Any] = {i: [] for i in range(nb_bins)}
        self.interval_weights = False

    def calibrate(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ):
        """
        Calibrate to the data by defining bins and storing target values (empirical distribution) and weights for each bin.

        Args:
            X (np.ndarray | pd.DataFrame): Input features for calibration (should be 1D array of bin categories). (n_samples,).
            y (np.ndarray | pd.Series | pd.DataFrame): Target values for calibration. (n_samples,).
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Weights for calibration (optional). (n_samples,). Optionally, the weighs can be 2D array of shape (n_samples, 2) representing lower and upper weights for each sample, which can be used to compute lower and upper cumulative probabilities accounting for this uncertainty (see Jonkers et al., 2026).
        """
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series) or isinstance(y, pd.DataFrame):
            y = y.to_numpy()
        if isinstance(weights, pd.Series) or isinstance(weights, pd.DataFrame):
            weights = weights.to_numpy()

        if not isinstance(X, np.ndarray) or X.ndim != 1:
            raise ValueError("X must be a 1D numpy array")
        if not np.issubdtype(X.dtype, np.integer):
            raise ValueError("X must be an array of integers")
        if np.any(X < 0) or np.any(X >= self.nb_bins):
            raise ValueError(f"X must be in the range [0, {self.nb_bins - 1}]")

        if not isinstance(y, np.ndarray) or y.ndim != 1:
            raise ValueError("y must be a 1D numpy array")
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")

        if self.y_min is None:
            self.y_min = np.min(y)
        if self.y_max is None:
            self.y_max = np.max(y)

        self.thresholds = np.sort(
            np.unique(np.concatenate([[self.y_min], [self.y_max], np.unique(y)]))
        )
        if weights is not None and self.weight_func is not None:
            raise ValueError("Cannot provide both weights and weight_func")
        if self.weight_func is not None:
            weights = self.weight_func(X, y)
        if weights is None:
            weights = np.ones(len(y))

        for i in range(self.nb_bins):
            self.bins[i] = y[X == i]
            if len(self.bins[i]) == 0:
                continue

            idx_sort = np.argsort(self.bins[i])
            self.bins[i] = self.bins[i][idx_sort]

            if weights.ndim == 1:
                self.weights[i] = np.zeros(len(self.thresholds))
            elif weights.ndim == 2:
                self.interval_weights = True
                self.weights[i] = np.zeros((len(self.thresholds), 2))
            else:
                raise ValueError("self.weights must be either 1D or 2D array")
            # weight zero if sample not in bin and sum weight if y is equal to threshold
            for j, threshold in enumerate(self.thresholds):
                self.weights[i][j] = np.sum(weights[(X == i) & (y == threshold)], axis=0)

    def predict(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame | None = None,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """
        Predict the CDF values for given bins and target values.

        Args:
            X (np.ndarray | pd.DataFrame): Input features for prediction (should be 1D array of bin categories).
            y (np.ndarray | pd.Series | pd.DataFrame | None): Target values for prediction (optional, not used in this function).
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Weights for calibration (optional). (n_samples,). Optionally, the weighs can be 2D array of shape (n_samples, 2) representing lower and upper weights for each sample, which can be used to compute lower and upper cumulative probabilities accounting for this uncertainty (see Jonkers et al., 2026)..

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

        if not isinstance(X, np.ndarray) or X.ndim != 1:
            raise ValueError("X must be a 1D numpy array")
        if not np.issubdtype(X.dtype, np.integer):
            raise ValueError("X must be an array of integers")
        if np.any(X < 0) or np.any(X >= self.nb_bins):
            raise ValueError(f"X must be in the range [0, {self.nb_bins - 1}]")

        if weights is not None and self.weight_func is not None:
            raise ValueError("Cannot provide both weights and weight_func")
        if self.weight_func is not None:
            weights = self.weight_func(X, y)
        if weights is None:
            if self.interval_weights:
                weights = np.ones((len(X), 2))
            else:
                weights = np.ones(len(X))

        weights_map = {i: weights[X == i] for i in range(self.nb_bins)}

        cdf_lower = np.zeros((len(X), len(self.thresholds)))
        cdf_upper = np.zeros((len(X), len(self.thresholds)))
        if self.interval_weights:
            cdf_hat_lower = np.zeros_like(cdf_lower)
            cdf_hat_upper = np.zeros_like(cdf_upper)
        for bin_idx in range(self.nb_bins):
            mask = X == bin_idx
            if not np.any(mask):
                continue

            if len(self.bins[bin_idx]) == 0:
                cdf_lower[mask, :] = 0
                cdf_upper[mask, :] = 1
                if self.interval_weights:
                    cdf_hat_lower[mask, :] = 0
                    cdf_hat_upper[mask, :] = 1
                continue
            if not self.interval_weights:
                cum_sum = np.cumsum(self.weights[bin_idx])[None, :]
                cum_prob_lower_bin = cum_sum / (
                    np.sum(self.weights[bin_idx]) + weights_map[bin_idx][:, None]
                )
                cum_prob_lower_bin[:, -1] = 1.0  # Ensure last value is exactly 1
                cum_prob_upper_bin = (cum_sum + weights_map[bin_idx][:, None]) / (
                    np.sum(self.weights[bin_idx]) + weights_map[bin_idx][:, None]
                )
                cdf_lower[X == bin_idx, :] = cum_prob_lower_bin
                cdf_upper[X == bin_idx, :] = cum_prob_upper_bin
            else:
                cum_sum_weights = np.cumsum(self.weights[bin_idx], axis=0)  # (n_thr, 2)
                cum_prob_lower_bin = np.zeros((len(X[X == bin_idx]), len(self.thresholds)))
                cum_prob_upper_bin = np.zeros((len(X[X == bin_idx]), len(self.thresholds)))
                for i in range(len(self.weights[bin_idx])):
                    cum_prob_upper_bin[:, i] = (
                        weights_map[bin_idx][:, 1] + cum_sum_weights[i, 1]
                    ) / (
                        weights_map[bin_idx][:, 1]
                        + cum_sum_weights[i, 1]
                        + np.sum(self.weights[bin_idx][i + 1 :, 0])
                    )
                    cum_prob_lower_bin[:, i] = cum_sum_weights[i, 0] / (
                        weights_map[bin_idx][:, 1]
                        + cum_sum_weights[i, 0]
                        + np.sum(self.weights[bin_idx][i + 1 :, 1])
                    )
                cum_prob_lower_bin[:, -1] = 1.0
                cdf_lower[X == bin_idx, :] = cum_prob_lower_bin
                cdf_upper[X == bin_idx, :] = cum_prob_upper_bin
                mid_weights = (self.weights[bin_idx][:, 0] + self.weights[bin_idx][:, 1]) / 2
                cum_prob_hat_lower_bin = np.cumsum(mid_weights)[None, :] / (
                    np.sum(mid_weights) + weights_map[bin_idx].mean(axis=1)[:, None]
                )
                cum_prob_hat_lower_bin[:, -1] = 1.0
                cum_prob_hat_upper_bin = (
                    np.cumsum(mid_weights)[None, :] + weights_map[bin_idx].mean(axis=1)[:, None]
                ) / (np.sum(mid_weights) + weights_map[bin_idx].mean(axis=1)[:, None])
                cdf_hat_lower[X == bin_idx, :] = cum_prob_hat_lower_bin
                cdf_hat_upper[X == bin_idx, :] = cum_prob_hat_upper_bin

        cdf_band = np.stack(
            [
                np.repeat(self.thresholds.reshape(1, -1), cdf_lower.shape[0], axis=0),
                cdf_lower,
                cdf_upper,
            ],
            axis=-1,
        )
        if self.interval_weights:
            cdf_band_hat = np.stack(
                [
                    np.repeat(self.thresholds.reshape(1, -1), cdf_hat_lower.shape[0], axis=0),
                    cdf_hat_lower,
                    cdf_hat_upper,
                ],
                axis=-1,
            )
            return cdf_band, cdf_band_hat
        return cdf_band
