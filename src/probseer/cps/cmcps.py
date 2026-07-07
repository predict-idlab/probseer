from typing import Any

import numpy as np
import pandas as pd  # type: ignore

from probseer.cps.ps import PredictiveSystem
from probseer.cps.weighting import WeightFunction  # type: ignore
from probseer.utils.utils import get_cdf  # type: ignore


class ConformityScore:
    """
    Base class for conformity score functions.
    """

    inverse_defined = False

    def __call__(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Compute the conformity score for given true and predicted values.

        Args:
            X (np.ndarray): Predicted values (e.g., from a model). (n_samples, n_features) or (n_samples,).
            y (np.ndarray): True target values. (n_samples,)

        Returns:
            np.ndarray: Conformity score. (n_samples,)
        """
        raise NotImplementedError("Subclasses should implement this method.")

    def inverse(self, score: np.ndarray, X: np.ndarray) -> np.ndarray:
        """
        Compute the inverse of the conformity score

        Args:
            score (np.ndarray): Conformity score. (n_samples,)
            X (np.ndarray): Input features. (n_samples, n_features) or (n_samples,)

        Returns:
            np.ndarray: y values corresponding to the given conformity score.
        """
        raise NotImplementedError("Inverse method is not defined for this class.")


class ResidualScore(ConformityScore):
    """
    Conformity score based on residuals: score = y - X.
    """

    inverse_defined = True

    def __call__(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Compute the residual conformity score.

        Args:
            X (np.ndarray): Predicted values. (n_samples,).
            y (np.ndarray): True target values. (n_samples,)

        Returns:
            np.ndarray: Residuals as conformity score. (n_samples,)
        """
        return np.array(y - X)

    def inverse(self, score: np.ndarray, X: np.ndarray) -> np.ndarray:
        """
        Compute the inverse of the residual conformity score.

        Args:
            score (np.ndarray): Residuals. (n_scores,)
            X (np.ndarray): Predicted values. (n_samples,)

        Returns:
            np.ndarray: y values corresponding to the given residuals. (n_samples, scores)
        """
        return X.reshape(-1, 1) + score.reshape(1, -1)  # shape (n_samples, n_scores)


class ResidualNormalizedScore(ConformityScore):
    """
    Conformity score based on normalized residuals: score = (y - X) / sigma.
    """

    inverse_defined = True

    def __call__(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Compute the normalized residual conformity score.

        score = (y - mu) / sigma, where X = (mu, sigma).

        Args:
            X (np.ndarray): Predicted values (e.g., from a model). tuple of (predicted_value, scale). (n_samples, 2) or (2,)
            y (np.ndarray): True target values. (n_samples,)

        Returns:
            np.ndarray: Normalized residuals as conformity score. (n_samples,)
        """
        X = np.asarray(X)
        # X shape: (n_samples, 2) or (2,)
        if X.ndim == 2:
            mu = X[:, 0]
            sigma = X[:, 1]
        else:  # (2,)
            mu = X[0]
            sigma = X[1]
        residuals = y - mu
        return residuals / sigma

    def inverse(self, score: np.ndarray, X: np.ndarray) -> np.ndarray:
        """
        Compute the inverse of the normalized residual conformity score.

        y = mu + score * sigma, where X = (mu, sigma).

        Args:
            score (np.ndarray): Normalized residuals. (n_scores,)
            X (np.ndarray): Predicted values (e.g., from a model). tuple of (predicted_value, scale). (n_samples, 2) or (2,)

        Returns:
            np.ndarray: y values corresponding to the given normalized residuals. (n_samples, n_scores)
        """
        X = np.asarray(X)
        if X.ndim == 2:
            mu = X[:, 0]
            sigma = X[:, 1]
        elif X.ndim == 1 and X.shape[0] == 2:
            mu = X[0]
            sigma = X[1]
        else:
            raise ValueError("X must be of shape (n_samples, 2) or (2,)")
        return mu + score * sigma


class PITScore(ConformityScore):
    """
    Conformity score based on probability integral transform (PIT).
    """

    inverse_defined = False

    def __call__(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Compute the PIT conformity score.

        Args:
            X (np.ndarray): Predicted CDF estimates (e.g., from a model). (n_samples, cdf_values, 2) or (cdf_values, 2)
            y (np.ndarray): True target values. (n_samples,)
        Return:
            np.ndarray: PIT values as conformity score. (n_samples,)
        """
        return get_cdf(X, y)


class CMConformalPredictiveSystem(PredictiveSystem):
    """
    Conformity measure-based conformal predictive systems (CMCPS).

    References:
        [1] Vovk, V., Shen, J., Manokhin, V. & Xie, M.-G. Nonparametric predictive distributions based on conformal prediction. Mach. Learn. 108, 445-474 (2019).
        [2] Jonkers, J., Wallendael, G. V., Duchateau, L. & Hoecke, S. V. Conformal Predictive Systems Under Covariate Shift. in Proceedings of the Thirteenth Symposium on Conformal and Probabilistic Prediction with Applications 406-423 (PMLR, 2024).
        [3] Jonkers, J., Verhaeghe, J., Wallendael, G. V., Duchateau, L. & Hoecke, S. V. Conformal Convolution and Monte Carlo Meta-learners for Predictive Inference of Individual Treatment Effects. Preprint at https://doi.org/10.48550/arXiv.2402.04906 (2025).
        [4] S. Allen, G. Gavrilopoulos, A. Henzi, G.-R. Kleger, and J. Ziegel, “In-sample calibration yields conformal calibration guarantees,” Mar. 05, 2025, arXiv: arXiv:2503.03841. doi: 10.48550/arXiv.2503.03841.
        [5] Jonkers, J., Ziegel, J. Generalized Conformal Predictive Systems Under Distributional Shifts (2026).
    """

    def __init__(
        self,
        model: Any,
        score: ConformityScore = ResidualScore(),
        y_min: float | None = None,
        y_max: float | None = None,
        verbose: bool = True,
        nb_y_grid: int = 1000,
        auto_min_max: bool = True,
        weight_func: WeightFunction | None = None,
    ):
        """
        Initialize the CMConformalPredictiveSystem with a base model, a conformity score function and optionally a weighting function.

        Args:
            model (Any): A fitted model that supports the `fit` and `predict` methods.
            score (ConformityScore): A conformity score function, either ResidualScore, ResidualNormalizedScore, or CDFScore.
            y_min (float | None): Minimum value for target variable (optional, used for calibration).
            y_max (float | None): Maximum value for target variable (optional, used for calibration).
            verbose (bool): If True, print additional information during processing.
            nb_y_grid (int): Number of grid points for y values (used for CDF prediction, if inverse score is not defined).
            auto_min_max (bool): If True, automatically set y_min and y_max based on the target values during training and calibration.
            weight_func (WeightFunction | None): A weighting function for computing weights (optional).
        """
        self.model = model
        self.score = score
        # check if ConformityScore is a subclass of ConformityScore
        if not issubclass(type(score), ConformityScore):
            raise ValueError("score must be a subclass of ConformityScore")
        self.y_min = y_min
        self.y_max = y_max
        self.verbose = verbose
        self.nb_y_grid = nb_y_grid
        self.auto_min_max = auto_min_max
        self.calibrated = False
        self.weight_func = weight_func

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ):
        """
        Fit the base model to the data.

        Args:
            X (np.ndarray | pd.DataFrame): Input features (n_samples, n_features).
            y (np.ndarray | pd.Series | pd.DataFrame): Target values (n_samples,).
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Weights for each sample (n_samples,).
        """
        assert len(X) == len(y), "X and y must have the same number of samples"
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if isinstance(y, pd.Series) or isinstance(y, pd.DataFrame):
            y = y.to_numpy()
        if isinstance(weights, pd.Series) or isinstance(weights, pd.DataFrame):
            weights = weights.to_numpy()
        if self.auto_min_max:
            self._set_y_min_max(y)
        if weights is not None:
            self.model.fit(X, y, sample_weight=weights)
        else:
            self.model.fit(X, y)

    def _set_y_min_max(self, y: np.ndarray):
        if self.y_min is None:
            self.y_min = np.min(y)
        else:
            self.y_min = np.minimum(self.y_min, np.min(y))
        if self.y_max is None:
            self.y_max = np.max(y)
        else:
            self.y_max = np.maximum(self.y_max, np.max(y))

    def calibrate(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ):
        """
        Calibrate the model using the provided data.

        Args:
            X (np.ndarray | pd.DataFrame): Input features (n_samples, n_features).
            y (np.ndarray | pd.Series | pd.DataFrame): Target values (n_samples,).
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Weights for each sample (n_samples,). If provided, these weights will be used for calibration instead of the weights computed by the weight_func. If weight_func is also provided, a ValueError will be raised. Optionally, the weighs can be 2D array of shape (n_samples, 2) representing lower and upper weights for each sample, which can be used to compute lower and upper cumulative probabilities accounting for this uncertainty (see Jonkers et al., 2026).
        """
        assert len(X) == len(y), "X and y must have the same number of samples"
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if isinstance(y, pd.Series) or isinstance(y, pd.DataFrame):
            y = y.to_numpy()
        if isinstance(weights, pd.Series) or isinstance(weights, pd.DataFrame):
            weights = weights.to_numpy()
        self._set_y_min_max(y)
        self.y = y.reshape(-1)
        self.y_pred = self.model.predict(X)
        self.calibrated = True
        self.scores = self.score(self.y_pred, y)
        idx_sort = np.argsort(self.scores)
        self.scores = self.scores[idx_sort]
        self.y = self.y[idx_sort]
        if weights is not None:
            if self.weight_func is not None:
                raise ValueError("Cannot provide both weights and weight_func")
            self.weights = weights[idx_sort]
        elif self.weight_func:
            self.X = X[idx_sort]
            self.weights = self.weight_func(self.X, self.y)
        else:
            self.weights = np.ones(len(y))
        if self.weights.ndim == 1:
            self.interval_weights = False
        else:
            self.interval_weights = True

    def predict(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame | None = None,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ):
        """
        Predict the CDF values for the given input features.

        Args:
            X (np.ndarray | pd.DataFrame): Input features (n_samples, n_features).
            y (np.ndarray | pd.Series | pd.DataFrame | None): True target values (optional, used for calibration).
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Weights for each sample (n_samples,). If provided, these weights will be used for prediction instead of the weights computed by the weight_func. If weight_func is also provided, a ValueError will be raised. Optionally, the weighs can be 2D array of shape (n_samples, 2) representing lower and upper weights for each sample, which can be used to compute lower and upper cumulative probabilities accounting for this uncertainty (see Jonkers et al., 2026).

        Returns:
            np.ndarray | tuple[np.ndarray, np.ndarray]: Predicted CDF band(s).
                If interval weights are not used, returns cdf_band with shape
                (n_samples, n_grid_points, 3), where the last dimension is
                (threshold, lower_cdf, upper_cdf). If interval weights are used,
                returns (cdf_band, cdf_band_hat), where cdf_band_hat is computed
                using the midpoint of the lower and upper weights.
        """
        if not self.calibrated:
            raise ValueError("Model must be calibrated before prediction.")
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series) or isinstance(y, pd.DataFrame):
            y = y.to_numpy()
        if isinstance(weights, pd.Series) or isinstance(weights, pd.DataFrame):
            weights = weights.to_numpy()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        y_pred = self.model.predict(X)
        if weights is not None and self.weight_func is not None:
            raise ValueError("Cannot provide both weights and weight_func")
        if self.weight_func is not None:
            weights = self.weight_func(X, y)  # shape (n_test_samples,)
        elif weights is None:
            if self.weights.ndim == 1:
                weights = np.ones(len(X))  # shape (n_test_samples,)
            elif self.weights.ndim == 2:
                weights = np.ones((len(X), 2))  # shape (n_test_samples, 2)
            else:
                raise ValueError("self.weights must be either 1D or 2D array")
        if self.score.inverse_defined:
            if y_pred.ndim == 1:
                y_pred = y_pred[:, None]
            cdf_thresholds = np.clip(
                self.score.inverse(self.scores[None, :], y_pred), self.y_min, self.y_max
            )
            cdf_thresholds = np.concatenate(
                (
                    np.repeat(np.asarray([[self.y_min]]), len(X), axis=0),
                    cdf_thresholds,
                    np.repeat(np.asarray([[self.y_max]]), len(X), axis=0),
                ),
                axis=1,
            )  # Since upper bound is inclusive
            if weights.ndim == 1:
                cdf_prob_lower = np.cumsum(self.weights)[None, :] / (
                    np.sum(self.weights) + weights[:, None]
                )  # shape (n_test_samples, n_cal_samples)
                cdf_prob_lower = np.concatenate(
                    (
                        np.repeat([[0]], len(X), axis=0),
                        cdf_prob_lower,
                        np.repeat([[1]], len(X), axis=0),
                    ),
                    axis=1,
                )  # shape (n_test_samples, n_cal_samples + 2)
                cdf_prob_upper = (np.cumsum(self.weights)[None, :] + weights[:, None]) / (
                    np.sum(self.weights) + weights[:, None]
                )  # shape
                cdf_prob_upper = np.concatenate(
                    (
                        weights[:, None] / (np.sum(self.weights) + weights[:, None]),
                        cdf_prob_upper,
                        np.repeat([[1]], len(X), axis=0),
                    ),
                    axis=1,
                )  # shape (n_test_samples, n_cal_samples + 2)
            elif weights.ndim == 2:  # Uncertain weights
                cdf_prob_lower = np.zeros((len(X), len(self.scores) + 2))
                cdf_prob_lower[:, -1] = 1.0
                cdf_prob_upper = np.zeros((len(X), len(self.scores) + 2))
                cdf_prob_upper[:, -1] = 1.0
                cdf_prob_upper[:, 0] = weights[:, 1] / (weights[:, 1] + np.sum(self.weights[:, 0]))
                cum_sum_weights = np.cumsum(self.weights, axis=0)  # shape (n_cal_samples, 2)
                for i in range(len(self.weights)):
                    cdf_prob_upper[:, i + 1] = (weights[:, 1] + cum_sum_weights[i, 1]) / (
                        weights[:, 1] + np.sum(self.weights[i + 1 :, 0]) + cum_sum_weights[i, 1]
                    )
                    cdf_prob_lower[:, i + 1] = cum_sum_weights[i, 0] / (
                        weights[:, 1] + np.sum(self.weights[i:, 1]) + cum_sum_weights[i, 0]
                    )
                mid_weights = (self.weights[:, 0] + self.weights[:, 1]) / 2
                cdf_prob_hat_lower = np.cumsum(mid_weights)[None, :] / (
                    np.sum(mid_weights) + weights.mean(axis=1)[:, None]
                )  # shape (n_test_samples, n_cal_samples)
                cdf_prob_hat_lower = np.concatenate(
                    (
                        np.repeat([[0]], len(X), axis=0),
                        cdf_prob_hat_lower,
                        np.repeat([[1]], len(X), axis=0),
                    ),
                    axis=1,
                )  # shape (n_test_samples, n_cal_samples + 2)
                cdf_prob_hat_upper = (
                    np.cumsum(mid_weights)[None, :] + weights.mean(axis=1)[:, None]
                ) / (
                    np.sum(mid_weights) + weights.mean(axis=1)[:, None]
                )  # shape (n_test_samples, n_cal_samples)
                cdf_prob_hat_upper = np.concatenate(
                    (
                        weights.mean(axis=1)[:, None]
                        / (np.sum(mid_weights) + weights.mean(axis=1)[:, None]),
                        cdf_prob_hat_upper,
                        np.repeat([[1]], len(X), axis=0),
                    ),
                    axis=1,
                )  # shape (n_test_samples, n_cal_samples + 2)
            else:
                raise ValueError("weights must be either 1D or 2D array")
        else:
            if self.weights.ndim == 2:
                raise NotImplementedError(
                    "uncertaint weights not available for non-inversable score functions"
                )
            y_grid = np.linspace(start=self.y_min, stop=self.y_max, num=self.nb_y_grid)  # type: ignore
            cdf_thresholds = np.repeat(y_grid[None, :], len(X), axis=0)

            s_star = np.zeros((len(X), self.nb_y_grid))
            for j, yj in enumerate(y_grid):
                s_star[:, j] = self.score(y_pred, np.repeat(yj, len(X)))

            W = np.sum(self.weights)
            w_new = weights[:, None]  # (n_test,1)
            den = W + w_new

            cw = np.concatenate([[0.0], np.cumsum(self.weights)])  # (n_cal+1,)

            idx_lo = np.searchsorted(self.scores, s_star, side="left")  # counts <  (n_test,m)
            idx_hi = np.searchsorted(self.scores, s_star, side="right")  # counts <= (n_test,m)

            mass_lo = cw[idx_lo]
            mass_hi = cw[idx_hi]

            cdf_prob_lower = mass_lo / den
            cdf_prob_upper = (mass_hi + w_new) / den

            cdf_prob_lower = np.concatenate(
                (np.zeros((len(X), 1)), cdf_prob_lower, np.ones((len(X), 1))), axis=1
            )
            cdf_prob_upper = np.concatenate(
                (np.zeros((len(X), 1)), cdf_prob_upper, np.ones((len(X), 1))), axis=1
            )
            cdf_thresholds = np.concatenate(
                (
                    np.repeat(np.asarray([[self.y_min]]), len(X), axis=0),
                    cdf_thresholds,
                    np.repeat(np.asarray([[self.y_max]]), len(X), axis=0),
                ),
                axis=1,
            )

        cdf_band = np.stack((cdf_thresholds, cdf_prob_lower, cdf_prob_upper), axis=-1)
        if self.weights.ndim == 2:
            cdf_band_hat = np.stack(
                (cdf_thresholds, cdf_prob_hat_lower, cdf_prob_hat_upper), axis=-1
            )
            return cdf_band, cdf_band_hat
        return cdf_band
