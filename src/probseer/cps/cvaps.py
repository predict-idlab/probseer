from typing import Any

import numpy as np
import pandas as pd  # type: ignore
import scipy  # type: ignore
from joblib import Parallel, delayed  # type: ignore
from tqdm import tqdm  # type: ignore

from probseer.cps.ps import PredictiveSystem
from probseer.cps.weighting import WeightFunction


class ConformalVennAbersPS(PredictiveSystem):
    """
    Conformal Venn-Abers predictive system (CVAPS) that provides distributional predictions with guaranteed grid calibration.

    References:
    [1] Jonkers, J., Wallendael, G. V., Duchateau, L. & Hoecke, S. V. Calibrated Regression-as-Classification for Probabilistic Forecasting. Workshop “Towards Trustworthy Predictions: Theory and Applications of Calibration for Modern AI” at AISTATS 2026 (2026).

    """

    def __init__(
        self,
        model: Any,
        y_min: float | None = None,
        y_max: float | None = None,
        verbose: bool = True,
        thresholds: list | np.ndarray | None = None,
        n_jobs: int = 1,
        weight_func: WeightFunction | None = None,
    ):
        """
        Initialize the CVAPS model with a discrete predictive distribution model and calibration settings.

        Args:
            model (Any): A fitted model that supports the `predict` method, which should return predicted CDF values for the input features of the format (n_samples, n_thresholds, 2). Note that n_thresholds values should not be required to be the same as the number of unique values in the target variable.
            y_min (float | None): Minimum value for target variable (optional, used for calibration).
            y_max (float | None): Maximum value for target variable (optional, used for calibration).
            verbose (bool): If True, print additional information during processing.
            thresholds (list | np.ndarray | None): Discrete thresholds for the target variable (optional).
            n_jobs (int): Number of parallel jobs to use for calibration.
            weight_func (WeightFunction | None): Optional weight function to compute weights for calibration and prediction.
        """
        self.model = model
        self.y_min = y_min
        self.y_max = y_max
        self.verbose = verbose
        self._thresholds = thresholds
        self.calibrated = False
        self.n_jobs = n_jobs
        self.interval_weights = False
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
            X (np.ndarray | pd.DataFrame): Input features for fitting.
            y (np.ndarray | pd.Series | pd.DataFrame): Target values for fitting.
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Weights for fitting.
        """
        assert len(X) == len(y), "X and y must have the same number of samples"
        if isinstance(X, np.ndarray) and X.ndim == 1:
            X = X.reshape(-1, 1)
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series) or isinstance(y, pd.DataFrame):
            y = y.to_numpy()
        if isinstance(weights, pd.Series) or isinstance(weights, pd.DataFrame):
            weights = weights.to_numpy()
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

        Args:
            X (np.ndarray | pd.DataFrame): Input features (n_samples, n_features).
            y (np.ndarray | pd.Series | pd.DataFrame): Target values (n_samples,).
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Weights (n_samples,).
        """
        assert len(X) == len(y), "X and y must have the same number of samples"
        if isinstance(X, np.ndarray) and X.ndim == 1:
            X = X.reshape(-1, 1)
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series) or isinstance(y, pd.DataFrame):
            y = y.to_numpy()
        if isinstance(weights, pd.Series) or isinstance(weights, pd.DataFrame):
            weights = weights.to_numpy()
        self.y = y.reshape(-1)
        self.pred_cdf = self.model.predict_cdf(X)
        self.pred_pmf = np.concatenate(
            (self.pred_cdf[:, 0, 1].reshape((-1, 1)), np.diff(self.pred_cdf[:, :, 1], axis=-1)),
            axis=-1,
        )
        if self._thresholds is None:
            self.thresholds = self.pred_cdf[0, :, 0]
        else:
            self.thresholds = self._thresholds

        if weights is not None and self.weight_func is not None:
            raise ValueError(
                "Cannot provide both weights and a weight function. Please provide only one of them."
            )
        if self.weight_func is not None:
            weights = self.weight_func(X, y)
        if weights is None:
            weights = np.ones(len(y))
        self.weights = weights
        if self.weights.ndim == 1:
            self.interval_weights = False
        elif self.weights.ndim == 2 and self.weights.shape[1] == 2:  # type: ignore
            self.interval_weights = True
        else:
            raise ValueError("Weights must be either 1D or 2D with shape (n_samples, 2)")
        self.calibrated = True

    def predict(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame | None = None,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ) -> np.ndarray:
        """
        Predict the CDF values for the given input features.

        Args:
            X (np.ndarray | pd.DataFrame): Input features (n_samples, n_features).
            y (np.ndarray | pd.Series | pd.DataFrame | None): True target values (optional, used for calibration).
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Weights (n_samples,).

        Returns:
            np.ndarray: Predicted CDF band with shape (n_samples, n_thresholds, 3),
                where the last dimension is (threshold, lower_cdf, upper_cdf).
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
        pred_cdf = self.model.predict(X)
        if weights is not None and self.weight_func is not None:
            raise ValueError(
                "Cannot provide both weights and a weight function. Please provide only one of them."
            )
        if self.weight_func is not None:
            weights = self.weight_func(X, y)
        if weights is None:
            if not self.interval_weights:
                weights = np.ones(len(X))  # shape (n_test_samples,)
            else:
                weights = np.ones((len(X), 2))  # shape (n_test_samples, 2)
        if self.interval_weights:
            # TODO: implement interval weights for CVAPS prediction if needed, currently only 1D weights are supported.
            raise ValueError("Currently only 1D weights are supported for CVAPS prediction")

        y_lower = np.concatenate((self.y, [self.thresholds[-1]]))
        y_upper = np.concatenate((self.y, [self.thresholds[0]]))

        def process_single_sample_cdf(i):
            pred_cdf_extended = np.concatenate((self.pred_cdf, [pred_cdf[i]]))
            weights_extended = np.concatenate((self.weights, [weights[i]]))
            cdf_upper_i = np.zeros((len(self.thresholds)))
            cdf_lower_i = np.zeros((len(self.thresholds)))
            for j, t in enumerate(self.thresholds):
                t_extended = y_upper <= t
                sorted_idx = np.argsort(pred_cdf_extended[:, j, 1])
                new_test_idx = np.where(sorted_idx == len(pred_cdf_extended) - 1)[0][0]
                t_extended = t_extended[sorted_idx]
                weights_extended_sorted = weights_extended[sorted_idx]
                cdf_upper_i[j] = scipy.optimize.isotonic_regression(
                    t_extended, weights=weights_extended_sorted, increasing=True
                ).x[new_test_idx]
                t_extended = y_lower <= t
                t_extended = t_extended[sorted_idx]
                cdf_lower_i[j] = scipy.optimize.isotonic_regression(
                    t_extended, weights=weights_extended_sorted, increasing=True
                ).x[new_test_idx]
            return cdf_lower_i, cdf_upper_i

        if self.n_jobs == 1:
            results = [
                process_single_sample_cdf(i) for i in tqdm(range(len(X)), disable=not self.verbose)
            ]
        else:
            results = Parallel(n_jobs=self.n_jobs)(
                delayed(process_single_sample_cdf)(i) for i in range(len(X))
            )

        cdf_lower_list, cdf_upper_list = zip(*results)
        cdf_upper = np.stack(cdf_upper_list, axis=0)
        cdf_lower = np.stack(cdf_lower_list, axis=0)

        cdf_lower, cdf_upper = one_sided_monotone_cdf_band(
            cdf_lower, cdf_upper, force_last_one=True, clip=True
        )

        cdf_band = np.stack(
            [np.asarray(self.thresholds).reshape(1, -1), cdf_lower, cdf_upper], axis=-1
        )
        return cdf_band


def _isotonic_envelope_upper(u_bound: np.ndarray) -> np.ndarray:
    """
    Smallest nondecreasing sequence >= u_bound (isotonic majorant).
    Constructed via cumulative max.
    """
    return np.maximum.accumulate(u_bound, axis=-1)


def _isotonic_envelope_lower(l_bound: np.ndarray) -> np.ndarray:
    """
    Largest nondecreasing sequence <= l_bound (isotonic minorant).
    Constructed via reverse cumulative min.
    """
    return np.minimum.accumulate(l_bound[..., ::-1], axis=-1)[..., ::-1]


def one_sided_monotone_cdf_band(
    lower_vals: np.ndarray, upper_vals: np.ndarray, force_last_one: bool = True, clip: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """
    One-sided monotone adjustment:
      - upper moved only upward to become nondecreasing
      - lower moved only downward to become nondecreasing
      - enforce 0<=lower<=upper<=1
      - optionally force last point to 1, then re-enforce monotonicity

    Args:
        lower_vals (np.ndarray): Initial lower CDF values, shape (n_samples, n_thresholds).
        upper_vals (np.ndarray): Initial upper CDF values, shape (n_samples, n_thresholds).
        force_last_one (bool): If True, force the last point of both lower and upper to be 1.0 after monotonic adjustment.
        clip (bool): If True, clip the final lower and upper values to be within [0, 1].

    Returns:
        tuple[np.ndarray, np.ndarray]: Adjusted lower and upper CDF values, both of shape (n_samples, n_thresholds).
    """
    L = lower_vals.copy()
    U = upper_vals.copy()

    if clip:
        L = np.clip(L, 0.0, 1.0)
        U = np.clip(U, 0.0, 1.0)

    # One-sided monotonicity
    U = _isotonic_envelope_upper(U)  # only increases U where needed
    L = _isotonic_envelope_lower(L)  # only decreases L where needed

    # Ensure ordering (conservative: push L down if it crosses U)
    L = np.minimum(L, U)

    if force_last_one:
        U[:, -1] = 1.0
        L[:, -1] = 1.0
        # Re-enforce monotonicity after pinning the end
        U = _isotonic_envelope_upper(U)
        L = _isotonic_envelope_lower(L)
        L = np.minimum(L, U)

    if clip:
        L = np.clip(L, 0.0, 1.0)
        U = np.clip(U, 0.0, 1.0)

    return L, U
