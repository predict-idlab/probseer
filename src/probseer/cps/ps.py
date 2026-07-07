import numpy as np
import pandas as pd  # type: ignore

from probseer.evaluation.metrics.regression import crps_cdf
from probseer.utils.utils import get_cdf, get_crisp_cdf


class PredictiveSystem:
    """
    Base class for predictive systems. This class defines the interface for fitting, calibrating, predicting, and evaluating predictive systems.
    """

    interval_weights = False

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ):
        pass

    def calibrate(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ):
        pass

    def predict(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame | None = None,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ):
        pass

    def evaluate(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
        thresholds: np.ndarray | None = None,
        return_pit_probs: bool = False,
    ) -> dict:
        """
        Evaluate the model using the given test data.

        Args:
            X (np.ndarray | pd.DataFrame): Input features (n_samples, n_features).
            y (np.ndarray | pd.Series | pd.DataFrame): True target values (n_samples,).
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Weights (n_samples,).
            thresholds (np.ndarray | None): Thresholds for evaluating marginal calibration.
            return_pit_probs (bool): Whether to return PIT probabilities.

        Returns:
            dict: Evaluation results.
        """
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series) or isinstance(y, pd.DataFrame):
            y = y.to_numpy()
        if isinstance(weights, pd.Series) or isinstance(weights, pd.DataFrame):
            weights = weights.to_numpy()
        if not self.interval_weights:
            cdf_band = self.predict(X, weights=weights)  # type: ignore
        else:
            cdf_band, cdf_band_hat = self.predict(X, weights=weights)  # type: ignore
        cdf_crisp = get_crisp_cdf(cdf_band)  # type: ignore
        pit_values = get_cdf(cdf_crisp, y, randomize=True)
        if thresholds is None:
            thresholds = np.quantile(y, (0.1, 0.25, 0.5, 0.75, 0.9))
        thres_probs = {}
        marg_cal = np.zeros((len(thresholds), 2))
        for i, threshold in enumerate(thresholds):
            thres_probs[threshold] = get_cdf(cdf_crisp, threshold)
            marg_cal[i] = [np.mean(thres_probs[threshold]), np.mean(y <= threshold)]
        crps_results = crps_cdf(y, cdf_crisp)
        dispersion = np.var(pit_values)
        results = {
            "crps": crps_results,
            "dispersion": dispersion,
            "marginal_calibration": marg_cal,
        }
        if self.interval_weights:
            cdf_crisp_hat = get_crisp_cdf(cdf_band_hat)
            crps_hat = crps_cdf(y, cdf_crisp_hat)
            pit_values_hat = get_cdf(cdf_crisp_hat, y, randomize=True)
            dispersion_hat = np.var(pit_values_hat)
            results["crps_hat"] = crps_hat
            results["dispersion_hat"] = dispersion_hat
        if return_pit_probs:
            results["pit"] = pit_values
            results["thres_probs"] = thres_probs
        return results
