from copy import deepcopy

import numpy as np
import pandas as pd  # type: ignore
from tqdm import tqdm  # type: ignore

from probseer.cps.ps import PredictiveSystem


class MondrianPredictiveSystem:

    def __init__(self, bins: list | np.ndarray, cps: PredictiveSystem):
        """
        Initialize the Mondrian conformal prediction system (CPS).

        Args:
            bins (list | np.ndarray): List of bins for each CPS.
            cps (PredictiveSystem): Conformal predictive system used for each bin.
        """
        if isinstance(bins, np.ndarray):
            bins = bins.reshape(-1).tolist()  # Ensure bins is a list.
        self.unique_bins = list(set(bins))
        self.cps = cps

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ):
        """
        Fit the Mondrian CPS to the data by fitting the underlying CPS to the entire dataset.

        Args:
            X (np.ndarray | pd.DataFrame): Input features for fitting.
            y (np.ndarray | pd.Series | pd.DataFrame): Target values for fitting.
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Weights for fitting.
        """
        self.cps.fit(X, y, weights)

    def calibrate(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame,
        bins: np.ndarray,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ):
        """
        Calibrate the Mondrian CPS by calibrating the underlying CPS separately for each bin.

        Args:
            X (np.ndarray | pd.DataFrame): Input features for calibration.
            y (np.ndarray | pd.Series | pd.DataFrame): Target values for calibration.
            bins (np.ndarray): Bin assignments for each sample in X.
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Weights for calibration.
        """
        self.categories_cps = {cat: deepcopy(self.cps) for cat in self.unique_bins}
        for cat, cps in self.categories_cps.items():
            if cat not in bins:
                raise ValueError(f"Category {cat} not found in bins")
            cps.calibrate(
                X[bins == cat],
                y[bins == cat],
                weights[bins == cat] if weights is not None else None,
            )
            self.interval_weights = cps.interval_weights
        self.calibrated = True

    def predict(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | pd.DataFrame | None = None,
        bins: np.ndarray | None = None,
        weights: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ):
        """
        Predict using the Mondrian CPS wrapper.

        Args:
            X (np.ndarray | pd.DataFrame): Input features for prediction.
            y (np.ndarray | pd.Series | pd.DataFrame | None): True target values (not used in this function).
            bins (np.ndarray | None): Bin assignments for each sample in X. If None, it is assumed that the bins are already assigned in the calibration step.
            weights (np.ndarray | pd.Series | pd.DataFrame | None): Weights for prediction.
        Returns:
            list | tuple[list, list]: Predicted CDF bands, one per sample.
                Each CDF band has last dimension (threshold, lower_cdf, upper_cdf).
                If interval weights are used, also returns cdf_band_hat for midpoint
                interval weights.
        """
        if not hasattr(self, "calibrated"):
            raise RuntimeError("The model must be calibrated before prediction.")

        n = len(X)

        cdf_band = [None] * n
        if self.interval_weights:
            cdf_band_hat = [None] * n

        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        if isinstance(y, pd.Series) or isinstance(y, pd.DataFrame):
            y = y.to_numpy()
        if isinstance(weights, pd.Series) or isinstance(weights, pd.DataFrame):
            weights = weights.to_numpy()

        for cat, cps in tqdm(self.categories_cps.items(), desc="Predicting with Mondrian CPS"):
            idx_cat = np.where(bins == cat)[0]
            if len(idx_cat) == 0:
                continue

            X_cat = X[idx_cat]
            results = cps.predict(  # type: ignore
                X_cat,
                y=(y[idx_cat] if y is not None else None),
                weights=(weights[idx_cat] if weights is not None else None),
            )
            if self.interval_weights:
                cdf_band_cat, cdf_band_hat_cat = results  # type: ignore
            else:
                cdf_band_cat = results  # type: ignore

            for i, idx in enumerate(idx_cat):
                cdf_band[idx] = cdf_band_cat[i]
                if self.interval_weights:
                    cdf_band_hat[idx] = cdf_band_hat_cat[i]

        if self.interval_weights:
            return cdf_band, cdf_band_hat
        return cdf_band
