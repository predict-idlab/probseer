import numpy as np

from probseer.cps.cidr import ConformalIDR
from probseer.cps.ps import PredictiveSystem


class _PositiveProbabilityAdapter:
    def __init__(self, model, pos_label):
        self.model = model
        self.pos_label = pos_label

    def fit(self, X, y, sample_weight=None):
        if sample_weight is not None:
            return self.model.fit(X, y, sample_weight=sample_weight)
        return self.model.fit(X, y)

    def predict(self, X):
        proba = self.model.predict_proba(X)
        if isinstance(self.pos_label, int):
            pos_index = self.pos_label
        else:
            raise ValueError(
                "pos_label should be an integer index of the positive class in the predict_proba output."
            )
        return proba[:, pos_index]


class VennAbersPredictiveSystem(PredictiveSystem):
    def __init__(self, model, pos_label=1, verbose=False, weight_func=None):
        self.model = model
        self.verbose = verbose
        self._cidr = ConformalIDR(
            model=_PositiveProbabilityAdapter(model, pos_label),
            y_min=0.0,
            y_max=1.0,
            C=0.0,
            verbose=verbose,
            weight_func=weight_func,
        )

    def fit(self, X, y, weights=None):
        self._cidr.fit(X, y, weights)

    def calibrate(self, X, y, weights=None):
        self._cidr.calibrate(X, y, weights)

    @staticmethod
    def _positive_probability_band(cdf_band):
        zero_idx = np.where(cdf_band[0, :, 0] == 0.0)[0]
        if len(zero_idx) != 1:
            raise ValueError("Venn-Abers CDF band must contain exactly one threshold at 0.0")
        i = zero_idx[0]
        p_lower = 1.0 - cdf_band[:, i, 2]
        p_upper = 1.0 - cdf_band[:, i, 1]
        return np.stack((p_lower, p_upper), axis=-1)

    def predict(self, X, y=None, weights=None):
        """
        Predict positive-class probability intervals.

        Returns:
            np.ndarray | tuple[np.ndarray, np.ndarray]: If interval weights are not used,
                returns proba_band with shape (n_samples, 2), where columns are
                (lower_probability, upper_probability). If interval weights are used,
                returns (proba_band, proba_band_hat), where proba_band_hat is computed
                using the midpoint of the lower and upper weights.
        """
        if self._cidr.interval_weights:
            cdf_band, cdf_band_hat = self._cidr.predict(X, y, weights)
        else:
            cdf_band = self._cidr.predict(X, y, weights)
        proba_band = self._positive_probability_band(cdf_band)
        if self._cidr.interval_weights:
            proba_band_hat = self._positive_probability_band(cdf_band_hat)
            return proba_band, proba_band_hat
        return proba_band
