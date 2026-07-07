from typing import Any

import numpy as np
import pandas as pd  # type: ignore


class WeightFunction:
    """
    Base class for weight functions.
    """

    def __call__(
        self,
        X: np.ndarray | pd.Series | pd.DataFrame | None = None,
        y: np.ndarray | pd.Series | pd.DataFrame | None = None,
    ) -> np.ndarray:
        """
        Compute the weights for given true and predicted values.

        Args:
            X (np.ndarray | pd.Series | pd.DataFrame | None): Input features.
            y (np.ndarray | pd.Series | pd.DataFrame | None): True target values.

        Returns:
            np.ndarray: Weights.
        """
        raise NotImplementedError("Subclasses should implement this method.")


class CounterfactualWeightFunction(WeightFunction):
    """
    Counterfactual weight function based on propensity scores.
    """

    def __init__(self, propensity_model: Any, treatment: int | bool):
        """
        Initialize the propensity weight function with a propensity model.

        Args:
            propensity_model: A fitted model that predicts propensity scores, which should have a `predict_proba` method.
            treatment (int | bool): The treatment variable.
        """
        self.propensity_model = propensity_model
        self.treatment = treatment

    def __call__(self, X, y=None):
        """
        Compute the propensity weights.

        Args:
            X (np.ndarray | pd.Series | pd.DataFrame): Input features.
            y (np.ndarray | pd.Series | pd.DataFrame | None): True target values (not used in this function).

        Returns:
            np.ndarray: Propensity weights.
        """
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        propensities = self.propensity_model.predict_proba(X)[:, 1]
        if self.treatment:
            weights = 1 / propensities
        else:
            weights = 1 / (1 - propensities)
        return weights
