import numpy as np
from numpy.typing import ArrayLike  # type: ignore
from scipy.stats import norm  # type: ignore
from sklearn.isotonic import IsotonicRegression  # type: ignore

from probseer.evaluation._quantile import (
    _alpha_array,
    _isotonic_quantile_pava_1d,
    _weighted_quantile_left,
)
from probseer.evaluation.metrics._utils import reduce_samplewise, validate_sample_weight
from probseer.evaluation.metrics.classification import (  # type: ignore
    binary_misclassification_loss,
    binary_neg_log_likelihood,
    brier_score_loss,
)
from probseer.evaluation.metrics.regression import pinball_loss
from probseer.utils.utils import get_cdf  # type: ignore


def pit_dispersion_samples(
    y_true: ArrayLike,
    y_pred_samples: ArrayLike,
    weights: ArrayLike | None = None,
    return_pit: bool = False,
) -> float | tuple[float, np.ndarray]:
    """
    Calculate the dispersion metric for a distribution.

    Args:
        y_true (ArrayLike): Observed values, shape (n_samples,)
        y_pred_samples (ArrayLike): Forecasted sampled distribution, shape (n_samples, n_forecast)
        weights (ArrayLike | None, optional): Weights for each sample, shape (n_samples, n_forecast). If None, all samples are equally weighted.
        return_pit (bool, optional): If True, also return the PIT values.

    Returns:
        float or tuple: Dispersion metric, optionally with PIT values.
    """
    y_true = np.asarray(y_true)
    y_pred_samples = np.asarray(y_pred_samples)
    weights = np.asarray(weights) if weights is not None else None
    if y_true.ndim != 1:
        raise ValueError("y_true must be a 1D array")
    if y_pred_samples.ndim != 2:
        raise ValueError("y_pred_samples must be a 2D array of shape (n_samples, n_forecast)")
    if y_true.shape[0] != y_pred_samples.shape[0]:
        raise ValueError("y_true and y_pred_samples must have the same number of samples")
    if weights is not None:
        if weights.ndim != 2:
            raise ValueError("weights must be a 2D array of shape (n_samples, n_forecast)")
        if weights.shape != y_pred_samples.shape:
            raise ValueError("weights must have the same shape as y_pred_samples")
        weights = weights / np.sum(weights, axis=1)[:, None]
    # Vectorized calculation of PIT values
    if weights is not None:
        p_values = np.average(y_pred_samples <= y_true[:, None], axis=1, weights=weights)  # type: ignore
    else:
        p_values = np.mean(y_pred_samples <= y_true[:, None], axis=1)
    # Compute dispersion metric
    if return_pit:
        return p_values.var(), p_values
    return p_values.var()


def pit_dispersion_cdf(
    y_true: ArrayLike, y_pred_cdf: ArrayLike, return_pit: bool = False
) -> float | tuple[float, np.ndarray]:
    """
    Calculate the dispersion metric for a distribution.

    Args:
        y_true (ArrayLike): Observed values, shape (n_samples,)
        y_pred_cdf (ArrayLike): Forecasted distribution in the form of a CDF, shape (n_samples, n_points, 2) where the last dimension contains the points and their corresponding CDF values.
        return_pit (bool, optional): If True, also return the PIT values.
    Returns:
        float or tuple: Dispersion metric, optionally with PIT values.
    """
    y_true = np.asarray(y_true)
    y_pred_cdf = np.asarray(y_pred_cdf)
    if y_true.ndim != 1:
        raise ValueError("y_true must be a 1D array")
    if y_pred_cdf.ndim != 3 or y_pred_cdf.shape[2] != 2:
        raise ValueError("y_pred_cdf must be a 3D array of shape (n_samples, n_points, 2)")
    if y_true.shape[0] != y_pred_cdf.shape[0]:
        raise ValueError("y_true and y_pred_cdf must have the same number of samples")
    # Compute PIT values
    p_values = get_cdf(y_pred_cdf, y_true)  # type: ignore
    # Compute dispersion metric
    if return_pit:
        return p_values.var(), p_values
    return p_values.var()


def pit_dispersion_normal(
    y_true: ArrayLike, y_pred_mean: ArrayLike, y_pred_sigma: ArrayLike, return_pit: bool = False
) -> float | tuple[float, np.ndarray]:
    """
    Calculate the dispersion metric assuming a normal distribution.

    Args:
        y_true (ArrayLike): Observed values, shape (n_samples,)
        y_pred_mean (ArrayLike): Mean predictions, shape (n_samples,)
        y_pred_sigma (ArrayLike): Standard deviations, shape (n_samples,)
        return_pit (bool, optional): If True, also return the PIT values.

    Returns:
        float or tuple: Dispersion metric, optionally with PIT values.
    """
    y_true = np.asarray(y_true)
    y_pred_mean = np.asarray(y_pred_mean)
    y_pred_sigma = np.asarray(y_pred_sigma)
    if y_true.ndim != 1:
        raise ValueError("y_true must be a 1D array")
    if y_pred_mean.ndim != 1:
        raise ValueError("y_pred_mean must be a 1D array")
    if y_pred_sigma.ndim != 1:
        raise ValueError("y_pred_sigma must be a 1D array")
    if y_true.shape[0] != y_pred_mean.shape[0] or y_true.shape[0] != y_pred_sigma.shape[0]:
        raise ValueError(
            "y_true, y_pred_mean, and y_pred_sigma must have the same number of samples"
        )
    # Compute PIT values assuming a normal distribution
    p_values = norm.cdf(y_true, loc=y_pred_mean, scale=y_pred_sigma)

    # Compute dispersion metric
    if return_pit:
        return p_values.var(), p_values
    return p_values.var()


def expected_calibration_error(
    y_true: ArrayLike, y_pred_prob: ArrayLike, n_bins: int = 10, bin_edges: np.ndarray | None = None
) -> float:
    """
    Compute the expected calibration error (ECE).

    Args:
        y_true (ArrayLike): Ground truth binary labels (0 or 1), shape (n_samples,)
        y_pred_prob (ArrayLike): Predicted probabilities for the positive class, shape (n_samples,)
        n_bins (int, optional): Number of bins to compute calibration. Default is 10.
        bin_edges (np.ndarray | None, optional): Edges of the bins. If None, bins are computed automatically. Default is None.

    Returns:
        float: Expected calibration error.
    """
    y_true = np.asarray(y_true)
    y_pred_prob = np.asarray(y_pred_prob)
    if y_true.ndim != 1:
        raise ValueError("y_true must be a 1D array")
    if y_pred_prob.ndim != 1:
        raise ValueError("y_pred_prob must be a 1D array")
    if y_true.shape[0] != y_pred_prob.shape[0]:
        raise ValueError("y_true and y_pred_prob must have the same number of samples")
    if np.any(y_pred_prob <= 0) or np.any(y_pred_prob >= 1):
        raise ValueError("y_pred_prob must be in the range (0, 1)")
    # Define bins
    if bin_edges is None:
        bins = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        bins = bin_edges
        n_bins = len(bin_edges) - 1
    bin_indices = np.digitize(y_pred_prob, bins) - 1  # bin index per sample

    ece = 0.0
    n = len(y_true)
    # Loop over bins
    for i in range(n_bins):
        mask = bin_indices == i
        if np.any(mask):
            bin_prob_mean = y_pred_prob[mask].mean()
            bin_true_mean = y_true[mask].mean()
            bin_fraction = mask.sum() / n
            ece += bin_fraction * abs(bin_true_mean - bin_prob_mean)
    return ece


def score_decomposition_binary(
    y_true: ArrayLike,
    y_pred_prob: ArrayLike,
    y_pred_cal: ArrayLike | None = None,
    y_pred_ref: ArrayLike | None = None,
    sample_weight: ArrayLike | None = None,
    score: str = "brier",
    y_min: float = 0.0,
    y_max: float = 1.0,
):
    """
    Compute the binary CORP score decomposition (MCB, DSC, and UNC components).

    S = MCB - DSC + UNC
    where:
        - MCB=(S_{y_pred_prob}-S_{y_pred_cal}): The miscalibration component is the difference of the mean scores of the orignal and calibrated forecast.
        - DSC=(S_{y_pred_ref}-S_{y_pred_cal}): The discrimination component quantifies the discrimination ability via the difference of the mean scores of the marginal/reference and calibrated forecast.
        - UNC=S_{y_pred_ref}: The uncertainty component is the mean score of the marginal/reference forecast.

    Args:
        y_true (ArrayLike): True binary labels (0 or 1).
        y_pred_prob (ArrayLike): Predicted probabilities for the positive class, shape (n_samples,)
        y_pred_cal (ArrayLike | None, optional): Calibrated probabilities for the positive class, shape (n_samples,). If None, isotonic regression is used to calibrate the original probabilities.
        y_pred_ref (ArrayLike | None, optional): Reference probabilities for the marginal forecast, shape (n_samples,). If None, it is assumed that the marginal forecast is the marginal event of the true labels (i.e., the mean of y_true).
        sample_weight (ArrayLike | None, optional): Sample weights for the calculation. If None, all samples are weighted equally.
        score (str, optional): The scoring rule to use. Default is "brier". Other options can be "log" for logarithmic score or "misclassification" for misclassification error.
        y_min (float, optional): Minimum value for isotonic regression calibration. Default is 0.0.
        y_max (float, optional): Maximum value for isotonic regression calibration. Default is 1.0.

    Returns:
        dict: A dictionary containing the MCB, DSC, and UNC components of the score decomposition.

    References:
        [1] Gneiting, T. & Resin, J. Regression diagnostics meets forecast evaluation: conditional calibration, reliability diagrams, and coefficient of determination. Electronic Journal of Statistics 17, 3226–3286 (2023).
        [2] Dimitriadis, T., Gneiting, T. & Jordan, A. I. Stable reliability diagrams for probabilistic classifiers. Proceedings of the National Academy of Sciences 118, e2016191118 (2021).
        [3] Jonkers et al. (2026). Functional calibration diagnostics for survival prediction under right censoring. [In preparation].
    """
    y_true = np.asarray(y_true)
    y_pred_prob = np.asarray(y_pred_prob)
    y_pred_cal = np.asarray(y_pred_cal) if y_pred_cal is not None else None
    y_pred_ref = np.asarray(y_pred_ref) if y_pred_ref is not None else None
    if y_true.ndim != 1:
        raise ValueError("y_true must be a 1D array")
    if y_pred_prob.ndim != 1:
        raise ValueError("y_pred_prob must be a 1D array")
    if len(y_true) != len(y_pred_prob) or (
        y_pred_cal is not None and len(y_true) != len(y_pred_cal)
    ):
        raise ValueError(
            "y_true, y_pred_prob, and y_pred_cal must have the same length if y_pred_cal is not None"
        )
    if np.any(y_pred_prob <= 0) or np.any(y_pred_prob >= 1):
        raise ValueError(
            "y_pred_prob and y_pred_cal must be in the range [0, 1] if y_pred_cal is not None"
        )
    sample_weight_arr = validate_sample_weight(
        sample_weight,
        y_true.shape[0],
        target_name="y_true",
    )
    if sample_weight_arr is not None:
        sample_weight_arr = np.asarray(sample_weight_arr, dtype=float)
        if np.any(~np.isfinite(sample_weight_arr)):
            raise ValueError("sample_weight must contain only finite values")
    if score == "brier":
        score_func = brier_score_loss
    elif score == "log":
        score_func = binary_neg_log_likelihood
    elif score == "misclassification":
        score_func = binary_misclassification_loss
    else:
        raise ValueError(
            f"Unsupported score: {score}. Supported scores are 'brier', 'log', and 'misclassification'."
        )
    if y_pred_cal is None:
        y_max = max(y_max, y_pred_prob.max())
        y_min = min(y_min, y_pred_prob.min())
        iso_reg = IsotonicRegression(y_min=y_min, y_max=y_max)
        y_pred_cal = iso_reg.fit_transform(
            y_pred_prob,
            y_true,
            sample_weight=sample_weight_arr,
        )
    else:
        if len(y_true) != len(y_pred_cal):
            raise ValueError("y_true and y_pred_cal must have the same length")
        if np.any(y_pred_cal <= 0) or np.any(y_pred_cal >= 1):
            raise ValueError("y_pred_cal must be in the range [0, 1]")
    if y_pred_ref is not None:
        if y_pred_ref.ndim == 0:
            y_pred_ref = np.full(y_true.shape, float(y_pred_ref), dtype=float)
        elif len(y_pred_ref) != len(y_true):
            raise ValueError("y_pred_ref must have the same length as y_true")
    else:
        y_pred_ref = (
            float(np.average(y_true, weights=sample_weight_arr))
            if sample_weight_arr is not None
            else float(np.mean(y_true))
        )
        y_pred_ref = np.full(y_true.shape, y_pred_ref, dtype=float)
    score_prob = score_func(y_true, y_pred_prob, sample_weight=sample_weight_arr)
    score_cal = score_func(y_true, y_pred_cal, sample_weight=sample_weight_arr)
    score_ref = score_func(y_true, y_pred_ref, sample_weight=sample_weight_arr)
    mcb = score_prob - score_cal
    dsc = score_ref - score_cal
    unc = score_ref
    return {"mcb": mcb, "dsc": dsc, "unc": unc}


def _quantile_forecast_matrix(values: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError(f"{name} must be a 1D or 2D array")
    if np.any(~np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _quantile_observed_matrix(
    y_true: ArrayLike,
    n_samples: int,
    n_quantiles: int,
) -> np.ndarray:
    y_true_arr = np.asarray(y_true, dtype=float)
    if y_true_arr.ndim == 1:
        if y_true_arr.shape[0] != n_samples:
            raise ValueError("y_true and y_pred_quantiles must have the same number of samples")
        y_true_arr = np.repeat(y_true_arr[:, None], n_quantiles, axis=1)
    elif y_true_arr.ndim == 2:
        if y_true_arr.shape == (n_samples, 1) and n_quantiles > 1:
            y_true_arr = np.repeat(y_true_arr, n_quantiles, axis=1)
        elif y_true_arr.shape != (n_samples, n_quantiles):
            raise ValueError("2D y_true must have the same shape as y_pred_quantiles")
    else:
        raise ValueError("y_true must be a 1D or 2D array")
    if np.any(~np.isfinite(y_true_arr)):
        raise ValueError("y_true must contain only finite values")
    return y_true_arr


def _quantile_weight_matrix(
    sample_weight: ArrayLike | None,
    n_samples: int,
    n_quantiles: int,
) -> np.ndarray:
    if sample_weight is None:
        return np.ones((n_samples, n_quantiles), dtype=float)
    weights = np.asarray(sample_weight, dtype=float)
    if weights.ndim == 1:
        weights = validate_sample_weight(weights, n_samples, target_name="y_true")
        weights = np.asarray(weights, dtype=float)
        weights = np.repeat(weights[:, None], n_quantiles, axis=1)
    elif weights.ndim == 2:
        if weights.shape != (n_samples, n_quantiles):
            raise ValueError("2D sample_weight must have the same shape as y_pred_quantiles")
    else:
        raise ValueError("sample_weight must be a 1D or 2D array")
    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("sample_weight must contain only finite non-negative values")
    if np.any(np.sum(weights, axis=0) <= 0):
        raise ValueError("Each quantile forecast column must have positive total weight")
    return weights


def _quantile_like_matrix(
    values: ArrayLike,
    shape: tuple[int, int],
    name: str,
) -> np.ndarray:
    n_samples, n_quantiles = shape
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1 and n_quantiles == 1:
        if arr.shape[0] != n_samples:
            raise ValueError(f"{name} must have the same number of samples as y_true")
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2 or arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if np.any(~np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _quantile_reference_matrix(
    y_true: np.ndarray,
    weights: np.ndarray,
    alpha: np.ndarray,
    y_pred_ref: ArrayLike | None,
) -> np.ndarray:
    n_samples, n_quantiles = y_true.shape
    if y_pred_ref is None:
        ref = np.empty(n_quantiles, dtype=float)
        for idx in range(n_quantiles):
            ref[idx] = _weighted_quantile_left(y_true[:, idx], weights[:, idx], float(alpha[idx]))
        return np.repeat(ref[None, :], n_samples, axis=0)

    arr = np.asarray(y_pred_ref, dtype=float)
    if arr.ndim == 0:
        ref = np.full((n_samples, n_quantiles), float(arr), dtype=float)
    elif arr.ndim == 1:
        if arr.size == 1:
            ref = np.full((n_samples, n_quantiles), float(arr[0]), dtype=float)
        elif n_quantiles > 1 and arr.size == n_quantiles:
            ref = np.repeat(arr.reshape(1, -1), n_samples, axis=0)
        elif arr.size == n_samples:
            ref = np.repeat(arr.reshape(-1, 1), n_quantiles, axis=1)
        else:
            raise ValueError(
                "1D y_pred_ref must be scalar-like, length n_samples, or length n_quantiles"
            )
    elif arr.ndim == 2 and arr.shape == (n_samples, n_quantiles):
        ref = arr
    else:
        raise ValueError("y_pred_ref must be scalar, 1D, or have the same shape as y_pred_quantiles")
    if np.any(~np.isfinite(ref)):
        raise ValueError("y_pred_ref must contain only finite values")
    return ref


def _isotonic_quantile_calibration(
    y_true: np.ndarray,
    y_pred_quantiles: np.ndarray,
    weights: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    y_pred_cal = np.empty_like(y_pred_quantiles, dtype=float)
    for idx in range(y_pred_quantiles.shape[1]):
        sort_idx = np.argsort(y_pred_quantiles[:, idx], kind="mergesort")
        y_cal_sorted = _isotonic_quantile_pava_1d(
            y_true_sorted=y_true[sort_idx, idx],
            y_pred_sorted=y_pred_quantiles[sort_idx, idx],
            weights_sorted=weights[sort_idx, idx],
            alpha=float(alpha[idx]),
        )
        y_pred_cal[sort_idx, idx] = y_cal_sorted
    return y_pred_cal


def _pinball_column_scores(
    y_true: np.ndarray,
    y_pred_quantiles: np.ndarray,
    weights: np.ndarray,
    alpha: np.ndarray,
    use_sample_weight: bool,
) -> np.ndarray:
    scores = np.empty(y_pred_quantiles.shape[1], dtype=float)
    for idx in range(y_pred_quantiles.shape[1]):
        score_weight = weights[:, idx] if use_sample_weight else None
        scores[idx] = float(
            pinball_loss(
                y_true[:, idx],
                y_pred_quantiles[:, idx],
                sample_weight=score_weight,
                alpha=float(alpha[idx]),
            )
        )
    return scores


def _decomposition_result(
    score_pred: np.ndarray,
    score_cal: np.ndarray,
    score_ref: np.ndarray,
) -> dict[str, float | np.ndarray]:
    mcb = score_pred - score_cal
    dsc = score_ref - score_cal
    unc = score_ref
    if mcb.size == 1:
        return {"mcb": float(mcb[0]), "dsc": float(dsc[0]), "unc": float(unc[0])}
    return {"mcb": mcb, "dsc": dsc, "unc": unc}


def score_decomposition_quantile(
    y_true: ArrayLike,
    y_pred_quantiles: ArrayLike,
    y_pred_cal: ArrayLike | None = None,
    y_pred_ref: ArrayLike | None = None,
    sample_weight: ArrayLike | None = None,
    alpha: ArrayLike | float = 0.5,
) -> dict[str, float | np.ndarray]:
    """
    Compute the quantile CORP score decomposition using pinball loss.

    Args:
        y_true: Observed values, shape (n_samples,) or (n_samples, n_alpha).
        y_pred_quantiles: Issued quantile forecasts, shape (n_samples,) or
            (n_samples, n_alpha).
        y_pred_cal: Optional calibrated quantile forecasts with the same shape
            as y_pred_quantiles. If None, weighted quantile PAV calibration is used.
        y_pred_ref: Optional marginal/reference forecast. If None, the weighted
            empirical marginal alpha-quantile is used per alpha.
        sample_weight: Optional sample weights. A 1D array is shared across alpha
            levels; a 2D array provides per-alpha weights.
        alpha: Quantile level or levels in (0, 1).

    Returns:
        A dictionary containing MCB, DSC, and UNC. Single-alpha inputs return
        floats; multi-alpha inputs return one-dimensional arrays with one value
        per alpha.
    """
    y_pred_arr = _quantile_forecast_matrix(y_pred_quantiles, "y_pred_quantiles")
    n_samples, n_quantiles = y_pred_arr.shape
    alpha_arr = _alpha_array(alpha)
    if alpha_arr.size != n_quantiles:
        raise ValueError(
            f"alpha must have one value per quantile forecast column; got "
            f"{alpha_arr.size} alpha values for {n_quantiles} columns"
        )
    y_true_arr = _quantile_observed_matrix(y_true, n_samples, n_quantiles)
    weights = _quantile_weight_matrix(sample_weight, n_samples, n_quantiles)

    if y_pred_cal is None:
        y_pred_cal_arr = _isotonic_quantile_calibration(
            y_true=y_true_arr,
            y_pred_quantiles=y_pred_arr,
            weights=weights,
            alpha=alpha_arr,
        )
    else:
        y_pred_cal_arr = _quantile_like_matrix(
            y_pred_cal,
            y_pred_arr.shape,
            "y_pred_cal",
        )

    y_pred_ref_arr = _quantile_reference_matrix(
        y_true=y_true_arr,
        weights=weights,
        alpha=alpha_arr,
        y_pred_ref=y_pred_ref,
    )
    use_sample_weight = sample_weight is not None
    score_pred = _pinball_column_scores(
        y_true_arr,
        y_pred_arr,
        weights,
        alpha_arr,
        use_sample_weight,
    )
    score_cal = _pinball_column_scores(
        y_true_arr,
        y_pred_cal_arr,
        weights,
        alpha_arr,
        use_sample_weight,
    )
    score_ref = _pinball_column_scores(
        y_true_arr,
        y_pred_ref_arr,
        weights,
        alpha_arr,
        use_sample_weight,
    )
    return _decomposition_result(score_pred, score_cal, score_ref)


def prediction_interval_coverage(
    y_true: ArrayLike,
    y_pred_interval: ArrayLike,
    sample_weight: ArrayLike | None = None,
    reduction: str = "mean",
) -> float | np.ndarray:
    """
    Calculate the coverage of prediction intervals.

    Args:
        y_true (ArrayLike): The true values (n,) for which the coverage is calculated.
        y_pred_interval (ArrayLike): Array of shape (n, 2) representing the prediction intervals.
        sample_weight (np.ndarray | None, optional): Sample weights (n,). Used only
            for aggregated reductions. Defaults to None.
        reduction (str, optional): The reduction method for combining the coverage
            values. Defaults to "mean".

    Returns:
        float | np.ndarray: The coverage of the prediction intervals.
    """
    y_true = np.asarray(y_true)
    y_pred_interval = np.asarray(y_pred_interval)
    sample_weight = np.asarray(sample_weight) if sample_weight is not None else None
    if y_pred_interval.ndim != 2 or y_pred_interval.shape[1] != 2:
        raise ValueError("y_pred_interval must be a 2D array of shape (n, 2)")
    lower_bound = y_pred_interval[:, 0]
    upper_bound = y_pred_interval[:, 1]
    coverage = ((y_true >= lower_bound) & (y_true <= upper_bound)).astype(float)
    sample_weight = validate_sample_weight(sample_weight, y_true.shape[0], target_name="y_true")
    return reduce_samplewise(coverage, sample_weight, reduction)
