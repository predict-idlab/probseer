import numpy as np
from numpy.typing import ArrayLike


def validate_sample_weight(
    sample_weight: ArrayLike | None,
    n_samples: int,
    *,
    target_name: str = "y_true",
    require_positive_sum: bool = True,
) -> np.ndarray | None:
    """Validate optional sample weights and return them as a numpy array."""
    if sample_weight is None:
        return None
    sample_weight = np.asarray(sample_weight)
    if sample_weight.ndim != 1:
        raise ValueError("sample_weight must be a 1D array of shape (n_samples,)")
    if sample_weight.shape[0] != n_samples:
        raise ValueError(f"sample_weight must have the same number of samples as {target_name}")
    if np.any(sample_weight < 0):
        raise ValueError("sample_weight must contain only non-negative values")
    if require_positive_sum and np.sum(sample_weight) <= 0:
        raise ValueError("sample_weight must sum to a positive value")
    return sample_weight


def reduce_samplewise(
    values: np.ndarray, sample_weight: np.ndarray | None, reduction: str | None
) -> float | np.ndarray:
    """Apply mean/sum/no reduction with optional sample weights."""
    if reduction == "mean":
        if sample_weight is None:
            return float(np.mean(values)) if values.ndim == 1 else np.mean(values, axis=0)
        return (
            float(np.average(values, weights=sample_weight))
            if values.ndim == 1
            else np.average(values, axis=0, weights=sample_weight)
        )
    if reduction == "sum":
        if sample_weight is None:
            return float(np.sum(values)) if values.ndim == 1 else np.sum(values, axis=0)
        if values.ndim == 1:
            return float(np.sum(values * sample_weight))
        return np.sum(values * sample_weight[:, None], axis=0)
    return values


def _to_2d_observed(y: ArrayLike, n_samples: int | None = None) -> np.ndarray:
    """Convert observed outcomes to shape (n_samples, d)."""
    arr = np.asarray(y, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError("Observed outcomes must be 1D or 2D.")
    if n_samples is not None and arr.shape[0] != n_samples:
        raise ValueError(f"Observed outcomes must have {n_samples} samples, got {arr.shape[0]}.")
    return arr


def _to_3d_samples(samples: ArrayLike, n_samples: int | None = None) -> np.ndarray:
    """Convert predictive samples to shape (n_samples, n_draws, d)."""
    arr = np.asarray(samples, dtype=float)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3:
        raise ValueError(
            "Predictive samples must be 2D or 3D with shape "
            "(n_samples, n_draws) or (n_samples, n_draws, d)."
        )
    if n_samples is not None and arr.shape[0] != n_samples:
        raise ValueError(f"Predictive samples must have {n_samples} samples, got {arr.shape[0]}.")
    return arr


def _normalize_cdf_input(
    y_pred_cdf: ArrayLike | list[ArrayLike],
    n_samples: int,
    *,
    name: str = "y_pred_cdf",
) -> list[np.ndarray]:
    """Normalize CDF input to a list of per-sample arrays of shape (m_i, 2)."""
    if isinstance(y_pred_cdf, list):
        if len(y_pred_cdf) != n_samples:
            raise ValueError(f"{name} must have length {n_samples}, got {len(y_pred_cdf)}.")
        curves = [np.asarray(c, dtype=float) for c in y_pred_cdf]
    else:
        arr = np.asarray(y_pred_cdf, dtype=float)
        if arr.ndim == 2 and arr.shape[1] == 2:
            curves = [arr.copy() for _ in range(n_samples)]
        elif arr.ndim == 3 and arr.shape[0] == n_samples and arr.shape[2] == 2:
            curves = [arr[i].copy() for i in range(arr.shape[0])]
        else:
            raise ValueError(
                f"{name} must be a list of length {n_samples}, an array of shape "
                f"({n_samples}, m, 2), or a single array of shape (m, 2). Got {arr.shape}."
            )

    for i, curve in enumerate(curves):
        if curve.ndim != 2 or curve.shape[1] != 2:
            raise ValueError(f"{name}[{i}] must have shape (m_i, 2), got {curve.shape}.")
        if np.any(np.diff(curve[:, 0]) < 0):
            raise ValueError(f"{name}[{i}] thresholds must be non-decreasing.")
        if np.any(np.diff(curve[:, 1]) < -1e-8):
            raise ValueError(f"{name}[{i}] CDF values must be non-decreasing.")
        if not np.isclose(curve[-1, 1], 1.0):
            raise ValueError(f"{name}[{i}] last CDF value must be 1.0.")
    return curves
