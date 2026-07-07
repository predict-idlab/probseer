from contextlib import contextmanager

import joblib  # type: ignore
import numpy as np
from numpy.typing import ArrayLike  # type: ignore
from scipy.interpolate import PchipInterpolator  # type: ignore


def survival_to_cdf(pred_survival: ArrayLike | list[ArrayLike]) -> np.ndarray | list[np.ndarray]:
    """Convert predicted survival function values to cumulative distribution function (CDF) values.

    Args:
        pred_survival (ArrayLike | list[ArrayLike]): Predicted survival function values. Can be a single array of shape (n_samples, n_time_bins, 2) or a list of arrays for each sample (allows for variable time bins).

    Returns:
        np.ndarray | list[np.ndarray]: Converted cumulative distribution function values.
    """
    if isinstance(pred_survival, list):
        pred_cdf = []
        for i in range(len(pred_survival)):
            pred_cdf_i = np.asarray(pred_survival[i]).copy()
            pred_cdf_i[:, :, 1] = 1 - pred_cdf_i[:, :, 1]
            pred_cdf.append(pred_cdf_i)
    else:
        pred_cdf = np.asarray(pred_survival).copy()  # type: ignore
        pred_cdf[:, :, 1] = 1 - pred_cdf[:, :, 1]  # type: ignore
    return pred_cdf


def cdf_to_survival(pred_cdf: ArrayLike | list[ArrayLike]) -> np.ndarray | list[np.ndarray]:
    """Convert cumulative distribution function (CDF) values to predicted survival function values.

    Args:
        pred_cdf (ArrayLike | list[ArrayLike]): Cumulative distribution function values. Can be a single array of shape (n_samples, n_time_bins, 2) or a list of arrays for each sample (allows for variable time bins).

    Returns:
        np.ndarray | list[np.ndarray]: Converted predicted survival function values.
    """
    if isinstance(pred_cdf, list):
        pred_survival = []
        for i in range(len(pred_cdf)):
            pred_survival_i = np.asarray(pred_cdf[i]).copy()
            pred_survival_i[:, :, 1] = 1 - pred_survival_i[:, :, 1]
            pred_survival.append(pred_survival_i)
    else:
        pred_survival = np.asarray(pred_cdf).copy()  # type: ignore
        pred_survival[:, :, 1] = 1 - pred_survival[:, :, 1]  # type: ignore
    return pred_survival


def cdf_point_masses(cdf_curve: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Convert a discrete CDF curve to support points and normalized point masses."""
    cdf_curve = np.asarray(cdf_curve, dtype=float)
    if cdf_curve.ndim != 2 or cdf_curve.shape[1] != 2:
        raise ValueError(f"cdf_curve must have shape (n_bins, 2), got {cdf_curve.shape}.")

    thresholds = cdf_curve[:, 0]
    cdf_values = cdf_curve[:, 1]
    pmf = np.diff(cdf_values, prepend=0.0)
    pmf = np.clip(pmf, 0.0, None)
    total = pmf.sum()
    if total <= 0:
        raise ValueError("CDF implies zero total mass.")
    pmf = pmf / total
    return thresholds, pmf


def get_inverse_cdf(cdf, alpha, method="right"):
    """
    Get the inverse CDF values for the given alpha level(s) based on the provided CDF.

    Args:
        cdf (np.ndarray): CDF array with last dimension [x, F(x)]:
            - shape (n_samples, n_bins, 2), or
            - shape (n_bins, 2) for a single CDF.
            Assumes F(x) (the second column) is already sorted ascending in each row.
        alpha (float or array-like): Probability level(s), e.g. 0.05 or [0.05, 0.5, 0.95].
            If array-like of length n_alpha, output will be (n_samples, n_alpha).
        method (str): Method for evaluating the CDF. Options are "right" or "interpolation".

    Returns:
        np.ndarray: Inverse CDF values with shape (n_samples,) or (n_samples, n_alpha) depending on the shape of y, containing the CDF values F(y).
    """
    cdf = np.asarray(cdf)
    if cdf.ndim == 2 and cdf.shape[1] == 2:
        cdf = cdf[None, ...]  # (1, n_bins, 2)
        squeeze_cdf = True
    elif cdf.ndim == 3 and cdf.shape[2] == 2:
        squeeze_cdf = False
    else:
        raise ValueError(
            f"cdf must have shape (n_bins, 2) or (n_samples, n_bins, 2), got {cdf.shape}"
        )

    x = cdf[..., 0]  # (n_samples, n_bins)
    F = cdf[..., 1]  # (n_samples, n_bins)
    n_samples, n_bins = F.shape

    alpha_arr = np.asarray(alpha)
    alpha_is_scalar = alpha_arr.ndim == 0
    if alpha_is_scalar:
        alpha_arr = alpha_arr.reshape(1)
    else:
        alpha_arr = alpha_arr.ravel()
    n_alpha = alpha_arr.size

    out = np.empty((n_samples, n_alpha), dtype=x.dtype)

    if method == "interpolation":
        for i in range(n_samples):
            Fi = F[i]
            xi = x[i]

            hi = np.searchsorted(Fi, alpha_arr, side="right")  # (n_alpha,)
            lo = hi - 1

            hi = np.clip(hi, 0, n_bins - 1)
            lo = np.clip(lo, 0, n_bins - 1)

            F_lo = Fi[lo]
            F_hi = Fi[hi]
            x_lo = xi[lo]
            x_hi = xi[hi]

            same = F_hi == F_lo
            out[i, same] = x_lo[same]

            if np.any(~same):
                t = (alpha_arr[~same] - F_lo[~same]) / (F_hi[~same] - F_lo[~same])
                out[i, ~same] = x_lo[~same] + t * (x_hi[~same] - x_lo[~same])

    elif method == "left":
        for i in range(n_samples):
            Fi = F[i]
            xi = x[i]
            idx = np.searchsorted(Fi, alpha_arr, side="left")
            idx = np.clip(idx, 0, n_bins - 1)
            out[i, :] = xi[idx]

    elif method == "right":
        for i in range(n_samples):
            Fi = F[i]
            xi = x[i]
            idx = np.searchsorted(Fi, alpha_arr, side="right") - 1
            idx = np.clip(idx, 0, n_bins - 1)
            out[i, :] = xi[idx]

    else:
        raise ValueError(f"Unknown method: {method!r}. Use 'interpolation', 'left', or 'right'.")

    # Shape cleanup for backward compatibility
    if squeeze_cdf:
        out = out[0]  # (n_alpha,)
        if alpha_is_scalar:
            return out[0]  # scalar
        return out  # (n_alpha,)

    if alpha_is_scalar:
        return out[:, 0]  # (n_samples,)
    return out  # (n_samples, n_alpha)


def get_cdf_general(cdf, y) -> np.ndarray:
    if isinstance(y, float) or isinstance(y, int):
        y = np.asarray([y], dtype=float).reshape(1, -1)
    if getattr(cdf, "cdf", None):
        return np.asarray(cdf.cdf(y), dtype=float).reshape(1, -1)
    if getattr(cdf[0], "cdf", None):
        return np.asarray([dist.cdf(y) for dist in cdf], dtype=float)
    return get_cdf(cdf, y, randomize=False, method="right")


def get_cdf(
    cdf: ArrayLike | list[ArrayLike],
    y: float | int | ArrayLike,
    randomize: bool = False,
    method: str = "right",
) -> np.ndarray:
    """
    Get CDF values F(y) from a thresholded CDF representation.

    Args:
        cdf (ArrayLike | list[ArrayLike]): CDF array(s) with last dimension [x, F(x)]:
            - shape (n_bins, 2)              -> single distribution
            - shape (n_samples, n_bins, 2)   -> batch of distributions
            - list of np.ndarray: each element shape (n_bins_i, 2)
            Per-sample arrays:
                [:, 0] = thresholds (sorted ascending)
                [:, 1] = CDF values at thresholds (non-decreasing)
        y (float | int | ArrayLike): Allowed shapes: sclar, (n_samples,), (n_samples, n_y), (1, n_y)
        randomize (bool): If True, randomize when y equals a threshold: U ~ Uniform(F(x[j-1]), F(x[j]))
        method (str): Method for evaluating the CDF. Options are "right" or "interpolation".

    Returns:
        np.ndarray with shape (n_samples,) or (n_samples, n_y) depending on the shape of y, containing the CDF values F(y).
    """

    if method not in {"right", "interpolation"}:
        raise ValueError("method must be 'right' or 'interpolation'")

    def _normalize_y(y_in, n_samples):
        if isinstance(y_in, (float, int)):
            return np.full((n_samples, 1), float(y_in))

        y_arr = np.asarray(y_in, dtype=float)

        if y_arr.ndim == 1:
            if n_samples == 1:
                return y_arr.reshape(1, -1)
            if y_arr.size == 1:
                return np.full((n_samples, 1), y_arr[0])
            if y_arr.size == n_samples:
                return y_arr.reshape(n_samples, 1)
            raise ValueError(f"1D y must have length 1 or n_samples; got {y_arr.size}")

        if y_arr.ndim == 2:
            if y_arr.shape[0] == 1:
                return np.repeat(y_arr, n_samples, axis=0)
            if y_arr.shape[0] == n_samples:
                return y_arr
            raise ValueError(f"2D y first dim must be 1 or n_samples; got {y_arr.shape[0]}")

        raise ValueError("y must be scalar, 1D or 2D")

    def _cdf_eval(x, F, y_vals):
        x = np.asarray(x, dtype=float).reshape(-1)
        F = np.asarray(F, dtype=float).reshape(-1)
        y_vals = np.asarray(y_vals, dtype=float)

        flat_y = y_vals.ravel()
        out = np.empty_like(flat_y, dtype=float)

        for k, val in enumerate(flat_y):
            if val < x[0]:
                out[k] = F[0]
                continue
            if val > x[-1]:
                out[k] = 1.0
                continue

            j = np.searchsorted(x, val, side="left")

            # Exact threshold
            if j < x.size and val == x[j]:
                if randomize:
                    F_left = 0.0 if j == 0 else F[j - 1]
                    out[k] = np.random.uniform(F_left, F[j])
                else:
                    out[k] = F[j]
                continue

            # Interior: x[j-1] < val < x[j]
            if method == "right":
                out[k] = F[j]
            else:  # interpolation
                i = j - 1
                w = (val - x[i]) / (x[j] - x[i])
                out[k] = F[i] + w * (F[j] - F[i])

        return out.reshape(y_vals.shape)

    # --- Main dispatch ---

    # Ragged list of CDFs
    if isinstance(cdf, list):
        n_samples = len(cdf)
        if n_samples == 0:
            raise ValueError("cdf list is empty")

        y_arr = _normalize_y(y, n_samples)
        out = np.empty_like(y_arr, dtype=float)

        for i in range(n_samples):
            cdf_i = np.asarray(cdf[i])
            if cdf_i.ndim != 2 or cdf_i.shape[1] != 2:
                raise ValueError(f"cdf[{i}] must have shape (n_bins, 2); got {cdf_i.shape}")
            out[i] = _cdf_eval(cdf_i[:, 0], cdf_i[:, 1], y_arr[i])

        return out.squeeze()

    # ndarray CDF
    cdf_arr = np.asarray(cdf)
    if cdf_arr.ndim == 2 and cdf_arr.shape[1] == 2:
        cdf_arr = cdf_arr[None, :, :]

    if cdf_arr.ndim != 3 or cdf_arr.shape[2] != 2:
        raise ValueError(
            "cdf must have shape (n_samples, n_bins, 2) or (n_bins, 2); " f"got {cdf_arr.shape}"
        )

    n_samples = cdf_arr.shape[0]
    y_arr = _normalize_y(y, n_samples)
    out = np.empty_like(y_arr, dtype=float)

    for i in range(n_samples):
        out[i] = _cdf_eval(cdf_arr[i, :, 0], cdf_arr[i, :, 1], y_arr[i])

    return out.squeeze()


def get_crisp_cdf(cdf_band: np.ndarray) -> np.ndarray:
    """
    Approach proposed by Allen et al. 2025 to obtain a crisp CDF from lower and upper CDF bounds.

    Args:
        cdf_band: Combined CDF band (shape: (n_samples, n_bins, 3)).

    Returns:
        np.ndarray: Crisp CDF (shape: (n_samples, n_bins, 2)).

    References:
        [1] S. Allen, G. Gavrilopoulos, A. Henzi, G.-R. Kleger, and J. Ziegel, “In-sample calibration yields conformal calibration guarantees,” Mar. 05, 2025, arXiv: arXiv:2503.03841. doi: 10.48550/arXiv.2503.03841.
    """
    if cdf_band.ndim != 3 or cdf_band.shape[2] != 3:
        raise ValueError(f"cdf_band must have shape (n_samples, n_bins, 3), got {cdf_band.shape}")
    cdf_crisp = np.zeros_like(cdf_band[:, :, :2])
    cdf_crisp[:, :, 0] = cdf_band[:, :, 0]
    cdf_crisp[:, :, 1] = (
        cdf_band[:, :, 2] - 0.5 * cdf_band[:, :, 2] ** 2 + 0.5 * cdf_band[:, :, 1] ** 2
    )
    return cdf_crisp


def cdf_to_interval(cdf: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """
    Compute a (1 - alpha) central interval from a CDF.

    Args:
        cdf (np.ndarray): CDF array with last dim [x, F(x)]:
        - shape (n_bins, 2), or
        - shape (n_samples, n_bins, 2).
        alpha (float): Significance level (e.g. 0.05 for a 95% interval).
    Returns:
        np.ndarray: If cdf has shape (n_samples, n_bins, 2): (n_samples, 2)
                    If cdf has shape (n_bins, 2): (2,)
                    Where [..., 0] = lower bound, [..., 1] = upper bound.
    """
    alpha_lower = alpha / 2.0
    alpha_upper = 1.0 - alpha / 2.0

    lower = get_inverse_cdf(cdf, alpha_lower, method="left")
    upper = get_inverse_cdf(cdf, alpha_upper, method="right")

    return np.stack([lower, upper], axis=-1)


def cdf_band_to_bounds(cdf_band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Split a combined CDF band into lower and upper CDF bound arrays.

    Args:
        cdf_band (np.ndarray): CDF band with last dimension [x, F_lower(x), F_upper(x)].

    Returns:
        tuple[np.ndarray, np.ndarray]: Lower and upper CDF bounds with last dimension [x, F(x)].
    """
    cdf_band = np.asarray(cdf_band)
    if cdf_band.ndim < 2 or cdf_band.shape[-1] != 3:
        raise ValueError("cdf_band must have last dimension [x, F_lower(x), F_upper(x)]")
    cdf_lower = np.stack((cdf_band[..., 0], cdf_band[..., 1]), axis=-1)
    cdf_upper = np.stack((cdf_band[..., 0], cdf_band[..., 2]), axis=-1)
    return cdf_lower, cdf_upper


def cdf_band_to_interval(
    cdf_band: np.ndarray,
    alpha: float = 0.05,
) -> np.ndarray:
    """
    Compute a (1 - alpha) central interval from CDF bounds.

    Args:
        cdf_band (np.ndarray): CDF band with last dimension [x, F_lower(x), F_upper(x)].
        alpha (float): Significance level (e.g. 0.05 for a 95% interval).

    Returns:
        np.ndarray: If input has shape (n_samples, n_bins, ...): (n_samples, 2)
                    If input has shape (n_bins, ...): (2,)
                    Where [..., 0] = lower bound, [..., 1] = upper bound.
    """
    cdf_lower, cdf_upper = cdf_band_to_bounds(cdf_band)

    alpha_lower = alpha / 2.0
    alpha_upper = 1.0 - alpha / 2.0

    lower = get_inverse_cdf(cdf_upper, alpha_lower, method="left")
    upper = get_inverse_cdf(cdf_lower, alpha_upper, method="right")

    return np.stack([lower, upper], axis=-1)


@contextmanager
def tqdm_joblib(tqdm_object):
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()


# Published Groeneboom & Wellner quantiles of the Chernoff distribution
# Table 3 in "Computing Chernoff's Distribution" (2001)
_p_upper = np.array(
    [
        0.50,
        0.51,
        0.52,
        0.53,
        0.54,
        0.55,
        0.56,
        0.57,
        0.58,
        0.59,
        0.60,
        0.61,
        0.62,
        0.63,
        0.64,
        0.65,
        0.66,
        0.67,
        0.68,
        0.69,
        0.70,
        0.71,
        0.72,
        0.73,
        0.74,
        0.75,
        0.76,
        0.77,
        0.78,
        0.79,
        0.80,
        0.81,
        0.82,
        0.83,
        0.84,
        0.85,
        0.86,
        0.87,
        0.88,
        0.89,
        0.90,
        0.91,
        0.92,
        0.93,
        0.94,
        0.95,
        0.96,
        0.97,
        0.98,
        0.99,
        0.991,
        0.992,
        0.993,
        0.994,
        0.995,
        0.996,
        0.997,
        0.998,
        0.999,
        0.9999,
    ],
    dtype=float,
)

_q_upper = np.array(
    [
        0.000000,
        0.013187,
        0.026383,
        0.039595,
        0.052830,
        0.066096,
        0.079402,
        0.092757,
        0.106168,
        0.119645,
        0.133196,
        0.146831,
        0.160560,
        0.174393,
        0.188342,
        0.202418,
        0.216633,
        0.230999,
        0.245530,
        0.260242,
        0.275151,
        0.290274,
        0.305629,
        0.321238,
        0.337123,
        0.353308,
        0.369821,
        0.386694,
        0.403959,
        0.421656,
        0.439828,
        0.458525,
        0.477804,
        0.497731,
        0.518383,
        0.539855,
        0.562252,
        0.585706,
        0.610378,
        0.636468,
        0.664235,
        0.694004,
        0.726216,
        0.761477,
        0.800658,
        0.845081,
        0.896904,
        0.960057,
        1.043030,
        1.171530,
        1.189813,
        1.209897,
        1.232241,
        1.257496,
        1.286659,
        1.321370,
        1.364637,
        1.423026,
        1.516664,
        1.784955,
    ],
    dtype=float,
)

# Build full symmetric grid down to 1e-4
_p_lower = 1.0 - _p_upper[::-1]
_q_lower = -_q_upper[::-1]

p_grid = np.concatenate([_p_lower[:-1], _p_upper])
q_grid = np.concatenate([_q_lower[:-1], _q_upper])

# Shape-preserving monotone interpolation
_q_interp = PchipInterpolator(p_grid, q_grid, extrapolate=False)


def chernoff_ppf(p: float | np.ndarray) -> float | np.ndarray:
    """
    Approximate Chernoff quantile q(p) for p in [1e-4, 1-1e-4].

    Args:
        p (float | np.ndarray): percentile

    Returns:
        float | np.ndarray: Chernoff quantile q(p) which is a scalar if p is scalar, else a numpy array.
    """
    p = np.asarray(p, dtype=float)
    if np.any((p < p_grid[0]) | (p > p_grid[-1])):
        raise ValueError(
            f"p must lie in [{p_grid[0]}, {p_grid[-1]}]. "
            "Outside this range, use a tail approximation or simulation."
        )
    out = _q_interp(p)
    return float(out) if out.ndim == 0 else out
