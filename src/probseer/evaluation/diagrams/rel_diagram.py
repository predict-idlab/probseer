from typing import Callable, Literal

import numpy as np
import scipy
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import TABLEAU_COLORS
from mpl_toolkits.axes_grid1 import make_axes_locatable  # type: ignore
from numpy.typing import ArrayLike
from scipy.stats import binom, gaussian_kde, norm  # type: ignore
from sklearn.isotonic import IsotonicRegression  # type: ignore

from probseer.evaluation._quantile import (
    _alpha_array,
    _isotonic_quantile_pava_1d,
    _tie_blocks,
)
from probseer.evaluation.metrics.calibration import (
    score_decomposition_binary,
    score_decomposition_quantile,
)
from probseer.utils.utils import (
    cdf_point_masses,
    chernoff_ppf,
    get_cdf,
    get_cdf_general,
    get_inverse_cdf,
)


def prepare_corp_rel_diagram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    functional: str = "cep",
    weights: np.ndarray | None = None,
    bands: str | None = None,
    k: int = 1000,
    asymptotic: bool | None = None,
    confidence: float = 0.90,
    alpha: float | ArrayLike = 0.5,
):
    """
    Prepare data for the CORP reliability diagram.

    Args:
        y_true (np.ndarray): True labels (n_samples,).
        y_pred (np.ndarray): Predicted cdf values (n_samples, n_grid_points, 2)
        weights (np.ndarray | None, optional): Weights assigned to individual samples.
        functional (str): The functional to use for the reliability diagram. Options are "cep" for the conditional event probability calibrated probabilities, "quantile" for quantile functionals, "expectile" for expectiles, "moments" for moment functionals, and restricted version "restricted_moments" or "restricted_quantile" or "restricted_expectile". Except the moment functionals, all functionals require some parameters to be specified, such as threshold for the conditional event probability, alpha for quantiles and expectiles, and tau for restricted functionals. This done by using the @ sybmol followed by the parameter name and value, e.g. functional="cep@threshold=0.5" or functional="quantile@alpha=0.5" or functional="restricted_moment@tau=1.0@moment_order=2.0". One can also specify a list of thresholds or quantiles then we use curly braces to specify the list, e.g. functional="cep@threshold={0.5, 0.7, 0.9}" or functional="quantile@alpha={0.25, 0.5, 0.75}".
        bands (str | None, optional): Possible values are 'consistency' or 'confidence'. If 'constistency', then consitency bands are computed, which assume that the forecast is calibrated, so the bands are positioned around the diagonal. If 'confidence', then confidence bands are computed which cluster around the CORP estimate. If None, no bands are computed.
        k (int, optional): Optional rounding resolution K. If None, use all unique-value intervals. If an integer, intervals are restricted to blocks of K-rounded x-values.
        asymptotic (bool | None, optional): If True, use asymptotic theory to compute the bands. If False, we use honest bands or resampling, depending on the method. If None, it is determined based on the size of the data.
        confidence (float, optional): Confidence level for the confidence bands. Default is 0.90.

    Returns:
        dict: A dictionary containing
            y_pred (np.ndarray): Sorted predicted probabilities. Depending on the functional parameters this can one or two-dimensional array. For example, for the conditional event probability functional, it is a 1D array of shape (n_samples,), while for the quantile functional, it is a 2D array of shape (n_samples, n_quantiles).
            y_cal (np.ndarray): Corresponding calibrated probabilities. Depending on the functional parameters this can one or two-dimensional array. For example, for the conditional event probability functional, it is a 1D array of shape (n_samples,), while for the quantile functional, it is a 2D array of shape (n_samples, n_quantiles).
            y_true': Corresponding true labels. Depending on the functional parameters this can one or two-dimensional array. For example, for the conditional event probability functional, it is a 1D array of shape (n_samples,), while for the quantile functional, it is a 2D array of shape (n_samples, n_quantiles).
            consistency (dict | None): Optional if specified bands, return as dict with keys lower and upper.
            confidence (dict | None):  Optional if specified bands, return as dict with keys lower and upper.
    """
    functional = functional.lower()
    functional_name = functional.split("@", maxsplit=1)[0]
    parsed_alpha = _parse_functional_numeric_list(functional, "alpha")
    if parsed_alpha is None and functional_name == "quantile":
        parsed_alpha = _parse_functional_bare_numeric_list(functional)
    if parsed_alpha is not None:
        alpha = parsed_alpha
    if functional_name in {"cep", "threshold"}:
        if y_true is None or y_pred is None:
            raise ValueError("y_true and y_pred are required for binary CEP diagrams")
        return prepare_corp_rel_diagram_cep(
            y_true=y_true,
            y_pred=y_pred,
            weights=weights,
            bands=bands,
            k=k,
            asymptotic=asymptotic,
            confidence=confidence,
        )
    if functional_name == "quantile":
        if y_true is None or y_pred is None:
            raise ValueError("y_true and y_pred are required for quantile diagrams")
        return prepare_corp_rel_diagram_quantile(
            y_true=y_true,
            y_pred=y_pred,
            weights=weights,
            bands=bands,
            k=k,
            asymptotic=asymptotic,
            confidence=confidence,
            alpha=alpha,
        )
    if functional_name == "restricted_quantile":
        raise NotImplementedError("Restricted quantile functional is not implemented yet.")
    if functional_name in ["expectile", "restricted_expectile"]:
        raise NotImplementedError(
            "Expectile or restricted expectile functional is not implemented yet."
        )
    if functional_name in {"rmst", "restricted_mean"}:
        raise NotImplementedError("Restricted mean functional is not implemented yet.")
    if functional_name in {"restricted_moment", "moment"}:
        raise NotImplementedError("Restricted moment functional is not implemented yet.")
    raise NotImplementedError(f"Functional {functional} is not implemented yet.")


def _parse_functional_numeric_list(functional: str, name: str) -> np.ndarray | None:
    marker = f"{name}="
    for part in functional.lower().split("@")[1:]:
        if part.startswith(marker):
            text = part.split("=", maxsplit=1)[1].strip().strip("{}")
            values = [value.strip() for value in text.split(",") if value.strip()]
            if not values:
                raise ValueError(f"{name} must contain at least one value")
            return np.asarray([float(value) for value in values], dtype=float)
    return None


def _parse_functional_bare_numeric_list(functional: str) -> np.ndarray | None:
    for part in functional.lower().split("@")[1:]:
        part = part.strip()
        if not part or "=" in part:
            continue
        text = part.strip("{}")
        values = [value.strip() for value in text.split(",") if value.strip()]
        if not values:
            raise ValueError("Functional parameter list must contain at least one value")
        return np.asarray([float(value) for value in values], dtype=float)
    return None


def local_variance_consistency_bands(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    weights: ArrayLike | None = None,
    y_grid: ArrayLike | None = None,
    functional: str = "cep",
    alpha: float | ArrayLike | None = None,
    density: float | ArrayLike | None = None,
) -> np.ndarray:
    """Estimate local influence-function variances for simple consistency bands."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    input_was_1d = y_true_arr.ndim == 1
    if y_true_arr.ndim == 1:
        y_true_2d = y_true_arr.reshape(-1, 1)
        y_pred_2d = y_pred_arr.reshape(-1, 1)
    elif y_true_arr.ndim == 2:
        y_true_2d = y_true_arr
        y_pred_2d = y_pred_arr
    else:
        raise ValueError("y_true and y_pred must be 1D or 2D arrays")

    if weights is None:
        weights_2d = np.ones_like(y_true_2d, dtype=float)
    else:
        weights_arr = np.asarray(weights, dtype=float)
        if weights_arr.ndim == 1 and y_true_2d.shape[1] > 1:
            weights_2d = np.repeat(weights_arr[:, None], y_true_2d.shape[1], axis=1)
        elif weights_arr.ndim == 1:
            weights_2d = weights_arr.reshape(-1, 1)
        else:
            weights_2d = weights_arr
        if weights_2d.shape != y_true_2d.shape:
            raise ValueError("weights must have the same shape as y_true and y_pred")
    if np.any(weights_2d < 0):
        raise ValueError("weights must be non-negative")

    functional_name = functional.lower().split("@", maxsplit=1)[0]
    parsed_alpha = _parse_functional_numeric_list(functional, "alpha")
    if alpha is None and parsed_alpha is not None:
        alpha = parsed_alpha

    n_cols = y_true_2d.shape[1]
    if alpha is None:
        alpha_arr = np.full(n_cols, 0.5)
    else:
        alpha_arr = np.asarray(alpha, dtype=float).reshape(-1)
        if alpha_arr.size == 1:
            alpha_arr = np.repeat(alpha_arr, n_cols)
        if alpha_arr.size != n_cols:
            raise ValueError("alpha must be scalar or have one value per column")

    if density is None:
        density_arr = np.ones(n_cols, dtype=float)
    else:
        density_arr = np.asarray(density, dtype=float).reshape(-1)
        if density_arr.size == 1:
            density_arr = np.repeat(density_arr, n_cols)
        if density_arr.size != n_cols:
            raise ValueError("density must be scalar or have one value per column")
        if np.any(density_arr <= 0):
            raise ValueError("density must be positive")

    out = np.zeros_like(y_true_2d, dtype=float)
    for col in range(n_cols):
        group_values = (
            np.asarray(y_grid, dtype=float)[:, col]
            if y_grid is not None and np.asarray(y_grid).ndim == 2
            else y_pred_2d[:, col]
        )
        for group in np.unique(group_values):
            idx = group_values == group
            w = weights_2d[idx, col]
            if np.sum(w) <= 0:
                continue
            if functional_name in {"cep", "threshold"}:
                z = y_pred_2d[idx, col]
                variance = np.mean(z * (1.0 - z) * (w / np.mean(w)) ** 2)
            elif functional_name == "quantile":
                phi = (
                    alpha_arr[col] - (y_true_2d[idx, col] <= y_pred_2d[idx, col]).astype(float)
                ) / density_arr[col]
                variance = np.mean(((w / np.mean(w)) * phi) ** 2)
            elif functional_name in {"mean", "expectation"}:
                centered = y_true_2d[idx, col] - np.average(y_true_2d[idx, col], weights=w)
                variance = np.average(centered**2, weights=w)
            else:
                raise NotImplementedError(
                    f"Local variance for functional '{functional}' is not implemented."
                )
            out[idx, col] = variance

    return out[:, 0] if input_was_1d else out


def _asymptotic_consistency_bands_1d_cep(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray | None = None,
    confidence: float = 0.90,
    simultanous: bool = True,
    mode: Literal["auto", "discrete", "continuous"] = "auto",
    grid_size: int = 10,
    bandwidth: float | None = None,
):

    n = len(y_true)
    alpha = 1.0 - confidence

    lower_bound = np.full(n, np.nan, dtype=float)
    upper_bound = np.full(n, np.nan, dtype=float)

    unique_pred = np.unique(y_pred)
    n_unique = unique_pred.size

    if mode == "auto":
        use_discrete_asymptotics = n_unique == 1 or n >= 8 * n_unique**2
    elif mode == "discrete":
        use_discrete_asymptotics = True
    elif mode == "continuous":
        use_discrete_asymptotics = False
    else:
        raise ValueError("mode must be 'auto', 'discrete', or 'continuous'")

    if use_discrete_asymptotics:

        if simultanous:
            crit = norm.ppf(1.0 - alpha / (2.0 * n_unique))
        else:
            crit = norm.ppf(1.0 - alpha / 2.0)

        for z_k in unique_pred:
            idx = np.where(y_pred == z_k)[0]
            n_k = len(idx)

            w_k = weights[idx]
            y_k = y_true[idx]

            mean_w_k = np.mean(w_k)

            if mean_w_k <= 0:
                continue

            # CEP influence function under the calibration null:
            # phi(Y; P_k) = Y - z_k.
            phi_k = y_k - z_k

            # Estimate tau_{0,H,k}^2.
            tau2_k = np.mean(((w_k / mean_w_k) * phi_k) ** 2)

            # Discrete support: root-n_k normal scaling.
            se_k = np.sqrt(tau2_k / n_k)

            lower_bound[idx] = z_k - crit * se_k
            upper_bound[idx] = z_k + crit * se_k

        lower_bound = np.clip(lower_bound, 0.0, 1.0)
        upper_bound = np.clip(upper_bound, 0.0, 1.0)

        return lower_bound, upper_bound

    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")

    if n_unique < grid_size:
        raise ValueError(
            "Not enough unique forecast values to construct " f"a grid of size {grid_size}."
        )

    # Force inclusion of empirical minimum and maximum forecast values.
    x_grid = [unique_pred[0], unique_pred[-1]]

    if grid_size > 2:
        middle_candidates = unique_pred[1:-1]

        probs = np.linspace(0.0, 1.0, grid_size)[1:-1]
        middle_targets = np.quantile(y_pred, probs)

        for target in middle_targets:
            available = np.setdiff1d(
                middle_candidates,
                np.asarray(x_grid),
                assume_unique=True,
            )

            if available.size == 0:
                break

            chosen = available[np.argmin(np.abs(available - target))]
            x_grid.append(chosen)

    x_grid = np.sort(np.asarray(x_grid, dtype=float))

    if x_grid.size != grid_size:
        raise ValueError("Could not construct the requested number of unique grid points.")

    if simultanous:
        # Bonferroni over the fixed grid.
        crit = chernoff_ppf(1.0 - alpha / (2.0 * len(x_grid)))
    else:
        crit = chernoff_ppf(1.0 - alpha / 2.0)

    if bandwidth is None:
        kde_y_pred = gaussian_kde(y_pred)  # unweighted density of issued forecasts X
        bandwidth = float(np.sqrt(kde_y_pred.covariance[0, 0]))
    else:
        bandwidth = float(bandwidth)
        kde_y_pred = gaussian_kde(
            y_pred,
            bw_method=bandwidth / np.std(y_pred, ddof=1),
        )

    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be positive")

    lower_grid = np.full(len(x_grid), np.nan, dtype=float)
    upper_grid = np.full(len(x_grid), np.nan, dtype=float)

    for grid_idx, x0 in enumerate(x_grid):
        # Unweighted estimate of f_X(x0).
        density_x0 = max(
            float(kde_y_pred(np.asarray([x0]))[0]),
            np.finfo(float).tiny,
        )

        # Use the same bandwidth for local smoothing of the weighted IF variance.
        kernel_values = norm.pdf((y_pred - x0) / bandwidth) / bandwidth
        kernel_sum = np.sum(kernel_values)

        if kernel_sum <= 0:
            continue

        # Estimate E[W | X=x0].
        mean_w_x0 = np.sum(kernel_values * weights) / kernel_sum

        if mean_w_x0 <= 0:
            continue

        # CEP influence function under the calibration null:
        # phi(Y; P_x0) = Y - x0.
        phi_x0 = y_true - x0

        # Estimate tau_{0,H}^2(x0).
        tau2_x0 = np.sum(kernel_values * ((weights / mean_w_x0) * phi_x0) ** 2) / kernel_sum

        # Continuous support: cube-root Chernoff scaling.
        scale_x0 = (tau2_x0 / (2.0 * n * density_x0)) ** (1.0 / 3.0)

        lo = x0 - crit * scale_x0
        hi = x0 + crit * scale_x0

        lower_grid[grid_idx] = lo
        upper_grid[grid_idx] = hi

    # Clip only the grid bands.
    lower_grid = np.clip(lower_grid, 0.0, 1.0)
    upper_grid = np.clip(upper_grid, 0.0, 1.0)

    if grid_size < n_unique:
        # Interpolate only inside the selected interior grid range.
        # Outside this range, keep NaN to avoid artificial edge bands.
        inside = (y_pred >= x_grid[0]) & (y_pred <= x_grid[-1])

        valid = np.isfinite(lower_grid) & np.isfinite(upper_grid)

        if np.sum(valid) < 2:
            raise ValueError("Not enough valid grid bands for interpolation.")

        lower_bound[inside] = np.interp(
            y_pred[inside],
            x_grid[valid],
            lower_grid[valid],
        )
        upper_bound[inside] = np.interp(
            y_pred[inside],
            x_grid[valid],
            upper_grid[valid],
        )
    else:
        for x0, lo, hi in zip(x_grid, lower_grid, upper_grid):
            idx = np.where(y_pred == x0)[0]
            lower_bound[idx] = lo
            upper_bound[idx] = hi

    return lower_bound, upper_bound


def _asymptotic_consistency_bands_1d_quantile(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray | None = None,
    quantile_level: float = 0.5,
    confidence: float = 0.90,
    simultanous: bool = True,
    mode: Literal["auto", "discrete", "continuous"] = "auto",
    grid_size: int = 10,
    bandwidth: float | None = None,
    outcome_bandwidth: float | None = None,
    density_floor: float = 1e-12,
):
    """
    Asymptotic consistency bands for a quantile reliability diagram.

    Args:
        y_true:
            Observed outcomes, e.g. event times.
        y_pred:
            Issued alpha-quantiles.
        weights:
            Optional IPCW/sample weights.
        quantile_level:
            Quantile level alpha. For the median use 0.5.
        confidence:
            Desired coverage level.
        simultanous:
            If True, use Bonferroni correction over support/grid points.
        mode:
            "discrete", "continuous", or "auto".
        grid_size:
            Number of grid points in the continuous finite-grid version.
        bandwidth:
            Bandwidth for smoothing over issued quantiles X.
        outcome_bandwidth:
            Bandwidth for estimating the conditional density of Y at the quantile.
        density_floor:
            Lower numerical bound for density estimates.

    returns:
        lower_bound, upper_bound
    """

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    if weights is None:
        weights = np.ones_like(y_true, dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)

    if weights.shape != y_true.shape:
        raise ValueError("weights must have the same shape as y_true")

    if np.any(weights < 0):
        raise ValueError("weights must be nonnegative")

    if not 0.0 < quantile_level < 1.0:
        raise ValueError("quantile_level must lie in (0, 1)")

    n = len(y_true)
    alpha = 1.0 - confidence

    lower_bound = np.full(n, np.nan, dtype=float)
    upper_bound = np.full(n, np.nan, dtype=float)

    unique_pred = np.unique(y_pred)
    n_unique = unique_pred.size

    if mode == "auto":
        use_discrete_asymptotics = n_unique == 1 or n >= 8 * n_unique**2
    elif mode == "discrete":
        use_discrete_asymptotics = True
    elif mode == "continuous":
        use_discrete_asymptotics = False
    else:
        raise ValueError("mode must be 'auto', 'discrete', or 'continuous'")

    # Outcome bandwidth used to estimate f_{P_x}(x).
    if outcome_bandwidth is None:
        try:
            kde_y_true = gaussian_kde(y_true, weights=weights)
            outcome_bandwidth = float(np.sqrt(kde_y_true.covariance[0, 0]))
        except Exception as exc:
            raise ValueError(
                "Could not estimate outcome_bandwidth automatically. "
                "Please provide outcome_bandwidth explicitly."
            ) from exc
    else:
        outcome_bandwidth = float(outcome_bandwidth)

    if not np.isfinite(outcome_bandwidth) or outcome_bandwidth <= 0:
        raise ValueError("outcome_bandwidth must be positive")

    if use_discrete_asymptotics:

        if simultanous:
            crit = norm.ppf(1.0 - alpha / (2.0 * n_unique))
        else:
            crit = norm.ppf(1.0 - alpha / 2.0)

        for z_k in unique_pred:
            idx = np.where(y_pred == z_k)[0]
            n_k = len(idx)

            w_k = weights[idx]
            y_k = y_true[idx]

            mean_w_k = np.mean(w_k)
            sum_w_k = np.sum(w_k)

            if mean_w_k <= 0 or sum_w_k <= 0:
                continue

            # Estimate f_{P_k}(z_k), the density of the latent outcome law
            # at the issued quantile z_k.
            kernel_y = norm.pdf((y_k - z_k) / outcome_bandwidth) / outcome_bandwidth
            density_y_zk = np.sum(w_k * kernel_y) / sum_w_k
            density_y_zk = max(float(density_y_zk), density_floor)

            # Quantile influence function under the calibration null:
            # phi(Y; P_k) = {alpha - 1(Y <= z_k)} / f_{P_k}(z_k).
            phi_k = (quantile_level - (y_k <= z_k).astype(float)) / density_y_zk

            # Estimate tau_{0,H,k}^2.
            tau2_k = np.mean(((w_k / mean_w_k) * phi_k) ** 2)

            # Discrete support: root-n_k normal scaling.
            se_k = np.sqrt(tau2_k / n_k)

            lower_bound[idx] = z_k - crit * se_k
            upper_bound[idx] = z_k + crit * se_k

        return lower_bound, upper_bound

    # Continuous finite-grid case.
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")

    if n_unique < grid_size:
        raise ValueError(
            "Not enough unique forecast values to construct " f"a grid of size {grid_size}."
        )

    # Force inclusion of empirical minimum and maximum issued quantiles.
    # These endpoint grid values are useful visually, but the Chernoff
    # approximation is formally an interior-point approximation.
    x_grid = [unique_pred[0], unique_pred[-1]]

    if grid_size > 2:
        middle_candidates = unique_pred[1:-1]

        probs = np.linspace(0.0, 1.0, grid_size)[1:-1]
        middle_targets = np.quantile(y_pred, probs)

        for target in middle_targets:
            available = np.setdiff1d(
                middle_candidates,
                np.asarray(x_grid),
                assume_unique=True,
            )

            if available.size == 0:
                break

            chosen = available[np.argmin(np.abs(available - target))]
            x_grid.append(chosen)

    x_grid = np.sort(np.asarray(x_grid, dtype=float))

    if x_grid.size != grid_size:
        raise ValueError("Could not construct the requested number of unique grid points.")

    if simultanous:
        # Bonferroni over the fixed grid.
        crit = chernoff_ppf(1.0 - alpha / (2.0 * len(x_grid)))
    else:
        crit = chernoff_ppf(1.0 - alpha / 2.0)

    if bandwidth is None:
        kde_y_pred = gaussian_kde(y_pred)  # unweighted density of issued quantiles X
        bandwidth = float(np.sqrt(kde_y_pred.covariance[0, 0]))
    else:
        bandwidth = float(bandwidth)
        sd_pred = np.std(y_pred, ddof=1)
        if not np.isfinite(sd_pred) or sd_pred <= 0:
            raise ValueError("Cannot use custom bandwidth because y_pred has no variation")
        kde_y_pred = gaussian_kde(
            y_pred,
            bw_method=bandwidth / sd_pred,
        )

    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be positive")

    lower_grid = np.full(len(x_grid), np.nan, dtype=float)
    upper_grid = np.full(len(x_grid), np.nan, dtype=float)

    for grid_idx, x0 in enumerate(x_grid):
        # Unweighted estimate of f_X(x0), the density of issued quantiles.
        density_x0 = max(
            float(kde_y_pred(np.asarray([x0]))[0]),
            density_floor,
        )

        # Kernel in issued-quantile space.
        kernel_x = norm.pdf((y_pred - x0) / bandwidth) / bandwidth
        kernel_x_sum = np.sum(kernel_x)

        if kernel_x_sum <= 0:
            continue

        # Estimate E[W | X=x0].
        mean_w_x0 = np.sum(kernel_x * weights) / kernel_x_sum

        if mean_w_x0 <= 0:
            continue

        # Estimate f_{P_x0}(x0), the conditional outcome density at the
        # target quantile x0, using the locally weighted empirical law.
        kernel_y_at_x0 = norm.pdf((y_true - x0) / outcome_bandwidth) / outcome_bandwidth

        denom_density = np.sum(kernel_x * weights)

        if denom_density <= 0:
            continue

        density_y_x0 = np.sum(kernel_x * weights * kernel_y_at_x0) / denom_density
        density_y_x0 = max(float(density_y_x0), density_floor)

        # Quantile influence function under the calibration null:
        # phi(Y; P_x0) = {alpha - 1(Y <= x0)} / f_{P_x0}(x0).
        phi_x0 = (quantile_level - (y_true <= x0).astype(float)) / density_y_x0

        # Estimate tau_{0,H}^2(x0).
        tau2_x0 = np.sum(kernel_x * ((weights / mean_w_x0) * phi_x0) ** 2) / kernel_x_sum

        # Continuous support: cube-root Chernoff scaling.
        scale_x0 = (tau2_x0 / (2.0 * n * density_x0)) ** (1.0 / 3.0)

        lo = x0 - crit * scale_x0
        hi = x0 + crit * scale_x0

        lower_grid[grid_idx] = lo
        upper_grid[grid_idx] = hi

    if grid_size < n_unique:
        valid = np.isfinite(lower_grid) & np.isfinite(upper_grid)

        if np.sum(valid) < 2:
            raise ValueError("Not enough valid grid bands for interpolation.")

        lower_bound = np.interp(
            y_pred,
            x_grid[valid],
            lower_grid[valid],
        )
        upper_bound = np.interp(
            y_pred,
            x_grid[valid],
            upper_grid[valid],
        )
    else:
        for x0, lo, hi in zip(x_grid, lower_grid, upper_grid):
            idx = np.where(y_pred == x0)[0]
            lower_bound[idx] = lo
            upper_bound[idx] = hi

    return lower_bound, upper_bound


def _honest_confidence_bands_1d_cep(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_cal: np.ndarray,
    weights: np.ndarray | None = None,
    confidence: float = 0.90,
    k: int | None = None,
):
    """
    Compute honest confidence bands for the CORP reliability diagram.

    Args:
        y_true (np.ndarray): True labels (n_samples,).
        y_pred (np.ndarray): Predicted probabilities (n_samples,).
        y_cal (np.ndarray): Calibrated probabilities (n_samples,).
        weights (np.ndarray | None): Weights assigned to individual samples. Default is None, which means equal weights for all samples.
        confidence (float): Confidence level for the confidence bands. Default is 0.90.
        k (int | None): Optional rounding resolution K. If None, use all unique-value intervals. If an integer, intervals are restricted to blocks of K-rounded x-values.

    Returns:
        lower_bound (np.ndarray): Lower bound of the confidence bands.
        upper_bound (np.ndarray): Upper bound of the confidence bands.
        isotonicity_violation (bool): True if there is an isotonicity violation in the confidence bands, False otherwise. Happens when we have crossing confidence bands.
    """
    alpha = 1 - confidence
    y_pred_sorted_idx = np.argsort(y_pred)
    y_pred_sorted = y_pred[y_pred_sorted_idx]
    y_true_sorted = y_true[y_pred_sorted_idx]
    y_cal_sorted = y_cal[y_pred_sorted_idx]
    weights_sorted = (
        weights[y_pred_sorted_idx] if weights is not None else np.ones_like(y_true_sorted)
    )
    y_pred_unique, tie_start, tie_counts = np.unique(
        y_pred_sorted, return_index=True, return_counts=True
    )
    tie_end = tie_start + tie_counts - 1
    tie_start_for_idx = np.empty_like(y_pred_sorted, dtype=int)
    tie_end_for_idx = np.empty_like(y_pred_sorted, dtype=int)
    for s, e in zip(tie_start, tie_end):
        tie_start_for_idx[s : e + 1] = s
        tie_end_for_idx[s : e + 1] = e

    # Interval family J. If k is None, this is the full Dimitriadis et al. unique-value interval family. If k is an integer, we restrict to blocks of K-rounded x-values.
    if k is None:
        block_starts = tie_start
        block_ends = tie_end
    else:
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        # y_pred_sorted = 1 is assigned to cell k (the last cell); other values fall into 0,...,k.
        cells = np.floor(np.clip(y_pred_sorted, 0, 1) * k).astype(int)
        cells = np.minimum(cells, k)  # ensure that y_pred_sorted=1 is assigned to cell k

        _, cell_starts, cell_counts = np.unique(cells, return_index=True, return_counts=True)
        block_starts = cell_starts
        block_ends = cell_starts + cell_counts - 1

    num_blocks = len(block_starts)
    num_intervals = num_blocks * (num_blocks + 1) // 2
    if num_intervals == 0:
        return np.zeros_like(y_pred), np.ones_like(y_pred), False

    # Two-sided union bound over all lower and upper interval events.
    delta = alpha / (2 * num_intervals)
    log_term = np.log(1 / delta)

    prefix_w = np.concatenate((np.zeros(1), np.cumsum(weights_sorted)))  # prefix sum of weights
    prefix_w2 = np.concatenate(
        (np.zeros(1), np.cumsum(weights_sorted**2))
    )  # prefix sum of weights squared
    prefix_wy = np.concatenate(
        (np.zeros(1), np.cumsum(weights_sorted * y_true_sorted))
    )  # prefix sum of weights * y_true

    # Candidate upper bounds are indexed by the last observation they cover.
    # Candidate lower bounds are indexed by the first observation they cover.
    upper_at_cover_end = np.ones_like(y_pred_sorted)
    lower_at_cover_start = np.zeros_like(y_pred_sorted)

    for a, j in enumerate(block_starts):
        for b in range(a, num_blocks):
            l = block_ends[b]

            W = prefix_w[l + 1] - prefix_w[j]  # sum of weights in the interval [j, l]
            W2 = prefix_w2[l + 1] - prefix_w2[j]  # sum of weights squared in the interval [j, l]
            WY = prefix_wy[l + 1] - prefix_wy[j]  # sum of weights * y_true in the interval [j, l]

            if W <= 0:
                continue  # skip empty intervals

            weighted_mean = WY / W
            n_eff = (W * W) / W2  # effective sample size

            radius = np.sqrt(log_term / (2 * n_eff))

            upper_jl = min(1.0, weighted_mean + radius)
            lower_jl = max(0.0, weighted_mean - radius)

            # Upper bound from an interval starting at j covers all x_i <= x_j, so we update the candidate upper bound for the last observation in the interval.
            upper_cover_end = tie_end_for_idx[j]
            upper_at_cover_end[upper_cover_end] = min(upper_at_cover_end[upper_cover_end], upper_jl)

            # Lower bound from an interval ending at l covers all x_i >= x_l, so we update the candidate lower bound for the first observation in the interval.
            lower_cover_start = tie_start_for_idx[l]
            lower_at_cover_start[lower_cover_start] = max(
                lower_at_cover_start[lower_cover_start], lower_jl
            )

    upper = np.minimum.accumulate(upper_at_cover_end[::-1])[::-1]
    lower = np.maximum.accumulate(lower_at_cover_start)

    # Check for isotonicity violations in the confidence bands and adjust for violations. This can happen when we have crossing confidence bands.
    isotonicity_violation = bool(np.any(lower > upper))
    lower = np.minimum(lower, y_cal_sorted)
    upper = np.maximum(upper, y_cal_sorted)

    return lower, upper, isotonicity_violation


def _honest_confidence_bands_1d_quantile(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_cal: np.ndarray,
    weights: np.ndarray | None = None,
    quantile_level: float = 0.5,
    confidence: float = 0.90,
    k: int | None = None,
):
    """
    Compute honest confidence bands for an isotonic quantile reliability diagram.

    Args:
        y_true (np.ndarray): Observed outcomes (n_samples,).
        y_pred (np.ndarray): Predicted quantiles (n_samples,).
        y_cal (np.ndarray): Calibrated quantiles (n_samples,).
        weights (np.ndarray | None): Optional weights. If None or constant, the
            construction matches the unweighted Dümbgen--Lüthi style band. If
            nonconstant, a weighted effective-sample-size analogue is used.
        quantile_level (float): Quantile level gamma in (0, 1).
        confidence (float): Confidence level. Default is 0.90.
        k (int | None): Optional binning resolution for forecast values. If None,
            use all unique forecast-value intervals. If an integer, restrict
            intervals to blocks of k cells over the observed y_pred range.

    Returns:
        lower_bound (np.ndarray): Lower confidence bound.
        upper_bound (np.ndarray): Upper confidence bound.
        isotonicity_violation (bool): True if lower > upper before adjustment.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_cal = np.asarray(y_cal, dtype=float)

    if y_true.shape != y_pred.shape or y_true.shape != y_cal.shape:
        raise ValueError("y_true, y_pred, and y_cal must have the same shape")

    if y_true.ndim != 1:
        raise ValueError("Only one-dimensional arrays are supported")

    if not 0.0 < quantile_level < 1.0:
        raise ValueError("quantile_level must lie in (0, 1)")

    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0, 1)")

    if weights is None:
        weights = np.ones_like(y_true, dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)

    if weights.shape != y_true.shape:
        raise ValueError("weights must have the same shape as y_true")

    if np.any(weights < 0):
        raise ValueError("weights must be nonnegative")

    alpha = 1.0 - confidence

    y_pred_sorted_idx = np.argsort(y_pred)
    y_pred_sorted = y_pred[y_pred_sorted_idx]
    y_true_sorted = y_true[y_pred_sorted_idx]
    y_cal_sorted = y_cal[y_pred_sorted_idx]
    weights_sorted = weights[y_pred_sorted_idx]

    n = len(y_true_sorted)

    y_pred_unique, tie_start, tie_counts = np.unique(
        y_pred_sorted,
        return_index=True,
        return_counts=True,
    )
    tie_end = tie_start + tie_counts - 1

    tie_start_for_idx = np.empty_like(y_pred_sorted, dtype=int)
    tie_end_for_idx = np.empty_like(y_pred_sorted, dtype=int)

    for s, e in zip(tie_start, tie_end):
        tie_start_for_idx[s : e + 1] = s
        tie_end_for_idx[s : e + 1] = e

    # Interval family. If k is None, use all intervals with endpoints in
    # the unique forecast values. If k is an integer, restrict to coarser cells.
    if k is None:
        block_starts = tie_start
        block_ends = tie_end
    else:
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")

        x_min = y_pred_sorted[0]
        x_max = y_pred_sorted[-1]

        if x_max == x_min:
            cells = np.zeros_like(y_pred_sorted, dtype=int)
        else:
            scaled = (y_pred_sorted - x_min) / (x_max - x_min)
            cells = np.floor(np.clip(scaled, 0.0, 1.0) * k).astype(int)
            cells = np.minimum(cells, k - 1)

        _, cell_starts, cell_counts = np.unique(
            cells,
            return_index=True,
            return_counts=True,
        )
        block_starts = cell_starts
        block_ends = cell_starts + cell_counts - 1

    num_blocks = len(block_starts)
    num_intervals = num_blocks * (num_blocks + 1) // 2

    if num_intervals == 0:
        return (
            np.full_like(y_pred_sorted, -np.inf, dtype=float),
            np.full_like(y_pred_sorted, np.inf, dtype=float),
            False,
        )

    # Bonferroni critical probability for the binomial interval tests.
    # This corresponds to the simple union-bound version of the
    # Dümbgen--Lüthi construction.
    kappa = alpha / (2.0 * num_intervals)

    # Detect whether the exact unweighted construction applies.
    exact_unweighted = np.allclose(weights_sorted, weights_sorted[0])

    # Precompute unweighted binomial critical counts.
    c_lower = np.zeros(n + 1, dtype=int)
    c_upper = np.zeros(n + 1, dtype=int)

    for m in range(1, n + 1):
        c_lower[m] = int(binom.ppf(kappa, m, quantile_level))
        c_upper[m] = int(binom.ppf(kappa, m, 1.0 - quantile_level))

    upper_at_cover_end = np.full_like(y_pred_sorted, np.inf, dtype=float)
    lower_at_cover_start = np.full_like(y_pred_sorted, -np.inf, dtype=float)

    for a, j in enumerate(block_starts):
        for b in range(a, num_blocks):
            l = block_ends[b]

            y_interval = y_true_sorted[j : l + 1]
            w_interval = weights_sorted[j : l + 1]

            if y_interval.size == 0:
                continue

            if exact_unweighted:
                m = y_interval.size
                y_order = np.sort(y_interval)

                cl = c_lower[m]
                cu = c_upper[m]

                if cl <= 0:
                    lower_jl = -np.inf
                else:
                    lower_jl = y_order[cl - 1]

                if cu <= 0:
                    upper_jl = np.inf
                else:
                    upper_jl = y_order[m - cu]

            else:
                # Weighted analogue using effective sample size and
                # weighted order statistics. This is not the exact
                # finite-sample honest Dümbgen--Lüthi construction.
                W = np.sum(w_interval)
                W2 = np.sum(w_interval**2)

                if W <= 0 or W2 <= 0:
                    continue

                n_eff = (W * W) / W2
                m_eff = max(1, int(np.floor(n_eff)))

                cl = int(binom.ppf(kappa, m_eff, quantile_level))
                cu = int(binom.ppf(kappa, m_eff, 1.0 - quantile_level))

                order = np.argsort(y_interval)
                y_order = y_interval[order]
                w_order = w_interval[order]
                cum_w = np.cumsum(w_order)

                if cl <= 0:
                    lower_jl = -np.inf
                else:
                    lower_threshold = (cl / m_eff) * W
                    lower_idx = np.searchsorted(cum_w, lower_threshold, side="left")
                    lower_idx = min(lower_idx, y_order.size - 1)
                    lower_jl = y_order[lower_idx]

                if cu <= 0:
                    upper_jl = np.inf
                else:
                    upper_threshold = W - (cu / m_eff) * W
                    upper_idx = np.searchsorted(cum_w, upper_threshold, side="right")
                    upper_idx = min(upper_idx, y_order.size - 1)
                    upper_jl = y_order[upper_idx]

            # Upper bound from an interval starting at j covers all x_i <= min(B).
            upper_cover_end = tie_end_for_idx[j]
            upper_at_cover_end[upper_cover_end] = min(
                upper_at_cover_end[upper_cover_end],
                upper_jl,
            )

            # Lower bound from an interval ending at l covers all x_i >= max(B).
            lower_cover_start = tie_start_for_idx[l]
            lower_at_cover_start[lower_cover_start] = max(
                lower_at_cover_start[lower_cover_start],
                lower_jl,
            )

    upper = np.minimum.accumulate(upper_at_cover_end[::-1])[::-1]
    lower = np.maximum.accumulate(lower_at_cover_start)

    isotonicity_violation = bool(np.any(lower > upper))

    # Ensure the fitted isotonic quantile curve lies inside the displayed band.
    lower = np.minimum(lower, y_cal_sorted)
    upper = np.maximum(upper, y_cal_sorted)

    return lower, upper, isotonicity_violation


def prepare_corp_rel_diagram_cep(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray | None = None,
    bands: str | None = None,
    k: int | None = None,
    asymptotic: bool | None = None,
    confidence: float = 0.90,
):
    """
    Prepare data for the CORP reliability diagram.

    Args:
        y_true (np.ndarray): True binary labels (0 or 1).
        y_pred (np.ndarray): Predicted probabilities.
        weights (np.ndarray | None, optional): Weights assigned to individual samples.
        bands (str | None, optional): Possible values are 'consistency' or 'confidence'. If 'constistency', then consitency bands are computed, which assume that the forecast is calibrated, so the bands are positioned around the diagonal. If 'confidence', then confidence bands are computed which cluster around the CORP estimate and follow the frequentist confidence interval. If None, no bands are computed.
        k (int | None, optional): Optional rounding resolution K. If None, use all unique-value intervals. If an integer, intervals are restricted to blocks of K-rounded x-values.
        asymptotic (bool | None, optional): If True, use asymptotic theory to compute the bands. If False, use resampling. If None, it is determined based on the size of the data.
        confidence (float, optional): Confidence level for the confidence bands. Default is 0.90.

    Returns:
        dict: A dictionary containing
            y_pred (np.ndarray): Sorted predicted probabilities.
            y_cal (np.ndarray): Corresponding calibrated probabilities.
            y_true': Corresponding true labels.
            consistency (dict | None): Optional if specified bands, return as dict with keys lower and upper.
            confidence (dict | None):  Optional if specified bands, return as dict with keys lower and upper.

    Sources:
        [1] T. Dimitriadis, T. Gneiting, and A. I. Jordan, “Stable reliability diagrams for probabilistic classifiers,” Proceedings of the National Academy of Sciences, vol. 118, no. 8, p. e2016191118, Feb. 2021, doi: 10.1073/pnas.2016191118.
        [2] T. Dimitriadis, L. Dümbgen, A. Henzi, M. Puke, and J. Ziegel, “Honest calibration assessment for binary outcome predictions,” Biometrika, vol. 110, pp. 663–680, 2023.

    """
    if not isinstance(y_true, np.ndarray) or y_true.ndim not in (1, 2):
        raise ValueError("y_true must be a 1D or 2D numpy array")
    if not isinstance(y_pred, np.ndarray) or y_pred.ndim not in (1, 2):
        raise ValueError("y_pred must be a 1D or 2D numpy array")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if np.any(y_pred < 0) or np.any(y_pred > 1):
        raise ValueError("y_pred must be in the range [0, 1]")
    if np.any(np.isnan(y_true)) or np.any(np.isnan(y_pred)):
        raise ValueError("y_true and y_pred must not contain NaN values")
    if weights is not None:
        if not isinstance(weights, np.ndarray) or weights.ndim not in (1, 2):
            raise ValueError("weights must be 1D or 2D numpy array")
        if y_true.shape != weights.shape:
            raise ValueError("y_true, y_pred, and weights must have the same shape")
    else:
        weights = np.ones_like(y_true)

    input_was_1d = y_pred.ndim == 1
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)
        y_true = y_true.reshape(-1, 1)
        weights = weights.reshape(-1, 1)  # type: ignore[union-attr]

    y_pred_sort_idx = np.argsort(y_pred, axis=0)
    y_pred = np.take_along_axis(y_pred, y_pred_sort_idx, axis=0).copy()
    y_true = np.take_along_axis(y_true, y_pred_sort_idx, axis=0).copy()
    weights = np.take_along_axis(weights, y_pred_sort_idx, axis=0).copy()  # type: ignore[arg-type]

    iso_reg = [IsotonicRegression(y_min=0, y_max=1) for _ in range(y_pred.shape[1])]
    y_cal = np.column_stack(
        [
            iso_reg[i].fit_transform(y_pred[:, i], y_true[:, i], sample_weight=weights[:, i])
            for i in range(y_pred.shape[1])
        ]
    )

    if bands is not None:
        lower_bound = np.zeros((len(y_pred), y_pred.shape[1]))
        upper_bound = np.zeros((len(y_pred), y_pred.shape[1]))
        for idx_tresh in range(y_pred.shape[1]):
            if bands == "consistency":
                n = len(y_true[:, idx_tresh])
                n_unique = np.unique(y_pred[:, idx_tresh]).size

                if asymptotic is None:
                    asymptotic = not ((n <= 1000) or (n <= 5000 and n <= 50 * n_unique))
                if not asymptotic:
                    lower, upper, _ = _honest_confidence_bands_1d_cep(
                        y_true=y_pred[:, idx_tresh],
                        y_pred=y_pred[:, idx_tresh],
                        y_cal=y_pred[:, idx_tresh],
                        weights=weights[:, idx_tresh],
                        confidence=confidence,
                        k=k,
                    )
                    lower_bound[:, idx_tresh] = lower
                    upper_bound[:, idx_tresh] = upper
                # we rely on asymptotic theory to compute the consistency bands
                else:
                    lower, upper = _asymptotic_consistency_bands_1d_cep(
                        y_true=y_true[:, idx_tresh],
                        y_pred=y_pred[:, idx_tresh],
                        weights=weights[:, idx_tresh],
                        confidence=confidence,
                    )
                    lower_bound[:, idx_tresh] = lower
                    upper_bound[:, idx_tresh] = upper

            elif bands == "confidence":
                if asymptotic:
                    # we use the asymptotic distribution to compute the confidence bands
                    raise NotImplementedError(
                        "Confidence bands using asymptotic theory are not implemented yet."
                    )
                else:
                    lower, upper, isotonicity_violation = _honest_confidence_bands_1d_cep(
                        y_true[:, idx_tresh],
                        y_pred[:, idx_tresh],
                        y_cal[:, idx_tresh],
                        weights[:, idx_tresh],
                        confidence=confidence,
                        k=k,
                    )
                    lower_bound[:, idx_tresh] = lower
                    upper_bound[:, idx_tresh] = upper
            else:
                raise ValueError(f"bands must be either 'consistency' or 'confidence', got {bands}")

    if input_was_1d:
        y_pred_out = y_pred[:, 0]
        y_cal_out = y_cal[:, 0]
        y_true_out = y_true[:, 0]
        weights_out = weights[:, 0]
        if bands is not None:
            lower_bound = lower_bound[:, 0]
            upper_bound = upper_bound[:, 0]
    else:
        y_pred_out = y_pred
        y_cal_out = y_cal
        y_true_out = y_true
        weights_out = weights

    return {
        "y_pred": y_pred_out,
        "y_cal": y_cal_out,
        "y_true": y_true_out,
        "weights": weights_out,
        "calibrated": y_cal_out,
        "functional": "cep",
        "x_label": "Forecast probability",
        "y_label": "CEP",
        "consistency": (
            {"lower": np.clip(lower_bound, 0, 1), "upper": np.clip(upper_bound, 0, 1)}
            if bands == "consistency"
            else None
        ),
        "confidence": (
            {"lower": np.clip(lower_bound, 0, 1), "upper": np.clip(upper_bound, 0, 1)}
            if bands == "confidence"
            else None
        ),
    }


def prepare_corp_rel_diagram_quantile(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    weights: ArrayLike | None = None,
    bands: str | None = None,
    alpha: float | ArrayLike = 0.5,
    k: int | None = None,
    asymptotic: bool | None = None,
    confidence: float = 0.90,
) -> dict:
    """Prepare a CORP reliability diagram for issued quantile forecasts."""
    y_pred = np.asarray(y_pred, dtype=float)
    if y_pred.ndim == 3 and y_pred.shape[-1] == 2:
        raise ValueError(
            "prepare_corp_rel_diagram_quantile expects issued quantile forecasts in y_pred, "
            "not CDF curves."
        )
    if y_pred.ndim not in (1, 2):
        raise ValueError("y_pred must be a 1D or 2D array of issued quantile forecasts")
    if np.any(~np.isfinite(y_pred)):
        raise ValueError("y_pred must contain only finite values")

    input_was_1d = y_pred.ndim == 1
    if input_was_1d:
        y_pred = y_pred.reshape(-1, 1)

    n_samples, n_quantiles = y_pred.shape
    alpha_arr = _alpha_array(alpha)
    if alpha_arr.size != n_quantiles:
        raise ValueError(
            f"alpha must have one value per quantile forecast column; got "
            f"{alpha_arr.size} alpha values for {n_quantiles} columns"
        )

    y_true = np.asarray(y_true, dtype=float)
    if y_true.ndim == 1:
        if y_true.shape[0] != n_samples:
            raise ValueError("y_true and y_pred must have the same number of samples")
        y_true = np.repeat(y_true[:, None], n_quantiles, axis=1)
    elif y_true.ndim == 2:
        if y_true.shape == (n_samples, 1) and n_quantiles > 1:
            y_true = np.repeat(y_true, n_quantiles, axis=1)
        elif y_true.shape != y_pred.shape:
            raise ValueError("2D y_true must have the same shape as y_pred")
    else:
        raise ValueError("y_true must be a 1D or 2D array")
    if np.any(~np.isfinite(y_true)):
        raise ValueError("y_true must contain only finite values")

    if weights is None:
        weights_arr = np.ones_like(y_pred, dtype=float)
    else:
        weights_arr = np.asarray(weights, dtype=float)
        if weights_arr.ndim == 1:
            if weights_arr.shape[0] != n_samples:
                raise ValueError("weights must have the same number of samples as y_pred")
            if n_quantiles > 1:
                raise ValueError(
                    "For multiple quantile levels, weights must have shape "
                    "(n_samples, n_quantiles)"
                )
            weights_arr = weights_arr.reshape(-1, 1)
        elif weights_arr.ndim == 2:
            if weights_arr.shape != y_pred.shape:
                raise ValueError("2D weights must have the same shape as y_pred")
        else:
            raise ValueError("weights must be a 1D or 2D array")
    if np.any(~np.isfinite(weights_arr)) or np.any(weights_arr < 0):
        raise ValueError("weights must contain only finite non-negative values")
    if np.any(np.sum(weights_arr, axis=0) <= 0):
        raise ValueError("Each quantile forecast column must have positive total weight")

    y_pred_sort_idx = np.argsort(y_pred, axis=0, kind="mergesort")
    y_pred_sorted = np.take_along_axis(y_pred, y_pred_sort_idx, axis=0).copy()
    y_true_sorted = np.take_along_axis(y_true, y_pred_sort_idx, axis=0).copy()
    weights_sorted = np.take_along_axis(weights_arr, y_pred_sort_idx, axis=0).copy()

    y_cal = np.column_stack(
        [
            _isotonic_quantile_pava_1d(
                y_true_sorted[:, idx],
                y_pred_sorted[:, idx],
                weights_sorted[:, idx],
                float(alpha_arr[idx]),
            )
            for idx in range(n_quantiles)
        ]
    )

    lower_bound = np.empty_like(y_cal)
    upper_bound = np.empty_like(y_cal)
    if bands is not None:
        for idx in range(n_quantiles):
            if bands == "confidence":
                if asymptotic:
                    raise NotImplementedError(
                        "Asymptotic quantile confidence bands are not implemented yet."
                    )
                lower, upper, _ = _honest_confidence_bands_1d_quantile(
                    y_true=y_true_sorted[:, idx],
                    y_pred=y_pred_sorted[:, idx],
                    y_cal=y_cal[:, idx],
                    weights=weights_sorted[:, idx],
                    quantile_level=float(alpha_arr[idx]),
                    confidence=confidence,
                    k=k,
                )
            elif bands == "consistency":
                lower, upper = _asymptotic_consistency_bands_1d_quantile(
                    y_true=y_true_sorted[:, idx],
                    y_pred=y_pred_sorted[:, idx],
                    weights=weights_sorted[:, idx],
                    quantile_level=float(alpha_arr[idx]),
                    confidence=confidence,
                )
            else:
                raise ValueError(f"bands must be either 'consistency' or 'confidence', got {bands}")
            lower_bound[:, idx] = lower
            upper_bound[:, idx] = upper

    if input_was_1d:
        y_pred_out = y_pred_sorted[:, 0]
        y_cal_out = y_cal[:, 0]
        y_true_out = y_true_sorted[:, 0]
        weights_out = weights_sorted[:, 0]
        alpha_out: float | np.ndarray = float(alpha_arr[0])
        if bands is not None:
            lower_bound = lower_bound[:, 0]
            upper_bound = upper_bound[:, 0]
    else:
        y_pred_out = y_pred_sorted
        y_cal_out = y_cal
        y_true_out = y_true_sorted
        weights_out = weights_sorted
        alpha_out = alpha_arr

    return {
        "y_pred": y_pred_out,
        "y_cal": y_cal_out,
        "y_true": y_true_out,
        "weights": weights_out,
        "calibrated": y_cal_out,
        "functional": "quantile",
        "alpha": alpha_out,
        "x_label": "Forecast quantile",
        "y_label": "Calibrated quantile",
        "consistency": (
            {"lower": lower_bound, "upper": upper_bound} if bands == "consistency" else None
        ),
        "confidence": (
            {"lower": lower_bound, "upper": upper_bound} if bands == "confidence" else None
        ),
    }


def _prepare_corp_rel_diagram_quantile_precomputed(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_cal: ArrayLike,
    weights: ArrayLike | None = None,
    bands: str | None = None,
    alpha: float | ArrayLike = 0.5,
    k: int | None = None,
    asymptotic: bool | None = None,
    confidence: float = 0.90,
) -> dict:
    y_pred_arr = np.asarray(y_pred, dtype=float)
    y_cal_arr = np.asarray(y_cal, dtype=float)
    if y_pred_arr.ndim not in (1, 2):
        raise ValueError("y_pred must be a 1D or 2D array of issued quantile forecasts")
    if y_pred_arr.shape != y_cal_arr.shape:
        raise ValueError("y_pred and y_cal must have the same shape")
    if np.any(~np.isfinite(y_pred_arr)) or np.any(~np.isfinite(y_cal_arr)):
        raise ValueError("y_pred and y_cal must contain only finite values")

    input_was_1d = y_pred_arr.ndim == 1
    if input_was_1d:
        y_pred_arr = y_pred_arr.reshape(-1, 1)
        y_cal_arr = y_cal_arr.reshape(-1, 1)

    n_samples, n_quantiles = y_pred_arr.shape
    alpha_arr = _alpha_array(alpha)
    if alpha_arr.size != n_quantiles:
        raise ValueError(
            f"alpha must have one value per quantile forecast column; got "
            f"{alpha_arr.size} alpha values for {n_quantiles} columns"
        )

    y_true_arr = np.asarray(y_true, dtype=float)
    if y_true_arr.ndim == 1:
        if y_true_arr.shape[0] != n_samples:
            raise ValueError("y_true and y_pred must have the same number of samples")
        y_true_arr = np.repeat(y_true_arr[:, None], n_quantiles, axis=1)
    elif y_true_arr.ndim == 2:
        if y_true_arr.shape == (n_samples, 1) and n_quantiles > 1:
            y_true_arr = np.repeat(y_true_arr, n_quantiles, axis=1)
        elif y_true_arr.shape != y_pred_arr.shape:
            raise ValueError("2D y_true must have the same shape as y_pred")
    else:
        raise ValueError("y_true must be a 1D or 2D array")
    if np.any(~np.isfinite(y_true_arr)):
        raise ValueError("y_true must contain only finite values")

    if weights is None:
        weights_arr = np.ones_like(y_pred_arr, dtype=float)
    else:
        weights_arr = np.asarray(weights, dtype=float)
        if weights_arr.ndim == 1:
            if weights_arr.shape[0] != n_samples:
                raise ValueError("weights must have the same number of samples as y_pred")
            if n_quantiles > 1:
                raise ValueError(
                    "For multiple quantile levels, weights must have shape "
                    "(n_samples, n_quantiles)"
                )
            weights_arr = weights_arr.reshape(-1, 1)
        elif weights_arr.ndim == 2:
            if weights_arr.shape != y_pred_arr.shape:
                raise ValueError("2D weights must have the same shape as y_pred")
        else:
            raise ValueError("weights must be a 1D or 2D array")
    if np.any(~np.isfinite(weights_arr)) or np.any(weights_arr < 0):
        raise ValueError("weights must contain only finite non-negative values")
    if np.any(np.sum(weights_arr, axis=0) <= 0):
        raise ValueError("Each quantile forecast column must have positive total weight")

    y_pred_sort_idx = np.argsort(y_pred_arr, axis=0, kind="mergesort")
    y_pred_sorted = np.take_along_axis(y_pred_arr, y_pred_sort_idx, axis=0).copy()
    y_cal_sorted = np.take_along_axis(y_cal_arr, y_pred_sort_idx, axis=0).copy()
    y_true_sorted = np.take_along_axis(y_true_arr, y_pred_sort_idx, axis=0).copy()
    weights_sorted = np.take_along_axis(weights_arr, y_pred_sort_idx, axis=0).copy()

    lower_bound = np.empty_like(y_cal_sorted)
    upper_bound = np.empty_like(y_cal_sorted)
    if bands is not None:
        for idx in range(n_quantiles):
            if bands == "confidence":
                if asymptotic:
                    raise NotImplementedError(
                        "Asymptotic quantile confidence bands are not implemented yet."
                    )
                lower, upper, _ = _honest_confidence_bands_1d_quantile(
                    y_true=y_true_sorted[:, idx],
                    y_pred=y_pred_sorted[:, idx],
                    y_cal=y_cal_sorted[:, idx],
                    weights=weights_sorted[:, idx],
                    quantile_level=float(alpha_arr[idx]),
                    confidence=confidence,
                    k=k,
                )
            elif bands == "consistency":
                lower, upper = _asymptotic_consistency_bands_1d_quantile(
                    y_true=y_true_sorted[:, idx],
                    y_pred=y_pred_sorted[:, idx],
                    weights=weights_sorted[:, idx],
                    quantile_level=float(alpha_arr[idx]),
                    confidence=confidence,
                )
            else:
                raise ValueError(f"bands must be either 'consistency' or 'confidence', got {bands}")
            lower_bound[:, idx] = lower
            upper_bound[:, idx] = upper

    if input_was_1d:
        y_pred_out = y_pred_sorted[:, 0]
        y_cal_out = y_cal_sorted[:, 0]
        y_true_out = y_true_sorted[:, 0]
        weights_out = weights_sorted[:, 0]
        alpha_out: float | np.ndarray = float(alpha_arr[0])
        if bands is not None:
            lower_bound = lower_bound[:, 0]
            upper_bound = upper_bound[:, 0]
    else:
        y_pred_out = y_pred_sorted
        y_cal_out = y_cal_sorted
        y_true_out = y_true_sorted
        weights_out = weights_sorted
        alpha_out = alpha_arr

    return {
        "y_pred": y_pred_out,
        "y_cal": y_cal_out,
        "y_true": y_true_out,
        "weights": weights_out,
        "calibrated": y_cal_out,
        "functional": "quantile",
        "alpha": alpha_out,
        "x_label": "Forecast quantile",
        "y_label": "Calibrated quantile",
        "consistency": (
            {"lower": lower_bound, "upper": upper_bound} if bands == "consistency" else None
        ),
        "confidence": (
            {"lower": lower_bound, "upper": upper_bound} if bands == "confidence" else None
        ),
    }


def prepare_corp_rel_diagram_restricted_moment(
    y_true: ArrayLike | None = None,
    *,
    y_pred_cdf: ArrayLike | list[ArrayLike] | None = None,
    event_time: ArrayLike | None = None,
    event: ArrayLike | None = None,
    y_pred_censoring_cdf: ArrayLike | list[ArrayLike] | None = None,
    censoring_survival_at_time: ArrayLike | None = None,
    censoring_survival: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    bands: str | None = None,
    tau: float | None = None,
    moment_order: float = 1.0,
    eps: float = 1e-8,
) -> dict:
    """Prepare a reliability diagram for RMST and restricted raw moments."""
    raise NotImplementedError("Restricted moment functional is not implemented yet.")


def corp_rel_diagram_binary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray | None = None,
    axs: Axes | list[Axes] | None = None,
    title: str = "",
    labels: list[str] | None = None,
    bands: str | None = "confidence",
    confidence: float = 0.90,
    asymptotic: bool = False,
    plot_prob_hist: bool = True,
    plot_cal_hist: bool = True,
    score: bool = True,
    k: int | None = None,
):
    """
    Plot/compute the CORP reliability diagram, with optional histograms of predicted probabilities and calibrated probabilities.

    Args:
        y_true (np.ndarray): True binary labels (0 or 1). (n_samples,) or (n_samples, n_thresholds)
        y_pred (np.ndarray): Predicted probabilities. (n_samples,) or (n_samples, n_thresholds)
        weights (np.ndarray | None, optional): Weights assigned to individual samples. If None, equal weights are used. (n_samples,) or (n_samples, n_thresholds)
        axs (matplotlib.axes.Axes | list[Axes], optional): Axes to plot on. If None, a new figure and axes will be created.
        title (str, optional): Title of the plot.
        labels (list[str], optional): Labels for the thresholds. If None, default labels will be used. (n_thresholds,)
        bands (str, optional): Possible values are 'consistency' or 'confidence'. If 'consistency', then consistency bands are computed, which assume that the forecast is calibrated, so the bands are positioned around the diagonal. If 'confidence', then confidence bands are computed which cluster around the CORP estimate and follow the frequentist confidence interval. If None, no bands are computed.
        confidence (float, optional): Confidence level for the confidence bands. Default is 0.90.
        plot_prob_hist (bool, optional): If True, plot histogram of predicted probabilities on the x-axis.
        plot_cal_hist (bool, optional): If True, plot histogram of calibrated probabilities (y_cal) on the y-axis.
        score (bool, optional): If True, compute the score decomposition for the reliability diagram.
        functional (str, optional): The functional to use for the reliability diagram. Default is "cep". Options are "cep" or "threshold" for the conditional event probability calibrated probabilities, "quantile" for quantile functionals, "expectile" for expectiles, and "moments" for moment functionals.
        asymptotic (bool, optional): If True, use asymptotic confidence bands. If False, use bootstrap confidence bands. Default is False.

    Returns:
        ax (matplotlib.axes.Axes, optional): Axes with the reliability diagram. If ax was None, a new figure and axes will be created and returned.

    Sources:
    [1] T. Dimitriadis, T. Gneiting, and A. I. Jordan, “Stable reliability diagrams for probabilistic classifiers,” Proceedings of the National Academy of Sciences, vol. 118, no. 8, p. e2016191118, Feb. 2021, doi: 10.1073/pnas.2016191118.
    """
    diagram = prepare_corp_rel_diagram_cep(
        y_true,
        y_pred,
        weights=weights,
        bands=bands,
        confidence=confidence,
        asymptotic=asymptotic,
        k=k,
    )
    diagram_y_pred = np.asarray(diagram["y_pred"])
    diagram_y_cal = np.asarray(diagram["y_cal"])
    diagram_y_true = np.asarray(diagram["y_true"])
    diagram_weights = np.asarray(diagram["weights"]) if diagram.get("weights") is not None else None

    if diagram_y_pred.ndim == 1:
        diagram_y_pred = diagram_y_pred.reshape(-1, 1)
        diagram_y_cal = diagram_y_cal.reshape(-1, 1)
        diagram_y_true = diagram_y_true.reshape(-1, 1)
        if diagram_weights is not None:
            diagram_weights = diagram_weights.reshape(-1, 1)

    n_diagrams = diagram_y_pred.shape[1]
    if labels is not None and len(labels) != n_diagrams:
        raise ValueError("labels must have one entry per reliability diagram")

    if axs is None:
        fig, axes_array = plt.subplots(
            figsize=(8 * n_diagrams, 8),
            ncols=n_diagrams,
            squeeze=False,
        )
        axes = axes_array.ravel().tolist()
    else:
        fig = None
        if isinstance(axs, Axes):
            axes = [axs]
        else:
            axes = np.ravel(np.asarray(axs, dtype=object)).tolist()
        if len(axes) != n_diagrams:
            raise ValueError("axs must contain one axis per reliability diagram")

    colors = list(TABLEAU_COLORS.values())

    # Optionally add axes for histograms
    ax_histx: list[Axes] = []
    ax_histy: list[Axes] = []
    if plot_prob_hist or plot_cal_hist:
        for idx, ax_i in enumerate(axes):
            divider = make_axes_locatable(ax_i)
            if plot_prob_hist:
                ax_histx.append(divider.append_axes("top", 1.0, pad=0.1, sharex=ax_i))
                plt.setp(ax_histx[idx].get_xticklabels(), visible=False)
                # Remove all spines except bottom (x-axis)
                for spine in ["left", "right", "top"]:
                    ax_histx[idx].spines[spine].set_visible(False)
            if plot_cal_hist:
                ax_histy.append(divider.append_axes("right", 1.0, pad=0.1, sharey=ax_i))
                plt.setp(ax_histy[idx].get_yticklabels(), visible=False)
                # Remove all spines except left (y-axis)
                for spine in ["right", "top", "bottom"]:
                    ax_histy[idx].spines[spine].set_visible(False)
    bins = len(diagram_y_pred) // 10 if len(diagram_y_pred) > 10 else 5

    # Main reliability diagram
    for i, ax_i in enumerate(axes):
        color = colors[i % len(colors)] if n_diagrams > 1 else "red"
        ax_i.plot(
            diagram_y_pred[:, i],
            diagram_y_cal[:, i],
            marker="o",
            linestyle="-",
            color=color,
            label=labels[i] if labels is not None else f"Threshold {i + 1}",
        )

    if diagram["consistency"] is not None:
        lower = np.asarray(diagram["consistency"]["lower"])
        upper = np.asarray(diagram["consistency"]["upper"])
        if lower.ndim == 1:
            lower = lower.reshape(-1, 1)
            upper = upper.reshape(-1, 1)
        for i, ax_i in enumerate(axes):
            color = colors[i % len(colors)] if n_diagrams > 1 else "blue"
            ax_i.fill_between(
                diagram_y_pred[:, i],
                lower[:, i],
                upper[:, i],
                color=color,
                alpha=0.2,
                label=f"Consistency bands ({labels[i] if labels is not None else f'Threshold {i + 1}'})",
            )
    elif diagram["confidence"] is not None:
        lower = np.asarray(diagram["confidence"]["lower"])
        upper = np.asarray(diagram["confidence"]["upper"])
        if lower.ndim == 1:
            lower = lower.reshape(-1, 1)
            upper = upper.reshape(-1, 1)
        for i, ax_i in enumerate(axes):
            color = colors[i % len(colors)] if n_diagrams > 1 else "blue"
            ax_i.fill_between(
                diagram_y_pred[:, i],
                lower[:, i],
                upper[:, i],
                color=color,
                alpha=0.2,
                label=f"Confidence bands ({labels[i] if labels is not None else f'Threshold {i + 1}'})",
            )
    for ax in axes:
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
        ax.legend()
        ax.set_xlabel("Forecast probability", fontweight="bold")
        ax.set_ylabel("CEP", fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True)

    # Plot histogram of predicted probabilities on x-axis
    if plot_prob_hist:
        for i, ax_histx_i in enumerate(ax_histx):
            ax_histx_i.hist(
                diagram_y_pred[:, i],
                bins=bins,
                range=(0, 1),
                color="gray",
                alpha=0.5,
                edgecolor="black",
            )
            ax_histx_i.set_yticks([])
            ax_histx_i.set_xlim(0, 1)
            ax_histx_i.grid(False)
        for i, ax_i in enumerate(axes):
            ax_i.axvline(
                np.mean(diagram_y_pred[:, i]),
                color="gray",
                linestyle="-",
                alpha=0.5,
                linewidth=3,
            )

    # Plot histogram of calibrated probabilities on y-axis
    if plot_cal_hist:
        for i, ax_histy_i in enumerate(ax_histy):
            ax_histy_i.hist(
                diagram_y_cal[:, i],
                bins=bins,
                range=(0, 1),
                orientation="horizontal",
                color="red",
                alpha=0.5,
                edgecolor="black",
            )
            ax_histy_i.set_xticks([])
            ax_histy_i.set_ylim(0, 1)
            ax_histy_i.grid(False)
        for i, ax_i in enumerate(axes):
            ax_i.axhline(
                np.mean(diagram_y_cal[:, i]),
                color="red",
                linestyle="-",
                alpha=0.5,
                linewidth=3,
            )

    if score:
        eps = np.finfo(float).eps
        for idx, ax in enumerate(axes):
            scores = score_decomposition_binary(
                diagram_y_true[:, idx],
                np.clip(diagram_y_pred[:, idx], eps, 1 - eps),
                np.clip(diagram_y_cal[:, idx], eps, 1 - eps),
                sample_weight=diagram_weights[:, idx] if diagram_weights is not None else None,
                score="brier",
            )
            # Show MCB, DSC, UNC with DSC in green
            ax.text(
                0.05,
                0.95,
                f"MCB: {scores['mcb']:.4f}\n",
                transform=ax.transAxes,
                fontsize=12,
                verticalalignment="top",
                bbox=dict(facecolor="none", edgecolor="none"),
                color="black",
            )
            ax.text(
                0.05,
                0.95 - 0.04,
                f"DSC: {scores['dsc']:.4f}",
                transform=ax.transAxes,
                fontsize=12,
                verticalalignment="top",
                bbox=dict(facecolor="none", edgecolor="none"),
                color="green",
            )
            ax.text(
                0.05,
                0.95 - 0.08,
                f"UNC: {scores['unc']:.4f}",
                transform=ax.transAxes,
                fontsize=12,
                verticalalignment="top",
                bbox=dict(facecolor="none", edgecolor="none"),
                color="black",
            )
    if plot_prob_hist:
        for ax_histx_i in ax_histx:
            ax_histx_i.set_title(title)
    else:
        for ax in axes:
            ax.set_title(title)
    if fig is not None:
        plt.show()
    return axes[0] if n_diagrams == 1 else axes


def corp_rel_diagram_quantile(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    weights: ArrayLike | None = None,
    axs: Axes | list[Axes] | None = None,
    title: str = "",
    labels: list[str] | None = None,
    bands: str | None = None,
    alpha: float | ArrayLike = 0.5,
    confidence: float = 0.90,
    asymptotic: bool | None = None,
    plot_pred_hist: bool = True,
    plot_cal_hist: bool = True,
    score: bool = False,
    k: int | None = None,
):
    """Plot a CORP reliability diagram for issued quantile forecasts."""
    diagram = prepare_corp_rel_diagram_quantile(
        y_true=y_true,
        y_pred=y_pred,
        weights=weights,
        bands=bands,
        alpha=alpha,
        confidence=confidence,
        asymptotic=asymptotic,
        k=k,
    )
    return _plot_corp_rel_diagram_quantile(
        diagram=diagram,
        axs=axs,
        title=title,
        labels=labels,
        plot_pred_hist=plot_pred_hist,
        plot_cal_hist=plot_cal_hist,
        score=score,
    )


def _plot_corp_rel_diagram_quantile(
    diagram: dict,
    axs: Axes | list[Axes] | None = None,
    title: str = "",
    labels: list[str] | None = None,
    plot_pred_hist: bool = True,
    plot_cal_hist: bool = True,
    score: bool = False,
):
    diagram_y_pred = np.asarray(diagram["y_pred"], dtype=float)
    diagram_y_cal = np.asarray(diagram["y_cal"], dtype=float)
    diagram_y_true = np.asarray(diagram["y_true"], dtype=float)
    diagram_weights = (
        np.asarray(diagram["weights"], dtype=float) if diagram.get("weights") is not None else None
    )
    if diagram_y_pred.ndim == 1:
        diagram_y_pred = diagram_y_pred.reshape(-1, 1)
        diagram_y_cal = diagram_y_cal.reshape(-1, 1)
        diagram_y_true = diagram_y_true.reshape(-1, 1)
        if diagram_weights is not None:
            diagram_weights = diagram_weights.reshape(-1, 1)
    if diagram_y_pred.shape != diagram_y_cal.shape:
        raise ValueError("y_pred and y_cal must have the same shape")
    if diagram_y_true.shape != diagram_y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if diagram_weights is not None and diagram_weights.shape != diagram_y_pred.shape:
        raise ValueError("weights and y_pred must have the same shape")

    n_diagrams = diagram_y_pred.shape[1]
    alpha_arr = _alpha_array(diagram.get("alpha", 0.5))
    if alpha_arr.size != n_diagrams:
        raise ValueError("diagram alpha must have one value per reliability diagram")
    score_values = None
    if score:
        score_values = score_decomposition_quantile(
            y_true=diagram_y_true,
            y_pred_quantiles=diagram_y_pred,
            y_pred_cal=diagram_y_cal,
            sample_weight=diagram_weights,
            alpha=alpha_arr,
        )
    if labels is not None and len(labels) != n_diagrams:
        raise ValueError("labels must have one entry per reliability diagram")

    if axs is None:
        fig, axes_array = plt.subplots(
            figsize=(8 * n_diagrams, 8),
            ncols=n_diagrams,
            squeeze=False,
        )
        axes = axes_array.ravel().tolist()
    else:
        fig = None
        if isinstance(axs, Axes):
            axes = [axs]
        else:
            axes = np.ravel(np.asarray(axs, dtype=object)).tolist()
        if len(axes) != n_diagrams:
            raise ValueError("axs must contain one axis per reliability diagram")

    colors = list(TABLEAU_COLORS.values())
    ax_histx: list[Axes] = []
    ax_histy: list[Axes] = []
    if plot_pred_hist or plot_cal_hist:
        for idx, ax_i in enumerate(axes):
            divider = make_axes_locatable(ax_i)
            if plot_pred_hist:
                ax_histx.append(divider.append_axes("top", 1.0, pad=0.1, sharex=ax_i))
                plt.setp(ax_histx[idx].get_xticklabels(), visible=False)
                for spine in ["left", "right", "top"]:
                    ax_histx[idx].spines[spine].set_visible(False)
            if plot_cal_hist:
                ax_histy.append(divider.append_axes("right", 1.0, pad=0.1, sharey=ax_i))
                plt.setp(ax_histy[idx].get_yticklabels(), visible=False)
                for spine in ["right", "top", "bottom"]:
                    ax_histy[idx].spines[spine].set_visible(False)

    bins = len(diagram_y_pred) // 10 if len(diagram_y_pred) > 10 else 5

    for idx, ax_i in enumerate(axes):
        color = colors[idx % len(colors)] if n_diagrams > 1 else "red"
        label = labels[idx] if labels is not None else f"Quantile {idx + 1}"
        ax_i.plot(
            diagram_y_pred[:, idx],
            diagram_y_cal[:, idx],
            marker="o",
            linestyle="-",
            color=color,
            label=label,
        )

    if diagram["consistency"] is not None:
        lower = np.asarray(diagram["consistency"]["lower"])
        upper = np.asarray(diagram["consistency"]["upper"])
        if lower.ndim == 1:
            lower = lower.reshape(-1, 1)
            upper = upper.reshape(-1, 1)
        for idx, ax_i in enumerate(axes):
            color = colors[idx % len(colors)] if n_diagrams > 1 else "blue"
            ax_i.fill_between(
                diagram_y_pred[:, idx],
                lower[:, idx],
                upper[:, idx],
                color=color,
                alpha=0.2,
                label=f"Consistency bands ({labels[idx] if labels is not None else f'Quantile {idx + 1}'})",
            )
    elif diagram["confidence"] is not None:
        lower = np.asarray(diagram["confidence"]["lower"])
        upper = np.asarray(diagram["confidence"]["upper"])
        if lower.ndim == 1:
            lower = lower.reshape(-1, 1)
            upper = upper.reshape(-1, 1)
        for idx, ax_i in enumerate(axes):
            color = colors[idx % len(colors)] if n_diagrams > 1 else "blue"
            ax_i.fill_between(
                diagram_y_pred[:, idx],
                lower[:, idx],
                upper[:, idx],
                color=color,
                alpha=0.2,
                label=f"Confidence bands ({labels[idx] if labels is not None else f'Quantile {idx + 1}'})",
            )

    for idx, ax_i in enumerate(axes):
        finite_values = np.concatenate(
            [
                diagram_y_pred[:, idx][np.isfinite(diagram_y_pred[:, idx])],
                diagram_y_cal[:, idx][np.isfinite(diagram_y_cal[:, idx])],
            ]
        )
        if finite_values.size == 0:
            lo, hi = 0.0, 1.0
        else:
            lo = float(np.min(finite_values))
            hi = float(np.max(finite_values))
            if lo == hi:
                pad = max(1.0, abs(lo) * 0.05)
            else:
                pad = 0.05 * (hi - lo)
            lo -= pad
            hi += pad
        ax_i.plot([lo, hi], [lo, hi], linestyle="--", color="gray", label="Perfect calibration")
        ax_i.set_xlabel("Forecast quantile", fontweight="bold")
        ax_i.set_ylabel("Calibrated quantile", fontweight="bold")
        ax_i.set_xlim(lo, hi)
        ax_i.set_ylim(lo, hi)
        ax_i.grid(True)
        ax_i.legend()

    if plot_pred_hist:
        for idx, ax_histx_i in enumerate(ax_histx):
            ax_histx_i.hist(
                diagram_y_pred[:, idx],
                bins=bins,
                color="gray",
                alpha=0.5,
                edgecolor="black",
            )
            ax_histx_i.set_yticks([])
            ax_histx_i.grid(False)
            axes[idx].axvline(
                np.mean(diagram_y_pred[:, idx]),
                color="gray",
                linestyle="-",
                alpha=0.5,
                linewidth=3,
            )

    if plot_cal_hist:
        for idx, ax_histy_i in enumerate(ax_histy):
            ax_histy_i.hist(
                diagram_y_cal[:, idx],
                bins=bins,
                orientation="horizontal",
                color="red",
                alpha=0.5,
                edgecolor="black",
            )
            ax_histy_i.set_xticks([])
            ax_histy_i.grid(False)
            axes[idx].axhline(
                np.mean(diagram_y_cal[:, idx]),
                color="red",
                linestyle="-",
                alpha=0.5,
                linewidth=3,
            )

    if score_values is not None:
        mcb = np.asarray(score_values["mcb"], dtype=float).reshape(-1)
        dsc = np.asarray(score_values["dsc"], dtype=float).reshape(-1)
        unc = np.asarray(score_values["unc"], dtype=float).reshape(-1)
        for idx, ax_i in enumerate(axes):
            ax_i.text(
                0.05,
                0.95,
                f"MCB: {mcb[idx]:.4f}\n",
                transform=ax_i.transAxes,
                fontsize=12,
                verticalalignment="top",
                bbox=dict(facecolor="none", edgecolor="none"),
                color="black",
            )
            ax_i.text(
                0.05,
                0.95 - 0.04,
                f"DSC: {dsc[idx]:.4f}",
                transform=ax_i.transAxes,
                fontsize=12,
                verticalalignment="top",
                bbox=dict(facecolor="none", edgecolor="none"),
                color="green",
            )
            ax_i.text(
                0.05,
                0.95 - 0.08,
                f"UNC: {unc[idx]:.4f}",
                transform=ax_i.transAxes,
                fontsize=12,
                verticalalignment="top",
                bbox=dict(facecolor="none", edgecolor="none"),
                color="black",
            )

    if plot_pred_hist:
        for ax_histx_i in ax_histx:
            ax_histx_i.set_title(title)
    else:
        for ax_i in axes:
            ax_i.set_title(title)
    if fig is not None:
        plt.show()
    return axes[0] if n_diagrams == 1 else axes


def corp_rel_diagram_survival(
    event_time: ArrayLike,
    event: ArrayLike,
    y_pred: (
        ArrayLike | list[ArrayLike] | list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous
    ),
    y_pred_censoring: (
        ArrayLike
        | list[ArrayLike]
        | list[scipy.stats.rv_continuous]
        | scipy.stats.rv_continuous
        | None
    ) = None,
    functional: str = "cep",
    alpha: float | ArrayLike = 0.5,
    weights: ArrayLike | None = None,
    axs: Axes | list[Axes] | None = None,
    title: str = "",
    labels: list[str] | None = None,
    bands: str | None = "auto",
    k: int | None = None,
    asymptotic: bool = False,
    confidence: float = 0.90,
    score: bool = True,
    plot_prob_hist: bool = True,
    plot_cal_hist: bool = True,
):
    """_summary_

    Args:
        event_time (ArrayLike): _description_
        event (ArrayLike): _description_
        y_pred (ArrayLike | list[ArrayLike] | list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous): _description_
        y_pred_censoring (ArrayLike | list[ArrayLike] | list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous | None, optional): _description_. Defaults to None.
        functional (str, optional): _description_. Defaults to "cep".
        axs (Axes | list[Axes] | None, optional): _description_. Defaults to None.
        title (str, optional): _description_. Defaults to "".
        labels (list[str] | None, optional): _description_. Defaults to None.
        bands (str | None, optional): Optional diagram bands. If "auto", CEP uses
            confidence bands and quantile uses no bands. Defaults to "auto".
        confidence (float, optional): _description_. Defaults to 0.90.
    """
    functional = functional.lower()
    functional_name = functional.split("@", maxsplit=1)[0]
    parsed_alpha = _parse_functional_numeric_list(functional, "alpha")
    if parsed_alpha is None and functional_name == "quantile":
        parsed_alpha = _parse_functional_bare_numeric_list(functional)
    alpha_for_quantile = parsed_alpha if parsed_alpha is not None else alpha
    if "cep" in functional_name or "threshold" in functional_name:
        plot_bands = "confidence" if bands == "auto" else bands
        y_true, y_pred_threshold, diagram_weights = prepare_corp_rel_diagram_survival(
            event_time=event_time,
            event=event,
            y_pred=y_pred,
            y_pred_censoring=y_pred_censoring,
            functional=functional,
            weights=weights,
        )
        return corp_rel_diagram_binary(
            y_true=y_true,
            y_pred=y_pred_threshold,
            weights=diagram_weights,
            axs=axs,
            title=title,
            labels=labels,
            bands=plot_bands,
            confidence=confidence,
            asymptotic=asymptotic,
            k=k,
            score=score,
            plot_prob_hist=plot_prob_hist,
            plot_cal_hist=plot_cal_hist,
        )
    if functional_name == "quantile":
        plot_bands = None if bands == "auto" else bands
        y_true_quantile, y_pred_quantile, quantile_weights, y_cal_quantile = (
            prepare_corp_rel_diagram_survival(
                event_time=event_time,
                event=event,
                y_pred=y_pred,
                y_pred_censoring=y_pred_censoring,
                functional=functional,
                alpha=alpha_for_quantile,
                weights=weights,
            )
        )
        diagram = _prepare_corp_rel_diagram_quantile_precomputed(
            y_true=y_true_quantile,
            y_pred=y_pred_quantile,
            weights=quantile_weights,
            y_cal=y_cal_quantile,
            bands=plot_bands,
            alpha=alpha_for_quantile,
            confidence=confidence,
            asymptotic=asymptotic,
            k=k,
        )
        return _plot_corp_rel_diagram_quantile(
            diagram=diagram,
            axs=axs,
            title=title,
            labels=labels,
            plot_pred_hist=plot_prob_hist,
            plot_cal_hist=plot_cal_hist,
            score=score,
        )
    else:
        raise NotImplementedError(
            f"Functional '{functional}' is not implemented for survival reliability diagrams."
        )


def _kaplan_meier_estimator(event_times, event):
    event_times = np.asarray(event_times, dtype=float)
    event = np.asarray(event).astype(bool)

    unique_times = np.sort(np.unique(event_times))
    survival_probs = []
    previous_survival_prob = 1.0

    for time in unique_times:
        deaths = np.sum((event_times == time) & event)
        risk_set = np.sum(event_times >= time)

        if risk_set > 0:
            previous_survival_prob *= 1.0 - deaths / risk_set

        survival_probs.append(previous_survival_prob)

    return np.column_stack([unique_times, survival_probs])


def _looks_like_scipy_distribution(value) -> bool:
    cdf = getattr(value, "cdf", None)
    return callable(cdf)


def _normalize_cdf_source(
    pred_cdf: (
        ArrayLike | list[ArrayLike] | list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous
    ),
    n_samples: int,
    name: str = "cdf",
) -> list[np.ndarray | scipy.stats.rv_continuous] | np.ndarray:
    if getattr(pred_cdf, "cdf", None):
        return [pred_cdf] * n_samples

    if isinstance(pred_cdf, list):
        if len(pred_cdf) != n_samples:
            raise ValueError(f"{name} must have length {n_samples}, got {len(pred_cdf)}")
        if all(getattr(item, "cdf", None) for item in pred_cdf):
            return pred_cdf
        return [np.asarray(curve, dtype=float) for _, curve in enumerate(pred_cdf)]

    pred_cdf = np.asarray(pred_cdf, dtype=float)
    if pred_cdf.ndim == 2:
        return np.repeat(pred_cdf[None, :, :], n_samples, axis=0)
    if pred_cdf.ndim == 3 and pred_cdf.shape[0] == n_samples and pred_cdf.shape[2] == 2:
        return pred_cdf
    raise ValueError(
        f"{name} must be a scipy distribution, a list of {n_samples} distributions or CDF "
        f"curves, a shared CDF curve of shape (n_points, 2), or an array of shape "
        f"({n_samples}, n_points, 2). Got {pred_cdf.shape}."
    )


def _subset_cdf_sources(
    sources: list[np.ndarray | scipy.stats.rv_continuous] | np.ndarray,
    idx: np.ndarray | slice,
) -> list[np.ndarray | scipy.stats.rv_continuous] | np.ndarray:
    if isinstance(sources, list):
        indices = np.arange(len(sources))[idx]
        return [sources[int(i)] for i in np.asarray(indices).reshape(-1)]
    return sources[idx]


def _cdf_values_at_sources(
    sources: list[np.ndarray | scipy.stats.rv_continuous] | np.ndarray,
    values: ArrayLike,
) -> np.ndarray:
    values_arr = np.asarray(values, dtype=float)
    if isinstance(sources, list) and sources and getattr(sources[0], "cdf", None):
        n_sources = len(sources)
        if values_arr.ndim == 0:
            return np.asarray([dist.cdf(float(values_arr)) for dist in sources], dtype=float)
        if values_arr.ndim == 1 and values_arr.size == n_sources:
            return np.asarray(
                [dist.cdf(float(values_arr[i])) for i, dist in enumerate(sources)],
                dtype=float,
            )
        if values_arr.ndim == 2 and values_arr.shape[0] == n_sources:
            return np.asarray(
                [dist.cdf(values_arr[i]) for i, dist in enumerate(sources)],
                dtype=float,
            )
        flat_values = values_arr.reshape(-1)
        return np.asarray([dist.cdf(flat_values) for dist in sources], dtype=float)
    return np.asarray(get_cdf_general(sources, values), dtype=float)


def _survival_values_at_sources(
    sources: list[np.ndarray | scipy.stats.rv_continuous] | np.ndarray,
    values: ArrayLike,
) -> np.ndarray:
    return 1.0 - _cdf_values_at_sources(sources, values)


def _inverse_cdf_values_at_sources(
    sources: list[np.ndarray | scipy.stats.rv_continuous] | np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    if isinstance(sources, list):
        if sources and getattr(sources[0], "ppf", None):
            out = np.asarray([dist.ppf(alpha) for dist in sources], dtype=float)
        else:
            out = np.asarray(
                [get_inverse_cdf(curve, alpha, method="left") for curve in sources],
                dtype=float,
            )
    else:
        out = np.asarray(get_inverse_cdf(sources, alpha, method="left"), dtype=float)
    if out.ndim == 1:
        out = out.reshape(-1, 1)
    if np.any(~np.isfinite(out)):
        raise ValueError("Issued quantile forecasts derived from y_pred must be finite")
    return out


def _survival_block_quantile_left(
    event_time: np.ndarray,
    event: np.ndarray,
    censoring_sources: list[np.ndarray | scipy.stats.rv_continuous] | np.ndarray,
    censoring_survival_at_time: np.ndarray,
    sample_weight: np.ndarray,
    alpha: float,
    eps: float,
) -> float:
    # For survival quantiles the observed-data weights depend on the candidate
    # action a through A_a and B_a. There is no single fixed pseudo-outcome and
    # sample-weight vector that can be passed to sklearn's IsotonicRegression.
    candidates = np.sort(np.unique(event_time))
    for candidate in candidates:
        observed_event_by_candidate = event & (event_time <= candidate)
        observed_beyond_candidate = event_time > candidate
        observed_for_candidate = observed_event_by_candidate | observed_beyond_candidate
        if not np.any(observed_for_candidate):
            continue

        censoring_survival_at_candidate = np.asarray(
            _survival_values_at_sources(censoring_sources, candidate),
            dtype=float,
        ).reshape(-1)
        event_weight = np.zeros_like(event_time, dtype=float)
        event_weight[observed_event_by_candidate] = sample_weight[
            observed_event_by_candidate
        ] / np.clip(censoring_survival_at_time[observed_event_by_candidate], eps, None)
        known_status_weight = event_weight.copy()
        known_status_weight[observed_beyond_candidate] = sample_weight[
            observed_beyond_candidate
        ] / np.clip(censoring_survival_at_candidate[observed_beyond_candidate], eps, None)
        denom = np.sum(known_status_weight)
        if denom <= 0:
            continue
        if np.sum(event_weight) / denom >= alpha:
            return float(candidate)
    if candidates.size > 0:
        # If the block contains no observed event before the requested alpha is
        # reached, the quantile is only known to be right-censored. Use the
        # largest observed time as the finite left-convention surrogate so the
        # reliability diagram remains drawable.
        return float(candidates[-1])
    raise ValueError("Could not identify a survival quantile for an empty calibration block")


def _survival_quantile_candidate_weights(
    event_time: np.ndarray,
    event: np.ndarray,
    censoring_sources: list[np.ndarray | scipy.stats.rv_continuous] | np.ndarray,
    censoring_survival_at_time: np.ndarray,
    sample_weight: np.ndarray,
    candidates: np.ndarray,
    eps: float,
) -> np.ndarray:
    candidates = np.asarray(candidates, dtype=float)
    observed_event_by_candidate = event & (event_time <= candidates)
    observed_beyond_candidate = event_time > candidates

    censoring_survival_at_candidate = np.asarray(
        _survival_values_at_sources(censoring_sources, candidates),
        dtype=float,
    ).reshape(-1)

    weights = np.zeros_like(event_time, dtype=float)
    weights[observed_event_by_candidate] = sample_weight[observed_event_by_candidate] / np.clip(
        censoring_survival_at_time[observed_event_by_candidate], eps, None
    )
    weights[observed_beyond_candidate] = sample_weight[observed_beyond_candidate] / np.clip(
        censoring_survival_at_candidate[observed_beyond_candidate],
        eps,
        None,
    )
    return weights


def _isotonic_survival_quantile_pava_1d(
    event_time_sorted: np.ndarray,
    event_sorted: np.ndarray,
    y_pred_sorted: np.ndarray,
    censoring_sources_sorted: list[np.ndarray | scipy.stats.rv_continuous] | np.ndarray,
    censoring_survival_at_time_sorted: np.ndarray,
    sample_weight_sorted: np.ndarray,
    alpha: float,
    eps: float,
) -> np.ndarray:
    def block_value(start: int, end: int) -> float:
        return _survival_block_quantile_left(
            event_time=event_time_sorted[start:end],
            event=event_sorted[start:end],
            censoring_sources=_subset_cdf_sources(censoring_sources_sorted, slice(start, end)),
            censoring_survival_at_time=censoring_survival_at_time_sorted[start:end],
            sample_weight=sample_weight_sorted[start:end],
            alpha=alpha,
            eps=eps,
        )

    blocks = []
    for start, end in _tie_blocks(y_pred_sorted):
        blocks.append({"start": start, "end": end, "value": block_value(start, end)})

    i = 0
    while i < len(blocks) - 1:
        if blocks[i]["value"] <= blocks[i + 1]["value"]:
            i += 1
            continue
        start = blocks[i]["start"]
        end = blocks[i + 1]["end"]
        blocks[i : i + 2] = [{"start": start, "end": end, "value": block_value(start, end)}]
        i = max(i - 1, 0)

    y_cal = np.empty_like(y_pred_sorted, dtype=float)
    for block in blocks:
        y_cal[block["start"] : block["end"]] = block["value"]
    return y_cal


def prepare_corp_rel_diagram_survival(
    event_time: ArrayLike,
    event: ArrayLike,
    y_pred: ArrayLike | list[ArrayLike] | list[scipy.stats.rv_continuous],
    y_pred_censoring: (
        ArrayLike
        | list[ArrayLike]
        | list[scipy.stats.rv_continuous]
        | scipy.stats.rv_continuous
        | None
    ) = None,
    functional: str = "cep",
    threshold: float | ArrayLike | None = None,
    alpha: float | ArrayLike = 0.5,
    weights: ArrayLike | None = None,
    eps: float = 1e-8,
):
    """Prepare IPCW-weighted binary CEP data for survival reliability diagrams.

    Args:
        event_time (ArrayLike): Observed event or censoring times.
        event (ArrayLike): Event indicators, where 1 means observed event and 0 means censored.
        y_pred (ArrayLike | list[ArrayLike] | list[scipy.stats.rv_continuous]): Event-time
            predictive CDFs or scipy distributions.
        y_pred_censoring: Censoring-time predictive CDFs or scipy distributions. If
            omitted, a marginal Kaplan-Meier censoring distribution is estimated.
        functional (str, optional): CEP functional. Thresholds can be supplied as
            ``cep@1.0,2.0`` or ``cep@threshold={1.0,2.0}``.
        threshold (float | ArrayLike | None, optional): Explicit CEP threshold(s).
        weights (ArrayLike | None, optional): Optional sample weights multiplied into IPCW
            weights.
        eps (float, optional): Minimum denominator for IPCW weights.
    """
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event).astype(bool)
    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")
    if np.any(~np.isfinite(event_time)):
        raise ValueError("event_time must contain only finite values")
    if eps <= 0:
        raise ValueError("eps must be positive")

    sample_weight = np.ones(event_time.shape[0], dtype=float)
    if weights is not None:
        sample_weight = np.asarray(weights, dtype=float)
        if sample_weight.ndim != 1:
            raise ValueError("weights must be a 1D array")
        if sample_weight.shape[0] != event_time.shape[0]:
            raise ValueError("weights must have the same length as event_time")
        if np.any(sample_weight < 0):
            raise ValueError("weights must contain only non-negative values")

    functional = functional.lower()
    functional_name = functional.split("@", maxsplit=1)[0]
    parsed_alpha = _parse_functional_numeric_list(functional, "alpha")
    if parsed_alpha is None and functional_name == "quantile":
        parsed_alpha = _parse_functional_bare_numeric_list(functional)
    if parsed_alpha is not None:
        alpha = parsed_alpha
    if "cep" in functional_name or "threshold" in functional_name:
        if threshold is not None:
            thresholds = np.asarray(threshold, dtype=float).reshape(-1)
        elif "@" in functional:
            threshold_text = functional.split("@", maxsplit=1)[1]
            if threshold_text.startswith("threshold="):
                threshold_text = threshold_text.split("=", maxsplit=1)[1]
            threshold_text = threshold_text.strip().strip("{}")
            thresholds = np.asarray(
                [float(value.strip()) for value in threshold_text.split(",") if value.strip()],
                dtype=float,
            )
        else:
            observed_events = event_time[event]
            if observed_events.size == 0:
                raise ValueError(
                    "At least one observed event is required to choose default thresholds."
                )
            thresholds = np.quantile(observed_events, [0.25, 0.5, 0.75])

        if thresholds.size == 0:
            raise ValueError("At least one threshold is required.")
        if np.any(~np.isfinite(thresholds)):
            raise ValueError("threshold values must be finite.")
        n_samples = event_time.shape[0]
        n_thresholds = thresholds.shape[0]

        y_cdf = _normalize_cdf_source(y_pred, n_samples, "y_pred")
        y_pred_threshold = _cdf_values_at_sources(y_cdf, thresholds.reshape(1, -1))
        if y_pred_censoring is None:
            censoring_survival = _kaplan_meier_estimator(event_time, (~event).astype(int))
            y_pred_censoring = censoring_survival.copy()
            y_pred_censoring[:, 1] = 1.0 - y_pred_censoring[:, 1]

        censoring_sources = _normalize_cdf_source(y_pred_censoring, n_samples, "y_pred_censoring")
        censoring_survival_at_threshold = _survival_values_at_sources(
            censoring_sources, thresholds.reshape(1, -1)
        ).reshape(-1, len(thresholds))
        censoring_survival_at_time = _survival_values_at_sources(
            censoring_sources, event_time
        ).reshape(-1, 1)
        censoring_survival_at_time = np.repeat(censoring_survival_at_time, n_thresholds, axis=1)

        observed_event_by_threshold = event[:, None] & (event_time[:, None] <= thresholds[None, :])
        observed_beyond_threshold = event_time[:, None] > thresholds[None, :]
        observed_for_functional = observed_event_by_threshold | observed_beyond_threshold

        y_true = observed_event_by_threshold.astype(float)
        denominators = np.where(
            observed_event_by_threshold,
            censoring_survival_at_time,
            censoring_survival_at_threshold,
        )
        ipcw_weights = np.zeros_like(y_true, dtype=float)
        ipcw_weights[observed_for_functional] = (
            sample_weight[:, None] / np.clip(denominators, eps, None)
        )[observed_for_functional]
        if n_thresholds == 1:
            mask = observed_for_functional[:, 0]
            if not np.any(mask):
                raise ValueError(
                    "No observations are usable for the requested survival CEP threshold."
                )
            y_pred_threshold = y_pred_threshold.reshape(-1, 1)
            return y_true[mask, 0], y_pred_threshold[mask, 0], ipcw_weights[mask, 0]

        if np.any(np.sum(ipcw_weights > 0, axis=0) == 0):
            raise ValueError("At least one survival CEP threshold has no usable observations.")
        return y_true, y_pred_threshold, ipcw_weights
    if functional_name == "quantile":
        n_samples = event_time.shape[0]
        alpha_arr = _alpha_array(alpha)
        y_cdf = _normalize_cdf_source(y_pred, n_samples, "y_pred")
        y_pred_quantiles = _inverse_cdf_values_at_sources(y_cdf, alpha_arr)
        if y_pred_quantiles.shape != (n_samples, alpha_arr.size):
            raise ValueError(
                "Derived issued quantiles must have shape "
                f"({n_samples}, {alpha_arr.size}), got {y_pred_quantiles.shape}"
            )
        if y_pred_censoring is None:
            censoring_survival = _kaplan_meier_estimator(event_time, (~event).astype(int))
            y_pred_censoring = censoring_survival.copy()
            y_pred_censoring[:, 1] = 1.0 - y_pred_censoring[:, 1]

        censoring_sources = _normalize_cdf_source(y_pred_censoring, n_samples, "y_pred_censoring")
        censoring_survival_at_time = _survival_values_at_sources(
            censoring_sources, event_time
        ).reshape(-1)

        y_pred_sorted = np.empty_like(y_pred_quantiles, dtype=float)
        y_cal = np.empty_like(y_pred_quantiles, dtype=float)
        y_true_sorted = np.empty_like(y_pred_quantiles, dtype=float)
        weights_sorted = np.empty_like(y_pred_quantiles, dtype=float)
        for idx_alpha, alpha_level in enumerate(alpha_arr):
            sort_idx = np.argsort(y_pred_quantiles[:, idx_alpha], kind="mergesort")
            censoring_sources_sorted = _subset_cdf_sources(censoring_sources, sort_idx)
            y_pred_sorted[:, idx_alpha] = y_pred_quantiles[sort_idx, idx_alpha]
            y_true_sorted[:, idx_alpha] = event_time[sort_idx]
            y_cal[:, idx_alpha] = _isotonic_survival_quantile_pava_1d(
                event_time_sorted=event_time[sort_idx],
                event_sorted=event[sort_idx],
                y_pred_sorted=y_pred_quantiles[sort_idx, idx_alpha],
                censoring_sources_sorted=censoring_sources_sorted,
                censoring_survival_at_time_sorted=censoring_survival_at_time[sort_idx],
                sample_weight_sorted=sample_weight[sort_idx],
                alpha=float(alpha_level),
                eps=eps,
            )
            weights_sorted[:, idx_alpha] = _survival_quantile_candidate_weights(
                event_time=event_time[sort_idx],
                event=event[sort_idx],
                censoring_sources=censoring_sources_sorted,
                censoring_survival_at_time=censoring_survival_at_time[sort_idx],
                sample_weight=sample_weight[sort_idx],
                candidates=y_cal[:, idx_alpha],
                eps=eps,
            )

        input_was_1d = alpha_arr.size == 1
        if input_was_1d:
            y_pred_out = y_pred_sorted[:, 0]
            y_cal_out = y_cal[:, 0]
            y_true_out = y_true_sorted[:, 0]
            weights_out = weights_sorted[:, 0]
        else:
            y_pred_out = y_pred_sorted
            y_cal_out = y_cal
            y_true_out = y_true_sorted
            weights_out = weights_sorted

        return y_true_out, y_pred_out, weights_out, y_cal_out
    if functional_name == "restricted_quantile":
        raise NotImplementedError("Restricted quantile functional is not implemented yet.")
    if functional_name in ["expectile", "restricted_expectile"]:
        raise NotImplementedError(
            "Expectile or restricted expectile functional is not implemented yet."
        )
    if functional_name in {"rmst", "restricted_mean"}:
        raise NotImplementedError("Restricted mean functional is not implemented yet.")
    if functional_name in {"restricted_moment", "moment"}:
        raise NotImplementedError("Restricted moment functional is not implemented yet.")
    raise NotImplementedError(f"Functional {functional} is not implemented yet.")
