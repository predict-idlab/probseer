import numpy as np
from numpy.typing import ArrayLike


def _alpha_array(alpha: float | ArrayLike) -> np.ndarray:
    alpha_arr = np.asarray(alpha, dtype=float).reshape(-1)
    if alpha_arr.size == 0:
        raise ValueError("alpha must contain at least one value")
    if np.any(~np.isfinite(alpha_arr)) or np.any(alpha_arr <= 0.0) or np.any(alpha_arr >= 1.0):
        raise ValueError("alpha values must lie in (0, 1)")
    return alpha_arr


def _weighted_quantile_left(
    values: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    positive = weights > 0
    if not np.any(positive):
        raise ValueError("Each quantile calibration block must have positive total weight")
    values = values[positive]
    weights = weights[positive]
    order = np.argsort(values, kind="mergesort")
    values = values[order]
    weights = weights[order]
    threshold = alpha * np.sum(weights)
    idx = np.searchsorted(np.cumsum(weights), threshold, side="left")
    return float(values[min(idx, values.size - 1)])


def _tie_blocks(sorted_values: np.ndarray) -> list[tuple[int, int]]:
    _, starts, counts = np.unique(sorted_values, return_index=True, return_counts=True)
    return [(int(start), int(start + count)) for start, count in zip(starts, counts)]


def _isotonic_quantile_pava_1d(
    y_true_sorted: np.ndarray,
    y_pred_sorted: np.ndarray,
    weights_sorted: np.ndarray,
    alpha: float,
) -> np.ndarray:
    # Quantiles are elicited by pinball loss, not squared loss. Sklearn's
    # IsotonicRegression would fit conditional means, while CORP quantile
    # recalibration needs each pooled block to solve
    # sum_i w_i {1(y_i <= a) - alpha} = 0.
    blocks = []
    for start, end in _tie_blocks(y_pred_sorted):
        blocks.append(
            {
                "start": start,
                "end": end,
                "value": _weighted_quantile_left(
                    y_true_sorted[start:end],
                    weights_sorted[start:end],
                    alpha,
                ),
            }
        )

    i = 0
    while i < len(blocks) - 1:
        if blocks[i]["value"] <= blocks[i + 1]["value"]:
            i += 1
            continue
        start = blocks[i]["start"]
        end = blocks[i + 1]["end"]
        blocks[i : i + 2] = [
            {
                "start": start,
                "end": end,
                "value": _weighted_quantile_left(
                    y_true_sorted[start:end],
                    weights_sorted[start:end],
                    alpha,
                ),
            }
        ]
        i = max(i - 1, 0)

    y_cal = np.empty_like(y_pred_sorted, dtype=float)
    for block in blocks:
        y_cal[block["start"] : block["end"]] = block["value"]
    return y_cal
