import numpy as np
from numpy.typing import ArrayLike  # type: ignore

from probseer.evaluation.metrics._metadata import metric_metadata
from probseer.evaluation.metrics._utils import reduce_samplewise, validate_sample_weight


@metric_metadata(
    kind="scoring_rule",
    elicit="event_probability",
    strictness="strictly_proper",
    strict_under="Binary outcomes with probabilities in [0, 1].",
    prediction_type="probability",
)
def brier_score_loss(
    y_true: ArrayLike,
    y_pred_prob: ArrayLike,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """
    Compute the Brier score for binary classification.

    Args:
        y_true (ArrayLike): True binary labels (0 or 1), shape (n_samples,)
        y_pred_prob (ArrayLike): Predicted probabilities for the positive class, shape (n_samples,)
        sample_weight (ArrayLike | None, optional): Weights for each sample. Default is None.
        reduction (str | None, optional): Specifies the reduction to apply to the output. Default is "mean".

    Returns:
        float | np.ndarray: The Brier score.
    """
    y_true = np.asarray(y_true)
    y_pred_prob = np.asarray(y_pred_prob)
    if len(y_true) != len(y_pred_prob):
        raise ValueError("y_true and y_pred_prob must have the same length")
    if np.any(y_pred_prob < 0) or np.any(y_pred_prob > 1):
        raise ValueError(
            f"y_pred_prob must be in the range [0, 1], got min={y_pred_prob.min()} and max={y_pred_prob.max()}"
        )
    sample_weight = validate_sample_weight(sample_weight, len(y_true), target_name="y_true")
    residual = y_true - y_pred_prob
    result = residual**2
    return reduce_samplewise(result, sample_weight, reduction)


@metric_metadata(
    kind="scoring_rule",
    elicit="event_probability",
    strictness="strictly_proper",
    strict_under="Binary outcomes with probabilities in (0, 1); implementation clips for numerical stability.",
    prediction_type="probability",
    notes="Negative logarithmic score; smaller values are better.",
)
def binary_neg_log_likelihood(
    y_true: ArrayLike,
    y_pred_prob: ArrayLike,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
    eps=1e-8,
) -> float | np.ndarray:
    """
    Compute the logarithmic score for binary classification.

    Args:
        y_true (ArrayLike): True binary labels (0 or 1).
        y_pred_prob (ArrayLike): Predicted probabilities.
        sample_weight (ArrayLike | None): Optional sample weights for each true
            value. If None, all true values are equally weighted. Used only for
            aggregated reductions.
        reduction (str | None): Specifies the reduction to apply to the output: 'mean', 'sum', or None. If 'mean', returns the average log score. If 'sum', returns the total log score. If None, returns the log score for each sample.
        eps (float): A small value to avoid log(0). Default is 1e-8.
    Returns:
        float | np.ndarray: The logarithmic score.
    """
    y_true = np.asarray(y_true)
    y_pred_prob = np.asarray(y_pred_prob)
    if len(y_true) != len(y_pred_prob):
        raise ValueError("y_true and y_pred_prob must have the same length")
    if np.any(y_pred_prob < 0) or np.any(y_pred_prob > 1):
        raise ValueError("y_pred_prob must be in the range [0, 1]")
    sample_weight = validate_sample_weight(sample_weight, len(y_true), target_name="y_true")

    result = -(
        np.log(np.clip(y_pred_prob, eps, 1 - eps)) * y_true
        + np.log(np.clip(1 - y_pred_prob, eps, 1 - eps)) * (1 - y_true)
    )
    return reduce_samplewise(result, sample_weight, reduction)


@metric_metadata(
    kind="scoring_rule",
    elicit="binary_classification_decision",
    strictness="none",
    relative_to="threshold_0_5",
    prediction_type="probability_thresholded",
    notes="Thresholds positive-class probabilities at 0.5 and assigns loss 0.5 at ties.",
)
def binary_misclassification_loss(
    y_true: ArrayLike,
    y_pred_prob: ArrayLike,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """
    Compute the misclassification loss for binary classification.

    Args:
        y_true (ArrayLike): True binary labels (0 or 1).
        y_pred_prob (ArrayLike): Predicted probabilities for the positive class, shape (n_samples,)
        sample_weight (ArrayLike | None, optional): Weights for each sample. Default is None.
        reduction (str | None, optional): Specifies the reduction to apply to the output. Default is "mean".

    Returns:
        float | np.ndarray: The misclassification score. Depending on the reduction parameter, this can be a single float (if reduction is 'mean' or 'sum') or an array of misclassification scores for each sample (if reduction is None).
    """
    y_true = np.asarray(y_true)
    y_pred_prob = np.asarray(y_pred_prob)
    if len(y_true) != len(y_pred_prob):
        raise ValueError("y_true and y_pred_prob must have the same length")
    if np.any(y_pred_prob < 0) or np.any(y_pred_prob > 1):
        raise ValueError("y_pred_prob must be in the range [0, 1]")
    sample_weight = validate_sample_weight(sample_weight, len(y_true), target_name="y_true")

    result = (
        ((y_pred_prob < 0.5) * y_true).astype(int)
        + ((y_pred_prob > 0.5) * (1 - y_true)).astype(int)
        + 0.5 * (y_pred_prob == 0.5).astype(int)
    )

    return reduce_samplewise(result.astype(float), sample_weight, reduction)
