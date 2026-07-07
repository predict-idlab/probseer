import numpy as np

from probseer.evaluation.metrics._utils import (  # type: ignore
    reduce_samplewise,
    validate_sample_weight,
)
from probseer.evaluation.metrics.regression import pinball_loss  # type: ignore
from probseer.utils.utils import get_cdf  # type: ignore


def pinball_loss_survival(
    event_time: np.ndarray,
    event: np.ndarray,
    y_pred_quantile: np.ndarray,
    y_pred_pit: np.ndarray | None = None,
    censoring_weights: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    alpha: list | np.ndarray | float = 0.5,
    max_time: float | None = None,
    reduction: str | None = "none",
    eps: float = 1e-8,
) -> float | np.ndarray:
    r"""Calculate the pinball loss for survival analysis, i.e., Portnoy's estimator.

    The pinball loss is a proper scoring rule for quantile regression, and Portnoy's estimator extends it to handle censored data in survival analysis. It also a proper scoring for right-censored data, if the weight (censoring weight)
    .. math::
        w = Pr(F(c) < F(t) \leq \alpha \mid t > c) = \frac{\alpha - F(c)}{1- F(c)},

    see Yanagisawa et al. (2023).

    Args:
        event_time (np.ndarray): Observed times (either event times or censoring times). (n_samples,)
        event (np.ndarray): Event indicators (1 if event occurred, 0 if censored). (n_samples,)
        y_pred_quantile (np.ndarray): Predicted quantiles for each sample. Shape (n_samples, n_quantiles) or (n_samples,) if only one quantile is provided.
        y_pred_pit (np.ndarray | None): Predicted probability integral transform (PIT) values for each sample. Shape (n_samples,). Required if censoring_weights is not provided, as it is used to calculate the censoring weights. Defaults to None.
        censoring_weights (np.ndarray | None, optional): Censoring weights for each sample. Shape (n_samples, n_quantiles). Defaults to None, in which case the weights are calculated using the predicted PIT values.
        sample_weight (np.ndarray | None, optional): Sample weights. Defaults to None.
        alpha (list | np.ndarray | float, optional): Quantile(s) for which to calculate the loss, can be a single value or a list of values. Defaults to 0.5.
        max_time (float | None, optional): Maximum event/censor time. Defaults to None.
        reduction (str | None, optional): Specifies the reduction to apply to the output: "mean", "sum", or "none".
            If "none" (default), returns the per-sample score. If "mean" or "sum", returns an aggregated score.
        eps (float, optional): Epsilon value to avoid division by zero. Defaults to 1e-8.

    Returns:
        float | np.ndarray: Pinball loss score(s) according to reduction.

    References:
        [1] Portnoy, S. Censored Regression Quantiles. Journal of the American Statistical Association 98, 1001-1012 (2003).
        [2] Yanagisawa, H. Proper Scoring Rules for Survival Analysis. in Proceedings of the 40th International Conference on Machine Learning 39165-39182 (PMLR, 2023).
    """
    if isinstance(alpha, (float, int)):
        alpha = np.array([alpha], dtype=float)
    else:
        alpha = np.asarray(alpha, dtype=float)
    if alpha.ndim != 1:
        raise ValueError("alpha must be a scalar or a 1D array-like of quantiles.")
    if reduction is None:
        reduction = "none"
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be one of {'mean', 'sum', 'none'}")

    event_time = np.asarray(event_time)
    event = np.asarray(event)
    y_pred_quantile = np.asarray(y_pred_quantile)

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")

    if y_pred_quantile.ndim == 1:
        y_pred_quantile = y_pred_quantile[:, None]
    if y_pred_quantile.shape[0] != event_time.shape[0]:
        raise ValueError("event_time and y_pred_quantile must have the same number of samples")
    if y_pred_quantile.shape[1] != len(alpha):
        raise ValueError(
            f"Number of quantiles ({len(alpha)}) does not match the number of predicted quantiles ({y_pred_quantile.shape[1]})."
        )

    if y_pred_pit is None and censoring_weights is None:
        raise ValueError("Either y_pred_pit or censoring_weights must be provided.")

    if censoring_weights is None and y_pred_pit is not None:
        y_pred_pit = np.asarray(y_pred_pit)
        if y_pred_pit.ndim != 1:
            raise ValueError("y_pred_pit must be a 1D array")
        if y_pred_pit.shape[0] != event_time.shape[0]:
            raise ValueError(
                f"Number of predicted PIT values ({y_pred_pit.shape[0]}) does not match the number of samples ({event_time.shape[0]})."
            )
        censoring_weights = (alpha[None, :] - y_pred_pit[:, None]) / np.clip(
            1 - y_pred_pit[:, None], eps, None
        )
        censoring_weights = np.where(
            y_pred_pit[:, None] <= alpha[None, :],
            censoring_weights,
            1.0,  # or 0.0, or any fixed constant in [0, 1]
        )
    elif censoring_weights is not None:
        censoring_weights = np.asarray(censoring_weights)
        if censoring_weights.ndim == 1 and len(alpha) == 1:
            if censoring_weights.shape[0] != event_time.shape[0]:
                raise ValueError(
                    f"censoring_weights must have shape {(event_time.shape[0], len(alpha))}, "
                    f"got {censoring_weights.shape}."
                )
            censoring_weights = censoring_weights[:, None]
        if censoring_weights.shape != (event_time.shape[0], len(alpha)):
            raise ValueError(
                f"censoring_weights must have shape {(event_time.shape[0], len(alpha))}, "
                f"got {censoring_weights.shape}."
            )

    score = np.zeros(event_time.shape[0], dtype=float)
    event_mask = event == 1
    censored_mask = event == 0

    if np.any(event_mask):
        event_loss = pinball_loss(
            y_true=event_time[event_mask],
            y_pred_quantiles=y_pred_quantile[event_mask],
            alpha=alpha,
            reduction=None,
        )
        score[event_mask] = np.mean(np.asarray(event_loss), axis=1)
    if max_time is None:
        max_time = np.max(event_time)
    max_time += eps  # type: ignore

    if np.any(censored_mask):
        base_loss = pinball_loss(
            y_true=event_time[censored_mask],
            y_pred_quantiles=y_pred_quantile[censored_mask],
            alpha=alpha,
            reduction=None,
        )
        tail_loss = pinball_loss(
            y_true=np.repeat(np.array(max_time), event_time[censored_mask].shape[0]),
            y_pred_quantiles=y_pred_quantile[censored_mask],
            alpha=alpha,
            reduction=None,
        )
        cens_w = np.asarray(censoring_weights[censored_mask])  # type: ignore
        censored_loss = cens_w * np.asarray(base_loss) + (1 - cens_w) * np.asarray(tail_loss)
        score[censored_mask] = np.mean(censored_loss, axis=1)
    sample_weight = validate_sample_weight(
        sample_weight,
        event_time.shape[0],
        target_name="event_time",
        require_positive_sum=False,
    )
    if reduction == "none":
        if sample_weight is not None:
            score *= sample_weight
        return score
    return reduce_samplewise(score, sample_weight, reduction)


def brier_score_multiclass_survival_discrete(
    event_time: np.ndarray,
    event: np.ndarray,
    y_pred_cdf: np.ndarray | list[np.ndarray],
    censoring_weights: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    eps: float = 1e-8,
):
    """Calculate the multiclass Brier score for the evaluation of the entire survival distribution.

    This is a proper scoring rule for right-censored data (see Yanagisawa et al. (2023)).

    Args:

        event_time (np.ndarray): Observed times (either event times or censoring times). (n_samples,)
        event (np.ndarray): Event indicators (1 if event occurred, 0 if censored). (n_samples,)
        y_pred_cdf (np.ndarray | list[np.ndarray]): Predicted cumulative distribution function values at observed times. (n_samples, n_time_bins), or list of CDF values for each sample (allows for variable time bins).
        censoring_weights (np.ndarray | list[np.ndarray] | None, optional): Weights for censoring instances. Defaults to None. If None, the score is calculated without weighting for censoring, to see what this weight corresponds to, see Yanagisawa et al. (2023) or code implementation. If provided, it should be an array of shape (n_samples, n_time_bins-1) or list of length n_samples containing the weights for each sample.
        sample_weight (np.ndarray | None, optional): Sample weights. Defaults to None.
        eps (float, optional): Epsilon value to avoid division by zero. Defaults to 1e-8.
    Returns:
        np.ndarray: The calculated Brier score for each sample. (n_samples,).
    References:
        [1] Yanagisawa, H. Proper Scoring Rules for Survival Analysis. in Proceedings of the 40th International Conference on Machine Learning 39165-39182 (PMLR, 2023).
    """
    if censoring_weights is not None and censoring_weights.shape[0] != event_time.shape[0]:
        raise ValueError(
            f"Number of censoring weights ({censoring_weights.shape[0]}) does not match the number of samples ({event_time.shape[0]})."
        )
    score = np.zeros(event_time.shape[0])
    for i in range(event_time.shape[0]):
        cdf = y_pred_cdf[i][:, 1]
        thresholds = y_pred_cdf[i][:, 0]
        likelihoods = np.diff(cdf)
        if censoring_weights is not None:
            censoring_weights_i = censoring_weights[i]
        else:
            censoring_weights_i = np.zeros_like(likelihoods)
            if event[i] == 1:
                # g_i < time[i] <= g_{i+1} => w_i = 1, else w_i = 0
                censoring_weights_i[
                    (thresholds[:-1] < event_time[i]) & (event_time[i] <= thresholds[1:])
                ] = 1
            else:
                c = event_time[i]
                F_c = get_cdf(y_pred_cdf[i], c, method="interpolation")
                den = np.clip(1 - F_c, eps, None)

                in_bin = (thresholds[:-1] < c) & (c <= thresholds[1:])
                after_mask = c <= thresholds[:-1]  # bins after censoring

                upper = np.searchsorted(thresholds, c, side="left")
                censoring_weights_i[in_bin] = (cdf[upper] - F_c) / den
                censoring_weights_i[after_mask] = likelihoods[after_mask] / den
        score[i] = np.sum(
            censoring_weights_i * (1 - likelihoods) ** 2
            + (1 - censoring_weights_i) * likelihoods**2
        )
    sample_weight = validate_sample_weight(
        sample_weight,
        event_time.shape[0],
        target_name="event_time",
        require_positive_sum=False,
    )
    if sample_weight is not None:
        score *= sample_weight
    return score


def brier_score_binary_survival_discrete(
    event_time: np.ndarray,
    event: np.ndarray,
    y_pred_cdf: np.ndarray | list[np.ndarray],
    eval_times: np.ndarray,
    censoring_weights: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    eps: float = 1e-8,
):
    """Calculate the binary Brier score for the evaluation of the survival distribution at specific time points.

    This is a proper scoring rule for right-censored data (see Yanagisawa et al. (2023)).

    Args:
        event_time (np.ndarray): Observed times (either event times or censoring times). (n_samples,)
        event (np.ndarray): Event indicators (1 if event occurred, 0 if censored). (n_samples,)
        y_pred_cdf (np.ndarray | list[np.ndarray]): Predicted cumulative distribution function values at observed times. (n_samples, n_time_bins), or list of CDF values for each sample (allows for variable time bins).
        eval_times (np.ndarray): Time points at which to evaluate the Brier score. Shape (n_eval_times,)
        censoring_weights (np.ndarray | None, optional): Weights for censoring instances. Defaults to None. If None, the score is calculated without weighting for censoring, to see what this weight corresponds to, see Yanagisawa et al. (2023) or code implementation. If provided, it should be an array of shape (n_samples, n_eval_times) or a list containing the weights for each sample.
        sample_weight (np.ndarray | None, optional): Sample weights. Defaults to None.
        eps (float, optional): Epsilon value to avoid division by zero. Defaults to 1e-8.
    Returns:
        np.ndarray: The calculated Brier score for each sample at each threshold. Shape (n_samples, n_thresholds).
    References:
        [1] Yanagisawa, H. Proper Scoring Rules for Survival Analysis. in Proceedings of the 40th International Conference on Machine Learning 39165-39182 (PMLR, 2023).
    """
    if censoring_weights is not None and censoring_weights.shape != (
        event_time.shape[0],
        eval_times.shape[0],
    ):
        raise ValueError(
            f"censoring_weights must have shape {(event_time.shape[0], eval_times.shape[0])}, "
            f"got {censoring_weights.shape}."
        )
    score = np.zeros((event_time.shape[0], eval_times.shape[0]))
    for i in range(event_time.shape[0]):
        F_c = get_cdf(y_pred_cdf[i], float(event_time[i]), method="interpolation")
        for j, eval_time in enumerate(eval_times):
            F_zeta = get_cdf(y_pred_cdf[i], float(eval_time), method="interpolation")
            if event_time[i] > eval_time:
                score[i, j] = F_zeta**2
            elif event[i] == 1:
                score[i, j] = (1 - F_zeta) ** 2
            else:
                if censoring_weights is None:
                    w = (F_zeta - F_c) / np.clip(1 - F_c, eps, None)
                    w = np.clip(w, 0, 1)
                else:
                    w = censoring_weights[i, j]

                score[i, j] = w * (1 - F_zeta) ** 2 + (1 - w) * F_zeta**2
    sample_weight = validate_sample_weight(
        sample_weight,
        event_time.shape[0],
        target_name="event_time",
        require_positive_sum=False,
    )
    if sample_weight is not None:
        score *= sample_weight[:, None]
    return score


def ranked_probability_score_survival_discrete(
    event_time: np.ndarray,
    event: np.ndarray,
    y_pred_cdf: np.ndarray | list[np.ndarray],
    censoring_weights: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    eps: float = 1e-8,
):
    """Calculate the ranked probability score for the evaluation of the entire survival distribution.

    This is a proper scoring rule for right-censored data (see Yanagisawa et al. (2023)).

    Args:
        event_time (np.ndarray): Observed event times. (n_samples,)
        event (np.ndarray): Event indicators (1 if event occurred, 0 otherwise). (n_samples,)
        y_pred_cdf (np.ndarray | list[np.ndarray]): Predicted cumulative distribution function values at observed times. (n_samples, n_time_bins), or list of CDF values for each sample (allows for variable time bins).
        censoring_weights (np.ndarray | None, optional): Weights for censoring instances. Defaults to None. If None, the score is calculated without weighting for censoring, to see what this weight corresponds to, see Yanagisawa et al. (2023) or code implementation. If provided, it should be an array of shape (n_samples, n_time_bins-2) or list of length n_samples containing the weights for each sample.
        sample_weight (np.ndarray | None, optional): Sample weights. Defaults to None.
        eps (float, optional): Epsilon value to avoid division by zero. Defaults to 1e-8.
    Returns:
        np.ndarray: The calculated ranked probability score for each sample. (n_samples,).
    References:
        [1] Yanagisawa, H. Proper Scoring Rules for Survival Analysis. in Proceedings of the 40th International Conference on Machine Learning 39165-39182 (PMLR, 2023).
    """
    if censoring_weights is not None and censoring_weights.shape[0] != event_time.shape[0]:
        raise ValueError(
            f"Number of censoring weights ({censoring_weights.shape[0]}) does not match the number of samples ({event_time.shape[0]})."
        )
    event_time = np.asarray(event_time)
    event = np.asarray(event)
    score = np.zeros(event_time.shape[0])
    for i in range(event_time.shape[0]):
        cdf_i = np.asarray(y_pred_cdf[i])
        brier_scores_i = brier_score_binary_survival_discrete(
            event_time=np.array([event_time[i]]),
            event=np.array([event[i]]),
            y_pred_cdf=cdf_i[None, :, :],
            eval_times=cdf_i[1:-1, 0],
            censoring_weights=(
                censoring_weights[i][None, :] if censoring_weights is not None else None
            ),
            sample_weight=None,
            eps=eps,
        )
        score[i] = brier_scores_i.sum()
    sample_weight = validate_sample_weight(
        sample_weight,
        event_time.shape[0],
        target_name="event_time",
        require_positive_sum=False,
    )
    if sample_weight is not None:
        score *= sample_weight
    return score


def log_score_survival_discrete(
    event_time: np.ndarray,
    event: np.ndarray,
    y_pred_cdf: np.ndarray,
    censoring_weights: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    eps: float = 1e-8,
):
    """Calculate the logarithmic score for discrete prediction of the survival distribution.

    This is a proper scoring rule for right-censored data (see Yanagisawa et al. (2023)).

    Args:
        event_time (np.ndarray): Observed times (either event times or censoring times). (n_samples,)
        event (np.ndarray): Event indicators (1 if event occurred, 0 if censored). (n_samples,)
        y_pred_cdf (np.ndarray | list[np.ndarray]): Predicted cumulative distribution function values at observed times. (n_samples, n_time_bins, 2), or list of CDF values for each sample (allows for variable time bins).
        censoring_weights (np.ndarray | None, optional): Weights for censoring instances. Defaults to None. If None, the score is calculated without weighting for censoring, this weight corresponds to Pr(c < t <= G_{i+1} | t > c) = (F(G_{i+1}) - F(c)) / (1 - F(c)) where G_i < c <= G_{i+1} and {G_i}_{i=1}^m are the time grid points. If provided, it should be an array of shape (n_samples,) containing the weights for each sample.
        sample_weight (np.ndarray | None, optional): Sample weights. Defaults to None.
        eps (float, optional): Epsilon value to avoid division by zero. Defaults to 1e-8.
    Returns:
        np.ndarray: The calculated logarithmic score for each sample. (n_samples,).
    References:
        [1] Yanagisawa, H. Proper Scoring Rules for Survival Analysis. in Proceedings of the 40th International Conference on Machine Learning 39165-39182 (PMLR, 2023).
    """
    if censoring_weights is not None and censoring_weights.shape[0] != event_time.shape[0]:
        raise ValueError(
            f"Number of censoring weights ({censoring_weights.shape[0]}) does not match the number of samples ({event_time.shape[0]})."
        )
    score = np.zeros(event_time.shape[0])
    for i in range(event_time.shape[0]):
        cdf = y_pred_cdf[i][:, 1]
        thresholds = y_pred_cdf[i][:, 0]
        # sup of f(t) for t > time[i]
        # TODO: maybe use get_cdf implemntation for consistency? but than we should also implement a left version of get_cdf.
        upper_bound = np.searchsorted(thresholds, event_time[i], side="left")
        lower_bound = upper_bound - 1
        ll_estimate = np.log(np.clip(cdf[upper_bound] - cdf[lower_bound], eps, None))
        if event[i] == 1:
            score[i] = -ll_estimate
        else:
            F_censoring = get_cdf(y_pred_cdf[i], float(event_time[i]), method="interpolation")
            if censoring_weights is None:
                censoring_weight = (cdf[upper_bound] - F_censoring) / np.clip(
                    1 - F_censoring, eps, None
                )
            else:
                censoring_weight = censoring_weights[i]
            score[i] = -(
                censoring_weight * ll_estimate
                + (1 - censoring_weight) * np.log(np.clip(1 - cdf[upper_bound], eps, None))
            )
    sample_weight = validate_sample_weight(
        sample_weight,
        event_time.shape[0],
        target_name="event_time",
        require_positive_sum=False,
    )
    if sample_weight is not None:
        score *= sample_weight
    return score
