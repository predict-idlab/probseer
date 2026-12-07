import numpy as np
import scipy  # type: ignore
from numpy.typing import ArrayLike

from probseer.evaluation.metrics._utils import (
    _normalize_cdf_input,
    _to_2d_observed,
    _to_3d_samples,
    reduce_samplewise,
    validate_sample_weight,
)
from probseer.evaluation.metrics.classification import brier_score_loss
from probseer.evaluation.metrics.regression import (
    crps_cdf,
    crps_samples,
    energy_score,
    pinball_loss,
)
from probseer.utils.utils import (
    cdf_point_masses,
    get_cdf,
    get_inverse_cdf,
    survival_to_cdf,
)


def brier_score_loss_ipcw(
    event_time: ArrayLike,
    event: ArrayLike,
    eval_times: ArrayLike,
    y_pred_survival: ArrayLike | list[ArrayLike],
    censoring_survival_at_eval_times: ArrayLike,
    censoring_survival: ArrayLike,
    sample_weight: ArrayLike | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Calculate the IPCW brier score for right-censored survival data.

    The IPCW brier score is a proper scoring rule for right-censored data, see Graf et al. (1999) and Rindt et al. (2022), under the assumption that the censoring distribution is correctly specified/known.

    Args:
        event_time (ArrayLike): Observed event times. (n_samples,)
        event (ArrayLike): Event indicators (1 if event occurred, 0 if censored). (n_samples,)
        eval_times (ArrayLike): Time points at which to evaluate the Brier score. Shape (n_eval_times,).
        y_pred_survival (ArrayLike | list[ArrayLike]): Predicted survival probabilities. Shape (n_samples, n_time_bins, 2).
        censoring_survival_at_eval_times (ArrayLike): Predicted censoring survival probabilities at evaluation times. Shape (n_samples, n_eval_times).
        censoring_survival (ArrayLike): Predicted censoring survival probabilities at observed times. Shape (n_samples,).
        sample_weight (ArrayLike | None, optional): Sample weights. Defaults to None.
        eps (float, optional): Epsilon value to avoid division by zero. Defaults to 1e-8.

    Returns:
        np.ndarray: The calculated IPCW Brier score for each sample at each threshold. Shape (n_samples, n_thresholds).
    References:
        [1] Graf, E., Schmoor, C., Sauerbrei, W. & Schumacher, M. Assessment and comparison of prognostic classification schemes for survival data. Statistics in Medicine 18, 2529-2545 (1999).
        [2] Rindt, D., Hu, R., Steinsaltz, D. & Sejdinovic, D. Survival regression with proper scoring rules and monotonic neural networks. in Proceedings of The 25th International Conference on Artificial Intelligence and Statistics 1190-1205 (PMLR, 2022).
        [3] Jonkers, J., Van Wallendael, G., Duchateau, L., & Van Hoecke, S. (2026). Proper Scoring Rules for Right-Censored Survival Data. arXiv preprint arXiv:2606.06393.
    """
    event_time = np.asarray(event_time)
    event = np.asarray(event)
    eval_times = np.asarray(eval_times)
    censoring_survival_at_eval_times = np.asarray(censoring_survival_at_eval_times)
    censoring_survival = np.asarray(censoring_survival)
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")
    if event_time.shape[0] != censoring_survival.shape[0]:
        raise ValueError("event_time and censoring_survival must have the same length")
    if eval_times.shape[0] != censoring_survival_at_eval_times.shape[1]:
        raise ValueError(
            "eval_times and censoring_survival_at_eval_times must have the same length"
        )
    pred_cdf = survival_to_cdf(y_pred_survival)
    pred_prob_event = get_cdf(pred_cdf, np.expand_dims(eval_times, 0), method="interpolation")
    score = (
        (1 - pred_prob_event) ** 2 * event[:, None] * (event_time[:, None] <= eval_times)
    ) / np.clip(censoring_survival[:, None], eps, None) + (
        pred_prob_event**2 * (event_time[:, None] > eval_times)
    ) / np.clip(
        censoring_survival_at_eval_times, eps, None
    )
    sample_weight = validate_sample_weight(
        sample_weight,
        event_time.shape[0],
        target_name="event_time",
        require_positive_sum=False,
    )
    if sample_weight is not None:
        score *= sample_weight[:, None]
    return score


def brier_score_loss_ipcw_cens_dist(
    event_time: ArrayLike,
    event: ArrayLike,
    eval_times: ArrayLike,
    y_pred_survival: ArrayLike | list[ArrayLike],
    y_pred_censoring: ArrayLike | list[ArrayLike],
    sample_weight: ArrayLike | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Calculate the IPCW Brier score for right-censored survival data.

    This version derives the IPCW weights directly from a predicted censoring
    survival curve `y_pred_censoring`, assumed to have the same format as
    `y_pred_survival`.

    Args:
        event_time (ArrayLike): Observed times (event or censoring times). Shape (n_samples,)
        event (ArrayLike): Event indicators (1 if event occurred, 0 if censored). Shape (n_samples,)
        eval_times (ArrayLike): Time points at which to evaluate the Brier score. Shape (n_eval_times,)
        y_pred_survival (ArrayLike | list[ArrayLike]): Predicted event survival curves.
            Same format as in your current function.
        y_pred_censoring (ArrayLike | list[ArrayLike]): Predicted censoring survival curves
            G(t | x) = P(C > t | x), in the same format as `y_pred_survival`.
        sample_weight (ArrayLike | None, optional): Sample weights. Defaults to None.
        eps (float, optional): Small constant to avoid division by zero. Defaults to 1e-8.

    Returns:
        np.ndarray: IPCW Brier score per sample and threshold. Shape (n_samples, n_eval_times)
    References:
        [1] Graf, E., Schmoor, C., Sauerbrei, W. & Schumacher, M. Assessment and comparison of prognostic classification schemes for survival data. Statistics in Medicine 18, 2529-2545 (1999).
        [2] Rindt, D., Hu, R., Steinsaltz, D. & Sejdinovic, D. Survival regression with proper scoring rules and monotonic neural networks. in Proceedings of The 25th International Conference on Artificial Intelligence and Statistics 1190-1205 (PMLR, 2022).
        [3] Jonkers, J., Van Wallendael, G., Duchateau, L., & Van Hoecke, S. (2026). Proper Scoring Rules for Right-Censored Survival Data. arXiv preprint arXiv:2606.06393.
    """
    # Censoring survival G(t) = P(C > t)
    # We obtain it as 1 - F_C(t), where F_C is the censoring CDF
    y_pred_censoring_cdf = survival_to_cdf(y_pred_censoring)
    eval_times = np.asarray(eval_times)
    prob_cens_eval_times = 1.0 - get_cdf(
        y_pred_censoring_cdf, eval_times.reshape(1, -1), method="interpolation"
    )
    prob_cens = 1.0 - get_cdf(y_pred_censoring_cdf, event_time, method="interpolation")

    return brier_score_loss_ipcw(
        event_time=event_time,
        event=event,
        eval_times=eval_times,
        y_pred_survival=y_pred_survival,
        censoring_survival_at_eval_times=prob_cens_eval_times,
        censoring_survival=prob_cens,
        sample_weight=sample_weight,
        eps=eps,
    )


def integrated_brier_score_loss_ipcw(
    event_time: ArrayLike,
    event: ArrayLike,
    y_pred_survival: ArrayLike | list[ArrayLike],
    y_pred_censoring: ArrayLike | list[ArrayLike],
    sample_weight: ArrayLike | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Calculate the IPCW integrated brier score for right-censored survival data.

    The IPCW integrated brier score is a proper scoring rule for right-censored data, see Graf et al. (1999) and Rindt et al. (2022), under the assumption that the censoring distribution is correctly specified/known.

    Args:
        event_time (ArrayLike): Observed times (either event times or censoring times). (n_samples,)
        event (ArrayLike): Event indicators (1 if event occurred, 0 if censored). (n_samples,)
        y_pred_survival (ArrayLike | list[ArrayLike]): Predicted survival probabilities. Shape (n_samples, n_time_bins, 2).
        y_pred_censoring (ArrayLike | list[ArrayLike]): Predicted censoring survival curves. Shape (n_samples, n_time_bins, 2).
        sample_weight (ArrayLike | None, optional): Sample weights. Defaults to None.
        eps (float, optional): Epsilon value to avoid division by zero. Defaults to 1e-8.
    Returns:
        np.ndarray: The calculated IPCW integrated Brier score for each sample. Shape (n_samples,).
    References:
        [1] Graf, E., Schmoor, C., Sauerbrei, W. & Schumacher, M. Assessment and comparison of prognostic classification schemes for survival data. Statistics in Medicine 18, 2529-2545 (1999).
        [2] Rindt, D., Hu, R., Steinsaltz, D. & Sejdinovic, D. Survival regression with proper scoring rules and monotonic neural networks. in Proceedings of The 25th International Conference on Artificial Intelligence and Statistics 1190-1205 (PMLR, 2022).
        [3] Jonkers, J., Van Wallendael, G., Duchateau, L., & Van Hoecke, S. (2026). Proper Scoring Rules for Right-Censored Survival Data. arXiv preprint arXiv:2606.06393.
    """
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)

    return np.mean(
        brier_score_loss_ipcw_cens_dist(
            event_time=event_time,
            event=event,
            eval_times=np.unique(event_time),  # Integrate over unique observed times
            y_pred_survival=y_pred_survival,
            y_pred_censoring=y_pred_censoring,
            sample_weight=sample_weight,
            eps=eps,
        ),
        axis=1,  # Average over thresholds
    )


def binary_negative_log_likelihood_ipcw(
    event_time: ArrayLike,
    event: ArrayLike,
    eval_times: ArrayLike,
    y_pred_survival: ArrayLike | list[ArrayLike],
    censoring_survival_at_eval_times: ArrayLike,
    censoring_survival: ArrayLike,
    sample_weight: ArrayLike | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Calculate the IPCW binomial negative log-likelihood for right-censored survival data.

    The IPCW binomial negative log-likelihood is a proper scoring rule for right-censored data, see Graf et al. (1999) and Rindt et al. (2022), under the assumption that the censoring distribution is correctly specified/known.

    Args:
        event_time (ArrayLike): Observed times (either event times or censoring times). (n_samples,)
        event (ArrayLike): Event indicators (1 if event occurred, 0 if censored). (n_samples,)
        eval_times (ArrayLike): Time points at which to evaluate the log-likelihood. Shape (n_eval_times,).
        y_pred_survival (ArrayLike | list[ArrayLike]): Predicted survival probabilities. Shape (n_samples, n_time_bins, 2).
        censoring_survival_at_eval_times (ArrayLike): Predicted censoring survival probabilities at evaluation times. Shape (n_samples, n_eval_times).
        censoring_survival (ArrayLike): Predicted censoring survival probabilities at observed times. Shape (n_samples,).
        sample_weight (ArrayLike | None, optional): Sample weights. Defaults to None.
        eps (float, optional): Epsilon value to avoid division by zero. Defaults to 1e-8.
    Returns:
        np.ndarray: The calculated IPCW binomial negative log-likelihood for each sample at each threshold. Shape (n_samples, n_thresholds).
    References:
        [1] Graf, E., Schmoor, C., Sauerbrei, W. & Schumacher, M. Assessment and comparison of prognostic classification schemes for survival data. Statistics in Medicine 18, 2529–2545 (1999).
        [2] Rindt, D., Hu, R., Steinsaltz, D. & Sejdinovic, D. Survival regression with proper scoring rules and monotonic neural networks. in Proceedings of The 25th International Conference on Artificial Intelligence and Statistics 1190–1205 (PMLR, 2022).
    """
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)
    eval_times = np.asarray(eval_times, dtype=float)
    censoring_survival_at_eval_times = np.asarray(censoring_survival_at_eval_times, dtype=float)
    censoring_survival = np.asarray(censoring_survival, dtype=float)

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if eval_times.ndim != 1:
        raise ValueError("eval_times must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")
    if censoring_survival.shape != event_time.shape:
        raise ValueError("censoring_survival must have shape (n_samples,)")
    if censoring_survival_at_eval_times.shape != (event_time.shape[0], eval_times.shape[0]):
        raise ValueError(
            "censoring_survival_at_eval_times must have shape "
            "(n_samples, n_eval_times)"
        )

    pred_cdf = survival_to_cdf(y_pred_survival)
    pred_prob_event = get_cdf(pred_cdf, eval_times.reshape(1, -1), method="interpolation")
    score = -(
        np.log(np.clip(pred_prob_event, eps, None))
        * event[:, None]
        * (event_time[:, None] <= eval_times)
        / np.clip(censoring_survival[:, None], eps, None)
        + np.log(np.clip(1 - pred_prob_event, eps, None))
        * (event_time[:, None] > eval_times)
        / np.clip(censoring_survival_at_eval_times, eps, None)
    )
    sample_weight = validate_sample_weight(
        sample_weight,
        event_time.shape[0],
        target_name="event_time",
        require_positive_sum=False,
    )
    if sample_weight is not None:
        score *= sample_weight[:, None]
    return score


def integrated_binary_negative_log_likelihood_ipcw(
    event_time: ArrayLike,
    event: ArrayLike,
    y_pred_survival: ArrayLike | list[ArrayLike],
    y_pred_censoring: ArrayLike | list[ArrayLike],
    sample_weight: ArrayLike | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Calculate the integrated IPCW binary negative log-likelihood.

    This evaluates `binary_negative_log_likelihood_ipcw` at the unique observed
    times and averages over those evaluation times for each sample.

    Args:
        event_time (ArrayLike): Observed times (event or censoring times). Shape (n_samples,).
        event (ArrayLike): Event indicators (1 if event occurred, 0 if censored). Shape (n_samples,).
        y_pred_survival (ArrayLike | list[ArrayLike]): Predicted event survival curves.
        y_pred_censoring (ArrayLike | list[ArrayLike]): Predicted censoring survival curves.
        sample_weight (ArrayLike | None, optional): Sample weights. Defaults to None.
        eps (float, optional): Small constant to avoid division by zero. Defaults to 1e-8.

    Returns:
        np.ndarray: Integrated IPCW binary negative log-likelihood per sample. Shape (n_samples,).
    """
    event_time = np.asarray(event_time, dtype=float)
    eval_times = np.unique(event_time)

    y_pred_censoring_cdf = survival_to_cdf(y_pred_censoring)
    censoring_survival_at_eval_times = 1.0 - np.asarray(
        get_cdf(y_pred_censoring_cdf, eval_times.reshape(1, -1), method="interpolation"),
        dtype=float,
    )
    if censoring_survival_at_eval_times.ndim == 1:
        censoring_survival_at_eval_times = censoring_survival_at_eval_times[None, :]

    censoring_survival = 1.0 - np.asarray(
        get_cdf(y_pred_censoring_cdf, event_time, method="interpolation"),
        dtype=float,
    ).reshape(-1)

    return np.mean(
        binary_negative_log_likelihood_ipcw(
            event_time=event_time,
            event=event,
            eval_times=eval_times,
            y_pred_survival=y_pred_survival,
            censoring_survival_at_eval_times=censoring_survival_at_eval_times,
            censoring_survival=censoring_survival,
            sample_weight=sample_weight,
            eps=eps,
        ),
        axis=1,
    )


def neg_log_likelihood_survival(
    event_time: ArrayLike,
    event: ArrayLike,
    y_pred_likelihood: ArrayLike,
    y_pred_pit: ArrayLike,
    sample_weight: ArrayLike | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Calculate the negative logarithmic score for continuous survival analysis.

    This is a proper scoring rule for right-censored data (see Rindt et al. (2022)). Note that this requires acces to the likelihood of the predictive distribution at event times, which is not always available for all models. If not available, one can use the discrete version of the logarithmic score, see Yanagisawa et al. (2023).

    Args:
        event_time (ArrayLike): Observed times (either event times or censoring times). (n_samples,)
        event (ArrayLike): Event indicators (1 if event occurred, 0 if censored). (n_samples,)
        y_pred_likelihood (ArrayLike): Predicted likelihood values. (n_samples,)
        y_pred_pit (ArrayLike): Predicted probability integral transform values. (n_samples,)
        sample_weight (ArrayLike | None, optional): Sample weights. Defaults to None.
        eps (float, optional): Epsilon value to avoid division by zero. Defaults to 1e-8.

    Returns:
        np.ndarray: The calculated logarithmic score for each sample. (n_samples,).

    References:
        [1] Rindt, D., Hu, R., Steinsaltz, D. & Sejdinovic, D. Survival regression with proper scoring rules and monotonic neural networks. in Proceedings of The 25th International Conference on Artificial Intelligence and Statistics 1190–1205 (PMLR, 2022).
        [2] Jonkers, J., Van Wallendael, G., Duchateau, L., & Van Hoecke, S. (2026). Proper Scoring Rules for Right-Censored Survival Data. arXiv preprint arXiv:2606.06393.
    """
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)
    y_pred_likelihood = np.asarray(y_pred_likelihood, dtype=float)
    y_pred_pit = np.asarray(y_pred_pit, dtype=float)

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if y_pred_likelihood.ndim != 1:
        raise ValueError("y_pred_likelihood must be a 1D array")
    if y_pred_pit.ndim != 1:
        raise ValueError("y_pred_pit must be a 1D array")
    if event.shape[0] != event_time.shape[0]:
        raise ValueError("event and event_time must have the same length")
    if y_pred_likelihood.shape[0] != event_time.shape[0]:
        raise ValueError("y_pred_likelihood and event_time must have the same length")
    if y_pred_pit.shape[0] != event_time.shape[0]:
        raise ValueError("y_pred_pit and event_time must have the same length")

    score = np.zeros(event_time.shape[0])
    score[event == 1] = -np.log(np.clip(y_pred_likelihood[event == 1], eps, None))
    score[event == 0] = -np.log(np.clip(1 - y_pred_pit[event == 0], eps, 1.0))
    sample_weight = validate_sample_weight(
        sample_weight,
        event_time.shape[0],
        target_name="event_time",
        require_positive_sum=False,
    )
    if sample_weight is not None:
        score *= sample_weight
    return score


# ---------------------------------------------------------------------
# CRPS (localized & marginalized, from Jonkers et al. (2026)
# ---------------------------------------------------------------------


def brier_score_loss_localized(
    event_time: ArrayLike,
    event: ArrayLike,
    fixed_censor_time: ArrayLike,
    eval_times: ArrayLike,
    y_pred_cdf: ArrayLike | list[ArrayLike],
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """Calculate the localized Brier score for right-censored survival data.

    For each sample i with fixed censoring time c_i, this computes the ordinary
    binary Brier score at each evaluation time using:
      - localized observed outcome y_i^obs = min(t_i, c_i)
      - localized predictive CDF F_{c_i}^flat, where F_{c_i}^flat(z)=1 for z>=c_i.

    Args:
        event_time (ArrayLike): Observed or latent times. Shape (n_samples,)
        event (ArrayLike): Event indicators (kept for API consistency), shape (n_samples,).
        fixed_censor_time (ArrayLike): Fixed censoring times c. Shape (n_samples,) or scalar.
        eval_times (ArrayLike): Evaluation times. Shape (n_eval_times,).
        y_pred_cdf (ArrayLike | list[ArrayLike]): Predicted CDF values. Shape
            (n_samples, n_time_bins, 2) or list of per-sample CDF arrays.
        sample_weight (ArrayLike | None, optional): Sample weights. Defaults to None.
        reduction (str | None, optional): 'mean', 'sum', or None.

    Returns:
        float | np.ndarray:
            - (n_eval_times,) for 'mean'/'sum'
            - (n_samples, n_eval_times) for None
    """
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)
    eval_times = np.asarray(eval_times, dtype=float)

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")
    if eval_times.ndim != 1:
        raise ValueError("eval_times must be a 1D array")

    n_samples = event_time.shape[0]

    fixed_censor_time = np.asarray(fixed_censor_time, dtype=float)
    if fixed_censor_time.ndim == 0:
        fixed_censor_time = np.repeat(fixed_censor_time, n_samples)
    if fixed_censor_time.shape != (n_samples,):
        raise ValueError(
            f"fixed_censor_time must have shape ({n_samples},), got {fixed_censor_time.shape}."
        )

    y_obs = np.minimum(event_time, fixed_censor_time)

    if isinstance(y_pred_cdf, list):
        if len(y_pred_cdf) != n_samples:
            raise ValueError("y_pred_cdf and event_time must have the same number of samples")

        y_pred_cdf_local = []
        for i, cdf_i in enumerate(y_pred_cdf):
            cdf_i = np.asarray(cdf_i, dtype=float).copy()
            thresholds = cdf_i[:, 0]
            c = fixed_censor_time[i]
            cdf_i[thresholds >= c, 1] = 1.0
            y_pred_cdf_local.append(cdf_i)
    else:
        y_pred_cdf = np.asarray(y_pred_cdf, dtype=float)
        if y_pred_cdf.ndim != 3 or y_pred_cdf.shape[-1] != 2:
            raise ValueError("y_pred_cdf must have shape (n_samples, n_time_bins, 2)")
        if y_pred_cdf.shape[0] != n_samples:
            raise ValueError("y_pred_cdf and event_time must have the same number of samples")

        y_pred_cdf_local = y_pred_cdf.copy()  # type: ignore
        thresholds = y_pred_cdf_local[:, :, 0]  # type: ignore
        censor_mask = thresholds >= fixed_censor_time[:, None]
        y_pred_cdf_local[:, :, 1] = np.where(censor_mask, 1.0, y_pred_cdf_local[:, :, 1])  # type: ignore

    # Pass eval_times as shape (1, n_eval_times) so get_cdf broadcasts over samples
    # instead of interpreting a 1D array as per-sample values when n_eval_times == n_samples.
    pred_prob = np.clip(
        np.asarray(
            get_cdf(y_pred_cdf_local, eval_times.reshape(1, -1), method="interpolation"),
            dtype=float,
        ),
        0,
        1,
    )
    if pred_prob.ndim == 0:
        pred_prob = pred_prob.reshape(1, 1)
    elif pred_prob.ndim == 1:
        if pred_prob.shape[0] == n_samples:
            pred_prob = pred_prob[:, None]
        elif pred_prob.shape[0] == eval_times.shape[0]:
            pred_prob = pred_prob[None, :]
        else:
            raise ValueError("Unexpected shape returned by get_cdf for pred_prob.")
    y_true_binary = (y_obs[:, None] <= eval_times[None, :]).astype(float)

    if reduction is None:
        reduction = "none"
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be one of {'mean', 'sum', 'none'}")

    if reduction == "none":
        per_time = [
            brier_score_loss(
                y_true=y_true_binary[:, j],
                y_pred_prob=pred_prob[:, j],
                sample_weight=None,
                reduction=None,
            )
            for j in range(eval_times.shape[0])
        ]
        return np.column_stack(per_time)

    per_time = [
        brier_score_loss(
            y_true=y_true_binary[:, j],
            y_pred_prob=pred_prob[:, j],
            sample_weight=sample_weight,
            reduction=reduction,
        )
        for j in range(eval_times.shape[0])
    ]
    return np.asarray(per_time, dtype=float)


def brier_score_loss_localized_scipy_dist(
    event_time: ArrayLike,
    event: ArrayLike,
    fixed_censor_time: ArrayLike,
    eval_times: ArrayLike,
    y_pred_dist: list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """Localized Brier score using scipy predictive distributions.

    This mirrors `brier_localized_survival`, but obtains event probabilities from
    distribution CDFs instead of discrete CDF arrays.
    """
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)
    eval_times = np.asarray(eval_times, dtype=float)

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")
    if eval_times.ndim != 1:
        raise ValueError("eval_times must be a 1D array")

    n_samples = event_time.shape[0]
    fixed_censor_time = np.asarray(fixed_censor_time, dtype=float)
    if fixed_censor_time.ndim == 0:
        fixed_censor_time = np.repeat(fixed_censor_time, n_samples)
    if fixed_censor_time.shape != (n_samples,):
        raise ValueError(
            f"fixed_censor_time must have shape ({n_samples},), got {fixed_censor_time.shape}."
        )

    dists = _normalize_scipy_dist_input(
        y_pred_dist,
        n_samples,
        name="y_pred_dist",
        required_methods=("cdf",),
    )
    y_obs = np.minimum(event_time, fixed_censor_time)

    pred_prob = np.zeros((n_samples, eval_times.shape[0]), dtype=float)
    for i in range(n_samples):
        c = float(fixed_censor_time[i])
        p_i = np.asarray(dists[i].cdf(eval_times), dtype=float)
        pred_prob[i] = np.where(eval_times >= c, 1.0, p_i)

    pred_prob = np.clip(pred_prob, 0, 1)
    y_true_binary = (y_obs[:, None] <= eval_times[None, :]).astype(float)

    if reduction is None:
        reduction = "none"
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be one of {'mean', 'sum', 'none'}")

    if reduction == "none":
        per_time = [
            brier_score_loss(
                y_true=y_true_binary[:, j],
                y_pred_prob=pred_prob[:, j],
                sample_weight=None,
                reduction=None,
            )
            for j in range(eval_times.shape[0])
        ]
        return np.column_stack(per_time)

    per_time = [
        brier_score_loss(
            y_true=y_true_binary[:, j],
            y_pred_prob=pred_prob[:, j],
            sample_weight=sample_weight,
            reduction=reduction,
        )
        for j in range(eval_times.shape[0])
    ]
    return np.asarray(per_time, dtype=float)


def brier_score_loss_marginalized_scipy_dist(
    event_time: ArrayLike,
    event: ArrayLike,
    eval_times: ArrayLike,
    y_pred_dist: list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous,
    y_pred_censoring_cdf: ArrayLike | list[ArrayLike] | None = None,
    y_pred_censoring_dist: (
        list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous | None
    ) = None,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
    eps: float = 1e-8,
    n_censor_grid: int = 128,
) -> float | np.ndarray:
    """Marginalized localized Brier score using scipy predictive distributions.

    For censoring, you can provide either:
      - `y_pred_censoring_cdf` (discrete CDF input), or
      - `y_pred_censoring_dist` (scipy distribution input).
    """
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)
    eval_times = np.asarray(eval_times, dtype=float)

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")
    if eval_times.ndim != 1:
        raise ValueError("eval_times must be a 1D array")
    if (y_pred_censoring_cdf is None) == (y_pred_censoring_dist is None):
        raise ValueError("Provide exactly one of y_pred_censoring_cdf or y_pred_censoring_dist.")

    n_samples = event_time.shape[0]
    dists = _normalize_scipy_dist_input(
        y_pred_dist,
        n_samples,
        name="y_pred_dist",
        required_methods=("cdf",),
    )

    censoring_curves = (
        _normalize_cdf_input(y_pred_censoring_cdf, n_samples, name="y_pred_censoring_cdf")
        if y_pred_censoring_cdf is not None
        else None
    )
    censoring_dists = (
        _normalize_scipy_dist_input(
            y_pred_censoring_dist,  # type: ignore[arg-type]
            n_samples,
            name="y_pred_censoring_dist",
            required_methods=("cdf", "ppf"),
        )
        if y_pred_censoring_dist is not None
        else None
    )

    score = np.zeros((n_samples, eval_times.shape[0]), dtype=float)

    for i in range(n_samples):
        y_i = float(event_time[i])
        if int(event[i]) == 0:
            c_values = np.array([y_i], dtype=float)
            c_weights = np.array([1.0], dtype=float)
        else:
            if censoring_curves is not None:
                c_values, c_weights = _conditional_censor_points_from_cdf(
                    np.asarray(censoring_curves[i], dtype=float),
                    y_i,
                    eps=eps,
                )
            else:
                c_values, c_weights = _conditional_censor_points_from_dist(
                    censoring_dists[i],  # type: ignore[index]
                    y_i,
                    n_grid=n_censor_grid,
                    eps=eps,
                )

        local_scores = np.zeros((len(c_values), eval_times.shape[0]), dtype=float)
        for j, c_val in enumerate(c_values):
            y_obs = min(y_i, float(c_val))
            pred_prob = np.asarray(dists[i].cdf(eval_times), dtype=float)
            pred_prob = np.where(eval_times >= c_val, 1.0, pred_prob)
            pred_prob = np.clip(pred_prob, 0, 1)
            y_true = (y_obs <= eval_times).astype(float)
            local_scores[j] = (y_true - pred_prob) ** 2

        score[i] = np.sum(local_scores * c_weights[:, None], axis=0)

    if reduction is None:
        reduction = "none"
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be one of {'mean', 'sum', 'none'}")

    sample_weight = validate_sample_weight(
        sample_weight,
        n_samples,
        target_name="event_time",
        require_positive_sum=False,
    )

    if reduction == "none":
        if sample_weight is not None:
            score *= sample_weight[:, None]
        return score

    return np.asarray(
        [reduce_samplewise(score[:, j], sample_weight, reduction) for j in range(score.shape[1])]
    )


def crps_localized(
    event_time: ArrayLike,
    event: ArrayLike,
    fixed_censor_time: ArrayLike,
    y_pred_cdf: ArrayLike | list[ArrayLike],
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """Calculate the localized CRPS for right-censored survival data under fixed censoring times.

    For each sample i with fixed censoring time c_i, this computes the ordinary CRPS
    of the censored predictive distribution F_{c_i}^flat at the censored outcome
    y_i^obs = min(t_i, c_i).

    In the discrete CDF representation, this is obtained by replacing all CDF values
    at thresholds >= c_i by 1, and evaluating CRPS at y_i^obs.

    Args:
        event_time (ArrayLike): Observed or latent times. Shape (n_samples,)
        event (ArrayLike): Event indicators (1 if event occurred before censoring, 0 if censored). Shape (n_samples,)
        fixed_censor_time (ArrayLike): Fixed censoring times c. Shape (n_samples,) or scalar.
        y_pred_cdf (ArrayLike | list[ArrayLike]): Predicted CDF values. Shape (n_samples, n_time_bins, 2)
            or list of per-sample CDF arrays.
        sample_weight (ArrayLike | None, optional): Sample weights. Defaults to None.
        reduction (str | None, optional): 'mean', 'sum', or None.

    Returns:
        float | np.ndarray: Localized CRPS according to reduction.
    """
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")

    n_samples = event_time.shape[0]

    fixed_censor_time = np.asarray(fixed_censor_time, dtype=float)
    if fixed_censor_time.ndim == 0:
        fixed_censor_time = np.repeat(fixed_censor_time, n_samples)
    if fixed_censor_time.shape != (n_samples,):
        raise ValueError(
            f"fixed_censor_time must have shape ({n_samples},), got {fixed_censor_time.shape}."
        )

    # Observed censored outcome y_obs = min(t, c)
    # If event_time is already the observed time, this is harmless.
    y_obs = np.minimum(event_time, fixed_censor_time)

    if isinstance(y_pred_cdf, list):
        if len(y_pred_cdf) != n_samples:
            raise ValueError("y_pred_cdf and event_time must have the same number of samples")

        y_pred_cdf_local = []
        for i, cdf_i in enumerate(y_pred_cdf):
            cdf_i = np.asarray(cdf_i, dtype=float).copy()
            thresholds = cdf_i[:, 0]
            c = fixed_censor_time[i]

            # Censor the predictive distribution: F_c^flat(z)=1 for z>=c
            cdf_i[thresholds >= c, 1] = 1.0
            y_pred_cdf_local.append(cdf_i)

    else:
        y_pred_cdf = np.asarray(y_pred_cdf, dtype=float)
        if y_pred_cdf.ndim != 3 or y_pred_cdf.shape[-1] != 2:
            raise ValueError("y_pred_cdf must have shape (n_samples, n_time_bins, 2)")
        if y_pred_cdf.shape[0] != n_samples:
            raise ValueError("y_pred_cdf and event_time must have the same number of samples")

        y_pred_cdf_local = y_pred_cdf.copy()  # type: ignore
        thresholds = y_pred_cdf_local[:, :, 0]  # type: ignore

        # Set F_c^flat(z)=1 for z>=c samplewise
        censor_mask = thresholds >= fixed_censor_time[:, None]
        y_pred_cdf_local[:, :, 1] = np.where(censor_mask, 1.0, y_pred_cdf_local[:, :, 1])  # type: ignore

    return crps_cdf(
        y_true=y_obs,
        y_pred_cdf=y_pred_cdf_local,
        sample_weight=sample_weight,
        reduction=reduction,
    )


def _normalize_scipy_dist_input(
    y_pred_dist: list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous,
    n_samples: int,
    *,
    name: str,
    required_methods: tuple[str, ...] = ("cdf",),
) -> list[scipy.stats.rv_continuous]:
    """Normalize scipy distribution input to one frozen distribution per sample."""
    if isinstance(y_pred_dist, list):
        if len(y_pred_dist) != n_samples:
            raise ValueError(f"{name} must have length {n_samples}, got {len(y_pred_dist)}.")
        dists = y_pred_dist
    else:
        dists = [y_pred_dist for _ in range(n_samples)]

    for i, dist_i in enumerate(dists):
        for method in required_methods:
            if not hasattr(dist_i, method):
                raise ValueError(f"{name}[{i}] must expose a '{method}' method.")
    return dists


def _draw_dist_samples(
    dist: scipy.stats.rv_continuous,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample from a scipy distribution with a best-effort random_state handoff."""
    try:
        samples = dist.rvs(size=size, random_state=rng)
    except TypeError:
        samples = dist.rvs(size=size)
    samples = np.asarray(samples, dtype=float).reshape(-1)
    if samples.shape[0] != size:
        raise ValueError(
            f"Distribution sampling produced {samples.shape[0]} values, expected {size}."
        )
    return samples


def _conditional_censor_points_from_cdf(
    censoring_cdf_curve: np.ndarray,
    y_observed: float,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Support points and weights for C | C >= y from a discrete censoring CDF."""
    c_thresholds, c_pmf = cdf_point_masses(censoring_cdf_curve)
    support_mask = c_thresholds >= y_observed

    if not np.any(support_mask):
        return np.array([y_observed], dtype=float), np.array([1.0], dtype=float)

    surv_left = float(np.sum(c_pmf[support_mask]))
    surv_left = float(np.clip(surv_left, eps, None))
    cond_weights = c_pmf[support_mask] / surv_left
    cond_points = c_thresholds[support_mask]
    return cond_points, cond_weights


def _conditional_censor_points_from_dist(
    censoring_dist: scipy.stats.rv_continuous,
    y_observed: float,
    n_grid: int = 128,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Approximate support points and weights for C | C >= y using quantile quadrature."""
    if n_grid <= 0:
        raise ValueError("n_grid must be a positive integer.")

    f_y = float(np.clip(censoring_dist.cdf(y_observed), 0.0, 1.0 - eps))
    tail_prob = float(np.clip(1.0 - f_y, eps, None))

    # Midpoint quadrature on u ~ Uniform(F(y), 1)
    u = f_y + tail_prob * ((np.arange(n_grid, dtype=float) + 0.5) / float(n_grid))
    u = np.clip(u, eps, 1.0 - eps)
    c_vals = np.asarray(censoring_dist.ppf(u), dtype=float)
    c_vals = np.where(np.isfinite(c_vals), c_vals, y_observed)
    c_vals = np.maximum(c_vals, y_observed)
    weights = np.full(n_grid, 1.0 / float(n_grid), dtype=float)
    return c_vals, weights


def crps_marginalized(
    event_time: ArrayLike,
    event: ArrayLike,
    y_pred_cdf: ArrayLike | list[ArrayLike],
    y_pred_censoring_cdf: ArrayLike | list[ArrayLike],
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
    eps: float = 1e-8,
) -> float | np.ndarray:
    """Calculate the marginalized localized CRPS for right-censored survival data.

    This implements
        \\bar S_CRPS(F; Y, Delta, X)
        = E[ S^flat_{CRPS,C}(F; Y, X) | Y, Delta, X ]

    by averaging the localized CRPS over the conditional law of C given (Y, Delta, X).

    For censored observations (Delta = 0), C = Y exactly, so the score collapses to the
    localized score at c = Y.

    For uncensored observations (Delta = 1), the conditional law is the censoring law
    truncated to {C >= Y}, and the marginalized score is a weighted average of localized
    scores over all such censoring times.

    Args:
        event_time (ArrayLike): Observed times Y = min(T, C). Shape (n_samples,)
        event (ArrayLike): Event indicators Delta (1 if event occurred, 0 if censored). Shape (n_samples,)
        y_pred_cdf (ArrayLike | list[ArrayLike]): Predicted event CDF values. Shape (n_samples, n_time_bins, 2),
            a list of per-sample CDF arrays, or a single shared array of shape (n_time_bins, 2).
        y_pred_censoring_cdf (ArrayLike | list[ArrayLike]): Predicted censoring CDF values. Same accepted formats
            as y_pred_cdf. May be shared across all samples or sample-specific.
        sample_weight (ArrayLike | None, optional): Sample weights. Defaults to None.
        reduction (str | None, optional): 'mean', 'sum', or None.
        eps (float, optional): Small constant for numerical stability. Defaults to 1e-8.

    Returns:
        float | np.ndarray: Marginalized localized CRPS according to reduction.
    """
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")

    if reduction is None:
        reduction = "none"
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be one of {'mean', 'sum', 'none'}")

    n_samples = event_time.shape[0]

    score = np.zeros(n_samples, dtype=float)

    for i in range(n_samples):
        y_i = float(event_time[i])
        delta_i = int(event[i])

        # Localized score needs the event CDF for just this sample
        event_curve_i = np.asarray(y_pred_cdf[i])  # type: ignore

        if delta_i == 0:
            # C = Y exactly
            score[i] = crps_localized(
                event_time=np.array([y_i], dtype=float),
                event=np.array([0], dtype=int),
                fixed_censor_time=np.array([y_i], dtype=float),
                y_pred_cdf=event_curve_i[None, :, :],  # type: ignore
                sample_weight=None,
                reduction="mean",
            )
            continue

        # Delta = 1: average over C | C >= Y
        c_thresholds, c_pmf = cdf_point_masses(y_pred_censoring_cdf[i])  # type: ignore
        support_mask = c_thresholds >= y_i

        surv_left = float(np.sum(c_pmf[support_mask]))
        surv_left = float(np.clip(surv_left, eps, None))
        cond_weights = c_pmf[support_mask] / surv_left

        local_scores = np.zeros(np.sum(support_mask), dtype=float)  # type: ignore
        for j, c_val in enumerate(c_thresholds[support_mask]):
            local_scores[j] = crps_localized(
                event_time=np.array([y_i], dtype=float),
                event=np.array([1], dtype=int),
                fixed_censor_time=np.array([float(c_val)], dtype=float),
                y_pred_cdf=event_curve_i[None, :, :],  # type: ignore
                sample_weight=None,
                reduction="mean",
            )

        score[i] = float(np.sum(cond_weights * local_scores))

    sample_weight = validate_sample_weight(
        sample_weight,
        n_samples,
        target_name="event_time",
        require_positive_sum=False,
    )

    if reduction == "none":
        if sample_weight is not None:
            score *= sample_weight
        return score

    return reduce_samplewise(score, sample_weight, reduction)


def crps_localized_scipy_dist(
    event_time: ArrayLike,
    event: ArrayLike,
    fixed_censor_time: ArrayLike,
    y_pred_dist: list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
    n_draws: int = 2048,
    random_state: int | np.random.Generator | None = None,
) -> float | np.ndarray:
    """Localized CRPS using scipy predictive distributions via Monte Carlo."""
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")
    if n_draws <= 1:
        raise ValueError("n_draws must be greater than 1.")

    n_samples = event_time.shape[0]
    fixed_censor_time = np.asarray(fixed_censor_time, dtype=float)
    if fixed_censor_time.ndim == 0:
        fixed_censor_time = np.repeat(fixed_censor_time, n_samples)
    if fixed_censor_time.shape != (n_samples,):
        raise ValueError(
            f"fixed_censor_time must have shape ({n_samples},), got {fixed_censor_time.shape}."
        )

    dists = _normalize_scipy_dist_input(
        y_pred_dist,
        n_samples,
        name="y_pred_dist",
        required_methods=("rvs",),
    )
    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )

    y_obs = np.minimum(event_time, fixed_censor_time)
    score = np.zeros(n_samples, dtype=float)

    for i in range(n_samples):
        c_i = float(fixed_censor_time[i])
        samples_i = _draw_dist_samples(dists[i], n_draws, rng)
        samples_i_local = np.minimum(samples_i, c_i)
        score[i] = float(
            crps_samples(
                y_true=np.array([y_obs[i]], dtype=float),
                y_pred_samples=samples_i_local[None, :],
                sample_weight=None,
                reduction="mean",
            )
        )

    sample_weight = validate_sample_weight(
        sample_weight,
        n_samples,
        target_name="event_time",
        require_positive_sum=False,
    )

    if reduction is None:
        reduction = "none"
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be one of {'mean', 'sum', 'none'}")
    if reduction == "none":
        if sample_weight is not None:
            score *= sample_weight
        return score
    return reduce_samplewise(score, sample_weight, reduction)


def crps_marginalized_scipy_dist(
    event_time: ArrayLike,
    event: ArrayLike,
    y_pred_dist: list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous,
    y_pred_censoring_cdf: ArrayLike | list[ArrayLike] | None = None,
    y_pred_censoring_dist: (
        list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous | None
    ) = None,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
    n_draws: int = 2048,
    n_censor_grid: int = 128,
    eps: float = 1e-8,
    random_state: int | np.random.Generator | None = None,
) -> float | np.ndarray:
    """Marginalized localized CRPS using scipy predictive distributions."""
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")
    if (y_pred_censoring_cdf is None) == (y_pred_censoring_dist is None):
        raise ValueError("Provide exactly one of y_pred_censoring_cdf or y_pred_censoring_dist.")

    n_samples = event_time.shape[0]
    dists = _normalize_scipy_dist_input(
        y_pred_dist,
        n_samples,
        name="y_pred_dist",
        required_methods=("rvs",),
    )
    censoring_curves = (
        _normalize_cdf_input(y_pred_censoring_cdf, n_samples, name="y_pred_censoring_cdf")
        if y_pred_censoring_cdf is not None
        else None
    )
    censoring_dists = (
        _normalize_scipy_dist_input(
            y_pred_censoring_dist,  # type: ignore[arg-type]
            n_samples,
            name="y_pred_censoring_dist",
            required_methods=("cdf", "ppf"),
        )
        if y_pred_censoring_dist is not None
        else None
    )

    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    score = np.zeros(n_samples, dtype=float)

    for i in range(n_samples):
        y_i = float(event_time[i])
        samples_i = _draw_dist_samples(dists[i], n_draws, rng)

        if int(event[i]) == 0:
            c_values = np.array([y_i], dtype=float)
            c_weights = np.array([1.0], dtype=float)
        else:
            if censoring_curves is not None:
                c_values, c_weights = _conditional_censor_points_from_cdf(
                    np.asarray(censoring_curves[i], dtype=float),
                    y_i,
                    eps=eps,
                )
            else:
                c_values, c_weights = _conditional_censor_points_from_dist(
                    censoring_dists[i],  # type: ignore[index]
                    y_i,
                    n_grid=n_censor_grid,
                    eps=eps,
                )

        local_scores = np.zeros(len(c_values), dtype=float)
        for j, c_val in enumerate(c_values):
            y_obs = min(y_i, float(c_val))
            samples_local = np.minimum(samples_i, float(c_val))
            local_scores[j] = float(
                crps_samples(
                    y_true=np.array([y_obs], dtype=float),
                    y_pred_samples=samples_local[None, :],
                    sample_weight=None,
                    reduction="mean",
                )
            )

        score[i] = float(np.sum(local_scores * c_weights))

    sample_weight = validate_sample_weight(
        sample_weight,
        n_samples,
        target_name="event_time",
        require_positive_sum=False,
    )

    if reduction is None:
        reduction = "none"
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be one of {'mean', 'sum', 'none'}")
    if reduction == "none":
        if sample_weight is not None:
            score *= sample_weight
        return score
    return reduce_samplewise(score, sample_weight, reduction)


def _broadcast_censor_time(
    censor_time: ArrayLike | float,
    n_samples: int,
    d: int,
) -> np.ndarray:
    """Broadcast censoring times to shape (n_samples, d)."""
    c = np.asarray(censor_time, dtype=float)

    if c.ndim == 0:
        return np.full((n_samples, d), float(c))

    if c.ndim == 1:
        if d == 1 and c.shape[0] == n_samples:
            return c[:, None]
        if c.shape[0] == d:
            return np.broadcast_to(c[None, :], (n_samples, d)).copy()
        raise ValueError(
            f"1D censor_time must have length {n_samples} (univariate) or {d} "
            f"(shared multivariate censoring vector), got {c.shape[0]}."
        )

    if c.ndim == 2 and c.shape == (n_samples, d):
        return c

    raise ValueError(
        f"censor_time must be scalar, shape ({n_samples},), shape ({d},), "
        f"or shape ({n_samples}, {d}). Got shape {c.shape}."
    )


def energy_score_localized(
    event_time: ArrayLike,
    event: ArrayLike,
    fixed_censor_time: ArrayLike | float,
    y_pred_samples: ArrayLike,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """Calculate the localized Energy Score for right-censored survival data.

    For each sample i with fixed censoring time c_i, this computes the ordinary
    energy score of the censored predictive sample distribution at the censored
    outcome y_i^obs = min(t_i, c_i), using the componentwise censoring map.

    In the sample representation, this is obtained by replacing each predictive
    sample z by min(z, c_i) componentwise and evaluating the ordinary energy
    score at y_i^obs = min(t_i, c_i).

    Args:
        event_time (ArrayLike): Observed or latent times. Shape (n_samples,) or (n_samples, d).
        event (ArrayLike): Event indicators. Shape (n_samples,). Kept for API consistency;
            not used directly in the localized fixed-censoring score.
        fixed_censor_time (ArrayLike | float): Fixed censoring times c. Scalar, shape (n_samples,),
            shape (d,), or shape (n_samples, d).
        y_pred_samples (ArrayLike): Predicted samples. Shape (n_samples, n_draws) or
            (n_samples, n_draws, d).
        sample_weight (ArrayLike | None, optional): Sample weights.
        reduction (str | None, optional): 'mean', 'sum', or None.

    Returns:
        float | np.ndarray: Localized energy score according to reduction.
    """
    event = np.asarray(event, dtype=int)
    y_pred_samples = _to_3d_samples(y_pred_samples)
    n_samples, _, d = y_pred_samples.shape
    y_true = _to_2d_observed(event_time, n_samples=n_samples)

    if y_true.shape[1] != d:
        raise ValueError(
            f"Observed dimension ({y_true.shape[1]}) and predictive sample dimension ({d}) must match."
        )
    if event.ndim != 1 or event.shape[0] != n_samples:
        raise ValueError("event must be a 1D array of length n_samples.")

    c = _broadcast_censor_time(fixed_censor_time, n_samples, d)

    # Localized observed outcome and localized predictive samples
    y_obs = np.minimum(y_true, c)
    y_pred_samples_local = np.minimum(y_pred_samples, c[:, None, :])

    return energy_score(
        y_true=y_obs,
        y_pred_samples=y_pred_samples_local,
        sample_weight=sample_weight,
        reduction=reduction,
    )


def _all_coordinates_observed(event: ArrayLike, n_samples: int, d: int) -> np.ndarray:
    """Per-row indicator that every coordinate is observed, from event of shape (n,) or (n, d)."""
    event = np.asarray(event, dtype=int)
    if event.ndim == 1 and event.shape[0] == n_samples:
        return event != 0
    if event.ndim == 2 and event.shape == (n_samples, d):
        return np.all(event != 0, axis=1)
    raise ValueError(f"event must have shape ({n_samples},) or ({n_samples}, {d}), got {event.shape}.")


def energy_score_marginalized(
    event_time: ArrayLike,
    event: ArrayLike,
    y_pred_samples: ArrayLike,
    censor_time_samples: ArrayLike,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """Calculate the marginalized localized Energy Score for right-censored survival data.

    This implements the localized-then-marginalized construction:
        \\bar S_ES(F; Y, Delta, X)
        = E[ S^flat_{ES,C}(F; Y, X) | Y, Delta, X ].

    Since the energy score is sample-based, the marginalization is approximated by
    averaging the localized energy score over samples from the conditional censoring
    law C | Y, Delta, X.

    The censoring time C is shared by all d coordinates, Y_k = min(T_k, C). If at least one
    coordinate is censored, C is observed exactly as C = max_k Y_k (censored coordinates equal
    C and observed ones do not exceed it), so the score collapses to the localized score at that
    C. If every coordinate is observed, C >= max_k Y_k is unknown and the score is averaged over
    the provided censoring-time samples. For d = 1 this is standard univariate right censoring
    (C = Y when censored).

    Args:
        event_time (ArrayLike): Observed times Y = min(T, C). Shape (n_samples,) or (n_samples, d).
        event (ArrayLike): Event indicators Delta. Shape (n_samples,), with 1 if every coordinate
            is observed and 0 if at least one is censored, or (n_samples, d) with one indicator
            per coordinate.
        y_pred_samples (ArrayLike): Predicted samples. Shape (n_samples, n_draws) or
            (n_samples, n_draws, d).
        censor_time_samples (ArrayLike): Samples of the shared censoring time from its conditional
            law C | C >= max_k Y_k, X, used for rows with every coordinate observed. Shape
            (n_samples, n_censor_draws); shape (n_samples, n_censor_draws, d) is accepted when the
            draws are identical across coordinates.
        sample_weight (ArrayLike | None, optional): Sample weights.
        reduction (str | None, optional): 'mean', 'sum', or None.

    Returns:
        float | np.ndarray: Marginalized localized energy score according to reduction.
    """
    y_pred_samples = _to_3d_samples(y_pred_samples)
    n_samples, _, d = y_pred_samples.shape
    y_true = _to_2d_observed(event_time, n_samples=n_samples)

    if y_true.shape[1] != d:
        raise ValueError(
            f"Observed dimension ({y_true.shape[1]}) and predictive sample dimension ({d}) must match."
        )
    all_observed = _all_coordinates_observed(event, n_samples, d)

    c_samples = np.asarray(censor_time_samples, dtype=float)
    if c_samples.ndim == 3:
        if c_samples.shape[2] not in (1, d):
            raise ValueError(
                f"Censoring-time sample dimension ({c_samples.shape[2]}) must be 1 or match the observed/sample "
                f"dimension ({d})."
            )
        if not np.array_equal(c_samples, np.broadcast_to(c_samples[:, :, :1], c_samples.shape)):
            raise ValueError("censor_time_samples must be identical across coordinates: the censoring time is shared.")
        c_samples = c_samples[:, :, 0]
    if c_samples.ndim != 2:
        raise ValueError(
            "censor_time_samples must have shape (n_samples, n_censor_draws) or "
            "(n_samples, n_censor_draws, d)."
        )
    if c_samples.shape[0] != n_samples:
        raise ValueError("censor_time_samples must have the same number of samples as event_time.")

    # Shared censoring time: known as max_k Y_k when some coordinate is censored.
    c_known = y_true.max(axis=1)
    score = np.zeros(n_samples, dtype=float)

    for i in range(n_samples):
        row = {
            "event_time": y_true[i : i + 1],
            "event": np.array([int(all_observed[i])]),
            "y_pred_samples": y_pred_samples[i : i + 1],
            "sample_weight": None,
            "reduction": "mean",
        }
        if not all_observed[i]:
            score[i] = energy_score_localized(fixed_censor_time=float(c_known[i]), **row)
            continue

        local_scores = np.zeros(c_samples.shape[1], dtype=float)
        for j in range(c_samples.shape[1]):
            local_scores[j] = energy_score_localized(fixed_censor_time=float(c_samples[i, j]), **row)
        score[i] = np.mean(local_scores)

    sample_weight = validate_sample_weight(
        sample_weight,
        n_samples,
        target_name="event_time",
        require_positive_sum=False,
    )

    if reduction is None:
        reduction = "none"
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be one of {'mean', 'sum', 'none'}")

    if reduction == "none":
        if sample_weight is not None:
            score *= sample_weight
        return score

    return reduce_samplewise(score, sample_weight, reduction)


def energy_score_marginalized_cens_dist(
    event_time: ArrayLike,
    event: ArrayLike,
    y_pred_samples: ArrayLike,
    y_pred_censoring_cdf: ArrayLike | list[ArrayLike],
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
    eps: float = 1e-8,
) -> float | np.ndarray:
    """Calculate the marginalized localized Energy Score for right-censored survival data
    using a discrete censoring CDF as input.

    This implements
        \\bar S_ES(F; Y, Delta, X)
        = E[ S^flat_{ES,C}(F; Y, X) | Y, Delta, X ]

    where:
        - the predictive distribution for the event time is represented by samples,
        - the censoring distribution is represented by a discrete CDF.

    The localized score is computed via `energy_score_localized(...)`. The censoring time C is
    shared by all d coordinates, Y_k = min(T_k, C), and the marginalization is exact with
    respect to the discrete censoring law:
        - if at least one coordinate is censored, then C = max_k Y_k exactly;
        - if every coordinate is observed, then C is distributed according to the censoring
          law truncated to {C >= max_k Y_k}.
    For d = 1 this is standard univariate right censoring (C = Y when censored).

    Args:
        event_time (ArrayLike): Observed times Y = min(T, C). Shape (n_samples,) or (n_samples, d).
        event (ArrayLike): Event indicators Delta. Shape (n_samples,), with 1 if every coordinate
            is observed and 0 if at least one is censored, or (n_samples, d) with one indicator
            per coordinate.
        y_pred_samples (ArrayLike): Predicted samples. Shape (n_samples, n_draws) or
            (n_samples, n_draws, d).
        y_pred_censoring_cdf (ArrayLike | list[ArrayLike]): Predicted censoring CDF values.
            Accepted formats:
                - shared array of shape (n_thresholds, 2),
                - array of shape (n_samples, n_thresholds, 2),
                - list of per-sample arrays of shape (n_thresholds_i, 2).
        sample_weight (ArrayLike | None, optional): Sample weights.
        reduction (str | None, optional): 'mean', 'sum', or None.
        eps (float, optional): Numerical stability constant. Defaults to 1e-8.

    Returns:
        float | np.ndarray: Marginalized localized energy score according to reduction.

    Notes:
        - The scalar censoring time is applied componentwise to the predictive samples.
    """
    y_pred_samples = _to_3d_samples(y_pred_samples)
    n_samples, _, d = y_pred_samples.shape
    y_true = _to_2d_observed(event_time, n_samples=n_samples)

    if y_true.shape[1] != d:
        raise ValueError(
            f"Observed dimension ({y_true.shape[1]}) and predictive sample dimension ({d}) must match."
        )
    all_observed = _all_coordinates_observed(event, n_samples, d)

    # Shared censoring time: known as max_k Y_k when some coordinate is censored, else C >= max_k Y_k.
    c_known = y_true.max(axis=1)
    score = np.zeros(n_samples, dtype=float)

    for i in range(n_samples):
        row = {
            "event_time": y_true[i : i + 1],
            "event": np.array([int(all_observed[i])]),
            "y_pred_samples": y_pred_samples[i : i + 1],
            "sample_weight": None,
            "reduction": "mean",
        }
        if not all_observed[i]:
            score[i] = energy_score_localized(fixed_censor_time=float(c_known[i]), **row)
            continue

        # Every coordinate observed: average over C | C >= max_k Y_k using the discrete censoring CDF
        c_thresholds, c_pmf = cdf_point_masses(y_pred_censoring_cdf[i])  # type: ignore
        support_mask = c_thresholds >= c_known[i]

        surv_left = float(np.sum(c_pmf[support_mask]))
        surv_left = float(np.clip(surv_left, eps, None))
        cond_weights = c_pmf[support_mask] / surv_left

        local_scores = np.zeros(np.sum(support_mask), dtype=float)  # type: ignore
        for j, c_val in enumerate(c_thresholds[support_mask]):
            local_scores[j] = energy_score_localized(fixed_censor_time=float(c_val), **row)

        score[i] = float(np.sum(cond_weights * local_scores))

    sample_weight = validate_sample_weight(
        sample_weight,
        n_samples,
        target_name="event_time",
        require_positive_sum=False,
    )

    if reduction is None:
        reduction = "none"
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be one of {'mean', 'sum', 'none'}")

    if reduction == "none":
        if sample_weight is not None:
            score *= sample_weight
        return score

    return reduce_samplewise(score, sample_weight, reduction)


def _censor_cdf_at_c(cdf_curve: np.ndarray, c: float) -> np.ndarray:
    """Construct the censored CDF F_c^flat of min(T, c)."""
    curve = np.asarray(cdf_curve, dtype=float).copy()
    thresholds = curve[:, 0]
    curve[thresholds >= c, 1] = 1.0
    return curve


def pinball_loss_localized_scipy_dist(
    event_time: ArrayLike,
    event: ArrayLike,
    fixed_censor_time: ArrayLike,
    y_pred_dist: list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous,
    alpha: ArrayLike | float = 0.5,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
    eps: float = 1e-8,
) -> float | np.ndarray:
    """Localized pinball / quantile score using scipy predictive distributions."""
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)

    if isinstance(alpha, (float, int)):
        alpha = np.array([alpha], dtype=float)
    else:
        alpha = np.asarray(alpha, dtype=float)
    if alpha.ndim != 1:
        raise ValueError("alpha must be a scalar or a 1D array-like.")

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")

    n_samples = event_time.shape[0]
    fixed_censor_time = np.asarray(fixed_censor_time, dtype=float)
    if fixed_censor_time.ndim == 0:
        fixed_censor_time = np.repeat(fixed_censor_time, n_samples)
    if fixed_censor_time.shape != (n_samples,):
        raise ValueError(
            f"fixed_censor_time must have shape ({n_samples},), got {fixed_censor_time.shape}."
        )

    dists = _normalize_scipy_dist_input(
        y_pred_dist,
        n_samples,
        name="y_pred_dist",
        required_methods=("ppf",),
    )
    alpha_for_ppf = np.clip(alpha, eps, 1.0 - eps)
    y_obs = np.minimum(event_time, fixed_censor_time)
    y_pred_quantiles_local = np.zeros((n_samples, len(alpha)), dtype=float)

    for i in range(n_samples):
        q_i = np.asarray(dists[i].ppf(alpha_for_ppf), dtype=float)
        y_pred_quantiles_local[i] = np.minimum(q_i, fixed_censor_time[i])

    losses = pinball_loss(
        y_true=y_obs,
        y_pred_quantiles=y_pred_quantiles_local,
        sample_weight=None,
        alpha=alpha,
        reduction=None,
    )
    score = np.mean(np.asarray(losses), axis=1)

    sample_weight = validate_sample_weight(
        sample_weight,
        n_samples,
        target_name="event_time",
        require_positive_sum=False,
    )

    if reduction is None:
        reduction = "none"
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be one of {'mean', 'sum', 'none'}")

    if reduction == "none":
        if sample_weight is not None:
            score *= sample_weight
        return score
    return reduce_samplewise(score, sample_weight, reduction)


def pinball_loss_marginalized_scipy_dist(
    event_time: ArrayLike,
    event: ArrayLike,
    y_pred_dist: list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous,
    y_pred_censoring_cdf: ArrayLike | list[ArrayLike] | None = None,
    y_pred_censoring_dist: (
        list[scipy.stats.rv_continuous] | scipy.stats.rv_continuous | None
    ) = None,
    alpha: ArrayLike | float = 0.5,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
    eps: float = 1e-8,
    n_censor_grid: int = 128,
) -> float | np.ndarray:
    """Marginalized localized pinball / quantile score using scipy predictive distributions."""
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)

    if isinstance(alpha, (float, int)):
        alpha = np.array([alpha], dtype=float)
    else:
        alpha = np.asarray(alpha, dtype=float)
    if alpha.ndim != 1:
        raise ValueError("alpha must be a scalar or a 1D array-like.")

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")
    if (y_pred_censoring_cdf is None) == (y_pred_censoring_dist is None):
        raise ValueError("Provide exactly one of y_pred_censoring_cdf or y_pred_censoring_dist.")

    n_samples = event_time.shape[0]
    dists = _normalize_scipy_dist_input(
        y_pred_dist,
        n_samples,
        name="y_pred_dist",
        required_methods=("ppf",),
    )
    censoring_curves = (
        _normalize_cdf_input(y_pred_censoring_cdf, n_samples, name="y_pred_censoring_cdf")
        if y_pred_censoring_cdf is not None
        else None
    )
    censoring_dists = (
        _normalize_scipy_dist_input(
            y_pred_censoring_dist,  # type: ignore[arg-type]
            n_samples,
            name="y_pred_censoring_dist",
            required_methods=("cdf", "ppf"),
        )
        if y_pred_censoring_dist is not None
        else None
    )

    alpha_for_ppf = np.clip(alpha, eps, 1.0 - eps)
    score = np.zeros(n_samples, dtype=float)

    for i in range(n_samples):
        y_i = float(event_time[i])
        q_i = np.asarray(dists[i].ppf(alpha_for_ppf), dtype=float)

        if int(event[i]) == 0:
            c_values = np.array([y_i], dtype=float)
            c_weights = np.array([1.0], dtype=float)
        else:
            if censoring_curves is not None:
                c_values, c_weights = _conditional_censor_points_from_cdf(
                    np.asarray(censoring_curves[i], dtype=float),
                    y_i,
                    eps=eps,
                )
            else:
                c_values, c_weights = _conditional_censor_points_from_dist(
                    censoring_dists[i],  # type: ignore[index]
                    y_i,
                    n_grid=n_censor_grid,
                    eps=eps,
                )

        local_scores = np.zeros(len(c_values), dtype=float)
        for j, c_val in enumerate(c_values):
            y_obs = min(y_i, float(c_val))
            q_local = np.minimum(q_i, float(c_val))[None, :]
            loss_j = pinball_loss(
                y_true=np.array([y_obs], dtype=float),
                y_pred_quantiles=q_local,
                sample_weight=None,
                alpha=alpha,
                reduction=None,
            )
            local_scores[j] = float(np.mean(np.asarray(loss_j)))

        score[i] = float(np.sum(local_scores * c_weights))

    sample_weight = validate_sample_weight(
        sample_weight,
        n_samples,
        target_name="event_time",
        require_positive_sum=False,
    )

    if reduction is None:
        reduction = "none"
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be one of {'mean', 'sum', 'none'}")

    if reduction == "none":
        if sample_weight is not None:
            score *= sample_weight
        return score
    return reduce_samplewise(score, sample_weight, reduction)


def pinball_loss_localized(
    event_time: ArrayLike,
    event: ArrayLike,
    fixed_censor_time: ArrayLike,
    y_pred_cdf: ArrayLike | list[ArrayLike],
    alpha: ArrayLike | float = 0.5,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """Calculate the localized discrete pinball / quantile score for right-censored survival data.

    For each sample i with fixed censoring time c_i, this computes the ordinary
    pinball loss of the censored predictive distribution F_{c_i}^flat at the censored
    outcome y_i^obs = min(t_i, c_i).

    Args:
        event_time (ArrayLike): Observed or latent times. Shape (n_samples,)
        event (ArrayLike): Event indicators. Shape (n_samples,). Kept for API consistency.
        fixed_censor_time (ArrayLike): Fixed censoring times c. Shape (n_samples,) or scalar.
        y_pred_cdf (ArrayLike | list[ArrayLike]): Predicted CDF values. Shape
            (n_samples, n_time_bins, 2), list of per-sample arrays, or shared (n_time_bins, 2).
        alpha (ArrayLike | float, optional): Quantile level(s). Defaults to 0.5.
        sample_weight (ArrayLike | None, optional): Sample weights.
        reduction (str | None, optional): 'mean', 'sum', or None.

    Returns:
        float | np.ndarray: Localized quantile score according to reduction.
    """
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)

    if isinstance(alpha, (float, int)):
        alpha = np.array([alpha], dtype=float)
    else:
        alpha = np.asarray(alpha, dtype=float)
    if alpha.ndim != 1:
        raise ValueError("alpha must be a scalar or a 1D array-like.")

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")

    n_samples = event_time.shape[0]
    curves = _normalize_cdf_input(y_pred_cdf, n_samples, name="y_pred_cdf")

    fixed_censor_time = np.asarray(fixed_censor_time, dtype=float)
    if fixed_censor_time.ndim == 0:
        fixed_censor_time = np.repeat(fixed_censor_time, n_samples)
    if fixed_censor_time.shape != (n_samples,):
        raise ValueError(
            f"fixed_censor_time must have shape ({n_samples},), got {fixed_censor_time.shape}."
        )

    y_obs = np.minimum(event_time, fixed_censor_time)
    y_pred_quantiles_local = np.zeros((n_samples, len(alpha)), dtype=float)

    for i in range(n_samples):
        cdf_local = _censor_cdf_at_c(curves[i], float(fixed_censor_time[i]))
        y_pred_quantiles_local[i] = np.asarray(
            get_inverse_cdf(cdf_local, alpha, method="left"),
            dtype=float,
        )

    losses = pinball_loss(
        y_true=y_obs,
        y_pred_quantiles=y_pred_quantiles_local,
        sample_weight=None,
        alpha=alpha,
        reduction=None,
    )
    score = np.mean(np.asarray(losses), axis=1)

    sample_weight = validate_sample_weight(
        sample_weight,
        n_samples,
        target_name="event_time",
        require_positive_sum=False,
    )

    if reduction is None:
        reduction = "none"
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be one of {'mean', 'sum', 'none'}")

    if reduction == "none":
        if sample_weight is not None:
            score *= sample_weight
        return score
    return reduce_samplewise(score, sample_weight, reduction)


def pinball_loss_marginalized(
    event_time: ArrayLike,
    event: ArrayLike,
    y_pred_cdf: ArrayLike | list[ArrayLike],
    y_pred_censoring_cdf: ArrayLike | list[ArrayLike],
    alpha: ArrayLike | float = 0.5,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
    eps: float = 1e-8,
) -> float | np.ndarray:
    """Calculate the marginalized localized discrete pinball / quantile score.

    This implements
        \\bar S_{Q,alpha}(F; Y, Delta, X)
        = E[ S^flat_{Q,alpha,C}(F; Y, X) | Y, Delta, X ]

    by averaging the localized quantile score over the conditional law of C given
    (Y, Delta, X).

    Supports:
        - one shared censoring distribution for all samples,
        - or one censoring distribution per sample,
        - with event and censoring CDFs on different threshold grids.

    Args:
        event_time (ArrayLike): Observed times Y = min(T, C). Shape (n_samples,)
        event (ArrayLike): Event indicators Delta. Shape (n_samples,)
        y_pred_cdf (ArrayLike | list[ArrayLike]): Predicted event CDF values. Shape
            (n_samples, n_time_bins, 2), list of per-sample arrays, or shared (n_time_bins, 2).
        y_pred_censoring_cdf (ArrayLike | list[ArrayLike]): Predicted censoring CDF values.
            Same accepted formats as y_pred_cdf.
        alpha (ArrayLike | float, optional): Quantile level(s). Defaults to 0.5.
        sample_weight (ArrayLike | None, optional): Sample weights.
        reduction (str | None, optional): 'mean', 'sum', or None.
        eps (float, optional): Numerical stability constant.

    Returns:
        float | np.ndarray: Marginalized localized quantile score according to reduction.
    """
    event_time = np.asarray(event_time, dtype=float)
    event = np.asarray(event, dtype=int)

    if isinstance(alpha, (float, int)):
        alpha = np.array([alpha], dtype=float)
    else:
        alpha = np.asarray(alpha, dtype=float)
    if alpha.ndim != 1:
        raise ValueError("alpha must be a scalar or a 1D array-like.")

    if event_time.ndim != 1:
        raise ValueError("event_time must be a 1D array")
    if event.ndim != 1:
        raise ValueError("event must be a 1D array")
    if event_time.shape[0] != event.shape[0]:
        raise ValueError("event_time and event must have the same length")

    if reduction is None:
        reduction = "none"
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be one of {'mean', 'sum', 'none'}")

    n_samples = event_time.shape[0]
    event_curves = _normalize_cdf_input(y_pred_cdf, n_samples, name="y_pred_cdf")
    censor_curves = _normalize_cdf_input(
        y_pred_censoring_cdf, n_samples, name="y_pred_censoring_cdf"
    )

    score_per_alpha = np.zeros((n_samples, len(alpha)), dtype=float)

    for i in range(n_samples):
        y_i = float(event_time[i])
        delta_i = int(event[i])

        if delta_i == 0:
            local = pinball_loss_localized(
                event_time=np.array([y_i], dtype=float),
                event=np.array([0], dtype=int),
                fixed_censor_time=np.array([y_i], dtype=float),
                y_pred_cdf=[event_curves[i]],
                alpha=alpha,
                sample_weight=None,
                reduction="none",
            )
            score_per_alpha[i, :] = (
                np.atleast_1d(local)[:, None].mean(axis=1) if np.ndim(local) > 1 else 0.0
            )
            # overwrite correctly below using raw losses
            cdf_local = _censor_cdf_at_c(event_curves[i], y_i)
            q_local = np.asarray(get_inverse_cdf(cdf_local, alpha, method="left"), dtype=float)
            losses = pinball_loss(
                y_true=np.array([y_i], dtype=float),
                y_pred_quantiles=q_local[None, :],
                sample_weight=None,
                alpha=alpha,
                reduction=None,
            )
            score_per_alpha[i, :] = np.asarray(losses)[0]
            continue

        c_thresholds, c_pmf = cdf_point_masses(censor_curves[i])
        support_mask = c_thresholds >= y_i

        surv_left = float(np.sum(c_pmf[support_mask]))
        surv_left = float(np.clip(surv_left, eps, None))
        cond_weights = c_pmf[support_mask] / surv_left

        local_losses = np.zeros((np.sum(support_mask), len(alpha)), dtype=float)  # type: ignore
        for j, c_val in enumerate(c_thresholds[support_mask]):
            cdf_local = _censor_cdf_at_c(event_curves[i], float(c_val))
            q_local = np.asarray(get_inverse_cdf(cdf_local, alpha, method="left"), dtype=float)
            losses = pinball_loss(
                y_true=np.array([y_i], dtype=float),
                y_pred_quantiles=q_local[None, :],
                sample_weight=None,
                alpha=alpha,
                reduction=None,
            )
            local_losses[j, :] = np.asarray(losses)[0]

        score_per_alpha[i, :] = np.sum(cond_weights[:, None] * local_losses, axis=0)  # type: ignore

    score = np.mean(score_per_alpha, axis=1)

    sample_weight = validate_sample_weight(
        sample_weight,
        n_samples,
        target_name="event_time",
        require_positive_sum=False,
    )

    if reduction == "none":
        if sample_weight is not None:
            score *= sample_weight
        return score
    return reduce_samplewise(score, sample_weight, reduction)
