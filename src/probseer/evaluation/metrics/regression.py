import numpy as np
import scipy  # type: ignore
from numpy.typing import ArrayLike  # type: ignore
from scipy.integrate import quad  # type: ignore
from scipy.spatial.distance import pdist  # type: ignore
from scipy.stats import gaussian_kde, norm  # type: ignore

from probseer.evaluation.metrics._metadata import metric_metadata
from probseer.evaluation.metrics._utils import (
    _to_2d_observed,
    _to_3d_samples,
    reduce_samplewise,
    validate_sample_weight,
)
from probseer.utils.utils import get_inverse_cdf


@metric_metadata(
    kind="scoring_rule",
    elicit="full_distribution",
    strictness="strictly_proper",
    strict_under="Valid predictive likelihood or density for the observed outcome.",
    prediction_type="likelihood",
    notes="Negative logarithmic score reported as negative log-likelihood; smaller values are better.",
)
def neg_log_likelihood(
    y_true: ArrayLike,
    y_pred_likelihood: ArrayLike,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
    eps: float = 1e-8,
):
    y_true = np.asarray(y_true).copy()
    y_pred_likelihood = np.asarray(y_pred_likelihood)
    score = -np.log(np.clip(y_pred_likelihood, a_min=eps, a_max=None))
    sample_weight = validate_sample_weight(sample_weight, y_true.shape[0], target_name="y_true")
    return reduce_samplewise(score, sample_weight, reduction)


@metric_metadata(
    kind="scoring_rule",
    elicit="full_distribution",
    strictness="none",
    prediction_type="samples",
    notes="KDE plug-in estimate of the negative logarithmic score; not guaranteed to be proper.",
)
def neg_log_likelihood_samples(
    y_true: ArrayLike,
    y_pred_samples: ArrayLike,
    weights: ArrayLike | None = None,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
    eps: float = 1e-8,
) -> float | np.ndarray:
    """
    Calculate the negative log-likelihood of the true values under the predicted sample distribution.

    The negative log-likelihood is estimated using a Gaussian kernel density estimate (KDE) of the predicted samples. If sample weights are provided, they are used in the KDE. If the KDE fails (e.g., due to degenerate samples), it falls back to a Gaussian moment match. Note that while the negative log-likelihood is a proper scoring rule, the KDE-based estimate is not guaranteed to be proper.

    Args:
        y_true: The true values (n,).
        y_pred_samples: The predicted samples (n, n_forecast).
        weights: Optional weights for each sample (n, n_forecast). If None,
            all samples are equally weighted.
        sample_weight: Optional sample weights for each true value (n,). If None,
            all true values are equally weighted. Used only for aggregated reductions.
        reduction: Specifies the reduction to apply to the output: 'mean', 'sum', or None. If 'mean', returns the average negative log-likelihood. If 'sum', returns the total negative log-likelihood. If None, returns the negative log-likelihood for each sample.
        eps: A small constant to prevent numerical issues when calculating the negative log-likelihood with a Gaussian moment match. This is used to ensure that the variance is not zero, which would lead to an undefined negative log-likelihood.

    Returns:
        The negative log-likelihood of the true values under the predicted sample distribution. Depending on the reduction parameter, this can be a single float (if reduction is 'mean' or 'sum') or an array of negative log-likelihoods for each sample (if reduction is None).
    """
    y_true = np.asarray(y_true)
    y_pred_samples = np.asarray(y_pred_samples)
    weights = np.asarray(weights) if weights is not None else None
    sample_weight = np.asarray(sample_weight) if sample_weight is not None else None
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
    sample_weight = validate_sample_weight(sample_weight, y_true.shape[0], target_name="y_true")

    lls = np.zeros(len(y_true))

    for i in range(len(y_true)):
        samples_i = y_pred_samples[i, :]
        weights_i = weights[i, :] if weights is not None else None  # type: ignore
        try:
            if weights_i is not None:
                kde = gaussian_kde(dataset=samples_i, weights=weights_i)
            else:
                kde = gaussian_kde(dataset=samples_i)
            ll = float(kde.logpdf(y_true[i]))
        except Exception:
            # KDE can fail for degenerate/singular samples; fall back to Gaussian moment match.
            if weights_i is None:
                mu = float(np.mean(samples_i))
                var = float(np.var(samples_i))
            else:
                mu = float(np.average(samples_i, weights=weights_i))  # type: ignore
                var = float(np.average((samples_i - mu) ** 2, weights=weights_i))  # type: ignore
            ll = float(norm.logpdf(y_true[i], loc=mu, scale=np.sqrt(max(var, eps**2))))
        lls[i] = -ll

    if reduction in {"mean", "sum"} and np.isnan(lls).any():
        return np.nan
    return reduce_samplewise(lls, sample_weight, reduction)


@metric_metadata(
    kind="scoring_rule",
    elicit="full_distribution",
    strictness="strictly_proper",
    strict_under="Predictive distributions expose a valid logpdf for the observed outcome.",
    prediction_type="scipy_distribution",
    notes="Logarithmic score reported as negative log-likelihood; larger values are better.",
)
def neg_log_likelihood_scipy(
    y_true: ArrayLike,
    y_pred_dist: list[scipy.stats.rv_continuous],
    sample_weight: ArrayLike | None = None,
    reduction="mean",
) -> float | np.ndarray:
    """Calculate the negative log-likelihood using scipy distributions.

    Args:
        y_true (ArrayLike): The true values (n,)
        y_pred_dist (list[scipy.stats.rv_continuous]): List of scipy distributions with methods .pdf and .logpdf
        sample_weight (ArrayLike | None): Optional sample weights for each true
            value (n,). If None, all true values are equally weighted. Used only
            for aggregated reductions.
        reduction (str): Specifies the reduction to apply to the output: 'mean', 'sum', or None. If 'mean', returns the average negative log-likelihood. If 'sum', returns the total negative log-likelihood. If None, returns the negative log-likelihood for each sample.

    Returns:
        float | np.ndarray: The negative log-likelihood of the true values under the predicted sample distribution. Depending on the reduction parameter, this can be a single float (if reduction is 'mean' or 'sum') or an array of negative log-likelihoods for each sample (if reduction is None).
    """
    y = np.asarray(y_true)
    sample_weight = np.asarray(sample_weight) if sample_weight is not None else None
    if y.ndim != 1:
        raise ValueError("y_true must be a 1D array")
    if len(y) != len(y_pred_dist):
        raise ValueError("y_true and y_pred_dist must have the same number of samples")
    sample_weight = validate_sample_weight(sample_weight, y.shape[0], target_name="y_true")
    lls = np.zeros(len(y))
    for i in range(len(y)):
        try:
            ll = y_pred_dist[i].logpdf(y[i])
        except Exception as e:
            print(f"Error in loglikelihood calculation for sample {i}: {e}")
            ll = np.nan
        lls[i] = -ll
    if reduction in {"mean", "sum"} and np.isnan(lls).any():
        return np.nan
    return reduce_samplewise(lls, sample_weight, reduction)


@metric_metadata(
    kind="scoring_rule",
    elicit="full_distribution",
    strictness="strictly_proper",
    strict_under="Univariate predictive distributions with finite first moment.",
    prediction_type="cdf",
)
def crps_cdf(
    y_true: ArrayLike,
    y_pred_cdf: ArrayLike,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """Calculate the discrete Continuous Ranked Probability Score (CRPS)

    Args:
        y_true (ArrayLike): The true values (n,)
        y_pred_cdf (ArrayLike): The discrete cumulative distribution function (CDF) of the forecasted distribution (n, m, 2)
            where m is the number of discrete points in the CDF and in the last dimension in first index
            the CDF inputs and in the second index the CDF valeus (i.e, corresponding quantiles).
        sample_weight (ArrayLike | None, optional): Optional sample weights for
            each true value (n,). If None, all true values are equally weighted.
            Used only for aggregated reductions.
        reduction (str | None, optional): Specifies the reduction to apply to the output: 'mean', 'sum', or None. If 'mean', returns the average CRPS. If 'sum', returns the total CRPS. If None, returns the CRPS for each sample.

    Returns:
        float | np.ndarray: The CRPS of the true values under the predicted CDF. Depending on the reduction parameter, this can be a single float (if reduction is 'mean' or 'sum') or an array of CRPS for each sample (if reduction is None).
    """
    y_true = np.asarray(y_true)
    if y_true.ndim != 1:
        raise ValueError("y_true must be a 1D array")
    if len(y_pred_cdf) != len(y_true):  # type: ignore
        raise ValueError("y_pred_cdf and y_true must have the same number of samples")
    sample_weight = validate_sample_weight(sample_weight, y_true.shape[0], target_name="y_true")

    # Check if y_pred_cdf is a list of arrays
    if isinstance(y_pred_cdf, list):
        results = []
        for i, cdf_i in enumerate(y_pred_cdf):
            cdf_i = np.asarray(cdf_i)
            xi = cdf_i[:, 0]
            Fi = cdf_i[:, 1]
            widths = np.hstack((Fi[0], np.diff(Fi)))

            yi = float(y_true[i])
            result = 2 * np.sum(widths * ((yi < xi) - Fi + 0.5 * widths) * (xi - yi))
            results.append(result)

        crps_results = np.asarray(results)
    else:
        y_pred_cdf = np.asarray(y_pred_cdf)
        # Ensure y_true is a column vector for broadcasting
        y_true = y_true.reshape(-1, 1)  # always (n, 1)
        # Extract CDF values and calculate bin widths
        cdf_input = y_pred_cdf[:, :, 0]  # cdf values
        cdf_values = y_pred_cdf[:, :, 1]  # F(cdf_input) values

        assert np.all(np.diff(cdf_input, axis=1) >= 0)
        assert np.all(
            np.diff(cdf_values, axis=1) >= -1e-8
        ), f"CDF values must be non-decreasing but got {cdf_values}"
        assert np.allclose(cdf_values[:, -1], 1.0)  # last value should be 1

        widths = np.diff(cdf_values)
        widths = np.hstack((cdf_values[:, 0, None], widths))  # Prepend the first value to widths

        # Calculate CRPS
        crps_results = 2 * np.sum(
            widths * ((y_true < cdf_input) - cdf_values + 0.5 * widths) * (cdf_input - y_true),
            axis=1,
        )

    return reduce_samplewise(crps_results, sample_weight, reduction)


@metric_metadata(
    kind="scoring_rule",
    elicit="full_distribution",
    strictness="strictly_proper",
    strict_under="Univariate predictive distributions with finite first moment.",
    prediction_type="scipy_distribution",
)
def crps_scipy(
    y_true: ArrayLike,
    y_pred_dist,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
    epsabs: float = 1e-8,
    epsrel: float = 1e-6,
    limit: int = 200,
) -> float | np.ndarray:
    """Calculate the CRPS for SciPy probability distributions.

    This implementation assumes each forecast is a SciPy frozen distribution with a
    `.cdf` method, for example `scipy.stats.norm(loc=..., scale=...)`.

    The CRPS is computed as
        CRPS(F, y) = ∫_{-∞}^y F(z)^2 dz + ∫_y^{∞} (1 - F(z))^2 dz.

    Args:
        y_true (ArrayLike): Observed values. Shape (n_samples,)
        y_pred_dist: Forecast distributions. Either
            - a list of length n_samples containing SciPy frozen distributions, or
            - a single SciPy frozen distribution, which is broadcast to all samples.
        sample_weight (ArrayLike | None, optional): Optional sample weights. Defaults to None.
        reduction (str | None, optional): 'mean', 'sum', or None. Defaults to "mean".
        epsabs (float, optional): Absolute tolerance for numerical integration. Defaults to 1e-8.
        epsrel (float, optional): Relative tolerance for numerical integration. Defaults to 1e-6.
        limit (int, optional): Maximum number of subintervals for `quad`. Defaults to 200.

    Returns:
        float | np.ndarray: The CRPS according to `reduction`.
    """
    y_true = np.asarray(y_true, dtype=float)
    if y_true.ndim != 1:
        raise ValueError("y_true must be a 1D array")

    n_samples = y_true.shape[0]

    if isinstance(y_pred_dist, (list, tuple)):
        if len(y_pred_dist) != n_samples:
            raise ValueError(f"y_pred_dist must have length {n_samples}, got {len(y_pred_dist)}.")
        dists = list(y_pred_dist)
    else:
        dists = [y_pred_dist] * n_samples

    for i, dist in enumerate(dists):
        if not hasattr(dist, "cdf"):
            raise ValueError(f"Forecast distribution at index {i} does not have a `.cdf` method.")

    sample_weight = validate_sample_weight(
        sample_weight,
        y_true.shape[0],
        target_name="y_true",
    )

    crps_results = np.zeros(n_samples, dtype=float)

    for i, (y, dist) in enumerate(zip(y_true, dists, strict=False)):
        left, _ = quad(
            lambda z: float(dist.cdf(z)) ** 2,
            -np.inf,
            float(y),
            epsabs=epsabs,
            epsrel=epsrel,
            limit=limit,
        )
        right, _ = quad(
            lambda z: (1.0 - float(dist.cdf(z))) ** 2,
            float(y),
            np.inf,
            epsabs=epsabs,
            epsrel=epsrel,
            limit=limit,
        )
        crps_results[i] = left + right

    return reduce_samplewise(crps_results, sample_weight, reduction)


@metric_metadata(
    kind="scoring_rule",
    elicit="full_distribution",
    strictness="strictly_proper",
    strict_under="Univariate predictive distributions with finite first moment.",
    prediction_type="samples",
    notes="Uses the unbiased off-diagonal U-statistic estimator for the sample forecast.",
)
def crps_samples(
    y_true: ArrayLike,
    y_pred_samples: ArrayLike,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """
    Calculate the Continuous Ranked Probability Score (CRPS) for sample forecasts.

    CRPS(F, y) = E_F |Y - y| - 0.5 E_F |Y - Y'|, where Y ~ F and Y' ~ F.
    This function evaluates CRPS as the one-dimensional energy score and uses the
    unbiased off-diagonal U-statistic for the pairwise sample term.

    Args:
        y_true (ArrayLike): The true values (n,)
        y_pred_samples (ArrayLike): The predicted samples (n, samples)
        sample_weight (ArrayLike | None, optional): Weights for each sample (n,).
            If None, all samples are equally weighted. Used only for aggregated
            reductions.
        reduction (str | None, optional): Specifies the reduction to apply to the output: 'mean', 'sum', or None. If 'mean', returns the average CRPS. If 'sum', returns the total CRPS. If None, returns the CRPS for each sample.

    Returns:
        float | np.ndarray: The CRPS score(s). Depending on the reduction parameter, this can be a single float (if reduction is 'mean' or 'sum') or an array of CRPS for each sample (if reduction is None).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred_samples = np.asarray(y_pred_samples, dtype=float)
    if y_true.ndim != 1:
        raise ValueError("y_true must be a 1D array")
    if y_pred_samples.ndim != 2:
        raise ValueError("y_pred_samples must be a 2D array of shape (n_samples, n_forecast)")
    if y_true.shape[0] != y_pred_samples.shape[0]:
        raise ValueError("y_true and y_pred_samples must have the same number of samples")
    return energy_score_samples(
        y_true=y_true[:, None],
        y_pred_samples=y_pred_samples[:, :, None],
        sample_weight=sample_weight,
        reduction=reduction,
        beta=1.0,
    )


@metric_metadata(
    kind="scoring_rule",
    elicit="full_distribution",
    strictness="strictly_proper",
    strict_under="Univariate predictive distributions with finite first moment.",
    prediction_type="normal_parameters",
    notes="This is the CRPS for a normal distribution, which has a closed-form solution. Evaluates the CRPS of the true values under the predicted normal distribution parameterized by mean and standard deviation.",
)
def crps_normal(
    y_true: ArrayLike,
    y_pred_mean: ArrayLike,
    y_pred_sigma: ArrayLike,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """
    Calculate the Continuous Ranked Probability Score (CRPS) for a normal distribution.

    Args:
        y_true (ArrayLike): The true values (n,)
        y_pred_mean (ArrayLike): The mean of the normal distribution (n,)
        y_pred_sigma (ArrayLike): The standard deviation of the normal distribution (n,)
        sample_weight (ArrayLike | None, optional): Weights for each sample (n,).
            If None, all samples are equally weighted. Used only for aggregated
            reductions.
        reduction (str | None, optional): Specifies the reduction to apply to the output: 'mean', 'sum', or None. If 'mean', returns the average CRPS. If 'sum', returns the total CRPS. If None, returns the CRPS for each sample.

    Returns:
        float | np.ndarray: The CRPS score(s). Depending on the reduction parameter, this can be a single float (if reduction is 'mean' or 'sum') or an array of CRPS for each sample (if reduction is None).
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
    sample_weight = validate_sample_weight(sample_weight, y_true.shape[0], target_name="y_true")
    # Ensure y is a column vector for broadcasting
    w = (y_true - y_pred_mean) / y_pred_sigma
    crps = y_pred_sigma * (
        w * (2 * scipy.stats.norm.cdf(w) - 1) + 2 * scipy.stats.norm.pdf(w) - 1 / np.sqrt(np.pi)
    )
    return reduce_samplewise(crps, sample_weight, reduction)


@metric_metadata(
    kind="scoring_rule",
    elicit="full_distribution",
    strictness="strictly_proper",
    strict_under="Multivariate predictive distributions with finite first moment.",
    prediction_type="samples",
    notes="Uses the unbiased off-diagonal U-statistic estimator for the sample forecast.",
)
def energy_score_samples(
    y_true: ArrayLike,
    y_pred_samples: ArrayLike,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
    beta: float = 1.0,
) -> float | np.ndarray:
    """Calculate the Energy Score (ES)

    ES_beta(F, y) = E ||X - y||^beta - 0.5 E ||X - X'||^beta.
    The sample implementation uses the unbiased off-diagonal U-statistic for
    the pairwise term, rather than the biased V-statistic that includes the
    zero diagonal.

    Args:
        y_true (ArrayLike): The true values. Shape (n_samples,) or (n_samples, d).
        y_pred_samples (ArrayLike): The predicted samples. Shape
            (n_samples, n_forecast) or (n_samples, n_forecast, d).
        sample_weight (ArrayLike | None, optional): Optional sample weights for
            each true value (n,). If None, all true values are equally weighted.
            Used only for aggregated reductions.
        reduction (str | None, optional): Specifies the reduction to apply to the output: 'mean', 'sum', or None. If 'mean', returns the average ES. If 'sum', returns the total ES. If None, returns the ES for each sample.
        beta (float, optional): Power parameter in the energy score. Must lie in
            (0, 2). Defaults to 1.0.

    Returns:
        float | np.ndarray: The Energy Score (ES) of the true values under the predicted sample distribution. Depending on the reduction parameter, this can be a single float (if reduction is 'mean' or 'sum') or an array of ES for each sample (if reduction is None).

    References:
        [1] Gneiting, T. & Raftery, A. E. Strictly Proper Scoring Rules, Prediction, and Estimation. Journal of the American Statistical Association 102, 359-378 (2007).
    """
    y_true = _to_2d_observed(y_true)
    y_pred_samples = _to_3d_samples(y_pred_samples, n_samples=y_true.shape[0])
    if y_true.shape[1] != y_pred_samples.shape[2]:
        raise ValueError("The dimensionality of y_true and y_pred_samples must match")
    if y_pred_samples.shape[1] < 2:
        raise ValueError("y_pred_samples must contain at least 2 forecast samples")
    beta = float(beta)
    if not 0.0 < beta < 2.0:
        raise ValueError("beta must be in the interval (0, 2)")
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred_samples)):
        raise ValueError("y_true and y_pred_samples must contain only finite values")
    sample_weight = validate_sample_weight(sample_weight, y_true.shape[0], target_name="y_true")

    target_distances = np.linalg.norm(y_pred_samples - y_true[:, None, :], axis=-1)
    if beta != 1.0:
        target_distances = target_distances**beta
    term1 = np.mean(target_distances, axis=1)
    term2 = np.empty(y_pred_samples.shape[0], dtype=float)
    for i, samples_i in enumerate(y_pred_samples):
        pairwise_distances = pdist(samples_i, metric="euclidean")
        if beta != 1.0:
            pairwise_distances = pairwise_distances**beta
        term2[i] = float(np.mean(pairwise_distances))
    es_results = term1 - 0.5 * term2
    return reduce_samplewise(es_results, sample_weight, reduction)


energy_score = energy_score_samples


@metric_metadata(
    kind="scoring_rule",
    elicit="mean_and_covariance",
    strictness="strictly_proper",
    strict_under="Positive definite covariance forecasts and finite second moments.",
    prediction_type="mean_covariance",
)
def dawid_sebastiani_score(
    y_true: ArrayLike,
    y_pred_mean: ArrayLike,
    y_pred_cov: ArrayLike,
    sample_weight: ArrayLike | None = None,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """Calculate the Dawid-Sebastiani Score (DSS)

    Args:
        y_true (ArrayLike): The true values (n, d) or (n,) for univariate case
        y_pred_mean (ArrayLike): The mean of the predicted distribution (n, d) or (n,) for univariate case
        y_pred_cov (ArrayLike): The covariance matrix of the predicted distribution (n, d, d) or (n,) for univariate case (i.e., variance)
        sample_weight (ArrayLike | None, optional): Optional sample weights for
            each true value (n,). If None, all true values are equally weighted.
            Used only for aggregated reductions.
        reduction (str | None, optional): Specifies the reduction to apply to the output: 'mean', 'sum', or None. If 'mean', returns the average DS. If 'sum', returns the total DS. If None, returns the DS for each sample.

    Returns:
        float | np.ndarray: The Dawid-Sebastiani Score (DSS) of the true values under the predicted distribution. Depending on the reduction parameter, this can be a single float (if reduction is 'mean' or 'sum') or an array of DSS for each sample (if reduction is None).

    References:
        [1] Dawid, A. P. & Sebastiani, P. Coherent Dispersion Criteria for Optimal Experimental Design. The Annals of Statistics 27, 65-81 (1999).
    """
    y_true = np.asarray(y_true)
    y_pred_mean = np.asarray(y_pred_mean)
    y_pred_cov = np.asarray(y_pred_cov)
    if y_true.ndim == 1:
        y_true = y_true[:, None]
    if y_pred_mean.ndim == 1:
        y_pred_mean = y_pred_mean[:, None]
    if y_pred_cov.ndim == 1:
        y_pred_cov = y_pred_cov[:, None, None]
    if y_true.shape[0] != y_pred_mean.shape[0] or y_true.shape[0] != y_pred_cov.shape[0]:
        raise ValueError("y_true, y_pred_mean, and y_pred_cov must have the same number of samples")
    if y_true.shape[1] != y_pred_mean.shape[1] or y_true.shape[1] != y_pred_cov.shape[1]:
        raise ValueError("The dimensionality of y_true, y_pred_mean, and y_pred_cov must match")
    sample_weight = validate_sample_weight(sample_weight, y_true.shape[0], target_name="y_true")

    diff = (y_true - y_pred_mean)[..., None]

    # log(det(cov))
    logdet = np.linalg.slogdet(y_pred_cov)[1]  # Shape (n,)

    # Mahalanobis distance
    inv_cov = np.linalg.inv(y_pred_cov)  # Shape (n, d, d)
    mahal = np.squeeze(diff.transpose(0, 2, 1) @ inv_cov @ diff, axis=(-1, -2))  # Shape (n,)

    ds_results = logdet + mahal  # Shape (n,)

    return reduce_samplewise(ds_results, sample_weight, reduction)


@metric_metadata(
    kind="scoring_rule",
    elicit="alpha_quantile",
    strictness="strictly_proper",
    strict_under="Unique alpha-quantile for each requested alpha level.",
    prediction_type="quantiles",
)
def pinball_loss(
    y_true: ArrayLike,
    y_pred_quantiles: ArrayLike,
    sample_weight: ArrayLike | None = None,
    alpha: ArrayLike | float = 0.5,
    reduction: str | None = "mean",
) -> np.ndarray | float:
    """
    Calculate the pinball loss for quantile regression.

    Args:
        y_true (ArrayLike): The true values (n,).
        y_pred_quantiles (ArrayLike): The predicted quantiles (n, n_q).
        sample_weight (ArrayLike | None, optional): Sample weights (n,). Defaults to None.
        alpha (ArrayLike | float, optional): The quantile(s) for which to calculate the loss. Defaults to 0.5. (n_q,) or scalar.
        reduction (str | None, optional): Specifies the reduction to apply to the output: 'mean', 'sum', or None. If 'mean', returns the average pinball loss. If 'sum', returns the total pinball loss. If None, returns the pinball loss for each sample and quantile. Defaults to "mean".

    Returns:
        np.ndarray: The pinball loss for each sample.
    """
    if isinstance(alpha, float):
        alpha = [alpha]
    alpha_array = np.asarray(alpha)
    y_true = np.asarray(y_true)
    y_pred_quantiles = np.asarray(y_pred_quantiles)
    if y_pred_quantiles.ndim == 1:
        y_pred_quantiles = y_pred_quantiles[:, None]
    if y_pred_quantiles.shape[1] != len(alpha_array):
        raise ValueError(
            f"Number of quantiles ({len(alpha_array)}) does not match the number of predicted quantiles ({y_pred_quantiles.shape[1]})."
        )
    sample_weight = validate_sample_weight(sample_weight, y_true.shape[0], target_name="y_true")
    losses = []
    for i, q in enumerate(alpha_array):
        residual = y_true - y_pred_quantiles[:, i]
        loss = np.where(residual >= 0, q * residual, (q - 1) * residual)
        losses.append(loss)
    losses_array = np.stack(losses, axis=1)
    reduced = reduce_samplewise(losses_array, sample_weight, reduction)
    if reduction in {"mean", "sum"}:
        reduced_arr = np.asarray(reduced)
        if reduced_arr.ndim == 1 and reduced_arr.shape[0] == 1:
            return float(reduced_arr[0])
    return reduced


@metric_metadata(
    kind="scoring_rule",
    elicit="alpha_quantile",
    strictness="strictly_proper",
    strict_under="Unique alpha-quantile for each requested alpha level.",
    prediction_type="cdf",
    notes="Only evaluates the requested quantiles, not the full CDF.",
)
def pinball_loss_cdf(
    y_true: ArrayLike,
    y_pred_cdf: ArrayLike,
    sample_weight: ArrayLike | None = None,
    alpha: ArrayLike | float = 0.5,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """
    Calculate the pinball loss for quantile regression using a predicted CDF.

    This implementation assumes that `y_pred_cdf` is a discrete CDF represented as an array of shape (n, m, 2), where the last dimension contains the CDF inputs and values. The predicted quantiles are obtained by interpolating the CDF at the specified alpha levels.

    Args:
        y_true (ArrayLike): The true values (n,).
        y_pred_cdf (ArrayLike): The discrete cumulative distribution function (CDF) of the forecasted distribution (n, m, 2)
            where m is the number of discrete points in the CDF and in the last dimension in first index
            the CDF inputs and in the second index the CDF valeus (i.e, corresponding quantiles).
    """
    y_true = np.asarray(y_true)
    y_pred_cdf = np.asarray(y_pred_cdf)
    if y_true.ndim != 1:
        raise ValueError("y_true must be a 1D array")
    if y_pred_cdf.ndim != 3:
        raise ValueError("y_pred_cdf must be a 3D array of shape (n_samples, n_points, 2)")
    if y_true.shape[0] != y_pred_cdf.shape[0]:
        raise ValueError("y_true and y_pred_cdf must have the same number of samples")
    return pinball_loss(
        y_true=y_true,
        y_pred_quantiles=get_inverse_cdf(y_pred_cdf, alpha),
        sample_weight=sample_weight,
        alpha=alpha,
        reduction=reduction,
    )


@metric_metadata(
    kind="scoring_rule",
    elicit="alpha_quantile",
    strictness="strictly_proper",
    strict_under="Unique alpha-quantile for each requested alpha level.",
    prediction_type="samples",
    notes="Uses empirical sample quantiles for the requested alpha levels.",
)
def pinball_loss_samples(
    y_true: ArrayLike,
    y_pred_samples: ArrayLike,
    sample_weight: ArrayLike | None = None,
    alpha: ArrayLike | float = 0.5,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """
    Calculate the pinball loss for sample forecasts.

    Args:
        y_true (ArrayLike): The true values (n,).
        y_pred_samples (ArrayLike): The predicted samples (n, n_forecast).
        sample_weight (ArrayLike | None, optional): Sample weights (n,). Defaults to None.
        alpha (ArrayLike | float, optional): The quantile(s) for which to calculate the loss. Defaults to 0.5. (n_q,) or scalar.
        reduction (str | None, optional): Specifies the reduction to apply to the output: 'mean', 'sum', or None. If 'mean', returns the average pinball loss. If 'sum', returns the total pinball loss. If None, returns the pinball loss for each sample and quantile. Defaults to "mean".

    Returns:
        float | np.ndarray: The pinball loss according to `reduction`.
            If `reduction is None`, returns shape (n_samples,) after averaging over alphas.
    """
    y_true = np.asarray(y_true)
    y_pred_samples = np.asarray(y_pred_samples)
    if y_true.ndim != 1:
        raise ValueError("y_true must be a 1D array")
    if y_pred_samples.ndim != 2:
        raise ValueError("y_pred_samples must be a 2D array of shape (n_samples, n_forecast)")
    if y_true.shape[0] != y_pred_samples.shape[0]:
        raise ValueError("y_true and y_pred_samples must have the same number of samples")
    return pinball_loss(
        y_true=y_true,
        y_pred_quantiles=np.percentile(y_pred_samples, q=alpha * 100, axis=1),  # type: ignore
        sample_weight=sample_weight,
        alpha=alpha,
        reduction=reduction,
    )


@metric_metadata(
    kind="scoring_rule",
    elicit="alpha_quantile",
    strictness="strictly_proper",
    strict_under="Unique alpha-quantile for each requested alpha level.",
    prediction_type="scipy_distribution",
    notes="Only evaluates the requested quantiles, not the full distribution.",
)
def pinball_loss_scipy(
    y_true: ArrayLike,
    y_pred_dist,
    sample_weight: ArrayLike | None = None,
    alpha: ArrayLike | float = 0.5,
    reduction: str | None = "mean",
) -> float | np.ndarray:
    """Calculate the pinball loss for SciPy probability distributions.

    This implementation assumes each forecast is a SciPy frozen distribution with a
    `.ppf` method, for example `scipy.stats.norm(loc=..., scale=...)`.

    For each quantile level alpha, the predicted quantile is obtained as
        q_alpha = F^{-1}(alpha)
    via the distribution's percent-point function `.ppf(alpha)`.

    Args:
        y_true (ArrayLike): Observed values. Shape (n_samples,)
        y_pred_dist: Forecast distributions. Either
            - a list/tuple of length n_samples containing SciPy frozen distributions, or
            - a single SciPy frozen distribution, which is broadcast to all samples.
        sample_weight (ArrayLike | None, optional): Optional sample weights. Defaults to None.
        alpha (ArrayLike | float, optional): Quantile level(s). Defaults to 0.5.
        reduction (str | None, optional): 'mean', 'sum', or None. Defaults to "mean".

    Returns:
        float | np.ndarray: The pinball loss according to `reduction`.
            If `reduction is None`, returns shape (n_samples,) after averaging over alphas.
    """
    y_true = np.asarray(y_true, dtype=float)
    if y_true.ndim != 1:
        raise ValueError("y_true must be a 1D array")

    if isinstance(alpha, (float, int)):
        alpha = np.array([alpha], dtype=float)
    else:
        alpha = np.asarray(alpha, dtype=float)

    if alpha.ndim != 1:
        raise ValueError("alpha must be a scalar or a 1D array-like.")
    if np.any((alpha <= 0.0) | (alpha >= 1.0)):
        raise ValueError("alpha values must lie strictly between 0 and 1.")

    n_samples = y_true.shape[0]

    if isinstance(y_pred_dist, (list, tuple)):
        if len(y_pred_dist) != n_samples:
            raise ValueError(f"y_pred_dist must have length {n_samples}, got {len(y_pred_dist)}.")
        dists = list(y_pred_dist)
    else:
        dists = [y_pred_dist] * n_samples

    for i, dist in enumerate(dists):
        if not hasattr(dist, "ppf"):
            raise ValueError(f"Forecast distribution at index {i} does not have a `.ppf` method.")

    # Extract predicted quantiles from the SciPy distributions
    y_pred_quantiles = np.zeros((n_samples, len(alpha)), dtype=float)
    for i, dist in enumerate(dists):
        try:
            q = np.asarray(dist.ppf(alpha), dtype=float)
        except Exception as e:
            raise ValueError(f"Could not evaluate `.ppf` for forecast {i}: {e}") from e

        if q.shape != (len(alpha),):
            q = np.asarray(q).reshape(-1)
            if q.shape != (len(alpha),):
                raise ValueError(
                    f"Forecast distribution at index {i} returned quantiles with shape {q.shape}, "
                    f"expected {(len(alpha),)}."
                )
        if np.any(~np.isfinite(q)):
            raise ValueError(
                f"Forecast distribution at index {i} returned non-finite quantiles for alpha={alpha}."
            )
        y_pred_quantiles[i] = q

    losses = pinball_loss(
        y_true=y_true,
        y_pred_quantiles=y_pred_quantiles,
        sample_weight=None,
        alpha=alpha,
        reduction=None,
    )

    # pinball_loss(..., reduction=None) returns (n_samples, n_alpha)
    # Average over alpha levels to match the survival-score style used elsewhere
    losses = np.asarray(losses, dtype=float)
    if losses.ndim == 1:
        score = losses
    else:
        score = np.mean(losses, axis=1)

    sample_weight = validate_sample_weight(
        sample_weight,
        n_samples,
        target_name="y_true",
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
