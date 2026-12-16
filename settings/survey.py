"""PISA's survey design: standard errors like OECD's, adjusted weights that count equally.

The OECD estimates sampling errors with 80 replicate weights: each statistic is
computed with the final student weight and again with every replicate weight, and the
spread of the replicates gives the standard error (balanced repeated replication with
Fay's adjustment, k = 0.5; OECD, 2024, PISA 2022 Technical Report, pp. 196-197).
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from . import config

REPLICATES = [f'W_FSTURWT{r}' for r in range(1, 81)]
FAY = 0.5


def brr(
    statistic: Callable[[pd.Series], float], frame: pd.DataFrame
) -> tuple[float, float]:
    """Calculate statistic with the final weight, and its standard error from replicates.

    `statistic` takes a column of weights for the rows of `frame` and returns a number.
    """
    estimate = statistic(frame[config.WEIGHT])
    replicates = np.array([statistic(frame[column]) for column in REPLICATES])
    variance = ((replicates - estimate) ** 2).sum() / (len(REPLICATES) * (1 - FAY) ** 2)
    return float(estimate), float(np.sqrt(variance))


def brr_coefficients(
    fit: Callable[[pd.Series], pd.Series], frame: pd.DataFrame
) -> tuple[pd.Series, pd.Series]:
    """Fit coefficients with the final weight, and their standard errors from replicates.

    `fit` takes a column of weights for the rows of `frame` and returns the model's
    coefficients as a Series.
    """
    estimate = fit(frame[config.WEIGHT])
    replicates = pd.DataFrame([fit(frame[column]) for column in REPLICATES])
    variance = ((replicates - estimate) ** 2).sum() / (len(REPLICATES) * (1 - FAY) ** 2)
    return estimate, np.sqrt(variance)


def share(flags: pd.Series, frame: pd.DataFrame) -> tuple[float, float]:
    """Weighted percentage of `frame` where `flags` is true, and its standard error."""
    flags = flags.astype(bool)
    return brr(lambda weights: 100 * weights[flags].sum() / weights.sum(), frame)


def mean(values: pd.Series, frame: pd.DataFrame) -> tuple[float, float]:
    """Weighted mean of `values` over the rows of `frame`, and its standard error."""
    return brr(lambda weights: float(np.average(values, weights=weights)), frame)


def country_equal(weights: pd.Series, country: pd.Series) -> pd.Series:
    """Rescale final weights within each country.

    Every country carries the same total weight; the average
    weight across all students is 1.
    """
    within = weights / weights.groupby(country).transform('sum')
    return within * len(weights) / country.nunique()
