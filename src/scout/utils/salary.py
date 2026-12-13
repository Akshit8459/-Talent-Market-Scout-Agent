
"""Salary normalization, annualization and percentile utilities."""

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Mapping

import numpy as np

from scout.state import JobPosting, PercentileBand, SalaryNormalization


ANNUAL_HOURS = 2080
WEEKS_PER_YEAR = 52
WORKING_DAYS_PER_YEAR = 260

# Illustrative static rates: units of currency per 1 USD.
# Replace/update these rates and record the actual source/date for a run.
DEFAULT_FX_RATES = {
    "USD": 1.0,
    "INR": 83.0,
    "EUR": 0.92,
    "GBP": 0.79,
    "CAD": 1.36,
    "AUD": 1.52,
    "CHF": 0.88,
    "SGD": 1.34,
}

USD_MIN_ANNUAL = 5_000.0
USD_MAX_ANNUAL = 1_500_000.0


@dataclass(frozen=True)
class SalaryNormalizationResult:
    """Result keeps contractor status and exclusion reason explicit."""

    normalization: SalaryNormalization | None
    excluded_reason: str | None
    is_contractor: bool


def _annualize(value: float, period: str) -> float:
    multipliers = {
        "annual": 1.0,
        "monthly": 12.0,
        "weekly": WEEKS_PER_YEAR,
        "daily": WORKING_DAYS_PER_YEAR,
        "hourly": ANNUAL_HOURS,
    }

    if period not in multipliers:
        raise ValueError(f"Unsupported salary period: {period}")

    return value * multipliers[period]


def normalize_salary(
    *,
    posting_id: str,
    minimum: float | int | None,
    maximum: float | int | None,
    currency: str | None,
    period: str,
    target_currency: str,
    employment_type: str = "unknown",
    fx_rates: Mapping[str, float] | None = None,
    fx_source: str = "Static configured reference rates",
    fx_date: str | None = None,
) -> SalaryNormalizationResult:
    """
    Normalize one posting's advertised salary.

    FX rates are expressed as currency units per USD.
    Example: 83 INR means 1 USD = 83 INR.

    Contractor postings are normalized but marked separately.
    """

    is_contractor = employment_type == "contract"

    if minimum is None or maximum is None:
        return SalaryNormalizationResult(
            normalization=None,
            excluded_reason="Salary range is missing or incomplete",
            is_contractor=is_contractor,
        )

    try:
        minimum = float(minimum)
        maximum = float(maximum)
    except (TypeError, ValueError):
        return SalaryNormalizationResult(
            normalization=None,
            excluded_reason="Salary values are not numeric",
            is_contractor=is_contractor,
        )

    if (
        not isfinite(minimum)
        or not isfinite(maximum)
        or minimum <= 0
        or maximum <= 0
    ):
        return SalaryNormalizationResult(
            normalization=None,
            excluded_reason="Salary values must be finite and positive",
            is_contractor=is_contractor,
        )

    if minimum > maximum:
        return SalaryNormalizationResult(
            normalization=None,
            excluded_reason="Minimum salary exceeds maximum salary",
            is_contractor=is_contractor,
        )

    original_currency = (currency or "").strip().upper()
    target_currency = target_currency.strip().upper()

    rates = dict(DEFAULT_FX_RATES)
    if fx_rates is not None:
        rates.update({
            code.upper(): float(rate)
            for code, rate in fx_rates.items()
        })

    if original_currency not in rates:
        return SalaryNormalizationResult(
            normalization=None,
            excluded_reason=f"Unsupported salary currency: {original_currency}",
            is_contractor=is_contractor,
        )

    if target_currency not in rates:
        return SalaryNormalizationResult(
            normalization=None,
            excluded_reason=f"Unsupported target currency: {target_currency}",
            is_contractor=is_contractor,
        )

    if rates[original_currency] <= 0 or rates[target_currency] <= 0:
        return SalaryNormalizationResult(
            normalization=None,
            excluded_reason="FX rates must be positive",
            is_contractor=is_contractor,
        )

    try:
        annual_min_original = _annualize(minimum, period)
        annual_max_original = _annualize(maximum, period)
    except ValueError as exc:
        return SalaryNormalizationResult(
            normalization=None,
            excluded_reason=str(exc),
            is_contractor=is_contractor,
        )

    # Convert original currency -> USD -> target currency.
    fx_rate = rates[target_currency] / rates[original_currency]

    annual_min_usd = annual_min_original / rates[original_currency]
    annual_max_usd = annual_max_original / rates[original_currency]

    if (
        annual_min_usd < USD_MIN_ANNUAL
        or annual_max_usd > USD_MAX_ANNUAL
    ):
        return SalaryNormalizationResult(
            normalization=None,
            excluded_reason=(
                "Annualized salary falls outside USD plausibility bounds "
                f"(${USD_MIN_ANNUAL:,.0f}–${USD_MAX_ANNUAL:,.0f})"
            ),
            is_contractor=is_contractor,
        )

    annual_min_target = annual_min_original * fx_rate
    annual_max_target = annual_max_original * fx_rate

    try:
        normalized = SalaryNormalization(
            posting_id=posting_id,
            original_currency=original_currency,
            original_min=minimum,
            original_max=maximum,
            original_period=period,
            annual_hours_assumption=ANNUAL_HOURS,
            target_currency=target_currency,
            annual_min=round(annual_min_target, 2),
            annual_max=round(annual_max_target, 2),
            fx_rate=fx_rate,
            fx_source=fx_source,
            fx_date=fx_date or date.today().isoformat(),
        )
    except Exception as exc:
        return SalaryNormalizationResult(
            normalization=None,
            excluded_reason=f"Salary validation failed: {exc}",
            is_contractor=is_contractor,
        )

    return SalaryNormalizationResult(
        normalization=normalized,
        excluded_reason=None,
        is_contractor=is_contractor,
    )


def calculate_percentile_band(
    values: list[float] | tuple[float, ...],
) -> PercentileBand | None:
    """Calculate P25, P50 and P75 using NumPy's linear interpolation."""

    clean_values = [
        float(value)
        for value in values
        if value is not None
        and isfinite(float(value))
        and float(value) > 0
    ]

    if not clean_values:
        return None

    p25, median, p75 = np.percentile(
        np.asarray(clean_values, dtype=float),
        [25, 50, 75],
        method="linear",
    )

    return PercentileBand(
        p25=round(float(p25), 2),
        median=round(float(median), 2),
        p75=round(float(p75), 2),
    )


def salary_distributions(
    postings: list[JobPosting],
) -> dict[str, PercentileBand | float | None]:
    """
    Calculate separate distributions over normalized non-contractor
    full-time postings.

    These are advertised pay ranges, not accepted offer compensation.
    """

    eligible = [
        posting
        for posting in postings
        if posting.employment_type == "full_time"
        and posting.salary_normalization is not None
    ]

    minimums = [
        posting.salary_normalization.annual_min
        for posting in eligible
    ]

    maximums = [
        posting.salary_normalization.annual_max
        for posting in eligible
    ]

    midpoints = [
        (posting.salary_normalization.annual_min
         + posting.salary_normalization.annual_max) / 2
        for posting in eligible
    ]

    midpoint_band = calculate_percentile_band(midpoints)

    return {
        "min_salary_distribution": calculate_percentile_band(minimums),
        "max_salary_distribution": calculate_percentile_band(maximums),
        "midpoint_distribution": midpoint_band,
        "midpoint_median": (
            midpoint_band.median if midpoint_band else None
        ),
        "disclosed_count": len(eligible),
    }
