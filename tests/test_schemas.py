
import pytest
from pydantic import ValidationError

from scout.state import (
    ParsedIntent,
    SearchPlan,
    SalaryNormalization,
    PercentileBand,
)


def test_parsed_intent_accepts_valid_request():
    intent = ParsedIntent(
        role="Data Analyst",
        location="Bangalore",
        work_mode="any",
        employment_type="any",
        target_currency="INR",
        is_ambiguous=False,
    )
    assert intent.role == "Data Analyst"
    assert intent.target_currency == "INR"


def test_search_plan_rejects_invalid_country_code():
    with pytest.raises(ValidationError):
        SearchPlan(
            title_variants=["Data Analyst"],
            location_query="Bangalore",
            country_code="india",  # Must be two characters
        )


def test_salary_rejects_reversed_range():
    with pytest.raises(ValidationError):
        SalaryNormalization(
            posting_id="job-001",
            original_currency="INR",
            original_min=1500000,
            original_max=1000000,
            original_period="annual",
            target_currency="INR",
            annual_min=1500000,
            annual_max=1000000,
            fx_rate=1.0,
            fx_source="test",
            fx_date="2026-12-13",
        )


def test_percentile_band_rejects_wrong_order():
    with pytest.raises(ValidationError):
        PercentileBand(p25=100000, median=80000, p75=120000)


def test_percentile_band_accepts_valid_order():
    band = PercentileBand(
        p25=60000,
        median=80000,
        p75=120000,
    )
    assert band.p25 <= band.median <= band.p75
