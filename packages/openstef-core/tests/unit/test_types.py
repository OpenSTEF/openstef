# SPDX-FileCopyrightText: 2025 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

import warnings
from datetime import UTC, datetime, time, timedelta, timezone
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import narwhals as nw
import pytest
from pydantic import BaseModel

from openstef_core.types import AvailableAt, LeadTime, Quantile, QuantileOrGlobal


@pytest.mark.parametrize(
    ("lead_time", "expected_string"),
    [
        pytest.param(timedelta(hours=18), "PT18H", id="PT18H"),
        pytest.param(timedelta(days=1, hours=12), "P1DT12H", id="P1DT12H"),
    ],
)
def test_lead_time_str(lead_time: timedelta, expected_string: str):
    # Act
    result = str(LeadTime(lead_time))

    # Assert
    assert result == expected_string


@pytest.mark.parametrize(
    "input_delta",
    [
        pytest.param(timedelta(days=1), id="days_only"),
        pytest.param(timedelta(hours=3), id="hours_only"),
        pytest.param(timedelta(minutes=30), id="minutes_only"),
        pytest.param(timedelta(days=5, hours=5, minutes=5), id="mixed"),
    ],
)
def test_lead_time_from_string_roundtrip(input_delta: timedelta):
    # Arrange
    original = LeadTime(input_delta)

    # Act
    str_repr = str(original)
    reconstructed = LeadTime.from_string(str_repr)

    # Assert
    assert reconstructed.value == original.value


@pytest.mark.parametrize(
    ("available_at", "expected_string"),
    [
        pytest.param(AvailableAt(day_offset=-1, time_of_day=time(6, 0)), "D-1T0600", id="no_tz"),
        pytest.param(AvailableAt(day_offset=-2, time_of_day=time(12, 0)), "D-2T1200", id="no_tz_D-2"),
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(6, 0), tzinfo=ZoneInfo("UTC")),
            "D-1T0600[UTC]",
            id="zoneinfo_utc",
        ),
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(6, 0), tzinfo=ZoneInfo("Europe/Amsterdam")),
            "D-1T0600[Europe/Amsterdam]",
            id="named_tz",
        ),
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(6, 0), tzinfo=UTC),
            "D-1T0600[UTC]",
            id="stdlib_utc",
        ),
    ],
)
def test_available_at_str(available_at: AvailableAt, expected_string: str):
    # Act
    result = str(available_at)

    # Assert
    assert result == expected_string


@pytest.mark.parametrize(
    "available_at",
    [
        pytest.param(AvailableAt(day_offset=-1, time_of_day=time(6, 0)), id="no_tz"),
        pytest.param(AvailableAt(day_offset=-2, time_of_day=time(12, 0)), id="no_tz_D-2"),
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(6, 0), tzinfo=ZoneInfo("UTC")),
            id="zoneinfo_utc",
        ),
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(6, 0), tzinfo=ZoneInfo("Europe/Amsterdam")),
            id="named_tz",
        ),
    ],
)
def test_available_at_from_string_roundtrip(available_at: AvailableAt):
    # Act
    reconstructed = AvailableAt.from_string(str(available_at))

    # Assert
    assert reconstructed.day_offset == available_at.day_offset
    assert reconstructed.time_of_day == available_at.time_of_day
    if available_at.tzinfo is None:
        assert reconstructed.tzinfo is None
    else:
        assert reconstructed.tzinfo is not None
        # Both should resolve to the same zone
        assert str(reconstructed.tzinfo) == str(available_at.tzinfo)


def test_available_at_from_string_legacy_colon_format():
    """The legacy DnTHH:MM format (with colon) should still be accepted."""
    at = AvailableAt.from_string("D-1T06:00")
    assert at.day_offset == -1
    assert at.time_of_day == time(6, 0)
    assert at.tzinfo is None


@pytest.mark.parametrize(
    "tz_str",
    [
        pytest.param("UTC", id="utc"),
        pytest.param("Europe/Amsterdam", id="named_tz"),
    ],
)
def test_available_at_from_string_legacy_colon_with_tz(tz_str: str):
    """Legacy colon format combined with timezone suffix."""
    at = AvailableAt.from_string(f"D-1T06:00[{tz_str}]")
    assert at.day_offset == -1
    assert at.time_of_day == time(6, 0)
    assert str(at.tzinfo) == tz_str


def test_available_at_from_string_rejects_positive_days_part():
    with pytest.raises(ValueError, match="Day offset must be negative or zero"):
        AvailableAt.from_string("D1T0600")


def test_available_at_rejects_positive_day_offset():
    with pytest.raises(ValueError, match="Day offset must be negative or zero"):
        AvailableAt(day_offset=1, time_of_day=time(6, 0))


def test_available_at_from_string_rejects_invalid():
    with pytest.raises(ValueError, match="Cannot convert"):
        AvailableAt.from_string("INVALID")


def test_available_at_from_string_rejects_trailing_garbage():
    with pytest.raises(ValueError, match="Cannot convert"):
        AvailableAt.from_string("D-1T0600INVALID")


def test_available_at_from_string_z_suffix():
    """'Z' suffix should parse as UTC."""
    at = AvailableAt.from_string("D-1T0600Z")
    assert at.day_offset == -1
    assert at.time_of_day == time(6, 0)
    assert at.tzinfo == ZoneInfo("UTC")


def test_available_at_from_string_rejects_invalid_tz():
    with pytest.raises(ZoneInfoNotFoundError):
        AvailableAt.from_string("D-1T0600[INVALID]")


_AMS = ZoneInfo("Europe/Amsterdam")


@pytest.mark.parametrize(
    ("available_at", "reference_date", "expected"),
    [
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(6, 0)),
            datetime(2026, 3, 6),  # noqa: DTZ001
            datetime(2026, 3, 5, 6, 0),  # noqa: DTZ001
            id="naive",
        ),
        pytest.param(
            AvailableAt(day_offset=-2, time_of_day=time(12, 0)),
            datetime(2026, 3, 6, 13),  # noqa: DTZ001
            datetime(2026, 3, 4, 12, 0),  # noqa: DTZ001
            id="naive_D-2",
        ),
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(6, 0), tzinfo=ZoneInfo("UTC")),
            datetime(2026, 3, 6, tzinfo=UTC),
            datetime(2026, 3, 5, 6, 0, tzinfo=UTC),
            id="utc_to_utc",
        ),
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(6, 0), tzinfo=_AMS),
            datetime(2026, 3, 6),  # noqa: DTZ001
            datetime(2026, 3, 5, 6, 0),  # noqa: DTZ001
            id="ams_tz_naive_ref_returns_naive",
        ),
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(6, 0), tzinfo=UTC),
            datetime(2026, 3, 6, tzinfo=_AMS),
            # Reference is Mar 6 00:00 CET = Mar 5 23:00 UTC.
            # Day extracted in UTC (self.tzinfo) → Mar 5, D-1 → Mar 4.
            # 06:00 UTC on Mar 4 = 07:00 CET (winter time, UTC+1)
            datetime(2026, 3, 4, 7, 0, tzinfo=_AMS),
            id="utc_tz_ams_ref_extracts_day_in_utc",
        ),
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(6, 0)),
            datetime(2026, 3, 6, tzinfo=UTC),
            datetime(2026, 3, 5, 6, 0, tzinfo=UTC),
            id="fallback_to_date_tz",
        ),
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(6, 0)),
            datetime(2026, 3, 6, tzinfo=timezone(timedelta(hours=1))),
            datetime(2026, 3, 5, 6, 0, tzinfo=timezone(timedelta(hours=1))),
            id="fallback_to_stdlib_fixed_offset_tz",
        ),
        # DST transition: clocks spring forward on 2026-03-29 in Europe/Amsterdam
        # 06:00 CEST (UTC+2) on Mar 29 = 04:00 UTC
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(6, 0), tzinfo=_AMS),
            datetime(2026, 3, 30, tzinfo=UTC),
            datetime(2026, 3, 29, 4, 0, tzinfo=UTC),
            id="ams_to_utc_after_dst_switch",
        ),
        # Day before DST: 06:00 CET (UTC+1) on Mar 28 = 05:00 UTC
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(6, 0), tzinfo=_AMS),
            datetime(2026, 3, 29, tzinfo=UTC),
            datetime(2026, 3, 28, 5, 0, tzinfo=UTC),
            id="ams_to_utc_before_dst_switch",
        ),
        # UTC 23:00 ref = CET midnight next day. Day must be extracted in AMS tz.
        # Jan 10 23:00 UTC = Jan 11 00:00 CET. D-1 → Jan 10. 14:30 CET = 13:30 UTC.
        pytest.param(
            AvailableAt(day_offset=-1, time_of_day=time(14, 30), tzinfo=_AMS),
            datetime(2026, 1, 10, 23, 0, tzinfo=UTC),
            datetime(2026, 1, 10, 13, 30, tzinfo=UTC),
            id="ams_d1_ref_utc_23h_cross_day_boundary",
        ),
        # D0 with UTC 23:00 ref. Jan 10 23:00 UTC = Jan 11 00:00 CET.
        # D0 → Jan 11. 23:59 CET = 22:59 UTC.
        pytest.param(
            AvailableAt(day_offset=0, time_of_day=time(23, 59), tzinfo=_AMS),
            datetime(2026, 1, 10, 23, 0, tzinfo=UTC),
            datetime(2026, 1, 11, 22, 59, tzinfo=UTC),
            id="ams_d0_ref_utc_23h_cross_day_boundary",
        ),
    ],
)
def test_available_at_apply(
    available_at: AvailableAt,
    reference_date: datetime,
    expected: datetime,
):
    # Act
    result = available_at.apply(reference_date)

    # Assert
    assert result == expected
    if reference_date.tzinfo is None:
        assert result.tzinfo is None
    else:
        assert result.tzinfo == reference_date.tzinfo


def test_available_at_day_offset():
    assert AvailableAt(day_offset=-1, time_of_day=time(6, 0)).day_offset == -1
    assert AvailableAt(day_offset=-2, time_of_day=time(12, 0)).day_offset == -2


def test_available_at_time_of_day():
    assert AvailableAt(day_offset=-1, time_of_day=time(6, 0)).time_of_day == time(6, 0)
    assert AvailableAt(day_offset=-2, time_of_day=time(12, 0)).time_of_day == time(12, 0)
    assert AvailableAt(day_offset=-1, time_of_day=time(5, 30)).time_of_day == time(5, 30)


@pytest.mark.parametrize("backend", [pytest.param("pandas", id="pandas"), pytest.param("polars", id="polars")])
def test_available_at_apply_index_naive(backend: Literal["pandas", "polars"]) -> None:
    """Apply offsets to naive timestamps while preserving the Narwhals backend."""
    index = nw.new_series(
        "timestamp",
        [
            datetime(2026, 3, 6),  # noqa: DTZ001
            datetime(2026, 3, 7),  # noqa: DTZ001
        ],
        backend=backend,
    )
    at = AvailableAt(day_offset=-1, time_of_day=time(6, 0))

    result = at.apply_index(index)

    expected = [
        datetime(2026, 3, 5, 6, 0),  # noqa: DTZ001
        datetime(2026, 3, 6, 6, 0),  # noqa: DTZ001
    ]
    assert result.to_list() == expected
    assert result.implementation == index.implementation


@pytest.mark.parametrize("backend", [pytest.param("pandas", id="pandas"), pytest.param("polars", id="polars")])
def test_available_at_apply_index_utc(backend: Literal["pandas", "polars"]) -> None:
    """Use the input timezone when the availability offset has no timezone."""
    index = nw.new_series(
        "timestamp",
        [datetime.fromisoformat("2026-03-06T00:00:00+00:00"), datetime.fromisoformat("2026-03-07T00:00:00+00:00")],
        backend=backend,
    )
    at = AvailableAt(day_offset=-1, time_of_day=time(6, 0))

    result = at.apply_index(index)

    expected = [datetime.fromisoformat("2026-03-05T06:00:00+00:00"), datetime.fromisoformat("2026-03-06T06:00:00+00:00")]
    assert result.to_list() == expected


@pytest.mark.parametrize("backend", [pytest.param("pandas", id="pandas"), pytest.param("polars", id="polars")])
def test_available_at_apply_index_cross_tz_dst(backend: Literal["pandas", "polars"]) -> None:
    """Apply Amsterdam wall-clock cutoffs across DST while preserving UTC timestamps."""
    # Index in UTC, AvailableAt in Europe/Amsterdam
    index = nw.new_series(
        "timestamp",
        [
            datetime.fromisoformat("2026-03-28T23:00:00+00:00"),
            datetime.fromisoformat("2026-03-29T00:00:00+00:00"),
            datetime.fromisoformat("2026-03-29T12:00:00+00:00"),
            datetime.fromisoformat("2026-03-30T00:00:00+00:00"),
        ],
        backend=backend,
    )
    at = AvailableAt(day_offset=-1, time_of_day=time(6, 0), tzinfo=_AMS)

    result = at.apply_index(index)

    expected = [
        datetime.fromisoformat("2026-03-28T05:00:00+00:00"),
        datetime.fromisoformat("2026-03-28T05:00:00+00:00"),
        datetime.fromisoformat("2026-03-28T05:00:00+00:00"),
        datetime.fromisoformat("2026-03-29T04:00:00+00:00"),
    ]
    assert result.to_list() == expected
    assert result.implementation == index.implementation


@pytest.mark.parametrize("backend", [pytest.param("pandas", id="pandas"), pytest.param("polars", id="polars")])
def test_available_at_apply_index_matches_apply(backend: Literal["pandas", "polars"]) -> None:
    """apply_index results should match element-wise apply() calls."""
    index = nw.new_series(
        "timestamp",
        [
            datetime.fromisoformat("2026-03-27T23:00:00+00:00"),
            datetime.fromisoformat("2026-03-28T00:00:00+00:00"),
            datetime.fromisoformat("2026-03-28T12:00:00+00:00"),
            datetime.fromisoformat("2026-03-29T12:00:00+00:00"),
            datetime.fromisoformat("2026-03-30T12:00:00+00:00"),
        ],
        backend=backend,
    )
    at = AvailableAt(day_offset=-1, time_of_day=time(6, 0), tzinfo=_AMS)

    mapped = at.apply_index(index)
    scalar = [at.apply(timestamp) for timestamp in index.to_list()]

    assert mapped.to_list() == scalar


def test_quantile_serialization_no_warnings():
    """Quantile used as dict key in a QuantileOrGlobal union must not trigger pydantic serialization warnings."""

    class Model(BaseModel):
        metrics: dict[QuantileOrGlobal, dict[str, float]]

    m = Model(metrics={Quantile(0.05): {"mae": 1.0}, Quantile(0.5): {"mae": 2.0}, "global": {"mae": 1.5}})

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=UserWarning, message="Pydantic serializer")
        data = m.model_dump_json()

    assert '"0.05"' in data
    assert '"0.5"' in data
    assert '"global"' in data


@pytest.mark.parametrize(
    ("quantile_value", "expected_format"),
    [
        pytest.param(0.5, "quantile_P50", id="integer_percentile"),
        pytest.param(0.025, "quantile_P2.5", id="fractional_percentile"),
        pytest.param(0.9999, "quantile_P99.99", id="multi_decimal_precision"),
    ],
)
def test_quantile_format(quantile_value: float, expected_format: str):
    assert Quantile(quantile_value).format() == expected_format


@pytest.mark.parametrize(
    ("value"),
    [0.025, 0.1, 0.5, 0.999, 0.9999],
)
def test_quantile_format_parse_roundtrip(value: float):
    """format() → parse() must recover the original value exactly."""
    q = Quantile(value)
    assert Quantile.parse(q.format()) == q


def test_quantile_parse_rejects_invalid():
    with pytest.raises(ValueError, match="Invalid quantile string"):
        Quantile.parse("not_a_quantile")


@pytest.mark.parametrize(
    ("percentile", "expected_quantile"),
    [
        pytest.param(50, 0.5, id="integer_percentile"),
        pytest.param(99.9, 0.999, id="fractional_percentile"),
        pytest.param(2.5, 0.025, id="small_fractional"),
    ],
)
def test_quantile_from_percentile(percentile: float, expected_quantile: float):
    result = Quantile.from_percentile(percentile)
    assert result == Quantile(expected_quantile)


def test_quantile_from_percentile_rejects_out_of_range():
    with pytest.raises(ValueError, match="Percentile must be between 0 and 100"):
        Quantile.from_percentile(101)


def test_quantile_to_percentile_precision():
    """to_percentile() must return exact values despite IEEE-754 float traps."""
    assert str(Quantile(0.999).to_percentile()) == "99.9"


@pytest.mark.parametrize(
    ("percentile"),
    [2.5, 10, 50, 99.9, 99.99],
)
def test_quantile_percentile_roundtrip(percentile: float):
    """from_percentile() → to_percentile() must recover the original value."""
    assert Quantile.from_percentile(percentile).to_percentile() == percentile


@pytest.mark.parametrize(
    ("quantile_value"),
    [-1.0, 1.1],
)
def test_quantile_rejects_out_of_range(quantile_value: float):
    with pytest.raises(ValueError, match="Quantile must be between 0 and 1"):
        Quantile(quantile_value)


@pytest.mark.parametrize(
    ("quantile_str", "expected"),
    [
        ("quantile_P50", True),
        ("quantile_P99.99", True),
        ("not_quantile", False),
    ],
)
def test_quantile_is_valid_quantile_string(quantile_str: str, expected: bool):
    assert Quantile.is_valid_quantile_string(quantile_str) == expected


@pytest.mark.parametrize(
    ("quantile_value", "expected_complement"),
    [
        pytest.param(0.1, 0.9, id="q10"),
        pytest.param(0.025, 0.975, id="q2.5"),
        pytest.param(0.5, 0.5, id="q50"),
        pytest.param(0.999, 0.001, id="q99.9"),
    ],
)
def test_quantile_complementary(quantile_value: float, expected_complement: float):
    assert Quantile(quantile_value).complementary() == Quantile(expected_complement)
