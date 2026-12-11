import logging
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from race_predictor.domain import Activity, ActivityType
from race_predictor.exceptions import UnsupportedExportFormatError
from race_predictor.sources import GarminCsvSource, StravaCsvSource, detect_source
from race_predictor.sources._base import ActivitySource, Row, _read_header
from tests.sources.conftest import WriteCsv


class _TinySource(ActivitySource):
    """Minimal adapter: column ``day`` is a date, ``km`` a distance."""

    name = "tiny"
    required_columns = frozenset({"day", "km"})

    def read_table(self, path: Path) -> pd.DataFrame:
        return pd.read_csv(path, dtype=str)

    def parse_row(self, row: Row, athlete_id: str) -> Activity | None:
        if row["day"] == "none":
            return None
        return Activity(
            athlete_id,
            datetime.fromisoformat(row["day"]),
            ActivityType.RUN,
            distance_m=float(row["km"]) * 1_000,
        )


def test_detect_source(strava_file: Path, garmin_file: Path) -> None:
    assert isinstance(detect_source(strava_file), StravaCsvSource)
    assert isinstance(detect_source(garmin_file), GarminCsvSource)


def test_detect_source_rejects_unknown_formats(write_csv: WriteCsv) -> None:
    path = write_csv("other.csv", "a,b", ["1,2"])
    with pytest.raises(UnsupportedExportFormatError, match=r"other\.csv.*strava.*garmin"):
        detect_source(path)


def test_read_header_of_unreadable_files(tmp_path: Path) -> None:
    assert _read_header(tmp_path / "missing.csv") == []
    binary = tmp_path / "binary.csv"
    binary.write_bytes(b"\xff\xfe\x00\x81")
    assert _read_header(binary) == []


def test_read_rejects_a_file_in_another_format(garmin_file: Path) -> None:
    with pytest.raises(UnsupportedExportFormatError, match="strava"):
        list(StravaCsvSource().read(garmin_file, "a1"))


def test_read_is_lazy(write_csv: WriteCsv) -> None:
    path = write_csv("tiny.csv", "day,km", ["2024-01-01,5", "2024-01-02,10"])
    activities = _TinySource().read(path, "a1")
    assert isinstance(activities, Iterator)
    assert next(activities).distance_m == 5_000.0


def test_read_skips_undated_and_invalid_rows(
    write_csv: WriteCsv, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_csv("tiny.csv", "day,km", ["2024-01-01,5", "none,5", "2024-01-03,-1"])
    with caplog.at_level(logging.WARNING):
        activities = list(_TinySource().read(path, "a1"))
    assert [activity.distance_m for activity in activities] == [5_000.0]
    assert "skipped 2 unreadable row(s)" in caplog.text
