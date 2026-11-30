import math

import numpy as np
import pandas as pd
import pytest

from race_predictor.exceptions import DataValidationError
from race_predictor.features import (
    AGGREGATES,
    RIEGEL_COLUMNS,
    SEQ_FEATURES,
    RaceDataset,
    build_query_dataset,
    build_race_dataset,
)
from tests.conftest import Days, Frame


@pytest.fixture
def cleaned(frame: Frame, days: Days) -> pd.DataFrame:
    """Two athletes: ``a`` with 10 training runs, a swim, a 10 km race; ``b`` with one race only."""
    rows = [
        *(
            {"date": days(i), "distance_m": 6_000.0 + 100 * i, "avg_speed_ms": 3.0 + 0.01 * i}
            for i in range(0, 50, 5)
        ),
        {"date": days(20), "type": "Swim", "distance_m": 1_500.0, "elapsed_s": 1_800.0},
        {"date": days(50), "distance_m": 10_000.0, "moving_s": 2_700.0, "is_race": True},
        {"date": days(60), "distance_m": 5_000.0},  # after the race: must not leak in
        {"date": days(10), "athlete_id": "b", "distance_m": 5_000.0, "is_race": True},
    ]
    return frame(rows).assign(
        is_race=lambda activities: activities["is_race"].fillna(False).astype(bool), is_triathlon=0
    )


def test_one_example_per_race_with_enough_history(cleaned: pd.DataFrame) -> None:
    dataset = build_race_dataset(cleaned)
    assert len(dataset) == 1  # athlete b has no earlier runs
    assert dataset.meta.loc[0, "athlete_id"] == "a"
    assert dataset.paces_s_per_km[0] == pytest.approx(270.0)  # 2700 s over 10 km
    assert dataset.race_time_s[0] == pytest.approx(2_700.0)


def test_sequence_holds_only_runs_before_the_race(cleaned: pd.DataFrame) -> None:
    (seq,) = build_race_dataset(cleaned).run_sequences
    assert seq.shape == (10, len(SEQ_FEATURES))
    days_to_race = seq[:, SEQ_FEATURES.index("days_to_race")]
    assert (days_to_race > 0).all()
    assert list(days_to_race) == sorted(days_to_race, reverse=True)  # oldest first


def test_static_features(cleaned: pd.DataFrame) -> None:
    static = build_race_dataset(cleaned).static.iloc[0]
    assert set(AGGREGATES) | set(RIEGEL_COLUMNS) <= set(static.index)
    assert static["n_runs"] == 10
    assert static["swim_sessions"] == 1 and static["swim_dist_total"] == 1_500.0
    assert static["bike_sessions"] == 0 and static["bike_t_total"] == 0.0
    assert static["longest_run_km"] == pytest.approx(10.5)
    # Riegel reference: the fastest run of at least 5 km (the last training run).
    assert static["riegel_ref_distance_m"] == 10_500.0
    assert static["riegel_ref_time_s"] == pytest.approx(10_500.0 / 3.45)


def test_riegel_reference_is_missing_without_a_long_run(frame: Frame, days: Days) -> None:
    rows = [{"date": days(i), "distance_m": 3_000.0} for i in range(5)]
    rows.append({"date": days(9), "distance_m": 5_000.0, "is_race": True})
    activities = frame(rows).assign(
        is_race=lambda table: table["is_race"].fillna(False).astype(bool)
    )
    static = build_race_dataset(activities).static.iloc[0]
    assert math.isnan(static["riegel_ref_time_s"])


def test_no_qualifying_race_is_an_error(cleaned: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="no race"):
        build_race_dataset(cleaned, min_runs=50)


def test_subset_by_positions_and_mask(cleaned: pd.DataFrame) -> None:
    dataset = build_race_dataset(cleaned, min_runs=0)
    assert len(dataset) == 2
    assert dataset.subset(np.array([1])).meta["athlete_id"].tolist() == ["b"]
    assert dataset.subset(np.array([True, False])).meta["athlete_id"].tolist() == ["a"]
    assert len(dataset.subset(np.array([], dtype=np.intp))) == 0


def test_inconsistent_parts_are_rejected() -> None:
    with pytest.raises(DataValidationError, match="inconsistent"):
        RaceDataset([], pd.DataFrame({"x": [1.0]}), np.array([1.0]), pd.DataFrame({"x": [1]}))


def test_query_dataset_describes_hypothetical_races_after_the_last_activity(
    cleaned: pd.DataFrame,
) -> None:
    athlete = cleaned[cleaned["athlete_id"] == "a"]
    dataset = build_query_dataset(athlete, [5_000.0, 10_000.0], elevation_gain_m=120.0)
    assert dataset.meta["race_distance_m"].tolist() == [5_000.0, 10_000.0]
    assert dataset.static["race_elevation_gain_m"].tolist() == [120.0, 120.0]
    assert dataset.meta["race_date"].nunique() == 1
    assert dataset.meta.loc[0, "race_date"] == athlete["date"].max() + pd.Timedelta(days=1)
    assert (dataset.paces_s_per_km == 0).all()


def test_query_dataset_uses_only_runs_before_the_race_date(
    cleaned: pd.DataFrame, days: Days
) -> None:
    athlete = cleaned[cleaned["athlete_id"] == "a"]
    dataset = build_query_dataset(athlete, [10_000.0], race_date=days(50))
    assert dataset.static.loc[0, "n_runs"] == 10


def test_query_dataset_needs_one_athlete_with_enough_runs(cleaned: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="one athlete"):
        build_query_dataset(cleaned, [10_000.0])
    with pytest.raises(DataValidationError, match="need 50 or more runs"):
        build_query_dataset(cleaned[cleaned["athlete_id"] == "a"], [10_000.0], min_runs=50)
