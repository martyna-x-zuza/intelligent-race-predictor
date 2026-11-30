from pathlib import Path

import numpy as np
import pytest

from race_predictor.evaluation import (
    AVAILABLE_FACTORIES,
    DEFAULT_FACTORIES,
    EvaluationParams,
    EvaluationProtocol,
    chronological_split,
    compare_models,
    evaluate,
    grouped_splits,
    load_dataset,
    protocol_predictions,
    run_baselines,
    write_report,
)
from race_predictor.exceptions import DataValidationError
from race_predictor.models import RiegelBaseline
from race_predictor.utils import timer
from tests.models.test_baselines import make_dataset

DATA = Path(__file__).parents[2] / "data"


def test_evaluate() -> None:
    metrics = evaluate(np.array([100.0, 200.0]), np.array([110.0, 180.0]))
    assert metrics.mae == pytest.approx(15.0)
    assert metrics.rmse == pytest.approx(np.sqrt((100 + 400) / 2))
    assert metrics.mape_pct == pytest.approx(10.0)
    assert metrics.median_ape_pct == pytest.approx(10.0)
    assert metrics.nrmse_pct == pytest.approx(100 * metrics.rmse / 100)


@pytest.mark.parametrize(
    ("actual", "predicted"), [([], []), ([1.0], [1.0, 2.0]), ([0.0, 1.0], [1.0, 1.0])]
)
def test_evaluate_rejects_invalid_input(actual: list[float], predicted: list[float]) -> None:
    with pytest.raises(DataValidationError):
        evaluate(np.array(actual), np.array(predicted))


def test_chronological_split_holds_out_each_athletes_latest_races() -> None:
    dataset = make_dataset(n=40)  # 8 athletes, 5 races each
    train, test = chronological_split(dataset)
    assert len(test) == 8 and len(set(train) | set(test)) == 40
    for athlete, races in dataset.meta.groupby("athlete_id"):
        held_out = races.index.intersection(test.tolist())
        assert len(held_out) == 1, athlete
        assert races.loc[held_out, "race_date"].iloc[0] == races["race_date"].max()


def test_chronological_split_rejects_bad_fractions() -> None:
    with pytest.raises(ValueError, match="test_fraction"):
        chronological_split(make_dataset(), test_fraction=1.0)


def test_grouped_splits_never_share_an_athlete() -> None:
    dataset = make_dataset()
    folds = list(grouped_splits(dataset, n_splits=4))
    assert len(folds) == 4
    athletes = dataset.meta["athlete_id"]
    for train, test in folds:
        assert not set(athletes.iloc[train]) & set(athletes.iloc[test])
    assert sorted(np.concatenate([test for _, test in folds])) == list(range(len(dataset)))


def test_grouped_splits_use_fewer_folds_with_few_athletes() -> None:
    dataset = make_dataset(n=10)
    small = dataset.subset(np.flatnonzero(dataset.meta["athlete_id"].isin(["a0", "a1"])))
    assert len(list(grouped_splits(small, n_splits=5))) == 2


def test_protocol_predictions_cover_both_protocols() -> None:
    dataset = make_dataset()
    results = {
        name: (pred, idx) for name, pred, idx in protocol_predictions(dataset, RiegelBaseline)
    }
    assert set(results) == set(EvaluationProtocol)
    pred, idx = results[EvaluationProtocol.GROUPED_CV]
    assert len(pred) == len(idx) == len(dataset)  # every race predicted exactly once


def test_compare_models_table() -> None:
    table = compare_models(make_dataset(), {"Riegel": RiegelBaseline})
    assert table["protocol"].tolist() == list(EvaluationProtocol)
    assert {"mae_time_min", "mape_pct", "median_ape_pct", "fit_s"} <= set(table.columns)
    assert (table["fit_s"] >= 0).all()


def test_timer_measures_even_when_the_block_raises() -> None:
    with pytest.raises(ZeroDivisionError), timer("boom") as elapsed:
        _ = 1 / 0
    assert elapsed.label == "boom" and elapsed.seconds >= 0


@pytest.mark.skipif(not DATA.exists(), reason="sample exports not present")
def test_baselines_on_the_sample_exports(tmp_path: Path) -> None:
    report, artifacts = tmp_path / "report.md", tmp_path / "artifacts"
    params = EvaluationParams(data_dir=DATA, models=("Riegel",))
    table = run_baselines(params, report, artifacts)
    assert table["model"].unique().tolist() == ["Riegel"]
    assert "| Riegel" in report.read_text()
    assert (artifacts / "results.csv").exists()
    assert "races from 1" in report.read_text()  # 1xx races


def test_load_dataset_uses_both_export_directories(tmp_path: Path) -> None:
    for name in ("strava_activities", "garmin_activities"):
        (tmp_path / name).mkdir()
    with pytest.raises(DataValidationError, match="no race"):
        load_dataset(tmp_path)  # no exports, so no races


def test_run_baselines_rejects_unknown_models(tmp_path: Path) -> None:
    params = EvaluationParams(data_dir=tmp_path, models=("Transformer",))
    with pytest.raises(ValueError, match="unknown models"):
        run_baselines(params, tmp_path / "report.md", tmp_path / "artifacts")


def test_write_report_keeps_hand_written_conclusions(tmp_path: Path) -> None:
    path = tmp_path / "report.md"
    write_report(path, "# Results\n\nold numbers\n\n## Conclusions\n\n(todo)\n")
    path.write_text(path.read_text().replace("(todo)", "Riegel is hard to beat."))
    write_report(path, "# Results\n\nnew numbers\n\n## Conclusions\n\n(todo)\n")
    text = path.read_text()
    assert "new numbers" in text and "old numbers" not in text
    assert "Riegel is hard to beat." in text and "(todo)" not in text


def test_the_recurrent_models_are_available_but_not_run_by_default() -> None:
    assert {"GRU", "LSTM"} <= set(AVAILABLE_FACTORIES)
    assert set(DEFAULT_FACTORIES) < set(AVAILABLE_FACTORIES)
    assert not {"GRU", "LSTM"} & set(DEFAULT_FACTORIES)
