"""Evaluation protocols.

* :func:`chronological_split`, the thesis protocol: each athlete's most recent races are the
  test set, so every test athlete was also seen in training.
* :func:`grouped_splits`, stricter: whole athletes are held out (``GroupKFold``), which measures
  how well a model generalises to a runner it has never seen.
"""

from collections.abc import Iterator

import numpy as np
from sklearn.model_selection import GroupKFold

from race_predictor.features import Index, RaceDataset


def chronological_split(dataset: RaceDataset, test_fraction: float = 0.2) -> tuple[Index, Index]:
    """Hold out the latest races of every athlete.

    Every athlete contributes at least one test race.

    Args:
        dataset: All races.
        test_fraction: Share of each athlete's races, latest first, that goes to the test set.

    Returns:
        ``(train, test)`` positions into ``dataset``.

    Raises:
        ValueError: If ``test_fraction`` is not strictly between 0 and 1.
    """
    if not 0 < test_fraction < 1:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")
    test = np.zeros(len(dataset), dtype=bool)
    for _, races in dataset.meta.groupby("athlete_id"):
        latest_first = races.sort_values("race_date", ascending=False).index.to_numpy()
        n_test = max(1, int(len(latest_first) * test_fraction))
        test[latest_first[:n_test]] = True
    return np.flatnonzero(~test), np.flatnonzero(test)


def grouped_splits(dataset: RaceDataset, n_splits: int = 5) -> Iterator[tuple[Index, Index]]:
    """Lazily split the races into folds that keep each athlete in a single fold.

    Uses fewer folds when there are fewer than ``n_splits`` athletes.

    Args:
        dataset: All races.
        n_splits: Number of folds.

    Yields:
        ``(train, test)`` positions into ``dataset`` for each fold.
    """
    groups = dataset.meta["athlete_id"].to_numpy()
    folds = GroupKFold(n_splits=min(n_splits, len(set(groups))))
    for train, test in folds.split(np.zeros(len(dataset)), groups=groups):
        yield np.asarray(train, dtype=np.intp), np.asarray(test, dtype=np.intp)
