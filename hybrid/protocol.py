"""Shared driver-disjoint split helpers for the RGH evaluation protocol."""

from __future__ import annotations

from typing import Mapping, Sequence


def fold_driver_splits(folds_document: Mapping[str, object], fold: int) -> dict[str, list[str]]:
    info = folds_document["folds"][str(int(fold))]  # type: ignore[index]
    all_drivers = sorted(str(driver) for driver in folds_document["drivers"])  # type: ignore[index]
    test_drivers = sorted(str(driver) for driver in info["test_drivers"])  # type: ignore[index]
    inner_drivers = sorted(str(driver) for driver in info["inner_val_drivers"])  # type: ignore[index]
    train_drivers = sorted(
        set(all_drivers) - set(test_drivers) - set(inner_drivers)
    )
    return {
        "train": train_drivers,
        "inner": inner_drivers,
        "test": test_drivers,
    }


def nested_driver_groups(drivers: Sequence[str], n_groups: int = 5) -> list[list[str]]:
    """Deterministic balanced driver-disjoint cross-fit partition.

    With 8-10 training drivers and 5 groups this yields 1-2 held-out drivers
    per nested split (train on the remaining 7-8, score the 1-2 held-out
    drivers), matching the nested cross-fit protocol.
    """
    ordered = sorted(str(driver) for driver in drivers)
    if not ordered:
        return []
    groups: list[list[str]] = [[] for _ in range(min(int(n_groups), len(ordered)))]
    for index, driver in enumerate(ordered):
        groups[index % len(groups)].append(driver)
    return [group for group in groups if group]


def nested_driver_group_map(
    drivers: Sequence[str], n_groups: int = 5
) -> dict[str, list[str]]:
    return {
        driver: group
        for group in nested_driver_groups(drivers, n_groups=n_groups)
        for driver in group
    }
