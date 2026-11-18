"""P4's fold-averaging aggregation and the RunReceipt source/target pairing rule."""

from __future__ import annotations

import pytest

from cogloadbench.contracts import ContractError, Protocol, RunReceipt, RunStatus
from cogloadbench.status import _fold_average


def _row(subject_id: str, split_id: str, bacc: float) -> dict:
    return {
        "subject_id": subject_id,
        "split_id": split_id,
        "BACC": bacc,
        "BACC_adj": bacc - 0.1,
        "MacroF1": bacc - 0.05,
        "ACC": bacc + 0.02,
        "per_class": {"0": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1}},
        "class_support": {"0": 1, "1": 1, "2": 1},
        "full_class_coverage": True,
        "min_test_atoms_per_class": 1,
        "low_resolution_fold": False,
    }


def test_fold_average_averages_each_subjects_repeated_scores():
    rows = [
        _row("sub-01", "dir__fold-1", 0.2),
        _row("sub-01", "dir__fold-2", 0.4),
        _row("sub-01", "dir__fold-3", 0.6),
        _row("sub-02", "dir__fold-1", 0.5),
        _row("sub-02", "dir__fold-2", 0.5),
        _row("sub-02", "dir__fold-3", 0.5),
    ]
    averaged = _fold_average(rows)
    by_subject = {row["subject_id"]: row for row in averaged}

    assert len(averaged) == 2  # one row per target subject, not one per fold
    assert by_subject["sub-01"]["BACC"] == pytest.approx(0.4)
    assert by_subject["sub-01"]["n_folds"] == 3
    assert by_subject["sub-02"]["BACC"] == pytest.approx(0.5)
    # class_support/coverage are read off any fold's row because the target test set
    # does not change across folds.
    assert by_subject["sub-01"]["class_support"] == {"0": 1, "1": 1, "2": 1}


def test_fold_average_dispersion_reflects_the_spread_across_folds():
    rows = [
        _row("sub-01", "dir__fold-1", 0.3),
        _row("sub-01", "dir__fold-2", 0.3),
        _row("sub-01", "dir__fold-3", 0.3),
    ]
    averaged = _fold_average(rows)
    assert averaged[0]["fold_bacc_dispersion"]["sd"] == pytest.approx(0.0)


def _receipt_kwargs(**overrides):
    base = dict(
        run_id="abc123",
        created_at="2026-01-01T00:00:00+00:00",
        dataset="d",
        scenario="s",
        protocol=Protocol.P1,
        split_id="fold-1",
        model_id="Poly-SVM",
        seed=2025,
        status=RunStatus.SUCCESS,
        hashes={},
        paths={},
        selection={},
        metrics={},
        model_info={},
        environment={},
        resources={},
    )
    base.update(overrides)
    return base


def test_source_and_target_scenario_must_be_set_together():
    # Neither set: fine (every protocol but P4).
    RunReceipt(**_receipt_kwargs())
    # Both set: fine (P4).
    RunReceipt(**_receipt_kwargs(source_scenario="a", target_scenario="b"))
    # Only one set: refused.
    with pytest.raises(ContractError, match="set together"):
        RunReceipt(**_receipt_kwargs(source_scenario="a"))
    with pytest.raises(ContractError, match="set together"):
        RunReceipt(**_receipt_kwargs(target_scenario="b"))
