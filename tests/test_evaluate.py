"""Metric definitions, window aggregation and out-of-fold merging."""

from __future__ import annotations

import numpy as np
import pytest

from cogloadbench.contracts import ContractError
from cogloadbench.evaluate import (
    aggregate_by_atom,
    aggregate_subject_metrics,
    build_results_summary,
    compute_atom_metrics,
    majority_train_reference,
    merge_out_of_fold,
    run_paired_inference,
    summarize,
)


def test_metrics_match_a_hand_computed_confusion_matrix():
    # 3 classes, 6 atoms. Confusion: class0 2/2, class1 1/2, class2 0/2.
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 0, 1, 0, 1, 1]
    metrics = compute_atom_metrics(y_true, y_pred, 3)

    assert metrics["ACC"] == pytest.approx(3 / 6)
    assert metrics["BACC"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    # class0: p=2/3, r=1 -> f1=0.8 | class1: p=1/3, r=0.5 -> f1=0.4 | class2: f1=0
    assert metrics["MacroF1"] == pytest.approx((0.8 + 0.4 + 0.0) / 3)
    assert metrics["confusion_matrix"] == [[2, 0, 0], [1, 1, 0], [0, 2, 0]]
    assert metrics["class_support"] == {"0": 2, "1": 2, "2": 2}
    assert metrics["full_class_coverage"] is True


def test_a_missing_true_class_shrinks_the_macro_denominator_not_the_penalty():
    # The subject truly has only classes 0 and 1; the model also predicts class 2.
    y_true = [0, 0, 1, 1]
    y_pred = [0, 2, 1, 1]
    metrics = compute_atom_metrics(y_true, y_pred, 3)

    assert metrics["n_true_classes"] == 2
    assert metrics["full_class_coverage"] is False
    # Averages run over the two present classes only.
    assert metrics["BACC"] == pytest.approx((0.5 + 1.0) / 2)
    # ...but predicting the absent class still costs class 0 its recall.
    assert metrics["per_class"]["0"]["recall"] == pytest.approx(0.5)
    assert metrics["per_class"]["2"]["support"] == 0


def test_chance_adjusted_bacc_uses_the_subjects_own_class_count():
    two_class = compute_atom_metrics([0, 0, 1, 1], [0, 0, 1, 1], 3)
    assert two_class["n_true_classes"] == 2
    assert two_class["BACC_adj"] == pytest.approx((1.0 - 0.5) / 0.5)

    three_class = compute_atom_metrics([0, 1, 2], [0, 1, 2], 3)
    assert three_class["BACC_adj"] == pytest.approx((1.0 - 1 / 3) / (1 - 1 / 3))

    chance = compute_atom_metrics([0, 0, 1, 1], [0, 1, 0, 1], 2)
    assert chance["BACC_adj"] == pytest.approx(0.0)


def test_five_window_probabilities_are_averaged_before_the_argmax():
    # Four windows lean to class 0 by a little; one leans hard to class 1.
    windows = np.array(
        [[0.6, 0.4], [0.6, 0.4], [0.6, 0.4], [0.6, 0.4], [0.0, 1.0]], dtype=np.float64
    )
    bundle = aggregate_by_atom(
        ["a"] * 5,
        windows,
        atom_subject={"a": "sub-01"},
        atom_label={"a": 0},
        n_classes=2,
    )
    assert bundle.atom_probabilities.shape == (1, 2)
    assert bundle.atom_probabilities[0, 0] == pytest.approx(2.4 / 5)
    assert bundle.n_windows[0] == 5
    # The mean is 0.48 vs 0.52, so the atom follows the average, not the majority vote.
    assert bundle.predicted_label[0] == 1


def test_a_tie_resolves_to_the_lowest_class_id():
    bundle = aggregate_by_atom(
        ["a", "a"],
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        atom_subject={"a": "sub-01"},
        atom_label={"a": 0},
        n_classes=2,
    )
    assert bundle.atom_probabilities[0].tolist() == [0.5, 0.5]
    assert bundle.predicted_label[0] == 0


def test_probabilities_that_do_not_sum_to_one_are_refused():
    with pytest.raises(ContractError, match="sum to one"):
        aggregate_by_atom(
            ["a"],
            np.array([[0.3, 0.3]]),
            atom_subject={"a": "sub-01"},
            atom_label={"a": 0},
            n_classes=2,
        )


def test_out_of_fold_merge_refuses_an_atom_predicted_twice():
    def bundle_for(atom_id: str):
        return aggregate_by_atom(
            [atom_id],
            np.array([[0.9, 0.1]]),
            atom_subject={atom_id: "sub-01"},
            atom_label={atom_id: 0},
            n_classes=2,
        )

    merged = merge_out_of_fold([bundle_for("a"), bundle_for("b")])
    assert merged.atom_id.tolist() == ["a", "b"]

    with pytest.raises(ContractError, match="more than one fold"):
        merge_out_of_fold([bundle_for("a"), bundle_for("a")])


def test_sample_standard_deviation_is_na_for_a_single_observation():
    assert summarize([0.5]) == {"mean": 0.5, "sd": "NA", "n": 1}
    two = summarize([0.4, 0.6])
    assert two["mean"] == pytest.approx(0.5)
    assert two["sd"] == pytest.approx(np.std([0.4, 0.6], ddof=1))


def test_every_subject_is_one_observation_regardless_of_atom_count():
    atom_subject = {"a1": "sub-01", "a2": "sub-01", "a3": "sub-01", "b1": "sub-02"}
    atom_label = {"a1": 0, "a2": 0, "a3": 1, "b1": 1}
    probabilities = np.array([[0.9, 0.1], [0.9, 0.1], [0.2, 0.8], [0.9, 0.1]])
    bundle = aggregate_by_atom(
        list(atom_subject),
        probabilities,
        atom_subject=atom_subject,
        atom_label=atom_label,
        n_classes=2,
    )
    rows = aggregate_subject_metrics(bundle, 2)
    assert [row["subject_id"] for row in rows] == ["sub-01", "sub-02"]

    summary = build_results_summary(rows, 2)
    assert summary["n_subjects"] == 2
    # sub-01 scores 1.0 and sub-02 scores 0.0; a subject with 3 atoms gets no extra weight.
    assert summary["BACC"]["mean"] == pytest.approx(0.5)


def test_low_resolution_folds_are_flagged():
    atom_subject = {f"a{i}": "sub-01" for i in range(4)}
    atom_label = {"a0": 0, "a1": 0, "a2": 0, "a3": 1}  # only 1 test atom in class 1
    bundle = aggregate_by_atom(
        list(atom_subject),
        np.tile([0.9, 0.1], (4, 1)),
        atom_subject=atom_subject,
        atom_label=atom_label,
        n_classes=2,
    )
    row = aggregate_subject_metrics(bundle, 2, low_resolution_atoms=3)[0]
    assert row["min_test_atoms_per_class"] == 1
    assert row["low_resolution_fold"] is True


def test_majority_train_predicts_the_training_majority_only():
    reference = majority_train_reference([0, 0, 0, 1], [0, 1, 1, 1], 2)
    assert reference["ACC"] == pytest.approx(0.25)
    assert reference["BACC"] == pytest.approx(0.5)


def test_paired_inference_refuses_an_incomplete_subject_matrix():
    scores = {
        "A": {"sub-01": 0.7, "sub-02": 0.6},
        "B": {"sub-01": 0.5},  # sub-02 missing: its job has not finished
    }
    with pytest.raises(ContractError, match="same subject set"):
        run_paired_inference(scores)


def test_paired_inference_reports_friedman_and_holm_corrected_pairs():
    subjects = [f"sub-{index:02d}" for index in range(1, 13)]
    scores = {
        "A": {subject: 0.90 for subject in subjects},
        "B": {subject: 0.60 for subject in subjects},
        "C": {subject: 0.30 for subject in subjects},
    }
    # Give every subject a little jitter so Wilcoxon has non-zero differences.
    for index, subject in enumerate(subjects):
        scores["A"][subject] += index * 1e-3
        scores["C"][subject] -= index * 1e-3

    result = run_paired_inference(scores, bootstrap_iterations=200)
    assert result["n_models"] == 3
    assert result["n_subjects"] == 12
    if result["pairwise"]:
        holm = [row["p_holm"] for row in result["pairwise"]]
        assert holm == sorted(holm)  # Holm adjusted p-values never decrease
        for row in result["pairwise"]:
            assert row["ci95"][0] <= row["median_difference"] <= row["ci95"][1]
