"""Metrics and subject-level aggregation from saved atom predictions.

BACC and Macro-F1 average over classes present in a subject's true labels. Predictions
of absent classes still contribute false positives to the present classes."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .contracts import ContractError, PredictionBundle, assert_probabilities

NA = "NA"


# ---------------------------------------------------------------------------
# window -> atom
# ---------------------------------------------------------------------------


def aggregate_by_atom(
    window_atom_ids: Sequence[str],
    window_probabilities: np.ndarray,
    *,
    atom_subject: Mapping[str, str],
    atom_label: Mapping[str, int],
    n_classes: int,
) -> PredictionBundle:
    """Average the window probabilities inside each atom, then take the argmax.

    This is one model's own decision aggregation. A 10 s atom averages its five windows;
    a native 2 s trial has a single window and is unchanged. Ties resolve to the lowest
    class id, because ``np.argmax`` returns the first maximum, which keeps the decision
    deterministic.
    """

    probabilities = assert_probabilities(window_probabilities, n_classes, where="window")
    if len(window_atom_ids) != probabilities.shape[0]:
        raise ContractError("window identities and probabilities are not aligned")

    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = defaultdict(int)
    for atom_id, row in zip(window_atom_ids, probabilities, strict=True):
        key = str(atom_id)
        sums[key] = row if key not in sums else sums[key] + row
        counts[key] += 1

    ordered = sorted(sums)
    atom_probabilities = np.stack([sums[key] / counts[key] for key in ordered])
    return PredictionBundle(
        atom_id=np.asarray(ordered),
        subject_id=np.asarray([atom_subject[key] for key in ordered]),
        true_label=np.asarray([atom_label[key] for key in ordered], dtype=np.int64),
        window_probabilities=probabilities,
        window_atom_id=np.asarray([str(value) for value in window_atom_ids]),
        atom_probabilities=atom_probabilities,
        n_windows=np.asarray([counts[key] for key in ordered], dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# atom metrics
# ---------------------------------------------------------------------------


def compute_atom_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], n_classes: int
) -> dict[str, Any]:
    """BACC, chance-adjusted BACC, Macro-F1, ACC and per-class diagnostics."""

    truth = np.asarray(y_true, dtype=np.int64)
    predicted = np.asarray(y_pred, dtype=np.int64)
    if truth.shape != predicted.shape or truth.size == 0:
        raise ContractError("metrics need aligned, non-empty label vectors")
    if truth.min() < 0 or truth.max() >= n_classes:
        raise ContractError(f"true labels escape 0..{n_classes - 1}")

    labels = list(range(n_classes))
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (truth, predicted), 1)
    support = confusion.sum(axis=1)
    present = [label for label in labels if support[label] > 0]

    per_class: dict[str, dict[str, float]] = {}
    for label in labels:
        true_positive = int(confusion[label, label])
        predicted_positive = int(confusion[:, label].sum())
        actual_positive = int(support[label])
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / actual_positive if actual_positive else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_class[str(label)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": actual_positive,
        }

    n_present = len(present)
    bacc = float(np.mean([per_class[str(label)]["recall"] for label in present]))
    macro_f1 = float(np.mean([per_class[str(label)]["f1"] for label in present]))
    accuracy = float(np.trace(confusion) / confusion.sum())
    chance = 1.0 / n_present
    bacc_adjusted = (bacc - chance) / (1.0 - chance) if n_present > 1 else float("nan")

    return {
        "BACC": bacc,
        "BACC_adj": bacc_adjusted,
        "MacroF1": macro_f1,
        "ACC": accuracy,
        "n_atoms": int(truth.size),
        "n_true_classes": n_present,
        "full_class_coverage": n_present == n_classes,
        "class_support": {str(label): int(support[label]) for label in labels},
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


# ---------------------------------------------------------------------------
# subject aggregation
# ---------------------------------------------------------------------------


def aggregate_subject_metrics(
    bundle: PredictionBundle, n_classes: int, *, low_resolution_atoms: int = 3
) -> list[dict[str, Any]]:
    """One metric row per test subject, computed on that subject's atoms only."""

    predicted = bundle.predicted_label
    rows: list[dict[str, Any]] = []
    for subject_id in sorted(set(bundle.subject_id.tolist())):
        mask = bundle.subject_id == subject_id
        metrics = compute_atom_metrics(bundle.true_label[mask], predicted[mask], n_classes)
        present_support = [
            value for value in metrics["class_support"].values() if value > 0
        ]
        metrics.update(
            {
                "subject_id": subject_id,
                "min_test_atoms_per_class": int(min(present_support)),
                "low_resolution_fold": int(min(present_support)) < low_resolution_atoms,
            }
        )
        rows.append(metrics)
    return rows


def merge_out_of_fold(bundles: Sequence[PredictionBundle]) -> PredictionBundle:
    """Merge a subject's P2 test folds before computing its out-of-fold score."""

    if not bundles:
        raise ContractError("nothing to merge")
    atom_ids = np.concatenate([bundle.atom_id for bundle in bundles])
    if len(set(atom_ids.tolist())) != atom_ids.size:
        raise ContractError("out-of-fold merge found an atom predicted in more than one fold")
    order = np.argsort(atom_ids, kind="stable")
    return PredictionBundle(
        atom_id=atom_ids[order],
        subject_id=np.concatenate([bundle.subject_id for bundle in bundles])[order],
        true_label=np.concatenate([bundle.true_label for bundle in bundles])[order],
        window_probabilities=np.concatenate(
            [bundle.window_probabilities for bundle in bundles]
        ),
        window_atom_id=np.concatenate([bundle.window_atom_id for bundle in bundles]),
        atom_probabilities=np.concatenate(
            [bundle.atom_probabilities for bundle in bundles]
        )[order],
        n_windows=np.concatenate([bundle.n_windows for bundle in bundles])[order],
    )


def summarize(values: Sequence[float]) -> dict[str, Any]:
    """Return the arithmetic mean and sample standard deviation (ddof=1).
    
    For one observation the standard deviation is NA."""

    finite = [float(value) for value in values if value is not None and math.isfinite(value)]
    if not finite:
        return {"mean": NA, "sd": NA, "n": 0}
    if len(finite) == 1:
        return {"mean": finite[0], "sd": NA, "n": 1}
    array = np.asarray(finite, dtype=np.float64)
    return {"mean": float(array.mean()), "sd": float(array.std(ddof=1)), "n": array.size}


def build_results_summary(
    subject_rows: Sequence[Mapping[str, Any]], n_classes: int
) -> dict[str, Any]:
    """Equal-weight subject aggregation: every subject is one observation."""

    if not subject_rows:
        raise ContractError("no subject rows to summarize")
    summary: dict[str, Any] = {
        "n_subjects": len(subject_rows),
        "n_subjects_full_class_coverage": sum(
            1 for row in subject_rows if row["full_class_coverage"]
        ),
        "min_test_atoms_per_class": min(
            int(row["min_test_atoms_per_class"]) for row in subject_rows
        ),
        "n_low_resolution_folds": sum(1 for row in subject_rows if row["low_resolution_fold"]),
    }
    for metric in ("BACC", "BACC_adj", "MacroF1", "ACC"):
        summary[metric] = summarize([row[metric] for row in subject_rows])
    per_class_mean: dict[str, dict[str, Any]] = {}
    per_class_sd: dict[str, dict[str, Any]] = {}
    for label in range(n_classes):
        key = str(label)
        for score in ("precision", "recall", "f1"):
            stats = summarize(
                [
                    row["per_class"][key][score]
                    for row in subject_rows
                    if row["class_support"][key] > 0
                ]
            )
            per_class_mean.setdefault(key, {})[score] = stats["mean"]
            per_class_sd.setdefault(key, {})[score] = stats["sd"]
    summary["per_class_mean"] = per_class_mean
    summary["per_class_sd"] = per_class_sd
    return summary


def majority_train_reference(
    train_labels: Sequence[int], test_labels: Sequence[int], n_classes: int
) -> dict[str, Any]:
    """Predict the training majority class as a no-training reference."""

    counts = np.bincount(np.asarray(train_labels, dtype=np.int64), minlength=n_classes)
    majority = int(np.argmax(counts))
    predicted = np.full(len(test_labels), majority, dtype=np.int64)
    return compute_atom_metrics(test_labels, predicted, n_classes)


# ---------------------------------------------------------------------------
# scenario-level inference
# ---------------------------------------------------------------------------


def run_paired_inference(
    scores_by_model: Mapping[str, Mapping[str, float]],
    *,
    alpha: float = 0.05,
    bootstrap_iterations: int = 10_000,
    bootstrap_seed: int = 2025,
) -> dict[str, Any]:
    """Run Friedman and Holm-corrected pairwise Wilcoxon tests.
    
    Scores map model IDs to subject BACC values. Every model must cover the same subjects."""

    from scipy.stats import friedmanchisquare, wilcoxon

    models = sorted(scores_by_model)
    if len(models) < 2:
        raise ContractError("paired inference needs at least two models")
    subject_sets = {model: set(scores_by_model[model]) for model in models}
    common = set.intersection(*subject_sets.values())
    incomplete = {
        model: sorted(subject_sets[model] ^ common)
        for model in models
        if subject_sets[model] != common
    }
    if incomplete:
        raise ContractError(
            "paired inference requires the same subject set for every model; "
            f"mismatched: { {k: v[:3] for k, v in incomplete.items()} }. "
            "Finish or repair the failed jobs instead of deleting models or subjects."
        )

    subjects = sorted(common)
    matrix = np.asarray(
        [[float(scores_by_model[model][subject]) for subject in subjects] for model in models]
    )
    statistic, p_value = friedmanchisquare(*matrix)
    result: dict[str, Any] = {
        "n_models": len(models),
        "n_subjects": len(subjects),
        "friedman": {"statistic": float(statistic), "p_value": float(p_value), "alpha": alpha},
        "pairwise": [],
    }
    if p_value >= alpha:
        result["pairwise_skipped_reason"] = (
            "the Friedman omnibus test did not reject at alpha; pairwise tests are not run"
        )
        return result

    generator = np.random.default_rng(bootstrap_seed)
    raw: list[dict[str, Any]] = []
    for left in range(len(models)):
        for right in range(left + 1, len(models)):
            differences = matrix[left] - matrix[right]
            if np.allclose(differences, 0.0):
                pair_p = 1.0
            else:
                pair_p = float(wilcoxon(matrix[left], matrix[right]).pvalue)
            raw.append(
                {
                    "model_a": models[left],
                    "model_b": models[right],
                    "median_difference": float(np.median(differences)),
                    "rank_biserial": _rank_biserial(differences),
                    "p_value": pair_p,
                    "ci95": _cluster_bootstrap_ci(
                        differences, generator, bootstrap_iterations
                    ),
                }
            )
    result["pairwise"] = _holm(raw, alpha)
    return result


def _rank_biserial(differences: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation: favourable minus unfavourable rank mass."""

    from scipy.stats import rankdata

    nonzero = differences[differences != 0]
    if nonzero.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero))
    total = ranks.sum()
    positive = ranks[nonzero > 0].sum()
    negative = ranks[nonzero < 0].sum()
    return float((positive - negative) / total)


def _cluster_bootstrap_ci(
    differences: np.ndarray, generator: np.random.Generator, iterations: int
) -> list[float]:
    """Subject-cluster bootstrap: resample subjects, never atoms."""

    n = differences.size
    draws = generator.integers(0, n, size=(iterations, n))
    means = differences[draws].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _holm(rows: list[dict[str, Any]], alpha: float) -> list[dict[str, Any]]:
    """Holm family-wise correction over the pairwise p-values."""

    ordered = sorted(rows, key=lambda row: row["p_value"])
    n = len(ordered)
    running = 0.0
    for index, row in enumerate(ordered):
        adjusted = min(1.0, (n - index) * row["p_value"])
        running = max(running, adjusted)  # Holm adjusted p-values are non-decreasing
        row["p_holm"] = running
        row["significant"] = running < alpha
    return ordered


def descriptive_ranks(
    scores_by_model: Mapping[str, float]
) -> dict[str, float]:
    """Within-scenario ranks by BACC; ties share the average rank. Rank 1 is best."""

    from scipy.stats import rankdata

    models = sorted(scores_by_model)
    values = np.asarray([float(scores_by_model[model]) for model in models])
    ranks = rankdata(-values)
    return dict(zip(models, (float(value) for value in ranks), strict=True))
