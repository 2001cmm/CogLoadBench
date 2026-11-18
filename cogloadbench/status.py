"""Rebuild progress and result tables from run receipts and atom predictions."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .contracts import ContractError, json_dumps
from .evaluate import build_results_summary, summarize
from .models.registry import model_specs
from .utils import get_logger, read_csv, read_json, write_csv, write_json

LOGGER = get_logger(__name__)

#: Include model identity, implementation status and source evidence beside each score.
RESULTS_SUMMARY_FIELDS = (
    "dataset", "scenario", "protocol", "model_id", "display_name",
    "implementation_status", "evidence_tier", "formal_exemption",
    "seed", "construct_group",
    "label_record_confounded", "n_subjects", "n_valid_folds", "n_pna",
    "min_test_atoms_per_class", "n_low_resolution_folds",
    "BACC_mean", "BACC_sd", "BACC_adj_mean", "BACC_adj_sd",
    "MacroF1_mean", "MacroF1_sd", "ACC_mean", "ACC_sd",
    "per_class_mean_json", "per_class_sd_json",
    "parameter_count", "model_size_value", "model_size_definition",
    "adapter", "adapter_input", "fit_transform",
)


def collect_status(config: Config, plan_path: str | Path) -> list[str]:
    """Human-readable progress, grouped by scenario, protocol and model."""

    plan = read_csv(plan_path)
    status_file = Path(plan_path).with_name("run_status.csv")
    recorded = read_csv(status_file) if status_file.is_file() else []
    states = {row["job_id"]: row for row in recorded}

    counts: dict[str, int] = defaultdict(int)
    by_group: dict[tuple[str, str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    failures: dict[str, int] = defaultdict(int)
    for row in plan:
        state = states.get(row["job_id"], {})
        status = state.get("current_status") or (
            "PNA" if row["initial_status"] == "PNA" else "pending"
        )
        counts[status] += 1
        by_group[(row["scenario"], row["protocol"], row["model_id"])][status] += 1
        if status == "failed":
            failures[state.get("error_type", "unknown")] += 1

    lines = [f"plan: {plan_path}", f"total jobs: {len(plan)}"]
    for status in ("success", "failed", "pending", "running", "PNA"):
        lines.append(f"  {status:8s} {counts.get(status, 0)}")
    lines.append("")
    for (scenario, protocol, model_id), group in sorted(by_group.items()):
        done = group.get("success", 0)
        total = sum(group.values())
        lines.append(f"  {scenario:20s} {protocol:3s} {model_id:12s} {done}/{total}")
    if failures:
        lines.append("")
        lines.append("failure types:")
        for error_type, count in sorted(failures.items(), key=lambda item: -item[1]):
            lines.append(f"  {error_type}: {count}")
    return lines


def summarize_results(
    config: Config, results_root: str | Path, output_root: str | Path
) -> dict[str, Any]:
    """Rebuild result tables from receipts and atom predictions.
    
    Merge P2/P3 out-of-fold predictions within subjects before scoring. For P4, average
    source-fold scores within each target subject, then average equally across subjects."""

    root = Path(results_root)
    receipts = sorted(root.rglob("run_receipt.json"))
    if not receipts:
        raise ContractError(f"no run receipts under {root}")

    grouped: dict[tuple[str, str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    model_info: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    # Keep model metadata from the same receipt as the selected predictions.
    model_info_created: dict[tuple[str, str, str, str, int], str] = {}
    # P4's ``scenario`` key holds a "source_to_target" direction label, not a real
    # scenario id, so the target scenario a P4 key's metrics are reported in has to come
    # from the receipt itself rather than from ``config.scenario(scenario_id)``.
    p4_target_scenario: dict[tuple[str, str, str, str, int], str] = {}
    newest: dict[tuple[Any, str], tuple[str, str]] = {}
    by_split: dict[tuple[Any, str], list[dict[str, Any]]] = {}
    superseded: list[str] = []
    n_success = 0
    ignored_stale = 0
    active_models = set(model_specs(config))

    for path in receipts:
        receipt = read_json(path)
        if receipt.get("status") != "success":
            continue
        # Summaries include only active models with the current configuration hash.
        if (
            str(receipt.get("model_id", "")) not in active_models
            or str(receipt.get("hashes", {}).get("config_hash", "")) != config.hash
        ):
            ignored_stale += 1
            continue
        n_success += 1
        key = (
            receipt["dataset"],
            receipt["scenario"],
            receipt["protocol"],
            receipt["model_id"],
            int(receipt["seed"]),
        )
        metrics_path = receipt.get("paths", {}).get("subject_metrics_path")
        if not metrics_path or not Path(metrics_path).is_file():
            raise ContractError(f"{path}: success receipt has no readable subject_metrics.csv")
        # A configuration or code change gives the same split a new run_id, so several
        # success receipts can coexist for one split. Only the newest may contribute, or
        # a subject's out-of-fold set would count the same atom twice.
        slot = (key, str(receipt["split_id"]))
        created = str(receipt.get("created_at", ""))
        if slot in newest and newest[slot][0] >= created:
            superseded.append(str(path))
            continue
        if slot in newest:
            superseded.append(newest[slot][1])
        newest[slot] = (created, str(path))
        by_split[slot] = [{**row, "_receipt": str(path)} for row in read_csv(metrics_path)]
        if created >= model_info_created.get(key, ""):
            model_info_created[key] = created
            model_info[key] = receipt.get("model_info", {})
            if receipt.get("protocol") == "P4":
                p4_target_scenario[key] = str(receipt.get("target_scenario", ""))

    for (key, _split_id), rows in sorted(by_split.items(), key=lambda item: str(item[0])):
        grouped[key].extend(rows)
    if superseded:
        LOGGER.warning(
            "ignored %d superseded receipt(s) for splits that were rerun", len(superseded)
        )
    if ignored_stale:
        LOGGER.warning(
            "ignored %d successful receipt(s) from inactive models or older configuration "
            "hashes",
            ignored_stale,
        )

    summary_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    p4_raw_rows: list[dict[str, Any]] = []
    for key, rows in sorted(grouped.items()):
        dataset, scenario_id, protocol, model_id, seed = key
        if protocol == "P4":
            # ``scenario_id`` is a "source_to_target" direction label here, not a real
            # scenario id; the receipt's own target_scenario says which scenario's
            # n_classes/construct_group/label_record_confounded the metrics are in.
            scenario = config.scenario(p4_target_scenario[key])
        else:
            scenario = config.scenario(scenario_id)
        if protocol in {"P2", "P3"}:
            # Merge P3 session OOF predictions before computing one result per subject.
            per_subject = _out_of_fold(rows, scenario_id, scenario.n_classes)
            oof_rows.extend(per_subject)
            observations = per_subject
        elif protocol == "P4":
            # Every target subject is tested in full by each of the five source-fold
            # models, so there is no out-of-fold partition to merge -- instead each
            # subject's five repeated scores are averaged into one first.
            typed = _typed(rows)
            per_subject = _fold_average(typed)
            p4_raw_rows.extend(typed)
            observations = per_subject
        else:
            observations = _typed(rows)
        aggregated = build_results_summary(observations, scenario.n_classes)
        info = model_info.get(key, {})
        # Report the model status saved with the run, even if the registry changes later.
        summary_rows.append(
            {
                "dataset": dataset,
                "scenario": scenario_id,
                "protocol": protocol,
                "model_id": model_id,
                "display_name": info.get("display_name", model_id),
                "implementation_status": info.get("implementation_status", "unknown"),
                "evidence_tier": info.get("evidence_tier", "unknown"),
                "formal_exemption": " ".join(str(info.get("formal_exemption") or "").split()),
                "seed": seed,
                "construct_group": scenario.construct_group.value,
                "label_record_confounded": int(scenario.label_record_confounded),
                "n_subjects": aggregated["n_subjects"],
                "n_valid_folds": len({row["split_id"] for row in rows}),
                "n_pna": 0,
                "min_test_atoms_per_class": aggregated["min_test_atoms_per_class"],
                "n_low_resolution_folds": aggregated["n_low_resolution_folds"],
                "BACC_mean": aggregated["BACC"]["mean"],
                "BACC_sd": aggregated["BACC"]["sd"],
                "BACC_adj_mean": aggregated["BACC_adj"]["mean"],
                "BACC_adj_sd": aggregated["BACC_adj"]["sd"],
                "MacroF1_mean": aggregated["MacroF1"]["mean"],
                "MacroF1_sd": aggregated["MacroF1"]["sd"],
                "ACC_mean": aggregated["ACC"]["mean"],
                "ACC_sd": aggregated["ACC"]["sd"],
                "per_class_mean_json": json_dumps(aggregated["per_class_mean"]),
                "per_class_sd_json": json_dumps(aggregated["per_class_sd"]),
                "parameter_count": info.get("parameter_count", "NA"),
                "model_size_value": info.get("model_size_value", "NA"),
                "model_size_definition": info.get("model_size_definition", "NA"),
                "adapter": info.get("adapter", "NA"),
                "adapter_input": info.get("adapter_input", "NA"),
                "fit_transform": info.get("fit_transform", "NA"),
            }
        )

    output = Path(output_root)
    summary_path = write_csv(output / "results_summary.csv", summary_rows, RESULTS_SUMMARY_FIELDS)
    if oof_rows:
        write_json(output / "subject_metrics_oof.json", oof_rows)
    if p4_raw_rows:
        write_json(output / "subject_metrics_p4_raw.json", p4_raw_rows)
    exempt = sorted(
        {row["model_id"] for row in summary_rows if row["formal_exemption"]}
    )
    unverified = sorted(
        {
            row["model_id"]
            for row in summary_rows
            if row["implementation_status"] != "fidelity_verified" and not row["formal_exemption"]
        }
    )
    if exempt:
        LOGGER.warning(
            "the summary includes %d model(s) admitted by an explicit formal exemption: %s",
            len(exempt),
            ", ".join(exempt),
        )
    if unverified:
        # Not an error here -- the gate in registry.assert_runnable is what refuses these
        # at run time, and a summary of an old results tree may predate a downgrade. But
        # it must never pass unremarked.
        LOGGER.warning(
            "the summary includes %d model(s) that are neither fidelity_verified nor "
            "exempt, so some receipts predate their current status: %s",
            len(unverified),
            ", ".join(unverified),
        )
    LOGGER.info("summarized %d successful runs into %s", n_success, summary_path)
    return {
        "n_runs": n_success,
        "n_result_units": len(summary_rows),
        "results_summary": str(summary_path),
        "exempt_models": exempt,
        "unverified_models": unverified,
        "ignored_stale_receipts": ignored_stale,
    }


def _out_of_fold(
    rows: list[dict[str, Any]], scenario_id: str, n_classes: int
) -> list[dict[str, Any]]:
    """Recompute one subject score from that subject's complete out-of-fold predictions."""

    from .evaluate import compute_atom_metrics

    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_subject[row["subject_id"]].append(row)

    results: list[dict[str, Any]] = []
    for subject_id, subject_rows in sorted(by_subject.items()):
        predictions: list[tuple[int, int]] = []
        seen_atoms: set[str] = set()
        for row in subject_rows:
            receipt = read_json(row["_receipt"])
            test_path = receipt["paths"]["test_prediction_path"]
            for prediction in read_csv(test_path):
                if prediction["subject_id"] != subject_id:
                    continue
                seen_atoms.add(prediction["atom_id"])
                predictions.append((int(prediction["true_label"]), int(prediction["pred_label"])))
        if not predictions:
            raise ContractError(f"{scenario_id}/{subject_id}: no out-of-fold predictions found")
        if len(seen_atoms) != len(predictions):
            raise ContractError(
                f"{scenario_id}/{subject_id}: the out-of-fold set predicts "
                f"{len(predictions) - len(seen_atoms)} atom(s) more than once; every atom "
                "must be tested exactly once across the five folds"
            )
        metrics = compute_atom_metrics(
            [pair[0] for pair in predictions], [pair[1] for pair in predictions], n_classes
        )
        fold_scores = [float(row["BACC"]) for row in subject_rows]
        present = [value for value in metrics["class_support"].values() if value > 0]
        metrics.update(
            {
                "subject_id": subject_id,
                "split_id": f"{subject_id}_oof",
                "n_folds": len(subject_rows),
                "n_oof_atoms": len(predictions),
                "min_test_atoms_per_class": int(min(present)),
                "low_resolution_fold": any(
                    str(row["low_resolution_fold"]) == "1" for row in subject_rows
                ),
                "fold_bacc_dispersion": summarize(fold_scores),
                "per_class_json": json_dumps(metrics["per_class"]),
                "class_support_json": json_dumps(metrics["class_support"]),
            }
        )
        results.append(metrics)
    return results


def _fold_average(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average a target subject's repeated per-fold scores into one row.

    P4 tests the whole target scenario under every one of the five source folds, so a
    target subject's five rows are five independent measurements of the same subject,
    not five disjoint partitions the way P2/P3's folds are. Averaging them first keeps
    "how much the source training fold happened to vary" out of the across-subject
    standard deviation this function's caller (``build_results_summary``) computes next.
    Class support, coverage and the low-resolution flag are read off the first fold's row
    because the target test set is identical across all five folds for one subject.
    """

    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_subject[row["subject_id"]].append(row)

    results: list[dict[str, Any]] = []
    for subject_id, subject_rows in sorted(by_subject.items()):
        template = subject_rows[0]
        fold_bacc = [float(row["BACC"]) for row in subject_rows]
        results.append(
            {
                "subject_id": subject_id,
                "split_id": f"{subject_id}_p4_fold_mean",
                "BACC": float(np.mean(fold_bacc)),
                "BACC_adj": float(np.mean([float(row["BACC_adj"]) for row in subject_rows])),
                "MacroF1": float(np.mean([float(row["MacroF1"]) for row in subject_rows])),
                "ACC": float(np.mean([float(row["ACC"]) for row in subject_rows])),
                "per_class": template["per_class"],
                "class_support": template["class_support"],
                "full_class_coverage": template["full_class_coverage"],
                "min_test_atoms_per_class": template["min_test_atoms_per_class"],
                "low_resolution_fold": template["low_resolution_fold"],
                "n_folds": len(subject_rows),
                "fold_bacc_dispersion": summarize(fold_bacc),
            }
        )
    return results


def _typed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Coerce the CSV strings of ``subject_metrics.csv`` back into metric types."""

    from .contracts import json_loads

    typed: list[dict[str, Any]] = []
    for row in rows:
        typed.append(
            {
                "subject_id": row["subject_id"],
                "split_id": row["split_id"],
                "BACC": float(row["BACC"]),
                "BACC_adj": float(row["BACC_adj"]),
                "MacroF1": float(row["MacroF1"]),
                "ACC": float(row["ACC"]),
                "per_class": json_loads("per_class_json", row["per_class_json"]),
                "class_support": json_loads("class_support_json", row["class_support_json"]),
                "full_class_coverage": str(row["full_class_coverage"]) == "1",
                "min_test_atoms_per_class": int(row["min_test_atoms_per_class"]),
                "low_resolution_fold": str(row["low_resolution_fold"]) == "1",
            }
        )
    return typed
