"""Build deterministic experiment jobs from split assignments and configured models."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .cache import fold_stats_dir, signal_cache_dir
from .config import Config
from .contracts import ContractError, Protocol
from .models.registry import get_model_spec, model_specs
from .splits import split_path
from .utils import get_logger, read_csv, sha256_mapping, write_csv

LOGGER = get_logger(__name__)

PLAN_FIELDS = (
    "job_id",
    "plan_type",
    "dataset",
    "scenario",
    "protocol",
    "split_id",
    "model_id",
    "seed",
    "input_view",
    "adapter_id",
    "assignment_path",
    "signal_cache_path",
    "fold_stats_path",
    "low_resolution_expected",
    "expected_output_dir",
    "initial_status",
    "pna_reason",
)

#: Main-matrix targets for the current 17-model Table IV registry and nine scenarios.
#: all nine scenarios are planned together. With a partial registry the real counts are
#: reported instead of asserting a number the current configuration cannot reach.
MAIN_MATRIX_TARGETS = {"P1": 765, "P2": 20_825, "total": 21_590}


def build_plan(
    config: Config,
    *,
    protocol: Protocol | str,
    scenarios: Sequence[str] | None = None,
    models: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    output: str | Path = "results/run_plan.csv",
    append: bool = False,
    plan_type: str = "main",
) -> list[dict[str, Any]]:
    selected = Protocol(str(protocol))
    all_scenarios = config.scenarios()
    scenario_ids = list(scenarios) if scenarios else sorted(all_scenarios)
    registry = model_specs(config)
    if models:
        model_ids = list(models)
    else:
        # Use the protocol's configured model subset when no explicit selection is supplied.
        declared = config.protocols.get(selected.value, {}).get("models")
        model_ids = list(declared) if declared else sorted(registry)
    unknown = [name for name in model_ids if name not in registry]
    if unknown:
        raise ContractError(f"unknown models: {unknown}")
    seed_list = list(seeds) if seeds else [int(config.training["seed"])]

    rows: list[dict[str, Any]] = []
    for scenario_id in scenario_ids:
        if scenario_id not in all_scenarios:
            raise ContractError(f"unknown scenario: {scenario_id}")
        scenario = all_scenarios[scenario_id]
        directory = config.path_for("splits") / scenario_id / selected.value
        split_ids, pna_reason = _discover_splits(directory, scenario_id, selected)
        n_channels = len(scenario.channels)
        windows_per_atom = (
            1
            if str(scenario.atom_type) == "2s_trial"
            else int(config.preprocessing["windows_per_10s_atom"])
        )
        for split_id in split_ids:
            for model_id in model_ids:
                spec = get_model_spec(config, model_id)
                # A model whose architecture is undefined below a channel count is not a
                # failure waiting to happen; it is simply not applicable to this montage.
                model_pna = pna_reason or (
                    f"{model_id} is defined for at least {spec.min_channels} electrodes; "
                    f"{scenario_id} supplies {n_channels}"
                    if n_channels < spec.min_channels
                    else ""
                )
                if not model_pna and windows_per_atom < spec.min_windows_per_atom:
                    model_pna = (
                        f"{model_id} requires at least {spec.min_windows_per_atom} consecutive "
                        f"2 s windows per atom; {scenario_id} supplies {windows_per_atom}"
                    )
                for seed in seed_list:
                    identity = {
                        "plan_type": plan_type,
                        "scenario": scenario_id,
                        "protocol": selected.value,
                        "split_id": split_id,
                        "model_id": model_id,
                        "seed": seed,
                    }
                    output_dir = (
                        config.path_for("results")
                        / "runs"
                        / scenario_id
                        / selected.value
                        / model_id
                        / split_id
                        / f"seed-{seed}"
                    )
                    rows.append(
                        {
                            "job_id": sha256_mapping(identity)[:16],
                            "plan_type": plan_type,
                            "dataset": scenario.dataset_id,
                            "scenario": scenario_id,
                            "protocol": selected.value,
                            "split_id": split_id,
                            "model_id": model_id,
                            "seed": seed,
                            "input_view": spec.input_view.value,
                            "adapter_id": spec.adapter,
                            "assignment_path": str(
                                split_path(config, scenario_id, selected, split_id)
                            ),
                            "signal_cache_path": str(signal_cache_dir(config, scenario_id)),
                            "fold_stats_path": str(
                                fold_stats_dir(
                                    config, scenario_id, selected.value, split_id, spec.adapter
                                )
                            ),
                            "low_resolution_expected": 0,
                            "expected_output_dir": str(output_dir),
                            "initial_status": "PNA" if model_pna else "pending",
                            "pna_reason": model_pna,
                        }
                    )
        if pna_reason:
            LOGGER.warning("%s/%s is PNA: %s", scenario_id, selected.value, pna_reason)

    target = Path(output)
    if append and target.is_file():
        existing = read_csv(target)
        known = {row["job_id"] for row in existing}
        rows = [*existing, *(row for row in rows if row["job_id"] not in known)]
    job_ids = [row["job_id"] for row in rows]
    if len(job_ids) != len(set(job_ids)):
        raise ContractError("the plan contains duplicate job_id values")
    plan_types = {row["plan_type"] for row in rows}
    if plan_type != "main" and "main" in plan_types:
        raise ContractError(
            f"refusing to mix plan_type {plan_type!r} into a file that holds main-matrix jobs"
        )
    write_csv(target, rows, PLAN_FIELDS)
    LOGGER.info("plan written: %d jobs -> %s", len(rows), target)
    return rows


def plan_counts(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Report per-protocol job counts against the configured matrix targets."""

    counts: dict[str, int] = {}
    for row in rows:
        counts[str(row["protocol"])] = counts.get(str(row["protocol"]), 0) + 1
    report: dict[str, Any] = {"per_protocol": counts, "total": len(rows)}
    report["targets"] = MAIN_MATRIX_TARGETS
    report["matches_target"] = {
        protocol: counts.get(protocol) == target
        for protocol, target in MAIN_MATRIX_TARGETS.items()
        if protocol != "total"
    }
    return report


P4_PLAN_FIELDS = (
    "job_id",
    "plan_type",
    "direction",
    "source_dataset",
    "target_dataset",
    "source_scenario",
    "target_scenario",
    "scenario",
    "protocol",
    "fold",
    "split_id",
    "model_id",
    "seed",
    "input_view",
    "adapter_id",
    "source_assignment_path",
    "target_assignment_path",
    "source_signal_cache_path",
    "target_signal_cache_path",
    "expected_output_dir",
    "initial_status",
    "pna_reason",
)


def build_p4_plan(
    config: Config,
    *,
    source_scenario_id: str,
    target_scenario_id: str,
    models: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    output: str | Path = "results/run_plan_p4.csv",
    append: bool = False,
    plan_type: str = "p4_transfer",
) -> list[dict[str, Any]]:
    """Enumerate fold/model/seed jobs for one P4 transfer direction.
    
    Use an explicit model selection or protocols.P4.models; require one of them."""

    from .splits import direction_name

    all_scenarios = config.scenarios()
    if source_scenario_id not in all_scenarios or target_scenario_id not in all_scenarios:
        raise ContractError(f"unknown scenario: {source_scenario_id} or {target_scenario_id}")
    source_scenario = all_scenarios[source_scenario_id]
    target_scenario = all_scenarios[target_scenario_id]

    registry = model_specs(config)
    if models:
        model_ids = list(models)
    else:
        declared = config.protocols.get("P4", {}).get("models")
        if not declared:
            raise ContractError(
                "P4 has no declared model subset (protocols.P4.models) and no --model was "
                "given; pass --model explicitly rather than planning the full registry"
            )
        model_ids = list(declared)
    unknown = [name for name in model_ids if name not in registry]
    if unknown:
        raise ContractError(f"unknown models: {unknown}")
    seed_list = list(seeds) if seeds else [int(config.training["seed"])]

    direction = direction_name(source_scenario_id, target_scenario_id)
    source_dir = config.path_for("splits") / source_scenario_id / "P4"
    target_dir = config.path_for("splits") / target_scenario_id / "P4"
    target_path = target_dir / f"{direction}__target.csv"
    if not target_path.is_file():
        raise ContractError(
            f"{direction}: no target assignment at {target_path}; run splits-p4 first"
        )
    fold_ids = sorted(
        int(path.stem.rsplit("-", 1)[-1]) for path in source_dir.glob(f"{direction}__fold-*.csv")
    )
    if not fold_ids:
        raise ContractError(f"{direction}: no source fold assignments under {source_dir}")

    rows: list[dict[str, Any]] = []
    for fold in fold_ids:
        source_split_id = f"{direction}__fold-{fold}"
        for model_id in model_ids:
            spec = get_model_spec(config, model_id)
            for seed in seed_list:
                identity = {
                    "plan_type": plan_type,
                    "direction": direction,
                    "protocol": "P4",
                    "fold": fold,
                    "model_id": model_id,
                    "seed": seed,
                }
                output_dir = (
                    config.path_for("results")
                    / "runs"
                    / direction
                    / "P4"
                    / model_id
                    / f"fold-{fold}"
                    / f"seed-{seed}"
                )
                rows.append(
                    {
                        "job_id": sha256_mapping(identity)[:16],
                        "plan_type": plan_type,
                        "direction": direction,
                        "source_dataset": source_scenario.dataset_id,
                        "target_dataset": target_scenario.dataset_id,
                        "source_scenario": source_scenario_id,
                        "target_scenario": target_scenario_id,
                        "scenario": direction,
                        "protocol": "P4",
                        "fold": fold,
                        "split_id": f"fold-{fold}",
                        "model_id": model_id,
                        "seed": seed,
                        "input_view": spec.input_view.value,
                        "adapter_id": spec.adapter,
                        "source_assignment_path": str(source_dir / f"{source_split_id}.csv"),
                        "target_assignment_path": str(target_path),
                        "source_signal_cache_path": str(
                            signal_cache_dir(config, source_scenario_id)
                        ),
                        "target_signal_cache_path": str(
                            signal_cache_dir(config, target_scenario_id)
                        ),
                        "expected_output_dir": str(output_dir),
                        "initial_status": "pending",
                        "pna_reason": "",
                    }
                )

    target_file = Path(output)
    if append and target_file.is_file():
        existing = read_csv(target_file)
        known = {row["job_id"] for row in existing}
        rows = [*existing, *(row for row in rows if row["job_id"] not in known)]
    job_ids = [row["job_id"] for row in rows]
    if len(job_ids) != len(set(job_ids)):
        raise ContractError("the P4 plan contains duplicate job_id values")
    write_csv(target_file, rows, P4_PLAN_FIELDS)
    LOGGER.info("P4 plan written: %d jobs -> %s", len(rows), target_file)
    return rows


def _discover_splits(
    directory: Path, scenario_id: str, protocol: Protocol
) -> tuple[list[str], str]:
    if not directory.is_dir():
        return [], (
            f"no {protocol.value} assignments exist for {scenario_id}; "
            "run the splits command first"
        )
    split_ids = sorted(path.stem for path in directory.glob("*.csv"))
    if not split_ids:
        return [], f"{scenario_id}/{protocol.value} produced no applicable assignment"
    return split_ids, ""
