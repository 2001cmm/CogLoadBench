"""P4 cross-dataset training and evaluation.

Fit transforms and select checkpoints on source data, then evaluate target subjects
using source training statistics."""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .cache import signal_cache_dir
from .config import Config
from .contracts import (
    ContractError,
    ModelSpec,
    Protocol,
    Role,
    RunReceipt,
    RunStatus,
    assert_probabilities,
)
from .evaluate import aggregate_by_atom, aggregate_subject_metrics, build_results_summary
from .models.registry import assert_runnable, build_model, get_model_spec
from .splits import direction_name, split_path
from .train import (
    TrainResult,
    _apply_fit_transform,
    _fit_torch,
    _now,
    _prepare_folds,
    _receipt_from_json,
    _run_dir,
    _save_torch,
    _snapshot_config,
    _torch_predict,
    _write_atom_predictions,
    _write_subject_metrics,
)
from .utils import (
    collect_environment,
    environment_hash,
    get_logger,
    local_code_hash,
    peak_memory_mb,
    read_json,
    reset_peak_memory,
    resolve_device,
    set_global_seed,
    sha256_file,
    sha256_mapping,
    write_csv,
    write_json,
)

LOGGER = get_logger(__name__)


def run_p4_job(
    config: Config,
    *,
    source_scenario_id: str,
    target_scenario_id: str,
    fold: int,
    model_id: str,
    seed: int | None = None,
    smoke: bool = False,
    device: str = "auto",
    max_epochs: int | None = None,
) -> TrainResult:
    """Execute one P4 fold-job and return its receipt. Never raises for a training failure."""

    device = resolve_device(device)
    direction = direction_name(source_scenario_id, target_scenario_id)
    source_split_id = f"{direction}__fold-{int(fold)}"
    target_split_id = f"{direction}__target"
    source_scenario = config.scenario(source_scenario_id)
    target_scenario = config.scenario(target_scenario_id)
    if source_scenario.n_classes != target_scenario.n_classes:
        raise ContractError(
            f"{direction}: source has {source_scenario.n_classes} classes, target has "
            f"{target_scenario.n_classes}"
        )
    if source_scenario.channels != target_scenario.channels:
        raise ContractError(f"{direction}: source and target channel layouts disagree")
    spec = get_model_spec(config, model_id)
    assert_runnable(spec, smoke=smoke)
    seed = int(config.training["seed"]) if seed is None else int(seed)

    started = time.perf_counter()
    environment = {**collect_environment(), "compute_device": device}
    hashes = _collect_p4_hashes(
        config,
        source_scenario_id,
        target_scenario_id,
        source_split_id,
        target_split_id,
        spec,
        environment,
    )
    run_id = sha256_mapping(
        {
            "source_scenario": source_scenario_id,
            "target_scenario": target_scenario_id,
            "protocol": Protocol.P4.value,
            "split_id": source_split_id,
            "model_id": model_id,
            "seed": seed,
            **hashes,
        }
    )[:32]
    run_dir = _run_dir(
        config, direction, Protocol.P4, model_id, f"fold-{int(fold)}", seed, run_id, smoke
    )

    existing = run_dir / "run_receipt.json"
    if existing.is_file():
        previous = read_json(existing)
        if previous.get("status") == RunStatus.SUCCESS.value:
            LOGGER.info("skipping %s: a matching success receipt already exists", run_id)
            return TrainResult(run_id, run_dir, RunStatus.SUCCESS, _receipt_from_json(previous))

    run_dir.mkdir(parents=True, exist_ok=True)
    _snapshot_config(config, run_dir)

    try:
        receipt = _execute_transfer(
            config,
            source_scenario_id=source_scenario_id,
            target_scenario_id=target_scenario_id,
            direction=direction,
            source_split_id=source_split_id,
            target_split_id=target_split_id,
            spec=spec,
            seed=seed,
            device=device,
            run_id=run_id,
            run_dir=run_dir,
            hashes=hashes,
            environment=environment,
            started=started,
            max_epochs=max_epochs,
        )
    except Exception as error:  # a failed job must not lose the rest of the matrix
        receipt = RunReceipt(
            run_id=run_id,
            created_at=_now(),
            dataset=f"{source_scenario.dataset_id}->{target_scenario.dataset_id}",
            scenario=direction,
            protocol=Protocol.P4,
            split_id=source_split_id,
            model_id=model_id,
            seed=seed,
            status=RunStatus.FAILED,
            hashes=hashes,
            paths={"run_dir": str(run_dir)},
            selection={},
            metrics={},
            model_info={},
            environment=environment,
            resources={
                "wall_time_seconds": time.perf_counter() - started,
                "device": device,
                **peak_memory_mb(device),
            },
            source_scenario=source_scenario_id,
            target_scenario=target_scenario_id,
            error_type=type(error).__name__,
            error_message=str(error),
            extra={"traceback": traceback.format_exc()},
        )
        LOGGER.error("%s failed: %s: %s", run_id, type(error).__name__, error)
    write_json(run_dir / "run_receipt.json", receipt.to_json())
    return TrainResult(run_id, run_dir, receipt.status, receipt)


# ---------------------------------------------------------------------------
# the job itself
# ---------------------------------------------------------------------------


def _execute_transfer(
    config: Config,
    *,
    source_scenario_id: str,
    target_scenario_id: str,
    direction: str,
    source_split_id: str,
    target_split_id: str,
    spec: ModelSpec,
    seed: int,
    device: str,
    run_id: str,
    run_dir: Path,
    hashes: dict[str, str],
    environment: dict[str, Any],
    started: float,
    max_epochs: int | None,
) -> RunReceipt:
    source_scenario = config.scenario(source_scenario_id)
    target_scenario = config.scenario(target_scenario_id)
    training = config.training
    set_global_seed(seed, deterministic=bool(training["deterministic_algorithms"]))
    reset_peak_memory(device)

    source_folds, source_adapted, source_prov, _source_cache = _prepare_folds(
        config,
        scenario_id=source_scenario_id,
        protocol=Protocol.P4,
        split_id=source_split_id,
        spec=spec,
    )
    if Role.TRAIN not in source_folds or Role.VAL not in source_folds:
        raise ContractError(f"{source_split_id}: a P4 source fold needs train and val roles")
    if Role.TEST in source_folds:
        raise ContractError(f"{source_split_id}: a P4 source fold must not carry a test role")

    # The source-fitted signal-level standardizer (when there is one) is handed to the
    # target call instead of letting it fit its own: a target split has no train role to
    # fit from, and even if it did, the protocol forbids fitting anything on the target.
    target_folds, target_adapted, _target_prov, target_cache = _prepare_folds(
        config,
        scenario_id=target_scenario_id,
        protocol=Protocol.P4,
        split_id=target_split_id,
        spec=spec,
        stats_dir_override=source_prov.get("stats_dir"),
    )
    if set(target_folds) != {Role.TEST}:
        raise ContractError(f"{target_split_id}: a P4 target split must carry only the test role")

    folds = {**source_folds, **target_folds}
    adapted = {**source_adapted, **target_adapted}
    # Fit on source training data once, then apply to source and target roles.
    adapted, transform_info = _apply_fit_transform(spec, adapted, config)
    train = folds[Role.TRAIN]
    input_shape = adapted[Role.TRAIN].shape[1:]

    if spec.backend == "torch":
        model, history, selection = _fit_torch(
            spec=spec,
            config=config,
            protocol=Protocol.P4,
            adapted=adapted,
            folds=folds,
            n_classes=source_scenario.n_classes,
            channel_names=source_scenario.channels,
            seed=seed,
            device=device,
            max_epochs=max_epochs,
            run_dir=run_dir,
        )
        checkpoint = _save_torch(model, run_dir)
        epochs_run = len(history)
        parameter_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        model_size_value, model_size_definition = None, None

        def predict(values: np.ndarray) -> np.ndarray:
            return _torch_predict(model, values, device)

    else:
        model = build_model(spec, input_shape, source_scenario.n_classes, spec.params)
        summary = model.fit(
            adapted[Role.TRAIN], train.y, n_classes=source_scenario.n_classes, seed=seed
        )
        history = [summary]
        epochs_run = int(summary.get("epochs_run", 0))
        selection = {
            "metric": None,
            "best_validation_mean": None,
            "best_validation_sd": None,
            "selected_epoch": 0,
            "selected_candidate": "frozen",
        }
        checkpoint = model.save(run_dir / "checkpoint.pkl")
        parameter_count = model.parameter_count()
        model_size_value, model_size_definition = model.model_size()
        predict = model.predict_proba

    # Metrics are reported in the target scenario's own atom identities. The model never
    # sees these; they only drive the bookkeeping that turns a prediction into a score.
    atom_label = {
        str(atom_id): int(label)
        for atom_id, label in zip(target_cache.atom_id, target_cache.y, strict=True)
    }
    atom_subject = {
        str(atom_id): str(subject)
        for atom_id, subject in zip(target_cache.atom_id, target_cache.subject_id, strict=True)
    }
    bundle = aggregate_by_atom(
        folds[Role.TEST].atom_id,
        assert_probabilities(
            predict(adapted[Role.TEST]), target_scenario.n_classes, where=spec.model_id
        ),
        atom_subject=atom_subject,
        atom_label=atom_label,
        n_classes=target_scenario.n_classes,
    )
    test_path = _write_atom_predictions(
        run_dir / "atom_predictions_test.csv", bundle, target_scenario.n_classes
    )
    subject_rows = aggregate_subject_metrics(
        bundle,
        target_scenario.n_classes,
        low_resolution_atoms=int(config.protocols["P2"]["low_resolution_test_atoms"]),
    )
    _write_subject_metrics(
        run_dir / "subject_metrics.csv",
        subject_rows,
        scenario_id=direction,
        dataset=target_scenario.dataset_id,
        protocol=Protocol.P4,
        model_id=spec.model_id,
        seed=seed,
        split_id=source_split_id,
        label_record_confounded=target_scenario.label_record_confounded,
    )
    metrics_by_role = build_results_summary(subject_rows, target_scenario.n_classes)

    if history:
        write_csv(
            run_dir / "training_history.csv",
            [{str(k): v for k, v in row.items()} for row in history],
            sorted({str(key) for row in history for key in row}),
        )

    return RunReceipt(
        run_id=run_id,
        created_at=_now(),
        dataset=f"{source_scenario.dataset_id}->{target_scenario.dataset_id}",
        scenario=direction,
        protocol=Protocol.P4,
        split_id=source_split_id,
        model_id=spec.model_id,
        seed=seed,
        status=RunStatus.SUCCESS,
        hashes={
            **hashes,
            "fold_stats_hash": source_prov["fold_stats_hash"],
            "adapted_cache_hash": source_prov["adapted_cache_hash"],
        },
        paths={
            "run_dir": str(run_dir),
            "checkpoint_path": str(checkpoint),
            "config_snapshot_path": str(run_dir / "config_snapshot.yaml"),
            "val_prediction_path": None,
            "test_prediction_path": str(test_path),
            "subject_metrics_path": str(run_dir / "subject_metrics.csv"),
        },
        selection=selection,
        metrics={
            **metrics_by_role,
            "label_record_confounded": target_scenario.label_record_confounded,
            "construct_group": target_scenario.construct_group.value,
        },
        model_info={
            "parameter_count": parameter_count,
            "model_size_value": model_size_value,
            "model_size_definition": model_size_definition,
            "implementation_status": spec.implementation_status.value,
            "backend": spec.backend,
            "input_view": spec.input_view.value,
            "adapter": spec.adapter,
            "display_name": spec.display_name,
            "evidence_tier": spec.evidence_tier.value,
            "reproduction_reference": spec.reproduction_reference,
            "fit_transform": spec.fit_transform,
            "adapter_input": source_prov["adapter_input"],
            "implementation_status_gate": (
                "formal_exemption" if spec.formal_exemption.strip() else "status"
            ),
            "formal_exemption": spec.formal_exemption or None,
            **transform_info,
        },
        environment=environment,
        resources={
            "wall_time_seconds": time.perf_counter() - started,
            "n_epochs_run": epochs_run,
            "n_train_windows": int(train.n_windows),
            "device": device,
            **peak_memory_mb(device),
        },
        source_scenario=source_scenario_id,
        target_scenario=target_scenario_id,
    )


def _collect_p4_hashes(
    config: Config,
    source_scenario_id: str,
    target_scenario_id: str,
    source_split_id: str,
    target_split_id: str,
    spec: ModelSpec,
    environment: dict[str, Any],
) -> dict[str, str]:
    source_cache_meta = read_json(
        signal_cache_dir(config, source_scenario_id) / "cache_meta.json"
    )
    target_cache_meta = read_json(
        signal_cache_dir(config, target_scenario_id) / "cache_meta.json"
    )
    source_assignment = split_path(config, source_scenario_id, Protocol.P4, source_split_id)
    target_assignment = split_path(config, target_scenario_id, Protocol.P4, target_split_id)
    return {
        "config_hash": config.hash,
        "source_manifest_hash": sha256_file(config.path_for("source_manifest")),
        "atoms_hash": sha256_file(config.path_for("atoms")),
        "source_assignment_hash": sha256_file(source_assignment),
        "target_assignment_hash": sha256_file(target_assignment),
        "source_signal_cache_hash": str(source_cache_meta["cache_hash"]),
        "target_signal_cache_hash": str(target_cache_meta["cache_hash"]),
        "local_code_hash": local_code_hash(),
        "environment_hash": environment_hash(environment),
        "model_spec_hash": sha256_mapping(
            {
                "model_id": spec.model_id,
                "constructor": spec.constructor,
                "params": dict(spec.params),
                "input_view": spec.input_view.value,
                "adapter": spec.adapter,
                "collate_fn": spec.collate_fn,
                "min_channels": spec.min_channels,
                "min_windows_per_atom": spec.min_windows_per_atom,
            }
        ),
    }


__all__ = ["run_p4_job"]
