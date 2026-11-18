"""Train and evaluate one scenario/protocol/split/model/seed job.

P1 and P3 select checkpoints by validation subject-mean Macro-F1, keeping the earliest
tied epoch. P2 trains for a fixed epoch count and keeps the final checkpoint.
All fitted transforms use training data only."""

from __future__ import annotations

import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .cache import (
    AdaptedCache,
    SignalCache,
    build_adapted_cache,
    build_fold_stats,
    load_fold_data,
    load_fold_data_adapted,
    signal_cache_dir,
)
from .config import Config
from .contracts import (
    AtomRecord,
    ContractError,
    FoldData,
    InputView,
    ModelSpec,
    Protocol,
    Role,
    RunReceipt,
    RunStatus,
    assert_probabilities,
)
from .evaluate import aggregate_by_atom, aggregate_subject_metrics, build_results_summary
from .models.adapters import consumes_raw_view, get_adapter
from .models.registry import assert_runnable, build_model, get_model_spec
from .splits import read_split, split_path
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

_VIEW_FILES = {InputView.BROADBAND: "broadband", InputView.FILTERBANK: "filterbank"}


@dataclass(frozen=True, slots=True)
class TrainResult:
    run_id: str
    run_dir: Path
    status: RunStatus
    receipt: RunReceipt


def run_job(
    config: Config,
    *,
    scenario_id: str,
    protocol: Protocol | str,
    split_id: str,
    model_id: str,
    seed: int | None = None,
    smoke: bool = False,
    device: str = "auto",
    max_epochs: int | None = None,
    atoms: Sequence[AtomRecord] | None = None,
) -> TrainResult:
    """Execute one job and return its receipt. Never raises for a training failure."""

    device = resolve_device(device)
    selected = Protocol(str(protocol))
    scenario = config.scenario(scenario_id)
    spec = get_model_spec(config, model_id)
    assert_runnable(spec, smoke=smoke)
    seed = int(config.training["seed"]) if seed is None else int(seed)

    started = time.perf_counter()
    # The compute device is part of the run identity, not just of the machine: section
    # 7.1 does not promise bit-equality across hardware, so a CPU run and a CUDA run of
    # the same job must not share a run_id and silently skip or overwrite each other.
    environment = {**collect_environment(), "compute_device": device}
    hashes = _collect_hashes(config, scenario_id, selected, split_id, spec, environment)
    run_id = sha256_mapping(
        {
            "scenario": scenario_id,
            "protocol": selected.value,
            "split_id": split_id,
            "model_id": model_id,
            "seed": seed,
            **hashes,
        }
    )[:32]
    run_dir = _run_dir(config, scenario_id, selected, model_id, split_id, seed, run_id, smoke)

    existing = run_dir / "run_receipt.json"
    if existing.is_file():
        previous = read_json(existing)
        if previous.get("status") == RunStatus.SUCCESS.value:
            LOGGER.info("skipping %s: a matching success receipt already exists", run_id)
            return TrainResult(run_id, run_dir, RunStatus.SUCCESS, _receipt_from_json(previous))

    run_dir.mkdir(parents=True, exist_ok=True)
    _snapshot_config(config, run_dir)

    try:
        receipt = _execute(
            config,
            scenario_id=scenario_id,
            protocol=selected,
            split_id=split_id,
            spec=spec,
            seed=seed,
            device=device,
            run_id=run_id,
            run_dir=run_dir,
            hashes=hashes,
            environment=environment,
            started=started,
            max_epochs=max_epochs,
            atoms=atoms,
        )
    except Exception as error:  # a failed job must not lose the rest of the matrix
        receipt = RunReceipt(
            run_id=run_id,
            created_at=_now(),
            dataset=scenario.dataset_id,
            scenario=scenario_id,
            protocol=selected,
            split_id=split_id,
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


def _prepare_folds(
    config: Config,
    *,
    scenario_id: str,
    protocol: Protocol,
    split_id: str,
    spec: ModelSpec,
    stats_dir_override: Path | None = None,
) -> tuple[dict[Role, FoldData], dict[Role, np.ndarray], dict[str, Any], SignalCache]:
    """Load and adapt one split before feature-space fitting.
    
    P4 prepares source and target roles separately, then merges them for one training-only
    fit. stats_dir_override reuses source signal statistics for target data."""

    scenario = config.scenario(scenario_id)
    cache = SignalCache(signal_cache_dir(config, scenario_id))
    if cache.n_classes != scenario.n_classes:
        raise ContractError(f"{scenario_id}: cache class count disagrees with the configuration")
    records = read_split(split_path(config, scenario_id, protocol, split_id))
    view_name = _VIEW_FILES[spec.input_view]
    _assert_channel_floor(spec, len(cache.meta["channel_names"]), scenario_id)

    # Raw-view features precede signal scaling; fitted feature scaling runs after adaptation.
    if consumes_raw_view(spec.adapter):
        adapted_dir = build_adapted_cache(config, scenario_id, spec.adapter, cache=cache)
        adapted_cache = AdaptedCache(adapted_dir, cache)
        folds = load_fold_data_adapted(cache, records, adapted_cache)
        adapted = {role: data.x for role, data in folds.items()}
        folds, adapted = _collate_after_adapter(spec, folds, adapted)
        provenance = {
            "fold_stats_hash": None,
            "adapted_cache_hash": adapted_cache.cache_hash,
            "adapter_input": "raw",
            "stats_dir": None,
        }
    else:
        stats_dir = (
            stats_dir_override
            if stats_dir_override is not None
            else build_fold_stats(
                config, scenario_id, protocol.value, split_id, spec.adapter, records, cache,
                view_name,
            )
        )
        folds = load_fold_data(cache, records, view_name, stats_dir)
        folds, inputs = _collate_before_adapter(spec, folds)
        adapted = {role: get_adapter(spec.adapter)(values) for role, values in inputs.items()}
        folds, adapted = _collate_after_adapter(spec, folds, adapted)
        provenance = {
            "fold_stats_hash": read_json(stats_dir / "stats_meta.json")["stats_hash"],
            "adapted_cache_hash": None,
            "adapter_input": "standardized",
            "stats_dir": stats_dir,
        }
    return folds, adapted, provenance, cache


def _execute(
    config: Config,
    *,
    scenario_id: str,
    protocol: Protocol,
    split_id: str,
    spec: ModelSpec,
    seed: int,
    device: str,
    run_id: str,
    run_dir: Path,
    hashes: Mapping[str, str],
    environment: Mapping[str, Any],
    started: float,
    max_epochs: int | None,
    atoms: Sequence[AtomRecord] | None,
) -> RunReceipt:
    scenario = config.scenario(scenario_id)
    training = config.training
    set_global_seed(seed, deterministic=bool(training["deterministic_algorithms"]))
    reset_peak_memory(device)

    folds, adapted, provenance, cache = _prepare_folds(
        config, scenario_id=scenario_id, protocol=protocol, split_id=split_id, spec=spec,
    )
    _assert_roles(folds, protocol, split_id)
    adapted, transform_info = _apply_fit_transform(spec, adapted, config)
    train = folds[Role.TRAIN]
    input_shape = adapted[Role.TRAIN].shape[1:]

    if spec.backend == "torch":
        model, history, selection = _fit_torch(
            spec=spec,
            config=config,
            protocol=protocol,
            adapted=adapted,
            folds=folds,
            n_classes=scenario.n_classes,
            channel_names=scenario.channels,
            seed=seed,
            device=device,
            max_epochs=max_epochs,
            run_dir=run_dir,
        )
        checkpoint = _save_torch(model, run_dir)
        epochs_run = len(history)
        parameter_count = int(
            sum(p.numel() for p in model.parameters() if p.requires_grad)
        )
        model_size_value, model_size_definition = None, None

        def predict(values: np.ndarray) -> np.ndarray:
            return _torch_predict(model, values, device)

    else:
        model = build_model(spec, input_shape, scenario.n_classes, spec.params)
        summary = model.fit(
            adapted[Role.TRAIN], train.y, n_classes=scenario.n_classes, seed=seed
        )
        history = [summary]
        # A classical model runs no epochs; reporting len(history) would claim one.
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

    atom_label = {
        str(atom_id): int(label)
        for atom_id, label in zip(cache.atom_id, cache.y, strict=True)
    }
    atom_subject = {
        str(atom_id): str(subject)
        for atom_id, subject in zip(cache.atom_id, cache.subject_id, strict=True)
    }

    prediction_paths: dict[str, str | None] = {"val_prediction_path": None}
    metrics_by_role: dict[str, Any] = {}
    for role in (Role.VAL, Role.TEST):
        if role not in folds:
            continue
        bundle = aggregate_by_atom(
            folds[role].atom_id,
            assert_probabilities(predict(adapted[role]), scenario.n_classes, where=spec.model_id),
            atom_subject=atom_subject,
            atom_label=atom_label,
            n_classes=scenario.n_classes,
        )
        name = "atom_predictions_test.csv" if role is Role.TEST else "atom_predictions_val.csv"
        path = _write_atom_predictions(run_dir / name, bundle, scenario.n_classes)
        key = "test_prediction_path" if role is Role.TEST else "val_prediction_path"
        prediction_paths[key] = str(path)
        if role is Role.TEST:
            subject_rows = aggregate_subject_metrics(
                bundle,
                scenario.n_classes,
                low_resolution_atoms=int(config.protocols["P2"]["low_resolution_test_atoms"]),
            )
            _write_subject_metrics(
                run_dir / "subject_metrics.csv",
                subject_rows,
                scenario_id=scenario_id,
                dataset=scenario.dataset_id,
                protocol=protocol,
                model_id=spec.model_id,
                seed=seed,
                split_id=split_id,
                label_record_confounded=scenario.label_record_confounded,
            )
            metrics_by_role = build_results_summary(subject_rows, scenario.n_classes)
            prediction_paths["subject_metrics_path"] = str(run_dir / "subject_metrics.csv")

    if history:
        write_csv(
            run_dir / "training_history.csv",
            [{str(k): v for k, v in row.items()} for row in history],
            sorted({str(key) for row in history for key in row}),
        )

    return RunReceipt(
        run_id=run_id,
        created_at=_now(),
        dataset=scenario.dataset_id,
        scenario=scenario_id,
        protocol=protocol,
        split_id=split_id,
        model_id=spec.model_id,
        seed=seed,
        status=RunStatus.SUCCESS,
        hashes={
            **hashes,
            "fold_stats_hash": provenance["fold_stats_hash"],
            "adapted_cache_hash": provenance["adapted_cache_hash"],
        },
        paths={
            "run_dir": str(run_dir),
            "checkpoint_path": str(checkpoint),
            "config_snapshot_path": str(run_dir / "config_snapshot.yaml"),
            **prediction_paths,
        },
        selection=selection,
        metrics={
            **metrics_by_role,
            "label_record_confounded": scenario.label_record_confounded,
            "construct_group": scenario.construct_group.value,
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
            "adapter_input": provenance["adapter_input"],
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
    )


# ---------------------------------------------------------------------------
# neural training
# ---------------------------------------------------------------------------


def _fit_torch(
    *,
    spec: ModelSpec,
    config: Config,
    protocol: Protocol,
    adapted: Mapping[Role, np.ndarray],
    folds: Mapping[Role, FoldData],
    n_classes: int,
    channel_names: Sequence[str] | None = None,
    seed: int,
    device: str,
    max_epochs: int | None,
    run_dir: Path,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    training = config.training
    epochs = int(max_epochs if max_epochs is not None else training["max_epochs"])
    patience = int(training["patience"])
    batch_size = int(training["batch_size"])
    clip = float(training["gradient_clip_norm"])
    # P4 selects its checkpoint on the source scenario's validation group, same rule as
    # P1/P3; it has no pooled-atoms-vs-subjects distinction of its own to make here.
    uses_validation = protocol in {Protocol.P1, Protocol.P3, Protocol.P4} and Role.VAL in folds

    torch_device = torch.device(device)
    network = build_model(spec, adapted[Role.TRAIN].shape[1:], n_classes, spec.params,
                          channel_names=channel_names)
    network.to(torch_device)

    criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(
            _atom_class_weights(folds[Role.TRAIN], n_classes), dtype=torch.float32
        ).to(torch_device)
    )
    optimizer = _build_optimizer(spec, network, torch)

    generator = torch.Generator().manual_seed(seed)
    train_dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(adapted[Role.TRAIN], dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(folds[Role.TRAIN].y, dtype=np.int64)),
    )
    # BatchNorm layers cannot estimate variance from a final batch of one. Drop only
    # that pathological tail (the shuffled sample changes each epoch); all other tail
    # batches remain intact.
    drop_singleton_tail = _drops_singleton_tail(len(train_dataset), batch_size)
    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        drop_last=drop_singleton_tail,
    )

    history: list[dict[str, Any]] = []
    best_state: dict[str, Any] | None = None
    best_score = -np.inf
    best_sd: float | None = None
    best_epoch = 0
    stale = 0

    for epoch in range(1, epochs + 1):
        network.train()
        total, seen = 0.0, 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(torch_device)
            batch_y = batch_y.to(torch_device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(network(batch_x), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), clip)
            optimizer.step()
            # Some architectures (EEGNet's max-norm) constrain weights after the step.
            constrain = getattr(network, "apply_constraints", None)
            if constrain is not None:
                constrain()
            total += float(loss.detach().cpu()) * batch_y.shape[0]
            seen += int(batch_y.shape[0])
        row: dict[str, Any] = {"epoch": epoch, "train_loss": total / max(1, seen)}

        if uses_validation:
            mean_f1, sd_f1 = _validation_subject_macro_f1(
                network, adapted[Role.VAL], folds[Role.VAL], n_classes, device
            )
            row["val_subject_mean_macro_f1"] = mean_f1
            row["val_subject_sd_macro_f1"] = sd_f1
            # Strictly greater, so the earliest epoch of a tie is kept.
            if mean_f1 > best_score:
                best_score, best_sd, best_epoch = mean_f1, sd_f1, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
                stale = 0
            else:
                stale += 1
        history.append(row)
        if uses_validation and stale >= patience:
            LOGGER.info("early stop at epoch %d (best epoch %d)", epoch, best_epoch)
            break

    if uses_validation:
        if best_state is None:
            raise ContractError("no validation epoch produced a finite selection score")
        network.load_state_dict(best_state)
        selection = {
            "metric": str(config.training["selection_metric"]),
            "best_validation_mean": best_score,
            "best_validation_sd": best_sd,
            "selected_epoch": best_epoch,
            "selected_candidate": "best_validation",
        }
    else:
        final = [value.detach() for value in network.parameters()]
        if not all(bool(torch.isfinite(value).all()) for value in final):
            raise ContractError(
                "the final P2 epoch holds non-finite parameters; the job fails rather than "
                "looking back at test to pick an earlier checkpoint"
            )
        selection = {
            "metric": None,
            "best_validation_mean": None,
            "best_validation_sd": None,
            "selected_epoch": len(history),
            "selected_candidate": "frozen",
        }
    return network, history, selection


_PRE_ADAPTER_COLLATES = {
    "sliding_2_concat_time": (2, 1, "concat_time"),
}
_POST_ADAPTER_COLLATES = {
    "atom_5_stack": (5, 5, "stack"),
    "sliding_4_stack": (4, 1, "stack"),
}


def _collate_before_adapter(
    spec: ModelSpec, folds: Mapping[Role, FoldData]
) -> tuple[dict[Role, FoldData], dict[Role, np.ndarray]]:
    """Build source-length samples before feature extraction when required.

    EEG-Deformer and Topological FC define their features on a 4 s segment. The signal
    cache intentionally remains 2 s; adjacent windows are joined inside each atom here,
    after split-specific standardization and without crossing atom boundaries.
    """

    if spec.collate_fn == "default" or spec.collate_fn in _POST_ADAPTER_COLLATES:
        return dict(folds), {role: fold.x for role, fold in folds.items()}
    if spec.collate_fn not in _PRE_ADAPTER_COLLATES:
        raise ContractError(f"{spec.model_id}: collate_fn {spec.collate_fn!r} is not registered")
    size, stride, operation = _PRE_ADAPTER_COLLATES[spec.collate_fn]
    collated = {
        role: _collate_fold(fold, fold.x, size=size, stride=stride, operation=operation)[0]
        for role, fold in folds.items()
    }
    return collated, {role: fold.x for role, fold in collated.items()}


def _collate_after_adapter(
    spec: ModelSpec,
    folds: Mapping[Role, FoldData],
    adapted: Mapping[Role, np.ndarray],
) -> tuple[dict[Role, FoldData], dict[Role, np.ndarray]]:
    """Stack per-window features into the source model's temporal sample."""

    if spec.collate_fn == "default" or spec.collate_fn in _PRE_ADAPTER_COLLATES:
        return dict(folds), dict(adapted)
    if spec.collate_fn not in _POST_ADAPTER_COLLATES:
        raise ContractError(f"{spec.model_id}: collate_fn {spec.collate_fn!r} is not registered")
    size, stride, operation = _POST_ADAPTER_COLLATES[spec.collate_fn]
    out_folds: dict[Role, FoldData] = {}
    out_values: dict[Role, np.ndarray] = {}
    for role, fold in folds.items():
        out_folds[role], out_values[role] = _collate_fold(
            fold, adapted[role], size=size, stride=stride, operation=operation
        )
    return out_folds, out_values


def _collate_fold(
    fold: FoldData,
    values: np.ndarray,
    *,
    size: int,
    stride: int,
    operation: str,
) -> tuple[FoldData, np.ndarray]:
    if values.shape[0] != fold.x.shape[0]:
        raise ContractError("collation values and FoldData rows are not aligned")
    grouped: dict[str, list[int]] = {}
    for row, atom_id in enumerate(fold.atom_id.tolist()):
        grouped.setdefault(str(atom_id), []).append(row)
    chunks: list[np.ndarray] = []
    labels: list[int] = []
    atoms: list[str] = []
    subjects: list[str] = []
    for atom_id, rows in grouped.items():
        if len(rows) < size:
            raise ContractError(
                f"{atom_id}: {len(rows)} cached windows cannot form a {size}-window input"
            )
        atom_labels = np.unique(fold.y[rows])
        atom_subjects = np.unique(fold.subject_id[rows])
        if atom_labels.size != 1 or atom_subjects.size != 1:
            raise ContractError(f"{atom_id}: windows disagree on label or subject")
        for start in range(0, len(rows) - size + 1, stride):
            block = np.asarray(values[rows[start : start + size]])
            if operation == "concat_time":
                chunk = np.concatenate(list(block), axis=-1)
            elif operation == "stack":
                chunk = block
            else:
                raise ContractError(f"unknown collation operation {operation!r}")
            chunks.append(chunk)
            labels.append(int(atom_labels[0]))
            atoms.append(atom_id)
            subjects.append(str(atom_subjects[0]))
    array = np.ascontiguousarray(np.stack(chunks), dtype=np.float32)
    collated = FoldData(
        role=fold.role,
        x=array,
        y=np.asarray(labels, dtype=np.int64),
        atom_id=np.asarray(atoms),
        subject_id=np.asarray(subjects),
    )
    return collated, array


def _drops_singleton_tail(n_samples: int, batch_size: int) -> bool:
    """Return whether batching would create one invalid BatchNorm training sample."""

    return n_samples > 1 and n_samples % batch_size == 1


def _validation_subject_macro_f1(
    network: Any, x: np.ndarray, fold: FoldData, n_classes: int, device: str
) -> tuple[float, float]:
    """Atom-level Macro-F1 per validation subject, then the mean and sample SD."""

    from .evaluate import compute_atom_metrics, summarize

    probabilities = _torch_predict(network, x, device)
    atom_label = dict(zip(fold.atom_id.tolist(), fold.y.tolist(), strict=True))
    atom_subject = dict(zip(fold.atom_id.tolist(), fold.subject_id.tolist(), strict=True))
    bundle = aggregate_by_atom(
        fold.atom_id,
        probabilities,
        atom_subject=atom_subject,
        atom_label=atom_label,
        n_classes=n_classes,
    )
    predicted = bundle.predicted_label
    scores = [
        compute_atom_metrics(
            bundle.true_label[bundle.subject_id == subject],
            predicted[bundle.subject_id == subject],
            n_classes,
        )["MacroF1"]
        for subject in sorted(set(bundle.subject_id.tolist()))
    ]
    stats = summarize(scores)
    sd = stats["sd"]
    return float(stats["mean"]), float("nan") if sd == "NA" else float(sd)


def _torch_predict(network: Any, x: np.ndarray, device: str, batch_size: int = 256) -> np.ndarray:
    import torch

    torch_device = torch.device(device)
    network.to(torch_device).eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            batch = torch.from_numpy(
                np.ascontiguousarray(x[start : start + batch_size], dtype=np.float32)
            ).to(torch_device)
            outputs.append(torch.softmax(network(batch), dim=1).cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float64)


def _atom_class_weights(fold: FoldData, n_classes: int) -> np.ndarray:
    """Compute w_k = N / (K * n_k) from training atom counts.
    
    Each window receives the weight of its atom class."""

    seen: dict[str, int] = {}
    for atom_id, label in zip(fold.atom_id.tolist(), fold.y.tolist(), strict=True):
        seen[str(atom_id)] = int(label)
    counts = np.bincount(np.asarray(list(seen.values()), dtype=np.int64), minlength=n_classes)
    if (counts == 0).any():
        raise ContractError(
            f"training role misses classes {np.flatnonzero(counts == 0).tolist()}"
        )
    return len(seen) / (n_classes * counts.astype(np.float64))


def _build_optimizer(spec: ModelSpec, network: Any, torch: Any) -> Any:
    params = dict(spec.params)
    learning_rate = float(params.get("learning_rate", 1e-3))
    weight_decay = float(params.get("weight_decay", 0.0))
    if spec.optimizer_builder == "riemannian_adam":
        # Manifold parameters require retraction after each optimizer step.
        import geoopt

        return geoopt.optim.RiemannianAdam(
            network.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
            stabilize=1,
        )
    factory = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    if spec.optimizer_builder not in factory:
        raise ContractError(
            f"{spec.model_id}: optimizer_builder {spec.optimizer_builder!r} is not registered"
        )
    return factory[spec.optimizer_builder](
        network.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )


def _save_torch(network: Any, run_dir: Path) -> Path:
    import torch

    path = run_dir / "checkpoint.pt"
    torch.save({"state_dict": network.state_dict()}, path)
    return path


# ---------------------------------------------------------------------------
# artifacts and helpers
# ---------------------------------------------------------------------------


def _write_atom_predictions(path: Path, bundle: Any, n_classes: int) -> Path:
    fields = ["atom_id", "subject_id", "true_label", "pred_label", "n_windows"] + [
        f"prob_{index}" for index in range(n_classes)
    ]
    predicted = bundle.predicted_label
    rows = []
    for position, atom_id in enumerate(bundle.atom_id):
        row = {
            "atom_id": str(atom_id),
            "subject_id": str(bundle.subject_id[position]),
            "true_label": int(bundle.true_label[position]),
            "pred_label": int(predicted[position]),
            "n_windows": int(bundle.n_windows[position]),
        }
        for index in range(n_classes):
            row[f"prob_{index}"] = float(bundle.atom_probabilities[position, index])
        rows.append(row)
    return write_csv(path, rows, fields)


def _write_subject_metrics(
    path: Path,
    subject_rows: Sequence[Mapping[str, Any]],
    *,
    scenario_id: str,
    dataset: str,
    protocol: Protocol,
    model_id: str,
    seed: int,
    split_id: str,
    label_record_confounded: bool,
) -> Path:
    from .contracts import json_dumps

    fields = [
        "dataset", "scenario", "protocol", "model_id", "seed", "split_id", "subject_id",
        "BACC", "BACC_adj", "MacroF1", "ACC", "per_class_json", "class_support_json",
        "full_class_coverage", "min_test_atoms_per_class", "low_resolution_fold",
        "label_record_confounded",
    ]
    rows = [
        {
            "dataset": dataset,
            "scenario": scenario_id,
            "protocol": protocol.value,
            "model_id": model_id,
            "seed": seed,
            "split_id": split_id,
            "subject_id": row["subject_id"],
            "BACC": row["BACC"],
            "BACC_adj": row["BACC_adj"],
            "MacroF1": row["MacroF1"],
            "ACC": row["ACC"],
            "per_class_json": json_dumps(row["per_class"]),
            "class_support_json": json_dumps(row["class_support"]),
            "full_class_coverage": int(row["full_class_coverage"]),
            "min_test_atoms_per_class": row["min_test_atoms_per_class"],
            "low_resolution_fold": int(row["low_resolution_fold"]),
            "label_record_confounded": int(label_record_confounded),
        }
        for row in subject_rows
    ]
    return write_csv(path, rows, fields)


def _assert_channel_floor(spec: ModelSpec, n_channels: int, scenario_id: str) -> None:
    """Refuse a scenario whose electrode count the architecture is undefined for.

    Some architectures reduce the electrode axis by a fixed schedule and simply have no
    valid configuration below a certain channel count. Padding
    the axis would invent electrodes the montage does not have, so the job is refused
    here and planned as PNA by ``plan.py`` instead.

    The count comes from the scenario's montage rather than from an adapted tensor, so
    the check reads the same whatever shape the adapter produces.
    """

    if int(n_channels) < spec.min_channels:
        raise ContractError(
            f"{spec.model_id} is defined for at least {spec.min_channels} electrodes; "
            f"{scenario_id} supplies {n_channels}"
        )


def _apply_fit_transform(
    spec: ModelSpec, adapted: Mapping[Role, np.ndarray], config: Config
) -> tuple[dict[Role, np.ndarray], dict[str, Any]]:
    """Fit configured feature statistics on the training role and apply them to every role."""

    values = dict(adapted)
    if spec.fit_transform == "identity":
        return values, {}
    if spec.fit_transform != "feature_standardizer":
        raise ContractError(
            f"{spec.model_id}: fit_transform {spec.fit_transform!r} is not registered"
        )
    epsilon = float(config.training["standardizer_epsilon"])
    train = np.asarray(values[Role.TRAIN], dtype=np.float64)
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True)
    std = np.where(std < epsilon, 1.0, std)
    for role, array in values.items():
        values[role] = ((np.asarray(array, dtype=np.float64) - mean) / std).astype(np.float32)
    return values, {
        "fit_transform_fitted_on": Role.TRAIN.value,
        "fit_transform_feature_count": int(train.reshape(train.shape[0], -1).shape[1]),
    }


def _assert_roles(folds: Mapping[Role, FoldData], protocol: Protocol, split_id: str) -> None:
    if Role.TRAIN not in folds or Role.TEST not in folds:
        raise ContractError(f"{split_id}: the assignment lacks a train or test role")
    if protocol is Protocol.P2 and Role.VAL in folds:
        raise ContractError(f"{split_id}: P2 must not carry a validation role")
    if protocol in {Protocol.P1, Protocol.P3} and Role.VAL not in folds:
        raise ContractError(f"{split_id}: {protocol.value} needs a validation role")


def _collect_hashes(
    config: Config,
    scenario_id: str,
    protocol: Protocol,
    split_id: str,
    spec: ModelSpec,
    environment: Mapping[str, Any],
) -> dict[str, str]:
    cache_meta = read_json(signal_cache_dir(config, scenario_id) / "cache_meta.json")
    assignment = split_path(config, scenario_id, protocol, split_id)
    return {
        "config_hash": config.hash,
        "source_manifest_hash": sha256_file(config.path_for("source_manifest")),
        "atoms_hash": sha256_file(config.path_for("atoms")),
        "assignment_hash": sha256_file(assignment),
        "signal_cache_hash": str(cache_meta["cache_hash"]),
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


def _run_dir(
    config: Config,
    scenario_id: str,
    protocol: Protocol,
    model_id: str,
    split_id: str,
    seed: int,
    run_id: str,
    smoke: bool,
) -> Path:
    root = config.path_for("results") / ("smoke" if smoke else "runs")
    return root / scenario_id / protocol.value / model_id / split_id / f"seed-{seed}" / run_id


def _snapshot_config(config: Config, run_dir: Path) -> None:
    import yaml

    with (run_dir / "config_snapshot.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(config.raw), handle, allow_unicode=True, sort_keys=True)


def _receipt_from_json(payload: Mapping[str, Any]) -> RunReceipt:
    data = dict(payload)
    data["protocol"] = Protocol(str(data["protocol"]))
    data["status"] = RunStatus(str(data["status"]))
    return RunReceipt(**data)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


__all__ = ["TrainResult", "run_job"]
