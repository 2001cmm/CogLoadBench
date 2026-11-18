"""Resolve configured model constructors and input adapters.

Formal runs require fidelity_verified status or a documented formal_exemption.
Smoke runs also accept registered and runnable models."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from ..config import Config
from ..contracts import (
    ContractError,
    EvidenceTier,
    ImplementationStatus,
    InputView,
    ModelSpec,
)
from ..utils import get_logger
from .adapters import get_adapter

LOGGER = get_logger(__name__)

#: The status a model must reach before its results may enter the main tables.
FORMAL_STATUS = ImplementationStatus.FIDELITY_VERIFIED


def model_specs(config: Config) -> dict[str, ModelSpec]:
    specs: dict[str, ModelSpec] = {}
    for model_id, raw in config.models.items():
        entry = dict(raw)
        spec = ModelSpec(
            model_id=model_id,
            display_name=str(entry.get("display_name", model_id)),
            family=str(entry["family"]),
            backend=str(entry["backend"]),
            input_view=InputView(str(entry["input_view"])),
            constructor=str(entry["constructor"]),
            adapter=str(entry["adapter"]),
            params=dict(entry.get("params", {})),
            implementation_status=ImplementationStatus(
                str(entry.get("implementation_status", "registered"))
            ),
            source_reference=str(entry["source_reference"]),
            reproduction_reference=str(entry["reproduction_reference"]),
            adaptation_note=str(entry.get("adaptation_note", "")),
            evidence_tier=EvidenceTier(str(entry["evidence_tier"])),
            trainer=str(entry.get("trainer", "default")),
            optimizer_builder=str(entry.get("optimizer_builder", "adam")),
            loss_builder=str(entry.get("loss_builder", "weighted_cross_entropy")),
            fit_transform=str(entry.get("fit_transform", "identity")),
            collate_fn=str(entry.get("collate_fn", "default")),
            checkpoint_kind=str(entry.get("checkpoint_kind", "state_dict")),
            min_channels=int(entry.get("min_channels", 1)),
            min_windows_per_atom=int(entry.get("min_windows_per_atom", 1)),
            unverified_reason=str(entry.get("unverified_reason", "")),
            formal_exemption=str(entry.get("formal_exemption", "")),
        )
        get_adapter(spec.adapter)  # fail now, not at training time
        specs[model_id] = spec
    _assert_unique_display_names(specs)
    return specs


def _assert_unique_display_names(specs: Mapping[str, ModelSpec]) -> None:
    """A results table is read by display name, so two rows may not share one."""

    seen: dict[str, str] = {}
    for model_id, spec in specs.items():
        clash = seen.get(spec.display_name)
        if clash is not None:
            raise ContractError(
                f"{model_id} and {clash} both display as {spec.display_name!r}"
            )
        seen[spec.display_name] = model_id


def list_models(
    config: Config, status: ImplementationStatus | str | None = None
) -> list[str]:
    specs = model_specs(config)
    if status is None:
        return sorted(specs)
    wanted = ImplementationStatus(str(status))
    return sorted(name for name, spec in specs.items() if spec.implementation_status is wanted)


def get_model_spec(config: Config, model_id: str) -> ModelSpec:
    specs = model_specs(config)
    if model_id not in specs:
        raise ContractError(
            f"unknown model {model_id!r}; configured models: {sorted(specs)}"
        )
    return specs[model_id]


def assert_runnable(spec: ModelSpec, *, smoke: bool) -> None:
    """Require verified status or a documented exemption for formal runs."""

    if smoke:
        return
    if spec.implementation_status is FORMAL_STATUS:
        return
    if spec.formal_exemption.strip():
        LOGGER.warning(
            "%s is %s and runs formally under an explicit exemption: %s",
            spec.model_id,
            spec.implementation_status.value,
            " ".join(spec.formal_exemption.split()),
        )
        return
    raise ContractError(
        f"{spec.model_id} is {spec.implementation_status.value}, not "
        f"{FORMAL_STATUS.value}. Run it with --smoke (results go to results/smoke/), "
        "complete its section 3.3 admission checks, or record a formal_exemption that "
        "says why it belongs in the main tables anyway."
    )


def build_model(
    spec: ModelSpec,
    input_shape: Sequence[int],
    n_classes: int,
    params: Mapping[str, Any] | None = None,
    *, channel_names: Sequence[str] | None = None,
) -> Any:
    """Instantiate one model from its ``module:attribute`` constructor reference."""

    settings = dict(params if params is not None else spec.params)
    if channel_names is not None and spec.model_id == "DHPL-Net":
        settings["channel_names"] = tuple(channel_names)
    target = _resolve(spec.constructor)
    if spec.backend == "torch":
        return target(tuple(int(value) for value in input_shape), int(n_classes), settings)
    return target(settings)


def _resolve(reference: str) -> Any:
    if ":" not in reference:
        raise ContractError(
            f"constructor {reference!r} must be written as 'module.path:attribute'"
        )
    module_name, attribute = reference.split(":", 1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ContractError(f"cannot import {module_name!r}: {exc}") from exc
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise ContractError(f"{module_name!r} has no attribute {attribute!r}") from exc
