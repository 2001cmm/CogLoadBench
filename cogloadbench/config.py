"""Load, validate and hash experiment configuration.

Formal mode checks fixed benchmark parameters; smoke mode permits development settings."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from .contracts import (
    ConstructGroup,
    ContractError,
    EvidenceTier,
    ImplementationStatus,
    InputView,
    json_dumps,
)
from .utils import sha256_file, sha256_text

Mode = Literal["formal", "smoke"]

REQUIRED_BLOCKS = (
    "project",
    "paths",
    "datasets",
    "preprocessing",
    "protocols",
    "training",
    "models",
    "analysis",
)

#: Parameter names whose value is a layer geometry, not a list of candidates to search
#: over. A sequence anywhere else in ``params`` is a search space and is refused in
#: formal mode, because the protocol runs one frozen configuration per model.
STRUCTURAL_SEQUENCE_PARAMS = frozenset({"hidden_layer_sizes", "fc_widths"})

# Fixed parameters used to identify a benchmark run.
FROZEN = {
    "target_fs": 128,
    "window_seconds": 2,
    "window_points": 256,
    "broadband_low": 1.0,
    "broadband_high": 45.0,
    "broadband_order": 4,
    "bands": (
        ("delta", 1.0, 4.0),
        ("theta", 4.0, 8.0),
        ("alpha", 8.0, 13.0),
        ("beta", 13.0, 30.0),
        ("gamma", 30.0, 45.0),
    ),
    "seed": 2025,
    "batch_size": 32,
    "max_epochs": 100,
    "patience": 15,
    "gradient_clip_norm": 1.0,
    "groups": 5,
    "p2_min_atoms_per_class": 5,
}


class ConfigurationError(ContractError):
    """The configuration violates a frozen contract."""


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{where} must be a mapping")
    return dict(value)


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """One of the nine label scenarios, flattened with its dataset facts."""

    scenario_id: str
    dataset_id: str
    display_name: str
    n_classes: int
    class_names: tuple[str, ...]
    atom_type: str
    construct_group: ConstructGroup
    label_record_confounded: bool
    label_mapping: Mapping[str, int]
    expected_p1_subjects: int
    expected_p2_subjects: int
    channels: tuple[str, ...]
    original_fs: float
    resample_up: int
    resample_down: int
    reference_scheme: str
    amplitude_unit: str
    reader: str

    @property
    def labels(self) -> tuple[int, ...]:
        return tuple(range(self.n_classes))


@dataclass(frozen=True, slots=True)
class Config:
    path: Path
    raw: Mapping[str, Any]
    mode: Mode

    # -- blocks -------------------------------------------------------------
    @property
    def root(self) -> Path:
        return self.path.parent

    @property
    def project(self) -> dict[str, Any]:
        return _mapping(self.raw["project"], "project")

    @property
    def preprocessing(self) -> dict[str, Any]:
        return _mapping(self.raw["preprocessing"], "preprocessing")

    @property
    def protocols(self) -> dict[str, Any]:
        return _mapping(self.raw["protocols"], "protocols")

    @property
    def training(self) -> dict[str, Any]:
        return _mapping(self.raw["training"], "training")

    @property
    def models(self) -> dict[str, Any]:
        return _mapping(self.raw["models"], "models")

    @property
    def analysis(self) -> dict[str, Any]:
        return _mapping(self.raw["analysis"], "analysis")

    @property
    def datasets(self) -> dict[str, Any]:
        return _mapping(self.raw["datasets"], "datasets")

    # -- resolved paths -----------------------------------------------------
    def resolve(self, relative: str | Path) -> Path:
        candidate = Path(relative)
        return candidate if candidate.is_absolute() else (self.root / candidate).resolve()

    def path_for(self, key: str) -> Path:
        paths = _mapping(self.raw["paths"], "paths")
        if key not in paths:
            raise ConfigurationError(f"paths.{key} is not configured")
        return self.resolve(str(paths[key]))

    def raw_root(self, dataset_id: str) -> Path:
        roots = _mapping(_mapping(self.raw["paths"], "paths").get("raw"), "paths.raw")
        if dataset_id not in roots:
            raise ConfigurationError(f"paths.raw.{dataset_id} is not configured")
        return self.resolve(str(roots[dataset_id]))

    # -- scenarios ----------------------------------------------------------
    def scenarios(self) -> dict[str, ScenarioConfig]:
        result: dict[str, ScenarioConfig] = {}
        for dataset_id, raw_dataset in self.datasets.items():
            dataset = _mapping(raw_dataset, f"datasets.{dataset_id}")
            resample = _mapping(dataset.get("resample"), f"datasets.{dataset_id}.resample")
            scenarios = _mapping(
                dataset.get("scenarios"), f"datasets.{dataset_id}.scenarios"
            )
            for scenario_id, raw_scenario in scenarios.items():
                if scenario_id in result:
                    raise ConfigurationError(f"duplicate scenario id: {scenario_id}")
                scenario = _mapping(raw_scenario, f"scenarios.{scenario_id}")
                result[scenario_id] = ScenarioConfig(
                    scenario_id=scenario_id,
                    dataset_id=dataset_id,
                    display_name=str(scenario.get("display_name", scenario_id)),
                    n_classes=int(scenario["n_classes"]),
                    class_names=tuple(str(name) for name in scenario["class_names"]),
                    atom_type=str(scenario["atom_type"]),
                    construct_group=ConstructGroup(str(scenario["construct_group"])),
                    label_record_confounded=bool(scenario["label_record_confounded"]),
                    label_mapping={
                        str(key): int(value)
                        for key, value in _mapping(
                            scenario.get("label_mapping"), f"{scenario_id}.label_mapping"
                        ).items()
                    },
                    expected_p1_subjects=int(scenario["expected_p1_subjects"]),
                    expected_p2_subjects=int(scenario["expected_p2_subjects"]),
                    channels=tuple(str(name) for name in dataset["channels"]),
                    original_fs=float(dataset["original_fs"]),
                    resample_up=int(resample["up"]),
                    resample_down=int(resample["down"]),
                    reference_scheme=str(dataset["reference_scheme"]),
                    amplitude_unit=str(dataset["amplitude_unit"]),
                    reader=str(dataset["reader"]),
                )
        return result

    def scenario(self, scenario_id: str) -> ScenarioConfig:
        scenarios = self.scenarios()
        if scenario_id not in scenarios:
            available = ", ".join(sorted(scenarios))
            raise ConfigurationError(
                f"unknown scenario {scenario_id!r}; configured scenarios: {available}"
            )
        return scenarios[scenario_id]

    def scenarios_for_dataset(self, dataset_id: str) -> Iterator[ScenarioConfig]:
        for scenario in self.scenarios().values():
            if scenario.dataset_id == dataset_id:
                yield scenario

    # -- identity -----------------------------------------------------------
    @property
    def hash(self) -> str:
        return config_hash(self.raw)


def config_hash(config: Mapping[str, Any]) -> str:
    """Stable digest of the configuration content, independent of key order."""

    return sha256_text(json_dumps(config))


def load_config(path: str | Path, *, mode: Mode = "formal") -> Config:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ConfigurationError(f"configuration file does not exist: {source}")
    try:
        with source.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"invalid YAML in {source}: {exc}") from exc
    config = Config(path=source, raw=_mapping(loaded, str(source)), mode=mode)
    validate_config(config, mode)
    return config


def validate_config(config: Config, mode: Mode = "formal") -> None:
    """Validate dataset, preprocessing, protocol, training and model settings."""

    missing = [block for block in REQUIRED_BLOCKS if block not in config.raw]
    if missing:
        raise ConfigurationError(f"config.yaml is missing blocks: {missing}")

    _validate_preprocessing(config)
    _validate_acceptance(config)
    _validate_protocols(config)
    _validate_training(config, mode)
    _validate_scenarios(config)
    _validate_models(config, mode)


def _validate_preprocessing(config: Config) -> None:
    preprocessing = config.preprocessing
    if int(preprocessing["target_fs"]) != FROZEN["target_fs"]:
        raise ConfigurationError("preprocessing.target_fs is frozen at 128 Hz (section 2.1)")
    window_seconds = int(preprocessing["window_seconds"])
    window_points = int(preprocessing["window_points"])
    if window_seconds != FROZEN["window_seconds"] or window_points != FROZEN["window_points"]:
        raise ConfigurationError("the observation window is frozen at 2 s = 256 points")
    if window_points != window_seconds * int(preprocessing["target_fs"]):
        raise ConfigurationError("window_points must equal window_seconds * target_fs")
    if int(preprocessing["atom_points_10s"]) != 10 * int(preprocessing["target_fs"]):
        raise ConfigurationError("atom_points_10s must equal 10 s at the target rate")
    if int(preprocessing["windows_per_10s_atom"]) != 5:
        raise ConfigurationError("a 10 s atom yields exactly 5 non-overlapping 2 s windows")

    broadband = _mapping(preprocessing.get("broadband"), "preprocessing.broadband")
    if (
        float(broadband["low"]) != FROZEN["broadband_low"]
        or float(broadband["high"]) != FROZEN["broadband_high"]
    ):
        raise ConfigurationError("the broadband view is frozen at 1-45 Hz")
    if int(broadband["order"]) != FROZEN["broadband_order"]:
        raise ConfigurationError("the broadband filter is a fourth-order Butterworth")

    bands = _mapping(preprocessing.get("bands"), "preprocessing.bands")
    expected = FROZEN["bands"]
    if list(bands) != [name for name, _, _ in expected]:
        raise ConfigurationError(
            f"the five bands must be declared in order: {[name for name, _, _ in expected]}"
        )
    previous_high: float | None = None
    for (name, low, high), (declared_name, edges) in zip(expected, bands.items(), strict=True):
        declared_low, declared_high = (float(edge) for edge in edges)
        if declared_name != name or declared_low != low or declared_high != high:
            raise ConfigurationError(f"band {declared_name} must be {low}-{high} Hz")
        if declared_low >= declared_high:
            raise ConfigurationError(f"band {name} has a non-increasing edge pair")
        if previous_high is not None and declared_low < previous_high:
            raise ConfigurationError(f"band {name} overlaps the previous band")
        previous_high = declared_high

    notch = _mapping(preprocessing.get("notch_hz", {}), "preprocessing.notch_hz")
    unknown = set(notch) - set(config.datasets)
    if unknown:
        raise ConfigurationError(f"notch_hz references unknown datasets: {sorted(unknown)}")


def _validate_acceptance(config: Config) -> None:
    """Check report integrity, tolerance values and notch decisions.
    
    An absent acceptance block is allowed only when no notch is configured."""

    preprocessing = config.preprocessing
    notch = preprocessing.get("notch_hz") or {}
    if not isinstance(notch, Mapping):
        raise ConfigurationError("preprocessing.notch_hz must be a mapping of dataset to Hz")
    block = preprocessing.get("acceptance")
    if block is None:
        if notch:
            raise ConfigurationError(
                f"preprocessing.notch_hz configures {sorted(notch)} but no section 2.4 "
                "acceptance is frozen; a notch may not be added without the measurement "
                "that justifies it"
            )
        return

    block = _mapping(block, "preprocessing.acceptance")
    from .acceptance import (
        EDGE_GUARD_TARGET_P95,
        EDGE_INTERIOR_P95_MAX,
        LINE_NOISE_PROMINENCE_MAX_DB,
        NARROW_BAND_PHASE_LAG_MAX_SAMPLES,
        NARROW_BAND_RELATIVE_MAX,
    )

    expected = {
        "item1_interior_p95_max": EDGE_INTERIOR_P95_MAX,
        "item1_guard_target_p95": EDGE_GUARD_TARGET_P95,
        "item2_relative_difference_max": NARROW_BAND_RELATIVE_MAX,
        "item2_phase_lag_max_samples": NARROW_BAND_PHASE_LAG_MAX_SAMPLES,
        "item3_prominence_max_db": LINE_NOISE_PROMINENCE_MAX_DB,
    }
    frozen = _mapping(block.get("tolerances"), "preprocessing.acceptance.tolerances")
    for name, value in expected.items():
        if float(frozen.get(name, float("nan"))) != float(value):
            raise ConfigurationError(
                f"preprocessing.acceptance.tolerances.{name} is {frozen.get(name)!r} but the "
                f"measurement was taken against {value!r}; re-run `acceptance --freeze` "
                "rather than editing the frozen value"
            )

    measured = _mapping(block.get("measured"), "preprocessing.acceptance.measured")
    exceeding = set(measured.get("item3_datasets_exceeding_threshold") or [])
    if exceeding != set(notch):
        raise ConfigurationError(
            f"the acceptance found {sorted(exceeding) or 'no'} dataset(s) over the line-noise "
            f"threshold but notch_hz configures {sorted(notch) or 'none'}; the two are "
            "written together by `acceptance --freeze` and must not be edited apart"
        )

    report = block.get("report")
    digest = block.get("report_sha256")
    if report and digest:
        path = config.resolve(str(report))
        if not path.is_file():
            raise ConfigurationError(
                f"preprocessing.acceptance.report does not exist: {path}"
            )
        if sha256_file(path) != str(digest):
            raise ConfigurationError(
                f"{path} has changed since the acceptance was frozen; re-run "
                "`acceptance --freeze` so the frozen numbers describe the report on disk"
            )
    if str(block.get("status")) != "passed":
        raise ConfigurationError(
            "preprocessing.acceptance.status is not 'passed'; section 2.4 requires the "
            "input scheme to be revised and re-accepted before formal results"
        )


def _validate_protocols(config: Config) -> None:
    protocols = config.protocols
    for name in ("P1", "P2", "P3", "P4"):
        if name not in protocols:
            raise ConfigurationError(f"protocols.{name} is required")
    p1 = _mapping(protocols["P1"], "protocols.P1")
    p2 = _mapping(protocols["P2"], "protocols.P2")
    if int(p1["groups"]) != FROZEN["groups"] or int(p2["groups"]) != FROZEN["groups"]:
        raise ConfigurationError("P1 and P2 both use exactly 5 groups (sections 4.1 and 5.1)")
    if p2.get("validation") is not False:
        raise ConfigurationError("P2 must declare validation: false (section 5.1)")
    if int(p2["min_atoms_per_class"]) != FROZEN["p2_min_atoms_per_class"]:
        raise ConfigurationError("P2 admission is frozen at 5 atoms per class (section 5.2)")
    p3 = _mapping(protocols["P3"], "protocols.P3")
    if int(p3["min_sessions"]) < 3:
        raise ConfigurationError("P3 needs at least three complete sessions (section 6.1)")
    known = set(config.scenarios())
    unknown = set(p3.get("scenarios", [])) - known
    if unknown:
        raise ConfigurationError(f"protocols.P3.scenarios references unknown: {sorted(unknown)}")


def _validate_training(config: Config, mode: Mode) -> None:
    training = config.training
    checks = {
        "seed": FROZEN["seed"],
        "batch_size": FROZEN["batch_size"],
        "max_epochs": FROZEN["max_epochs"],
        "patience": FROZEN["patience"],
    }
    for key, expected in checks.items():
        if int(training[key]) != expected and mode == "formal":
            raise ConfigurationError(
                f"training.{key} is frozen at {expected} in formal mode (section 7.1)"
            )
    if float(training["gradient_clip_norm"]) != FROZEN["gradient_clip_norm"]:
        raise ConfigurationError("training.gradient_clip_norm is frozen at 1.0 (section 7.1)")
    if training.get("lr_scheduler") is not None:
        raise ConfigurationError("section 7.1 forbids a learning-rate scheduler")
    if mode == "formal":
        if training.get("deterministic_algorithms") is not True:
            raise ConfigurationError("formal runs require deterministic algorithms")
        if training.get("cudnn_benchmark") is not False:
            raise ConfigurationError("formal runs require cudnn_benchmark: false")
        if config.raw.get("temporary") is True or config.project.get("temporary") is True:
            raise ConfigurationError("formal configuration must not be marked temporary")
        if config.project.get("smoke") is True:
            raise ConfigurationError("formal mode cannot run a smoke configuration")


def _validate_scenarios(config: Config) -> None:
    scenarios = config.scenarios()
    if not scenarios:
        raise ConfigurationError("at least one scenario must be configured")
    for scenario_id, scenario in scenarios.items():
        if len(scenario.class_names) != scenario.n_classes:
            raise ConfigurationError(f"{scenario_id}: class_names length must equal n_classes")
        if len(set(scenario.class_names)) != scenario.n_classes:
            raise ConfigurationError(f"{scenario_id}: class_names must be unique")
        labels = sorted(set(scenario.label_mapping.values()))
        if labels != list(range(scenario.n_classes)):
            raise ConfigurationError(
                f"{scenario_id}: label_mapping must encode 0..{scenario.n_classes - 1} "
                f"contiguously, got {labels}"
            )
        if not scenario.channels or len(set(scenario.channels)) != len(scenario.channels):
            raise ConfigurationError(f"{scenario_id}: channels must be a unique non-empty list")
        if scenario.resample_up < 1 or scenario.resample_down < 1:
            raise ConfigurationError(f"{scenario_id}: resample ratio must be positive integers")
        expected_target = scenario.original_fs * scenario.resample_up / scenario.resample_down
        if abs(expected_target - float(config.preprocessing["target_fs"])) > 1e-9:
            raise ConfigurationError(
                f"{scenario_id}: resample {scenario.resample_up}/{scenario.resample_down} maps "
                f"{scenario.original_fs} Hz to {expected_target} Hz, not the target 128 Hz"
            )
        if scenario.expected_p2_subjects > scenario.expected_p1_subjects:
            raise ConfigurationError(
                f"{scenario_id}: P2 admission is stricter than P1, so its expected subject "
                "count cannot be larger"
            )


def _validate_models(config: Config, mode: Mode) -> None:
    models = config.models
    if not models:
        raise ConfigurationError("at least one model must be configured")
    for model_id, raw_model in models.items():
        model = _mapping(raw_model, f"models.{model_id}")
        view = model.get("input_view")
        try:
            InputView(str(view))
        except ValueError as exc:
            raise ConfigurationError(
                f"models.{model_id}.input_view must be broadband or filterbank, got {view!r}"
            ) from exc
        required = (
            "family",
            "backend",
            "constructor",
            "adapter",
            "source_reference",
            "reproduction_reference",
            "adaptation_note",
            "evidence_tier",
        )
        for field_name in required:
            if not str(model.get(field_name, "")).strip():
                raise ConfigurationError(f"models.{model_id}.{field_name} is required")
        try:
            EvidenceTier(str(model["evidence_tier"]))
        except ValueError as exc:
            raise ConfigurationError(
                f"models.{model_id}.evidence_tier must be one of "
                f"{[tier.value for tier in EvidenceTier]}, got {model['evidence_tier']!r}"
            ) from exc
        try:
            status = ImplementationStatus(str(model.get("implementation_status", "registered")))
        except ValueError as exc:
            raise ConfigurationError(
                f"models.{model_id}.implementation_status must be one of "
                f"{[value.value for value in ImplementationStatus]}"
            ) from exc
        if status is not ImplementationStatus.FIDELITY_VERIFIED and not str(
            model.get("unverified_reason", "")
        ).strip():
            raise ConfigurationError(
                f"models.{model_id} is {status.value}; models.{model_id}.unverified_reason "
                "must say why it has not been accepted"
            )
        exemption = str(model.get("formal_exemption", "")).strip()
        if exemption and status is ImplementationStatus.FIDELITY_VERIFIED:
            raise ConfigurationError(
                f"models.{model_id} is fidelity_verified, so formal_exemption is dead text; "
                "remove it"
            )
        if exemption and len(exemption) < 40:
            raise ConfigurationError(
                f"models.{model_id}.formal_exemption overrides the section 3.3 gate and must "
                "state the reason in full"
            )
        # The reproduction reference is the migration basis, so it must name a file that
        # actually exists. A stale path would make the whole fidelity ledger unfalsifiable.
        reproduction = Path(str(model["reproduction_reference"]))
        if reproduction.is_absolute() and not reproduction.is_file():
            raise ConfigurationError(
                f"models.{model_id}.reproduction_reference does not exist: {reproduction}"
            )
        params = model.get("params")
        if not isinstance(params, Mapping):
            raise ConfigurationError(f"models.{model_id}.params must be a mapping")
        candidates = [
            name
            for name, value in params.items()
            if isinstance(value, list) and name not in STRUCTURAL_SEQUENCE_PARAMS
        ]
        if candidates and mode == "formal":
            raise ConfigurationError(
                f"models.{model_id}.params holds a candidate list for {candidates}; the main "
                "matrix runs one frozen configuration per model (section 7.1)"
            )
