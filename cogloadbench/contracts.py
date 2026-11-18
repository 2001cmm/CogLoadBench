"""Shared records and field validation for datasets, splits, models and results."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np


class ContractError(Exception):
    """A value violates a frozen framework contract."""


class DataLayout(StrEnum):
    CONTINUOUS = "continuous_ct"
    EPOCHED = "epoched_ect"


class AtomType(StrEnum):
    DYNAMIC_10S = "10s_dynamic"
    STATIC_10S = "10s_static"
    TRIAL_2S = "2s_trial"


class ConstructGroup(StrEnum):
    INDUCED_DIFFICULTY = "induced_task_difficulty"
    SUBJECTIVE_RATING = "subjective_rating"
    TASK_VS_REST = "task_vs_rest"


class Protocol(StrEnum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class Role(StrEnum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class InputView(StrEnum):
    BROADBAND = "broadband"
    FILTERBANK = "filterbank"


class ImplementationStatus(StrEnum):
    REGISTERED = "registered"
    RUNNABLE = "runnable"
    FIDELITY_VERIFIED = "fidelity_verified"


class RunStatus(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"
    PNA = "PNA"


def _text(name: str, value: Any, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ContractError(f"{name} must be a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ContractError(f"{name} must not be empty")
    return value


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractError(f"{name} must be a positive integer, got {value!r}")
    return value


def _finite(name: str, value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ContractError(f"{name} must be finite, got {value!r}")
    return number


def json_dumps(value: Any) -> str:
    """Serialize to the single compact JSON form used inside every CSV cell."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def json_loads(name: str, value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ContractError(f"{name} must contain JSON: {exc}") from exc


@dataclass(frozen=True, slots=True)
class SourceRecord:
    """One raw continuous record or one epoch container file."""

    source_id: str
    dataset: str
    subject_id: str
    session_id: str
    record_id: str
    source_type: str
    source_path: str
    source_sha256: str
    original_fs: float
    n_channels: int
    channel_names: tuple[str, ...]
    data_layout: DataLayout
    amplitude_unit: str
    reference_scheme: str
    annotation_path: str = ""
    n_samples: int | None = None
    duration_seconds: float | None = None
    n_trials: int | None = None
    samples_per_trial: int | None = None
    trial_duration_seconds: float | None = None
    record_label: str = ""
    status: str = "included"
    exclusion_reason: str = ""

    def __post_init__(self) -> None:
        for name in ("source_id", "dataset", "subject_id", "record_id", "source_type"):
            _text(name, getattr(self, name))
        for name in ("session_id", "annotation_path", "record_label", "exclusion_reason"):
            _text(name, getattr(self, name), allow_empty=True)
        if self.status not in {"included", "excluded"}:
            raise ContractError("status must be 'included' or 'excluded'")
        if self.status == "excluded" and not self.exclusion_reason:
            raise ContractError(f"excluded source {self.source_id} needs an exclusion_reason")
        if self.source_path.strip() != self.source_path or not self.source_path:
            raise ContractError("source_path must be a non-empty, untrimmed-free relative path")
        if self.source_path.startswith(("/", "\\")) or ":" in self.source_path:
            raise ContractError(
                f"source_path must be relative to the dataset raw root: {self.source_path!r}"
            )
        _finite("original_fs", self.original_fs)
        _positive_int("n_channels", self.n_channels)
        if len(self.channel_names) != self.n_channels:
            raise ContractError("channel_names length must equal n_channels")
        if len(set(self.channel_names)) != self.n_channels:
            raise ContractError("channel_names must be unique")
        if self.status == "included":
            if self.data_layout is DataLayout.CONTINUOUS:
                _positive_int("n_samples", self.n_samples)
                _finite("duration_seconds", self.duration_seconds)
                if self.n_trials is not None:
                    raise ContractError("continuous sources must not declare n_trials")
            else:
                _positive_int("n_trials", self.n_trials)
                _positive_int("samples_per_trial", self.samples_per_trial)
                _finite("trial_duration_seconds", self.trial_duration_seconds)
                if self.n_samples is not None:
                    raise ContractError(
                        "epoch containers must not report a continuous n_samples; "
                        "trial count times trial length is not a recording duration"
                    )

    def to_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["channel_names"] = json_dumps(list(self.channel_names))
        row["data_layout"] = self.data_layout.value
        for key, value in row.items():
            if value is None:
                row[key] = ""
        return row


@dataclass(frozen=True, slots=True)
class SignalContainer:
    """Signals as read from one source, before any protocol-dependent transform."""

    source_id: str
    data: np.ndarray
    layout: DataLayout
    sampling_rate_hz: float
    channel_names: tuple[str, ...]
    amplitude_unit: str

    def __post_init__(self) -> None:
        expected_ndim = 2 if self.layout is DataLayout.CONTINUOUS else 3
        if self.data.ndim != expected_ndim:
            raise ContractError(
                f"{self.layout.value} data must be {expected_ndim}-dimensional, "
                f"got shape {self.data.shape}"
            )
        channel_axis = 0 if self.layout is DataLayout.CONTINUOUS else 1
        if self.data.shape[channel_axis] != len(self.channel_names):
            raise ContractError(
                f"container has {self.data.shape[channel_axis]} channels but "
                f"{len(self.channel_names)} channel names"
            )
        _finite("sampling_rate_hz", self.sampling_rate_hz)

    def extract(self, atom: AtomRecord) -> np.ndarray:
        """Return one atom as ``[channels, samples]`` at the native sampling rate."""

        if self.layout is DataLayout.CONTINUOUS:
            if atom.trial_index is not None:
                raise ContractError(f"{atom.atom_id} carries a trial index on a continuous source")
            if atom.end_sample > self.data.shape[1]:
                raise ContractError(
                    f"{atom.atom_id} ends at {atom.end_sample} beyond source length "
                    f"{self.data.shape[1]}"
                )
            window = self.data[:, atom.start_sample : atom.end_sample]
        else:
            if atom.trial_index is None:
                raise ContractError(f"{atom.atom_id} needs a trial index on an epoch container")
            if atom.trial_index >= self.data.shape[0]:
                raise ContractError(
                    f"{atom.atom_id} references trial {atom.trial_index} of "
                    f"{self.data.shape[0]}"
                )
            window = self.data[atom.trial_index, :, atom.start_sample : atom.end_sample]
        if window.shape[1] != atom.n_samples:
            raise ContractError(
                f"{atom.atom_id} yielded {window.shape[1]} samples, expected {atom.n_samples}"
            )
        return np.ascontiguousarray(window, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class AtomRecord:
    """One evaluation atom: a 10-second segment or one native 2-second trial."""

    atom_id: str
    source_id: str
    dataset: str
    scenario: str
    subject_id: str
    session_id: str
    record_id: str
    start_sample: int
    end_sample: int
    start_seconds: float
    end_seconds: float
    raw_label: str
    label: int
    atom_type: AtomType
    construct_group: ConstructGroup
    label_record_confounded: bool
    trial_index: int | None = None
    robust_outlier_fraction: float | None = None
    max_flatline_seconds: float | None = None
    high_corr_pair_fraction: float | None = None
    channel_collapse_flag: bool | None = None
    mad_zero_channel_count: int | None = None

    def __post_init__(self) -> None:
        for name in ("atom_id", "source_id", "dataset", "scenario", "subject_id", "record_id"):
            _text(name, getattr(self, name))
        _text("session_id", self.session_id, allow_empty=True)
        if isinstance(self.label, bool) or not isinstance(self.label, int) or self.label < 0:
            raise ContractError("label must be a non-negative integer")
        if self.start_sample < 0:
            raise ContractError("start_sample must be non-negative")
        if self.end_sample <= self.start_sample:
            raise ContractError("end_sample must exceed start_sample (half-open interval)")
        if self.trial_index is not None and self.trial_index < 0:
            raise ContractError("trial_index must be non-negative")
        if self.atom_type is AtomType.TRIAL_2S and self.trial_index is None:
            raise ContractError(f"{self.atom_id} is a native trial but carries no trial_index")

    @property
    def n_samples(self) -> int:
        return self.end_sample - self.start_sample

    def with_quality(self, quality: Mapping[str, Any]) -> AtomRecord:
        values = asdict(self)
        values["atom_type"] = self.atom_type
        values["construct_group"] = self.construct_group
        values.update(quality)
        return AtomRecord(**values)

    def to_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["atom_type"] = self.atom_type.value
        row["construct_group"] = self.construct_group.value
        row["label_record_confounded"] = int(self.label_record_confounded)
        if self.channel_collapse_flag is not None:
            row["channel_collapse_flag"] = int(self.channel_collapse_flag)
        for key, value in row.items():
            if value is None:
                row[key] = ""
        return row

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> AtomRecord:
        def optional_float(key: str) -> float | None:
            value = row.get(key, "")
            return None if value in {"", None} else float(value)

        def optional_int(key: str) -> int | None:
            value = row.get(key, "")
            return None if value in {"", None} else int(value)

        collapse = row.get("channel_collapse_flag", "")
        return cls(
            atom_id=str(row["atom_id"]),
            source_id=str(row["source_id"]),
            dataset=str(row["dataset"]),
            scenario=str(row["scenario"]),
            subject_id=str(row["subject_id"]),
            session_id=str(row.get("session_id", "")),
            record_id=str(row["record_id"]),
            start_sample=int(row["start_sample"]),
            end_sample=int(row["end_sample"]),
            start_seconds=float(row["start_seconds"]),
            end_seconds=float(row["end_seconds"]),
            raw_label=str(row["raw_label"]),
            label=int(row["label"]),
            atom_type=AtomType(str(row["atom_type"])),
            construct_group=ConstructGroup(str(row["construct_group"])),
            label_record_confounded=str(row["label_record_confounded"]) in {"1", "True", "true"},
            trial_index=optional_int("trial_index"),
            robust_outlier_fraction=optional_float("robust_outlier_fraction"),
            max_flatline_seconds=optional_float("max_flatline_seconds"),
            high_corr_pair_fraction=optional_float("high_corr_pair_fraction"),
            channel_collapse_flag=(
                None if collapse in {"", None} else str(collapse) in {"1", "True", "true"}
            ),
            mad_zero_channel_count=optional_int("mad_zero_channel_count"),
        )


@dataclass(frozen=True, slots=True)
class SplitRecord:
    """One atom's group and role inside one split assignment."""

    atom_id: str
    dataset: str
    scenario: str
    subject_id: str
    protocol: Protocol
    split_id: str
    fold: int
    group_id: int
    role: Role

    def __post_init__(self) -> None:
        for name in ("atom_id", "dataset", "scenario", "subject_id", "split_id"):
            _text(name, getattr(self, name))
        if self.fold < 1:
            raise ContractError("fold is 1-based and must be >= 1")
        if self.group_id < 1:
            raise ContractError("group_id is 1-based and must be >= 1")
        if self.protocol is Protocol.P2 and self.role is Role.VAL:
            raise ContractError("P2 has no validation role (design document section 5.1)")

    def to_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["protocol"] = self.protocol.value
        row["role"] = self.role.value
        return row

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> SplitRecord:
        return cls(
            atom_id=str(row["atom_id"]),
            dataset=str(row["dataset"]),
            scenario=str(row["scenario"]),
            subject_id=str(row["subject_id"]),
            protocol=Protocol(str(row["protocol"])),
            split_id=str(row["split_id"]),
            fold=int(row["fold"]),
            group_id=int(row["group_id"]),
            role=Role(str(row["role"])),
        )


@dataclass(frozen=True, slots=True)
class FoldData:
    """One role's tensors plus the identity needed to trace every row back."""

    role: Role
    x: np.ndarray
    y: np.ndarray
    atom_id: np.ndarray
    subject_id: np.ndarray

    def __post_init__(self) -> None:
        rows = self.x.shape[0]
        for name in ("y", "atom_id", "subject_id"):
            values = getattr(self, name)
            if values.shape[0] != rows:
                raise ContractError(
                    f"FoldData.{name} has {values.shape[0]} rows but x has {rows}"
                )
        if rows == 0:
            raise ContractError(f"FoldData for role {self.role.value} is empty")
        if not np.isfinite(self.x).all():
            raise ContractError(f"FoldData for role {self.role.value} contains non-finite values")

    @property
    def n_windows(self) -> int:
        return int(self.x.shape[0])


class EvidenceTier(StrEnum):
    """How strong the provenance behind one model's numbers is.

    The tier never decides whether a model is integrated and never licenses dropping a
    model for scoring badly. It exists so a paper or a results table can describe each
    row accurately: a high-confidence reproduction and a benchmark adaptation must not
    be written up in the same words.
    """

    #: The source reproduction matched the paper on several independent targets.
    HIGH_CONFIDENCE = "high_confidence_reproduction"
    #: Rebuilt to agree with the paper's text where the paper is explicit.
    PAPER_CONSISTENT = "paper_consistent_rebuild"
    #: Core mechanism preserved, but the unified contract forced a real adaptation.
    BENCHMARK_ADAPTED = "benchmark_adapted"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Model constructor, input adapter, provenance and training hooks.
    
    source_reference identifies the paper or source project; reproduction_reference
    identifies the implementation used for comparison. Hooks configure training,
    optimization, loss, collation and checkpoint format."""

    model_id: str
    display_name: str
    family: str
    backend: str
    input_view: InputView
    constructor: str
    adapter: str
    params: Mapping[str, Any]
    implementation_status: ImplementationStatus
    source_reference: str
    reproduction_reference: str
    adaptation_note: str
    evidence_tier: EvidenceTier
    trainer: str = "default"
    optimizer_builder: str = "adam"
    loss_builder: str = "weighted_cross_entropy"
    fit_transform: str = "identity"
    collate_fn: str = "default"
    checkpoint_kind: str = "state_dict"
    #: Smallest electrode count the architecture is mathematically defined for. A
    #: scenario with fewer channels is planned as PNA instead of being run and failed.
    min_channels: int = 1
    #: Smallest number of 2 s windows that must belong to one evaluation atom. Models
    #: that reproduce a 4/8/10 s source input are PNA on native 2 s trial atoms.
    min_windows_per_atom: int = 1
    #: Why the model is not yet ``fidelity_verified``. Required while it is not.
    unverified_reason: str = ""
    #: Documented exception to the fidelity_verified gate, included in result receipts.
    formal_exemption: str = ""

    def __post_init__(self) -> None:
        for name in (
            "model_id",
            "display_name",
            "family",
            "backend",
            "constructor",
            "adapter",
            "trainer",
            "source_reference",
            "reproduction_reference",
            "adaptation_note",
        ):
            _text(name, getattr(self, name))
        if self.backend not in {"sklearn", "torch", "custom"}:
            raise ContractError(f"{self.model_id}: backend must be sklearn, torch or custom")
        _positive_int("min_channels", self.min_channels)
        _positive_int("min_windows_per_atom", self.min_windows_per_atom)
        if (
            self.implementation_status is not ImplementationStatus.FIDELITY_VERIFIED
            and not self.unverified_reason.strip()
        ):
            raise ContractError(
                f"{self.model_id} is {self.implementation_status.value}; record why it is "
                "not fidelity_verified in unverified_reason rather than leaving it blank"
            )
        if self.formal_exemption.strip():
            if self.implementation_status is ImplementationStatus.FIDELITY_VERIFIED:
                raise ContractError(
                    f"{self.model_id} is already fidelity_verified, so a formal_exemption "
                    "would be dead text that hides nothing and explains nothing"
                )
            if len(self.formal_exemption.strip()) < 40:
                raise ContractError(
                    f"{self.model_id}: a formal_exemption overrides the section 3.3 gate, so "
                    "it must state the reason in full rather than a word or two"
                )


@dataclass(frozen=True, slots=True)
class PredictionBundle:
    """Window probabilities, their atom aggregation and the identity of each row."""

    atom_id: np.ndarray
    subject_id: np.ndarray
    true_label: np.ndarray
    window_probabilities: np.ndarray
    window_atom_id: np.ndarray
    atom_probabilities: np.ndarray
    n_windows: np.ndarray

    def __post_init__(self) -> None:
        n_atoms = self.atom_id.shape[0]
        if self.atom_probabilities.shape[0] != n_atoms:
            raise ContractError("atom probabilities and atom identities are not aligned")
        if self.window_probabilities.shape[0] != self.window_atom_id.shape[0]:
            raise ContractError("window probabilities and window identities are not aligned")
        for name in ("window_probabilities", "atom_probabilities"):
            values = getattr(self, name)
            if not np.isfinite(values).all() or values.min() < 0.0:
                raise ContractError(f"{name} must be finite and non-negative")
            if not np.allclose(values.sum(axis=1), 1.0, atol=1e-6):
                raise ContractError(f"{name} rows must sum to one")

    @property
    def predicted_label(self) -> np.ndarray:
        return np.argmax(self.atom_probabilities, axis=1).astype(np.int64)


@dataclass(frozen=True, slots=True)
class RunReceipt:
    """Machine-readable outcome of one scenario-protocol-split-model-seed job."""

    run_id: str
    created_at: str
    dataset: str
    scenario: str
    protocol: Protocol
    split_id: str
    model_id: str
    seed: int
    status: RunStatus
    hashes: Mapping[str, str]
    paths: Mapping[str, str | None]
    selection: Mapping[str, Any]
    metrics: Mapping[str, Any]
    model_info: Mapping[str, Any]
    environment: Mapping[str, Any]
    resources: Mapping[str, Any]
    reason: str = ""
    error_type: str = ""
    error_message: str = ""
    #: P4 source and target scenario IDs; scenario also stores a readable source->target label.
    source_scenario: str = ""
    target_scenario: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _text("run_id", self.run_id)
        if self.status is RunStatus.PNA and not self.reason:
            raise ContractError("a PNA receipt must state the data condition that caused it")
        if self.status is RunStatus.FAILED and not self.error_type:
            raise ContractError("a failed receipt must record an error_type")
        if bool(self.source_scenario) != bool(self.target_scenario):
            raise ContractError(
                "source_scenario and target_scenario must be set together (P4) or both left "
                "empty (every other protocol)"
            )

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["protocol"] = self.protocol.value
        payload["status"] = self.status.value
        return payload


def assert_probabilities(values: np.ndarray, n_classes: int, *, where: str) -> np.ndarray:
    """Enforce the framework-wide probability contract."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != n_classes:
        raise ContractError(f"{where}: expected shape [N,{n_classes}], got {array.shape}")
    if not np.isfinite(array).all():
        raise ContractError(f"{where}: probabilities contain non-finite values")
    if array.min() < 0.0 or array.max() > 1.0 + 1e-9:
        raise ContractError(f"{where}: probabilities outside [0,1]")
    if not np.allclose(array.sum(axis=1), 1.0, atol=1e-6):
        raise ContractError(f"{where}: probability rows do not sum to one")
    return array


SOURCE_MANIFEST_FIELDS: tuple[str, ...] = (
    "source_id",
    "dataset",
    "subject_id",
    "session_id",
    "record_id",
    "source_type",
    "source_path",
    "source_sha256",
    "annotation_path",
    "original_fs",
    "n_channels",
    "channel_names",
    "data_layout",
    "n_samples",
    "duration_seconds",
    "n_trials",
    "samples_per_trial",
    "trial_duration_seconds",
    "amplitude_unit",
    "reference_scheme",
    "record_label",
    "status",
    "exclusion_reason",
)

ATOM_FIELDS: tuple[str, ...] = (
    "atom_id",
    "source_id",
    "dataset",
    "scenario",
    "subject_id",
    "session_id",
    "record_id",
    "trial_index",
    "start_sample",
    "end_sample",
    "start_seconds",
    "end_seconds",
    "raw_label",
    "label",
    "atom_type",
    "construct_group",
    "label_record_confounded",
    "robust_outlier_fraction",
    "max_flatline_seconds",
    "high_corr_pair_fraction",
    "channel_collapse_flag",
    "mad_zero_channel_count",
)

SPLIT_FIELDS: tuple[str, ...] = (
    "atom_id",
    "dataset",
    "scenario",
    "subject_id",
    "protocol",
    "split_id",
    "fold",
    "group_id",
    "role",
)


def rows_to_csv_dicts(records: Sequence[Any]) -> list[dict[str, Any]]:
    return [record.to_row() for record in records]
