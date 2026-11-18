"""The four-method reader interface plus the two shared raw-format loaders.

Reader interface:

    discover_sources(raw_root, dataset_config) -> list[SourceRecord]
    load_container(source)                     -> SignalContainer
    build_atoms(source, scenario_config)       -> list[AtomRecord]
    extract_atom(container, atom)              -> ndarray[C, T]

No reader performs a protocol split, a standardization or a model transform.
"""

from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ScenarioConfig
from ..contracts import (
    AtomRecord,
    ContractError,
    DataLayout,
    SignalContainer,
    SourceRecord,
)


class DatasetReader(ABC):
    """One reader per dataset. Construction only records the raw root."""

    dataset_id: str

    def __init__(self, raw_root: str | Path) -> None:
        #: Machine-readable notes drained into the atoms report by ``atoms.py``. Any
        #: interval a reader declines to index must leave a record here.
        self.issues: list[dict[str, Any]] = []
        self.raw_root = Path(raw_root).expanduser().resolve()
        if not self.raw_root.is_dir():
            raise ContractError(
                f"{self.dataset_id}: raw root does not exist: {self.raw_root}. "
                "Point paths.raw in config.yaml at the release directory; "
                "the framework never downloads data."
            )

    # -- interface ----------------------------------------------------------
    @abstractmethod
    def discover_sources(self) -> list[SourceRecord]:
        """Identify files and metadata only; never keep whole signals in memory."""

    @abstractmethod
    def load_container(self, source: SourceRecord) -> SignalContainer:
        """Read one source, select the real EEG channels and fix the layout."""

    @abstractmethod
    def build_atoms(
        self, source: SourceRecord, scenario: ScenarioConfig
    ) -> list[AtomRecord]:
        """Return atom indices and labels at the native sampling rate."""

    def extract_atom(self, container: SignalContainer, atom: AtomRecord) -> np.ndarray:
        """Slice one atom out of a container. Uniform across every dataset."""

        return container.extract(atom)

    def record_issue(self, code: str, message: str, **fields: Any) -> None:
        """Record why something was not indexed. Never used to hide a hard failure."""

        self.issues.append({"dataset": self.dataset_id, "code": code, "message": message, **fields})

    # -- shared helpers -----------------------------------------------------
    def absolute_path(self, source: SourceRecord) -> Path:
        """Resolve a manifest-relative source path under this reader's raw root."""

        resolved = (self.raw_root / source.source_path).resolve()
        try:
            resolved.relative_to(self.raw_root)
        except ValueError as exc:
            raise ContractError(
                f"{source.source_id}: source path escapes the raw root: {source.source_path}"
            ) from exc
        if not resolved.is_file():
            raise ContractError(f"{source.source_id}: file does not exist: {resolved}")
        return resolved

    def relative_path(self, path: Path) -> str:
        return path.resolve().relative_to(self.raw_root).as_posix()


def make_atom_id(
    *,
    dataset: str,
    scenario: str,
    subject_id: str,
    session_id: str,
    record_id: str,
    start_sample: int,
    end_sample: int,
    trial_index: int | None = None,
) -> str:
    """Deterministic atom identity.
    
    The identity is derived from the addressing fields only, never from a row number, so
    regenerating ``atoms.csv`` from the same raw files reproduces the same IDs."""

    session = session_id or "nosession"
    tail = (
        f"trial{trial_index:05d}"
        if trial_index is not None
        else f"{start_sample:09d}-{end_sample:09d}"
    )
    return f"{dataset}::{scenario}::{subject_id}::{session}::{record_id}::{tail}"


def segment_bounds(n_samples: int, atom_samples: int, *, limit: int | None = None) -> list[
    tuple[int, int]
]:
    """Non-overlapping ``[start, end)`` atom bounds; an incomplete tail is dropped."""

    usable = n_samples if limit is None else min(n_samples, limit)
    return [
        (start, start + atom_samples)
        for start in range(0, usable - atom_samples + 1, atom_samples)
    ]


def read_muse_csv(path: Path, channels: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Read one Muse four-channel CSV as ``(timestamps[T], data[C, T])``.

    Shared by CL-Drive and CLARE, whose releases use the same
    ``Timestamp,TP9,AF7,AF8,TP10`` header and the same 1/256 s quantization. The header
    is required to match exactly; a renamed or reordered column is an error rather than
    a silently reordered montage.
    """

    expected_header = ["Timestamp", *channels]
    timestamps: list[float] = []
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ContractError(f"empty Muse CSV: {path}") from exc
        if [field.strip() for field in header] != expected_header:
            raise ContractError(f"{path}: expected header {expected_header}, got {header}")
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(expected_header):
                raise ContractError(f"{path}:{line_number}: expected {len(expected_header)} fields")
            try:
                # Preserve dropped samples as non-finite so the atom indexer excludes them.
                # Non-numeric tokens remain parsing errors.
                values = [float(field) if field.strip() else float("nan") for field in row]
            except ValueError as exc:
                raise ContractError(f"{path}:{line_number}: non-numeric value") from exc
            if not values or values[0] != values[0]:
                raise ContractError(f"{path}:{line_number}: missing timestamp")
            timestamps.append(values[0])
            rows.append(values[1:])
    if not rows:
        raise ContractError(f"{path}: no data rows")
    data = np.asarray(rows, dtype=np.float64).T
    return np.asarray(timestamps, dtype=np.float64), np.ascontiguousarray(data)


def read_eeglab_set(
    path: Path, channels: Sequence[str]
) -> tuple[np.ndarray, float, DataLayout]:
    """Read one EEGLAB ``.set`` file and select ``channels`` in the given order.

    MNE converts EEGLAB data to volts on read, so the values are scaled back to
    microvolts here. The EEGLAB format carries no explicit physical-unit field, so this
    is the documented microvolt convention rather than a measured unit; ``manifest.py``
    records it as an assumption on every source of these two datasets.
    """

    import mne

    epochs_error: Exception | None = None
    try:
        container = mne.io.read_epochs_eeglab(str(path), verbose="ERROR")
        layout = DataLayout.EPOCHED
    except Exception as exc:  # not an epoched file; fall back to continuous
        epochs_error = exc
        try:
            container = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
        except Exception as raw_exc:
            raise ContractError(
                f"{path}: readable neither as EEGLAB epochs ({epochs_error}) "
                f"nor as continuous EEGLAB ({raw_exc})"
            ) from raw_exc
        layout = DataLayout.CONTINUOUS

    available = list(container.ch_names)
    missing = [name for name in channels if name not in available]
    if missing:
        raise ContractError(f"{path}: missing required channels {missing}")
    container.pick(list(channels))
    if list(container.ch_names) != list(channels):
        raise ContractError(f"{path}: channel order did not follow the requested montage")
    data = np.asarray(container.get_data(), dtype=np.float64) * 1e6
    sampling_rate = float(container.info["sfreq"])
    return data, sampling_rate, layout
