"""CLARE: Muse four-channel records at a native 256 Hz, four sessions per subject.

``eeg_data_exp_<j>.csv`` is session ``j``; ``Labels/<subject>.csv`` holds one column per
session (``level_0 ... level_3``) and one row per 10 s interval. Design document section
1 fixes the alignment: the first EEG timestamp of a session is the relative zero, and
label row ``i`` covers ``[10i, 10(i+1))`` s. Only atoms with a complete 2560-sample
window and a matching label row are indexed; ``atoms.py`` then drops any atom holding a
non-finite EEG value.
"""

from __future__ import annotations

import csv
import re
from functools import cached_property
from pathlib import Path

import numpy as np

from ..config import ScenarioConfig
from ..contracts import (
    AtomRecord,
    AtomType,
    ContractError,
    DataLayout,
    SignalContainer,
    SourceRecord,
)
from ..utils import sha256_file
from .base import DatasetReader, make_atom_id, read_muse_csv

_RECORD_PATTERN = re.compile(r"^eeg_data_exp_(?P<session>\d+)\.csv$")
_SAMPLING_RATE = 256.0
_SAMPLE_PERIOD = 1.0 / _SAMPLING_RATE
_ATOM_SECONDS = 10
_ATOM_SAMPLES = int(_SAMPLING_RATE * _ATOM_SECONDS)  # 2560
_CHANNELS: tuple[str, ...] = ("TP9", "AF7", "AF8", "TP10")


class ClareReader(DatasetReader):
    dataset_id = "clare"

    @property
    def eeg_root(self) -> Path:
        return self.raw_root / "EEG" / "EEG"

    @property
    def label_root(self) -> Path:
        return self.raw_root / "Labels"

    def discover_sources(self) -> list[SourceRecord]:
        if not self.eeg_root.is_dir():
            raise ContractError(f"CLARE EEG directory not found: {self.eeg_root}")
        subject_dirs = {
            path.name: path for path in self.eeg_root.iterdir() if path.is_dir()
        }
        sources: list[SourceRecord] = []
        for label_path in sorted(self.label_root.glob("*.csv")):
            subject_number = label_path.stem
            subject_id = f"sub-{subject_number}"
            subject_dir = subject_dirs.get(subject_number)
            if subject_dir is None:
                # The release ships a label file for a subject with no EEG directory.
                # It is recorded as an exclusion rather than silently dropped.
                sources.append(
                    SourceRecord(
                        source_id=f"clare::{subject_id}::missing_eeg",
                        dataset=self.dataset_id,
                        subject_id=subject_id,
                        session_id="",
                        record_id="missing_eeg",
                        source_type="task_record",
                        source_path=self.relative_path(label_path),
                        source_sha256=sha256_file(label_path),
                        annotation_path=self.relative_path(label_path),
                        original_fs=_SAMPLING_RATE,
                        n_channels=len(_CHANNELS),
                        channel_names=_CHANNELS,
                        data_layout=DataLayout.CONTINUOUS,
                        amplitude_unit="release_native_amplitude",
                        reference_scheme="vendor_fixed_muse",
                        status="excluded",
                        exclusion_reason=(
                            f"label file {label_path.name} has no matching EEG directory "
                            f"under {self.eeg_root.name}"
                        ),
                    )
                )
                continue
            for path in sorted(subject_dir.glob("eeg_data_exp_*.csv")):
                match = _RECORD_PATTERN.fullmatch(path.name)
                if match is None:
                    continue
                session_number = int(match.group("session"))
                session_id = f"exp-{session_number}"
                n_rows = _count_data_rows(path)
                sources.append(
                    SourceRecord(
                        source_id=f"clare::{subject_id}::{session_id}",
                        dataset=self.dataset_id,
                        subject_id=subject_id,
                        session_id=session_id,
                        record_id=session_id,
                        source_type="task_record",
                        source_path=self.relative_path(path),
                        source_sha256=sha256_file(path),
                        annotation_path=self.relative_path(label_path),
                        original_fs=_SAMPLING_RATE,
                        n_channels=len(_CHANNELS),
                        channel_names=_CHANNELS,
                        data_layout=DataLayout.CONTINUOUS,
                        amplitude_unit="release_native_amplitude",
                        reference_scheme="vendor_fixed_muse",
                        n_samples=n_rows,
                        duration_seconds=n_rows / _SAMPLING_RATE,
                        record_label=str(session_number),
                    )
                )
        if not sources:
            raise ContractError(f"no CLARE records found under {self.eeg_root}")
        return sources

    def load_container(self, source: SourceRecord) -> SignalContainer:
        path = self.absolute_path(source)
        timestamps, data = read_muse_csv(path, _CHANNELS)
        _assert_uniform_timestamps(timestamps, path)
        return SignalContainer(
            source_id=source.source_id,
            data=data,
            layout=DataLayout.CONTINUOUS,
            sampling_rate_hz=_SAMPLING_RATE,
            channel_names=_CHANNELS,
            amplitude_unit=source.amplitude_unit,
        )

    def build_atoms(self, source: SourceRecord, scenario: ScenarioConfig) -> list[AtomRecord]:
        if scenario.scenario_id != "clare_rating3":
            raise ContractError(f"CLARE does not define scenario {scenario.scenario_id!r}")
        session_number = int(source.record_label)
        ratings = self._labels[source.subject_id][f"level_{session_number}"]
        n_complete = int(source.n_samples or 0) // _ATOM_SAMPLES
        n_atoms = min(n_complete, len(ratings))
        atoms: list[AtomRecord] = []
        skipped = 0
        for index in range(n_atoms):
            if ratings[index] is None:
                skipped += 1
                continue
            start = index * _ATOM_SAMPLES
            end = start + _ATOM_SAMPLES
            raw_label = str(ratings[index])
            if raw_label not in scenario.label_mapping:
                raise ContractError(
                    f"{source.source_id}: rating {raw_label!r} is not in the "
                    f"{scenario.scenario_id} label mapping"
                )
            atoms.append(
                AtomRecord(
                    atom_id=make_atom_id(
                        dataset=self.dataset_id,
                        scenario=scenario.scenario_id,
                        subject_id=source.subject_id,
                        session_id=source.session_id,
                        record_id=source.record_id,
                        start_sample=start,
                        end_sample=end,
                    ),
                    source_id=source.source_id,
                    dataset=self.dataset_id,
                    scenario=scenario.scenario_id,
                    subject_id=source.subject_id,
                    session_id=source.session_id,
                    record_id=source.record_id,
                    start_sample=start,
                    end_sample=end,
                    start_seconds=start / _SAMPLING_RATE,
                    end_seconds=end / _SAMPLING_RATE,
                    raw_label=raw_label,
                    label=scenario.label_mapping[raw_label],
                    atom_type=AtomType.DYNAMIC_10S,
                    construct_group=scenario.construct_group,
                    label_record_confounded=scenario.label_record_confounded,
                )
            )
        if skipped:
            self.record_issue(
                "clare_unrated_interval",
                f"{skipped} of {n_atoms} intervals carry no rating and form no atom",
                source_id=source.source_id,
                scenario=scenario.scenario_id,
                subject_id=source.subject_id,
                record_id=source.record_id,
            )
        return atoms

    @cached_property
    def _labels(self) -> dict[str, dict[str, list[int | None]]]:
        """``{subject_id: {'level_0': [rating or None per 10 s interval], ...}}``."""

        result: dict[str, dict[str, list[int | None]]] = {}
        for path in sorted(self.label_root.glob("*.csv")):
            with path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if not rows:
                raise ContractError(f"{path}: no label rows")
            columns = [name for name in rows[0] if name.startswith("level_")]
            if not columns:
                raise ContractError(f"{path}: no level_* rating columns")
            per_session: dict[str, list[int | None]] = {name: [] for name in columns}
            for row in rows:
                for name in columns:
                    value = row[name].strip()
                    # An empty cell is an unrated 10 s interval, so it forms no atom.
                    # The rest of the session is unaffected; atoms.py records the count.
                    per_session[name].append(None if not value else int(float(value)))
            result[f"sub-{path.stem}"] = per_session
        if not result:
            raise ContractError(f"no CLARE label files under {self.label_root}")
        return result


def _assert_uniform_timestamps(timestamps: np.ndarray, path: Path) -> None:
    """Require timestamps spaced at 1/256 s."""

    if timestamps.size < 2:
        raise ContractError(f"{path}: fewer than two samples")
    deltas = np.diff(timestamps)
    if not np.allclose(deltas, _SAMPLE_PERIOD, atol=1e-6):
        worst = int(np.argmax(np.abs(deltas - _SAMPLE_PERIOD)))
        raise ContractError(
            f"{path}: timestamp step {deltas[worst]:.8f} s at sample {worst + 1} "
            f"differs from the expected {_SAMPLE_PERIOD:.8f} s"
        )


def _count_data_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        total = sum(1 for line in handle if line.strip())
    if total < 2:
        raise ContractError(f"{path}: no data rows")
    return total - 1
