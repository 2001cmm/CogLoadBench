"""CL-Drive: Muse four-channel driving records at a native 256 Hz.

Each subject drives nine difficulty levels. ``eeg_data_level_<L>.csv`` is the task
record for level ``L``; the ``eeg_baseline_level_<L>.csv`` files are pre-task baselines
and carry no cognitive-load label, so they are not indexed.

``Labels/Labels/<subject>.csv`` holds one row per completed 10 s interval with columns
``time, lvl_1 ... lvl_9``; ``time`` counts 10, 20, ... seconds from the start of the
record. The two scenarios read the same signals but different labels:

* ``cldrive_rating3``  - the per-interval subjective rating, so the label varies inside
  one record (``label_record_confounded = false``).
* ``cldrive_difficulty3`` - the driving level of the record itself, inherited unchanged
  by every atom of that record."""

from __future__ import annotations

import csv
import re
from functools import cached_property
from pathlib import Path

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

_RECORD_PATTERN = re.compile(r"^eeg_data_level_(?P<level>[1-9])\.csv$")
_SAMPLING_RATE = 256.0
_ATOM_SECONDS = 10
_ATOM_SAMPLES = int(_SAMPLING_RATE * _ATOM_SECONDS)  # 2560
_CHANNELS: tuple[str, ...] = ("TP9", "AF7", "AF8", "TP10")


class ClDriveReader(DatasetReader):
    dataset_id = "cldrive"

    @property
    def eeg_root(self) -> Path:
        return self.raw_root / "EEG" / "EEG"

    @property
    def label_root(self) -> Path:
        return self.raw_root / "Labels" / "Labels"

    def discover_sources(self) -> list[SourceRecord]:
        if not self.eeg_root.is_dir():
            raise ContractError(f"CL-Drive EEG directory not found: {self.eeg_root}")
        sources: list[SourceRecord] = []
        for subject_dir in sorted(path for path in self.eeg_root.iterdir() if path.is_dir()):
            subject_number = subject_dir.name
            subject_id = f"sub-{subject_number}"
            label_path = self.label_root / f"{subject_number}.csv"
            has_labels = label_path.is_file()
            for path in sorted(subject_dir.glob("eeg_data_level_?.csv")):
                match = _RECORD_PATTERN.fullmatch(path.name)
                if match is None:
                    continue
                level = match.group("level")
                n_rows = _count_data_rows(path)
                common = {
                    "source_id": f"cldrive::{subject_id}::level_{level}",
                    "dataset": self.dataset_id,
                    "subject_id": subject_id,
                    "session_id": "",
                    "record_id": f"level_{level}",
                    "source_type": "task_record",
                    "source_path": self.relative_path(path),
                    "source_sha256": sha256_file(path),
                    "annotation_path": (
                        self.relative_path(label_path) if has_labels else ""
                    ),
                    "original_fs": _SAMPLING_RATE,
                    "n_channels": len(_CHANNELS),
                    "channel_names": _CHANNELS,
                    "data_layout": DataLayout.CONTINUOUS,
                    "amplitude_unit": "release_native_amplitude",
                    "reference_scheme": "vendor_fixed_muse",
                    "record_label": level,
                }
                if not has_labels:
                    sources.append(
                        SourceRecord(
                            **common,
                            status="excluded",
                            exclusion_reason=(
                                f"no label file {label_path.name}; the record carries no "
                                "cognitive-load label"
                            ),
                        )
                    )
                    continue
                sources.append(
                    SourceRecord(
                        **common,
                        n_samples=n_rows,
                        duration_seconds=n_rows / _SAMPLING_RATE,
                    )
                )
        if not sources:
            raise ContractError(f"no CL-Drive task records found under {self.eeg_root}")
        return sources

    def load_container(self, source: SourceRecord) -> SignalContainer:
        path = self.absolute_path(source)
        _timestamps, data = read_muse_csv(path, _CHANNELS)
        return SignalContainer(
            source_id=source.source_id,
            data=data,
            layout=DataLayout.CONTINUOUS,
            sampling_rate_hz=_SAMPLING_RATE,
            channel_names=_CHANNELS,
            amplitude_unit=source.amplitude_unit,
        )

    def build_atoms(self, source: SourceRecord, scenario: ScenarioConfig) -> list[AtomRecord]:
        if scenario.scenario_id not in {"cldrive_rating3", "cldrive_difficulty3"}:
            raise ContractError(f"CL-Drive does not define scenario {scenario.scenario_id!r}")
        level = source.record_label
        ratings = self._labels[source.subject_id][f"lvl_{level}"]
        n_complete = int(source.n_samples or 0) // _ATOM_SAMPLES
        if scenario.scenario_id == "cldrive_rating3":
            # The label varies inside the record, so an atom needs its own rating row.
            n_atoms = min(n_complete, len(ratings))
            atom_type = AtomType.DYNAMIC_10S
        else:
            # The label is the record's own difficulty level, so the record length alone
            # bounds the atoms.
            n_atoms = n_complete
            atom_type = AtomType.STATIC_10S
        skipped = 0
        atoms: list[AtomRecord] = []
        for index in range(n_atoms):
            start = index * _ATOM_SAMPLES
            end = start + _ATOM_SAMPLES
            if scenario.scenario_id == "cldrive_rating3":
                if ratings[index] is None:
                    skipped += 1
                    continue
                raw_label = str(ratings[index])
            else:
                raw_label = level
            if raw_label not in scenario.label_mapping:
                raise ContractError(
                    f"{source.source_id}: raw label {raw_label!r} is not in the "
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
                    atom_type=atom_type,
                    construct_group=scenario.construct_group,
                    label_record_confounded=scenario.label_record_confounded,
                )
            )
        if skipped:
            self.record_issue(
                "cldrive_unrated_interval",
                f"{skipped} of {n_atoms} intervals carry no rating and form no atom",
                source_id=source.source_id,
                scenario=scenario.scenario_id,
                subject_id=source.subject_id,
                record_id=source.record_id,
            )
        return atoms

    @cached_property
    def _labels(self) -> dict[str, dict[str, list[int | None]]]:
        """``{subject_id: {'lvl_1': [rating or None per 10 s interval], ...}}``."""

        result: dict[str, dict[str, list[int | None]]] = {}
        for path in sorted(self.label_root.glob("*.csv")):
            subject_id = f"sub-{path.stem}"
            with path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if not rows:
                raise ContractError(f"{path}: no label rows")
            columns = [f"lvl_{level}" for level in range(1, 10)]
            missing = [name for name in ("time", *columns) if name not in rows[0]]
            if missing:
                raise ContractError(f"{path}: missing label columns {missing}")
            per_level: dict[str, list[int | None]] = {name: [] for name in columns}
            for index, row in enumerate(rows):
                expected_time = (index + 1) * _ATOM_SECONDS
                if int(float(row["time"])) != expected_time:
                    raise ContractError(
                        f"{path} row {index + 1}: time is {row['time']}, expected "
                        f"{expected_time} s; the label grid must be a strict 10 s series"
                    )
                for name in columns:
                    value = row[name].strip()
                    # An empty cell means that 10 s interval carries no rating. In this
                    # release whole columns are empty, which is how the file records a
                    # level the participant never drove.
                    per_level[name].append(None if not value else int(float(value)))
            result[subject_id] = per_level
        if not result:
            raise ContractError(f"no CL-Drive label files under {self.label_root}")
        return result


def _count_data_rows(path: Path) -> int:
    """Count CSV data rows (excluding the header) without loading the signal."""

    with path.open("r", encoding="utf-8", newline="") as handle:
        total = sum(1 for line in handle if line.strip())
    if total < 2:
        raise ContractError(f"{path}: no data rows")
    return total - 1

