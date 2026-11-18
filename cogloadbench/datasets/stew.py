"""STEW: 14-channel Emotiv text records at a native 128 Hz.

Each subject contributes one ``lo`` and one ``hi`` task record. ``STEW-Condition2`` uses
the condition itself; ``STEW-Rating2`` uses the record-level subjective rating binned as
1-3 -> low and 4-9 -> high, which every 10 s atom of that record inherits unchanged."""

from __future__ import annotations

import re
from functools import cached_property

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
from .base import DatasetReader, make_atom_id, segment_bounds

_FILE_PATTERN = re.compile(r"^sub(?P<subject>\d{2})_(?P<condition>lo|hi)\.txt$")
_SAMPLING_RATE = 128.0
_ATOM_SAMPLES = 1280  # 10 s at 128 Hz


class StewReader(DatasetReader):
    dataset_id = "stew"

    def discover_sources(self) -> list[SourceRecord]:
        sources: list[SourceRecord] = []
        channels = _CHANNELS
        for path in sorted(self.raw_root.glob("sub??_*.txt")):
            match = _FILE_PATTERN.fullmatch(path.name)
            if match is None:
                continue
            subject_id = f"sub-{match.group('subject')}"
            condition = match.group("condition")
            n_rows, n_columns = _text_shape(path)
            if n_columns != len(channels):
                raise ContractError(
                    f"{path}: {n_columns} columns, expected {len(channels)} EEG channels"
                )
            sources.append(
                SourceRecord(
                    source_id=f"stew::{subject_id}::{condition}",
                    dataset=self.dataset_id,
                    subject_id=subject_id,
                    session_id="",
                    record_id=condition,
                    source_type="task_record",
                    source_path=self.relative_path(path),
                    source_sha256=sha256_file(path),
                    original_fs=_SAMPLING_RATE,
                    n_channels=len(channels),
                    channel_names=channels,
                    data_layout=DataLayout.CONTINUOUS,
                    amplitude_unit="release_native_amplitude",
                    reference_scheme="vendor_fixed_emotiv",
                    n_samples=n_rows,
                    duration_seconds=n_rows / _SAMPLING_RATE,
                    record_label=condition,
                )
            )
        if not sources:
            raise ContractError(f"no STEW records found under {self.raw_root}")
        return sources

    def load_container(self, source: SourceRecord) -> SignalContainer:
        path = self.absolute_path(source)
        values = np.loadtxt(path, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != source.n_channels:
            raise ContractError(f"{source.source_id}: unexpected shape {values.shape}")
        return SignalContainer(
            source_id=source.source_id,
            data=np.ascontiguousarray(values.T),
            layout=DataLayout.CONTINUOUS,
            sampling_rate_hz=_SAMPLING_RATE,
            channel_names=source.channel_names,
            amplitude_unit=source.amplitude_unit,
        )

    def build_atoms(self, source: SourceRecord, scenario: ScenarioConfig) -> list[AtomRecord]:
        condition = source.record_label
        if scenario.scenario_id == "stew_condition2":
            raw_label = condition
        elif scenario.scenario_id == "stew_rating2":
            rating = self._ratings.get((source.subject_id, condition))
            if rating is None:
                # 3 of the 48 recorded subjects have no ratings row. They are dropped
                # from this scenario only, with the reason recorded by manifest.py.
                return []
            raw_label = str(rating)
        else:
            raise ContractError(f"STEW does not define scenario {scenario.scenario_id!r}")
        if raw_label not in scenario.label_mapping:
            raise ContractError(
                f"{source.source_id}: raw label {raw_label!r} is not in the "
                f"{scenario.scenario_id} label mapping"
            )
        label = scenario.label_mapping[raw_label]
        atoms: list[AtomRecord] = []
        for start, end in segment_bounds(int(source.n_samples or 0), _ATOM_SAMPLES):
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
                    label=label,
                    atom_type=AtomType.STATIC_10S,
                    construct_group=scenario.construct_group,
                    label_record_confounded=scenario.label_record_confounded,
                )
            )
        return atoms

    @cached_property
    def _ratings(self) -> dict[tuple[str, str], int]:
        """Parse ``ratings.txt`` as ``subject, rest_rating, test_rating``.

        The rest column belongs to the ``lo`` recording and the test column to the
        ``hi`` recording. Cached because every source of this scenario needs it.
        """

        path = self.raw_root / "ratings.txt"
        if not path.is_file():
            raise ContractError(f"stew_rating2 requires the release ratings file: {path}")
        ratings: dict[tuple[str, str], int] = {}
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                fields = [field.strip() for field in line.split(",")]
                if len(fields) != 3:
                    raise ContractError(f"{path}:{line_number}: expected 3 comma-separated fields")
                try:
                    subject_number = int(fields[0])
                    per_condition = {"lo": int(fields[1]), "hi": int(fields[2])}
                except ValueError as exc:
                    raise ContractError(f"{path}:{line_number}: non-integer value") from exc
                subject_id = f"sub-{subject_number:02d}"
                for condition, rating in per_condition.items():
                    if not 1 <= rating <= 9:
                        raise ContractError(
                            f"{path}:{line_number}: rating {rating} outside the 1-9 scale"
                        )
                    key = (subject_id, condition)
                    if key in ratings:
                        raise ContractError(f"{path}: duplicate rating row for {subject_id}")
                    ratings[key] = rating
        if not ratings:
            raise ContractError(f"{path}: no usable rating rows")
        return ratings


_CHANNELS: tuple[str, ...] = (
    "AF3",
    "F7",
    "F3",
    "FC5",
    "T7",
    "P7",
    "O1",
    "O2",
    "P8",
    "T8",
    "FC6",
    "F4",
    "F8",
    "AF4",
)


def _text_shape(path) -> tuple[int, int]:
    """Count rows and columns without holding the whole record in memory."""

    row_count = 0
    column_count: int | None = None
    with path.open("r", encoding="utf-8") as handle:
        for row_count, line in enumerate(handle, start=1):
            fields = line.split()
            if not fields:
                raise ContractError(f"{path}:{row_count}: blank row")
            if column_count is None:
                column_count = len(fields)
            elif len(fields) != column_count:
                raise ContractError(f"{path}:{row_count}: inconsistent column count")
    if row_count == 0 or column_count is None:
        raise ContractError(f"{path}: empty record")
    return row_count, column_count
