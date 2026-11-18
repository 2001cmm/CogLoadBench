"""EEGMAT: 19-channel 500 Hz EDF rest/arithmetic recordings.

Use the first 60 s of each record. Rename T3/T4/T5/T6 to T7/T8/P7/P8 and exclude
the A2-A1 reference trace and ECG channel."""

from __future__ import annotations

import re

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

_FILE_PATTERN = re.compile(r"^Subject(?P<subject>\d{2})_(?P<condition>[12])\.edf$")
_SAMPLING_RATE = 500.0
_ATOM_SAMPLES = 5_000  # 10 s at 500 Hz
_COMMON_WINDOW_SAMPLES = 30_000  # [0, 60) s
_CONDITION_LABELS = {"1": "rest", "2": "math"}

# Release name -> unified montage name, in the order the unified montage declares.
_LEGACY_RENAME = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
_NON_EEG = {"A2-A1", "ECG"}


class EegMatReader(DatasetReader):
    dataset_id = "eegmat"

    def discover_sources(self) -> list[SourceRecord]:
        import mne

        sources: list[SourceRecord] = []
        for path in sorted(self.raw_root.glob("Subject??_?.edf")):
            match = _FILE_PATTERN.fullmatch(path.name)
            if match is None:
                continue
            subject_id = f"sub-{match.group('subject')}"
            condition = _CONDITION_LABELS[match.group("condition")]
            # Header only: never preload 36 x 2 full recordings just to index them.
            raw = mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR")
            sampling_rate = float(raw.info["sfreq"])
            if sampling_rate != _SAMPLING_RATE:
                raise ContractError(
                    f"{path}: {sampling_rate} Hz, expected the release rate {_SAMPLING_RATE} Hz"
                )
            channels = _select_channels(raw.ch_names, path)
            n_samples = int(raw.n_times)
            if n_samples < _COMMON_WINDOW_SAMPLES:
                raise ContractError(
                    f"{path}: {n_samples / sampling_rate:.1f} s is shorter than the frozen "
                    "60 s common window"
                )
            sources.append(
                SourceRecord(
                    source_id=f"eegmat::{subject_id}::{condition}",
                    dataset=self.dataset_id,
                    subject_id=subject_id,
                    session_id="",
                    record_id=condition,
                    source_type="edf_record",
                    source_path=self.relative_path(path),
                    source_sha256=sha256_file(path),
                    original_fs=sampling_rate,
                    n_channels=len(channels),
                    channel_names=channels,
                    data_layout=DataLayout.CONTINUOUS,
                    amplitude_unit="uV",
                    reference_scheme="linked_ears",
                    n_samples=n_samples,
                    duration_seconds=n_samples / sampling_rate,
                    record_label=condition,
                )
            )
        if not sources:
            raise ContractError(f"no EEGMAT EDF records found under {self.raw_root}")
        return sources

    def load_container(self, source: SourceRecord) -> SignalContainer:
        import mne

        path = self.absolute_path(source)
        raw = mne.io.read_raw_edf(str(path), preload=True, verbose="ERROR")
        names = {_normalize(name): name for name in raw.ch_names}
        picks = [names[channel] for channel in source.channel_names]
        raw.pick(picks)
        data = np.asarray(raw.get_data(), dtype=np.float64) * 1e6
        return SignalContainer(
            source_id=source.source_id,
            data=np.ascontiguousarray(data),
            layout=DataLayout.CONTINUOUS,
            sampling_rate_hz=float(raw.info["sfreq"]),
            channel_names=source.channel_names,
            amplitude_unit="uV",
        )

    def build_atoms(self, source: SourceRecord, scenario: ScenarioConfig) -> list[AtomRecord]:
        if scenario.scenario_id != "eegmat_rest_math2":
            raise ContractError(f"EEGMAT does not define scenario {scenario.scenario_id!r}")
        raw_label = source.record_label
        if raw_label not in scenario.label_mapping:
            raise ContractError(f"{source.source_id}: unmapped raw label {raw_label!r}")
        label = scenario.label_mapping[raw_label]
        bounds = segment_bounds(
            int(source.n_samples or 0), _ATOM_SAMPLES, limit=_COMMON_WINDOW_SAMPLES
        )
        if len(bounds) != 6:
            raise ContractError(
                f"{source.source_id}: the 60 s window must yield exactly 6 atoms, got {len(bounds)}"
            )
        return [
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
            for start, end in bounds
        ]


def _normalize(name: str) -> str:
    """``'EEG T3'`` -> ``'T7'``: strip the modality prefix and apply the legacy rename."""

    cleaned = name.strip()
    for prefix in ("EEG ", "ECG "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    cleaned = cleaned.strip()
    return _LEGACY_RENAME.get(cleaned, cleaned)


def _select_channels(names: list[str], path) -> tuple[str, ...]:
    normalized = [_normalize(name) for name in names]
    if len(set(normalized)) != len(normalized):
        raise ContractError(f"{path}: channel names collide after the legacy rename")
    selected = tuple(name for name in normalized if name not in _NON_EEG)
    if len(selected) != 19:
        raise ContractError(
            f"{path}: {len(selected)} EEG channels after dropping {sorted(_NON_EEG)}, expected 19"
        )
    return selected
