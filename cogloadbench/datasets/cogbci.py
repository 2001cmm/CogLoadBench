"""COG-BCI: continuous 500 Hz EEGLAB recordings with three sessions.

Read sub-XX/ses-SX/eeg/<task>.set using the 62 common EEG channels. Exclude ECG1
and Cz, which is absent in subjects 01–09. Form complete 10 s atoms with task labels."""

from __future__ import annotations

import re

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
from .base import DatasetReader, make_atom_id, read_eeglab_set, segment_bounds

_SUBJECT_PATTERN = re.compile(r"^sub-(?P<subject>\d{2})$")
_SESSION_PATTERN = re.compile(r"^ses-(?P<session>S\d)$")
_SAMPLING_RATE = 500.0
_ATOM_SAMPLES = 5_000  # 10 s at 500 Hz

_SCENARIO_TASKS = {
    "cog_matb3": ("MATBeasy", "MATBmed", "MATBdiff"),
    "cog_nback3": ("zeroBACK", "oneBACK", "twoBACK"),
}
_ALL_TASKS = tuple(task for tasks in _SCENARIO_TASKS.values() for task in tasks)

CHANNELS: tuple[str, ...] = (
    "Fp1", "Fz", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "CP5",
    "CP1", "Pz", "P3", "P7", "O1", "Oz", "O2", "P4", "P8", "CP6",
    "TP10", "CP2", "FCz", "C4", "T8", "FT8", "FC6", "FC2", "F4", "F8",
    "Fp2", "AF7", "AF3", "AFz", "F1", "F5", "FT7", "FC3", "C1", "C5",
    "TP7", "CP3", "P1", "P5", "PO7", "PO3", "POz", "PO4", "PO8", "P6",
    "P2", "CPz", "CP4", "TP8", "C6", "C2", "FC4", "FT10", "F6", "AF8",
    "AF4", "F2",
)


class CogBciReader(DatasetReader):
    dataset_id = "cogbci"

    def discover_sources(self) -> list[SourceRecord]:
        import mne

        sources: list[SourceRecord] = []
        for subject_dir in sorted(self.raw_root.iterdir()):
            subject_match = _SUBJECT_PATTERN.fullmatch(subject_dir.name)
            if subject_match is None or not subject_dir.is_dir():
                continue
            subject_id = subject_dir.name
            for session_dir in sorted(subject_dir.iterdir()):
                session_match = _SESSION_PATTERN.fullmatch(session_dir.name)
                if session_match is None or not session_dir.is_dir():
                    continue
                session_id = session_match.group("session")
                for task in _ALL_TASKS:
                    path = session_dir / "eeg" / f"{task}.set"
                    if not path.is_file():
                        continue
                    # Header only: montage and length checks must not preload 500 Hz
                    # continuous data for 29 subjects x 3 sessions x 6 tasks.
                    raw = mne.io.read_raw_eeglab(str(path), preload=False, verbose="ERROR")
                    sampling_rate = float(raw.info["sfreq"])
                    if sampling_rate != _SAMPLING_RATE:
                        raise ContractError(
                            f"{path}: {sampling_rate} Hz, expected {_SAMPLING_RATE} Hz"
                        )
                    missing = [name for name in CHANNELS if name not in raw.ch_names]
                    if missing:
                        raise ContractError(f"{path}: missing stable channels {missing}")
                    n_samples = int(raw.n_times)
                    sources.append(
                        SourceRecord(
                            source_id=f"cogbci::{subject_id}::{session_id}::{task}",
                            dataset=self.dataset_id,
                            subject_id=subject_id,
                            session_id=session_id,
                            record_id=task,
                            source_type="eeglab_continuous",
                            source_path=self.relative_path(path),
                            source_sha256=sha256_file(path),
                            original_fs=sampling_rate,
                            n_channels=len(CHANNELS),
                            channel_names=CHANNELS,
                            data_layout=DataLayout.CONTINUOUS,
                            amplitude_unit="uV",
                            reference_scheme="common",
                            n_samples=n_samples,
                            duration_seconds=n_samples / sampling_rate,
                            record_label=task,
                        )
                    )
        if not sources:
            raise ContractError(f"no COG-BCI .set records found under {self.raw_root}")
        return sources

    def load_container(self, source: SourceRecord) -> SignalContainer:
        path = self.absolute_path(source)
        data, sampling_rate, layout = read_eeglab_set(path, CHANNELS)
        if layout is not DataLayout.CONTINUOUS:
            raise ContractError(f"{source.source_id}: expected a continuous EEGLAB record")
        return SignalContainer(
            source_id=source.source_id,
            data=data,
            layout=DataLayout.CONTINUOUS,
            sampling_rate_hz=sampling_rate,
            channel_names=CHANNELS,
            amplitude_unit="uV",
        )

    def build_atoms(self, source: SourceRecord, scenario: ScenarioConfig) -> list[AtomRecord]:
        tasks = _SCENARIO_TASKS.get(scenario.scenario_id)
        if tasks is None:
            raise ContractError(f"COG-BCI does not define scenario {scenario.scenario_id!r}")
        if source.record_label not in tasks:
            return []  # the other task family of the same session
        raw_label = source.record_label
        if raw_label not in scenario.label_mapping:
            raise ContractError(f"{source.source_id}: unmapped task {raw_label!r}")
        label = scenario.label_mapping[raw_label]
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
            for start, end in segment_bounds(int(source.n_samples or 0), _ATOM_SAMPLES)
        ]
