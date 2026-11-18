"""Neuro2021: 61-channel 250 Hz epoched EEGLAB recordings.

Read labelled MATB tasks from S1/S2 in P<NN>/P<NN>/S<k>/eeg/. Exclude rest files
and the unlabelled S3 competition test set. Each native 2 s trial is one atom,
resampled and filtered independently."""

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
from .base import DatasetReader, make_atom_id, read_eeglab_set

_FILE_PATTERN = re.compile(
    r"^alldata_sbj(?P<subject>\d{2})_sess(?P<session>[12])_(?P<task>MATBeasy|MATBmed|MATBdiff)\.set$"
)
_SAMPLING_RATE = 250.0
_SAMPLES_PER_TRIAL = 500  # exactly 2.000 s
_LABELLED_SESSIONS = ("1", "2")

CHANNELS: tuple[str, ...] = (
    "Fp1", "Fz", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "CP5",
    "CP1", "Pz", "P3", "P7", "O1", "Oz", "O2", "P4", "P8", "CP6",
    "CP2", "FCz", "C4", "T8", "FT8", "FC6", "FC2", "F4", "F8", "Fp2",
    "AF7", "AF3", "AFz", "F1", "F5", "FT7", "FC3", "C1", "C5", "TP7",
    "CP3", "P1", "P5", "PO7", "PO3", "POz", "PO4", "PO8", "P6", "P2",
    "CPz", "CP4", "TP8", "C6", "C2", "FC4", "FT10", "F6", "AF8", "AF4",
    "F2",
)


class Neuro2021Reader(DatasetReader):
    dataset_id = "neuro2021"

    def discover_sources(self) -> list[SourceRecord]:
        import mne

        sources: list[SourceRecord] = []
        for path in sorted(self.raw_root.glob("P*/P*/S*/eeg/alldata_sbj*_sess*_MATB*.set")):
            match = _FILE_PATTERN.fullmatch(path.name)
            if match is None:
                continue
            session_number = match.group("session")
            if session_number not in _LABELLED_SESSIONS:
                continue
            subject_id = f"sub-{match.group('subject')}"
            session_id = f"S{session_number}"
            task = match.group("task")
            epochs = mne.io.read_epochs_eeglab(str(path), verbose="ERROR")
            sampling_rate = float(epochs.info["sfreq"])
            if sampling_rate != _SAMPLING_RATE:
                raise ContractError(f"{path}: {sampling_rate} Hz, expected {_SAMPLING_RATE} Hz")
            missing = [name for name in CHANNELS if name not in epochs.ch_names]
            if missing:
                raise ContractError(f"{path}: missing channels {missing}")
            n_trials = len(epochs)
            samples_per_trial = int(epochs.get_data(copy=False).shape[-1])
            if samples_per_trial != _SAMPLES_PER_TRIAL:
                raise ContractError(
                    f"{path}: {samples_per_trial} samples per trial, expected "
                    f"{_SAMPLES_PER_TRIAL}"
                )
            sources.append(
                SourceRecord(
                    source_id=f"neuro2021::{subject_id}::{session_id}::{task}",
                    dataset=self.dataset_id,
                    subject_id=subject_id,
                    session_id=session_id,
                    record_id=task,
                    source_type="eeglab_epochs",
                    source_path=self.relative_path(path),
                    source_sha256=sha256_file(path),
                    original_fs=sampling_rate,
                    n_channels=len(CHANNELS),
                    channel_names=CHANNELS,
                    data_layout=DataLayout.EPOCHED,
                    amplitude_unit="uV",
                    reference_scheme="average",
                    n_trials=n_trials,
                    samples_per_trial=samples_per_trial,
                    trial_duration_seconds=samples_per_trial / sampling_rate,
                    record_label=task,
                )
            )
        if not sources:
            raise ContractError(
                f"no labelled Neuro2021 MATB .set files found under {self.raw_root}"
            )
        return sources

    def load_container(self, source: SourceRecord) -> SignalContainer:
        path = self.absolute_path(source)
        data, sampling_rate, layout = read_eeglab_set(path, CHANNELS)
        if layout is not DataLayout.EPOCHED:
            raise ContractError(f"{source.source_id}: expected an epoched EEGLAB container")
        return SignalContainer(
            source_id=source.source_id,
            data=data,
            layout=DataLayout.EPOCHED,
            sampling_rate_hz=sampling_rate,
            channel_names=CHANNELS,
            amplitude_unit="uV",
        )

    def build_atoms(self, source: SourceRecord, scenario: ScenarioConfig) -> list[AtomRecord]:
        if scenario.scenario_id != "neuro_difficulty3":
            raise ContractError(f"Neuro2021 does not define scenario {scenario.scenario_id!r}")
        raw_label = source.record_label
        if raw_label not in scenario.label_mapping:
            raise ContractError(f"{source.source_id}: unmapped task {raw_label!r}")
        label = scenario.label_mapping[raw_label]
        samples = int(source.samples_per_trial or 0)
        return [
            AtomRecord(
                atom_id=make_atom_id(
                    dataset=self.dataset_id,
                    scenario=scenario.scenario_id,
                    subject_id=source.subject_id,
                    session_id=source.session_id,
                    record_id=source.record_id,
                    start_sample=0,
                    end_sample=samples,
                    trial_index=trial_index,
                ),
                source_id=source.source_id,
                dataset=self.dataset_id,
                scenario=scenario.scenario_id,
                subject_id=source.subject_id,
                session_id=source.session_id,
                record_id=source.record_id,
                trial_index=trial_index,
                start_sample=0,
                end_sample=samples,
                start_seconds=0.0,
                end_seconds=samples / _SAMPLING_RATE,
                raw_label=raw_label,
                label=label,
                atom_type=AtomType.TRIAL_2S,
                construct_group=scenario.construct_group,
                label_record_confounded=scenario.label_record_confounded,
            )
            for trial_index in range(int(source.n_trials or 0))
        ]
