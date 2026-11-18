"""Source manifest contracts."""

from __future__ import annotations

import pytest

from cogloadbench.contracts import ContractError, DataLayout, SourceRecord


def _continuous(**overrides) -> SourceRecord:
    values = {
        "source_id": "stew::sub-01::lo",
        "dataset": "stew",
        "subject_id": "sub-01",
        "session_id": "",
        "record_id": "lo",
        "source_type": "task_record",
        "source_path": "sub01_lo.txt",
        "source_sha256": "0" * 64,
        "original_fs": 128.0,
        "n_channels": 2,
        "channel_names": ("AF3", "F7"),
        "data_layout": DataLayout.CONTINUOUS,
        "amplitude_unit": "release_native_amplitude",
        "reference_scheme": "vendor_fixed_emotiv",
        "n_samples": 19_200,
        "duration_seconds": 150.0,
    }
    values.update(overrides)
    return SourceRecord(**values)


def test_source_path_must_be_relative_to_the_dataset_root():
    with pytest.raises(ContractError, match="relative"):
        _continuous(source_path="D:/raw/stew/sub01_lo.txt")
    with pytest.raises(ContractError, match="relative"):
        _continuous(source_path="/raw/sub01_lo.txt")


def test_channel_names_must_match_the_declared_count_and_be_unique():
    with pytest.raises(ContractError, match="n_channels"):
        _continuous(n_channels=3)
    with pytest.raises(ContractError, match="unique"):
        _continuous(channel_names=("AF3", "AF3"))


def test_an_excluded_source_must_state_why():
    with pytest.raises(ContractError, match="exclusion_reason"):
        _continuous(status="excluded")
    excluded = _continuous(status="excluded", exclusion_reason="no label file")
    assert excluded.to_row()["exclusion_reason"] == "no label file"


def test_a_continuous_source_reports_duration_and_no_trial_count():
    record = _continuous()
    row = record.to_row()
    assert row["n_samples"] == 19_200
    assert row["n_trials"] == ""
    with pytest.raises(ContractError, match="n_trials"):
        _continuous(n_trials=149)


def test_an_epoch_container_never_reports_a_continuous_duration():
    """Trial count times trial length is not a recording duration."""

    epoched = SourceRecord(
        source_id="neuro2021::sub-01::S1::MATBeasy",
        dataset="neuro2021",
        subject_id="sub-01",
        session_id="S1",
        record_id="MATBeasy",
        source_type="eeglab_epochs",
        source_path="P01/P01/S1/eeg/alldata_sbj01_sess1_MATBeasy.set",
        source_sha256="1" * 64,
        original_fs=250.0,
        n_channels=2,
        channel_names=("Fp1", "Fz"),
        data_layout=DataLayout.EPOCHED,
        amplitude_unit="uV",
        reference_scheme="average",
        n_trials=149,
        samples_per_trial=500,
        trial_duration_seconds=2.0,
    )
    assert epoched.to_row()["n_samples"] == ""
    assert epoched.to_row()["duration_seconds"] == ""

    with pytest.raises(ContractError, match="not a recording duration"):
        SourceRecord(
            source_id="x",
            dataset="neuro2021",
            subject_id="sub-01",
            session_id="S1",
            record_id="MATBeasy",
            source_type="eeglab_epochs",
            source_path="a.set",
            source_sha256="1" * 64,
            original_fs=250.0,
            n_channels=2,
            channel_names=("Fp1", "Fz"),
            data_layout=DataLayout.EPOCHED,
            amplitude_unit="uV",
            reference_scheme="average",
            n_trials=149,
            samples_per_trial=500,
            trial_duration_seconds=2.0,
            n_samples=149 * 500,
        )


def test_channel_names_round_trip_as_a_json_array():
    row = _continuous().to_row()
    assert row["channel_names"] == '["AF3","F7"]'
    assert row["data_layout"] == "continuous_ct"
