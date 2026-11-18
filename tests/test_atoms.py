"""Atom identity, boundaries, quality indicators and per-scenario validation."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import make_atom, synthetic_atoms

from cogloadbench.atoms import _longest_flat_run, _quality_indicators, validate_atoms
from cogloadbench.contracts import AtomRecord, AtomType, ConstructGroup, ContractError
from cogloadbench.datasets.base import make_atom_id, segment_bounds

QUALITY = {
    "robust_z_threshold": 8.0,
    "flatline_mad_ratio": 0.01,
    "high_corr_threshold": 0.995,
    "channel_collapse_fraction": 0.5,
}


def test_atom_ids_are_deterministic_and_never_derived_from_a_row_number():
    first = make_atom_id(
        dataset="stew",
        scenario="stew_condition2",
        subject_id="sub-01",
        session_id="",
        record_id="lo",
        start_sample=1280,
        end_sample=2560,
    )
    second = make_atom_id(
        dataset="stew",
        scenario="stew_condition2",
        subject_id="sub-01",
        session_id="",
        record_id="lo",
        start_sample=1280,
        end_sample=2560,
    )
    assert first == second
    assert "000001280-000002560" in first


def test_a_native_trial_is_addressed_by_its_trial_index():
    atom_id = make_atom_id(
        dataset="neuro2021",
        scenario="neuro_difficulty3",
        subject_id="sub-01",
        session_id="S1",
        record_id="MATBeasy",
        start_sample=0,
        end_sample=500,
        trial_index=148,
    )
    assert atom_id.endswith("trial00148")


def test_segment_bounds_drop_an_incomplete_tail():
    assert segment_bounds(5000, 1280) == [(0, 1280), (1280, 2560), (2560, 3840)]
    assert segment_bounds(1279, 1280) == []


def test_segment_bounds_respect_a_common_window_limit():
    # EEGMAT: 182 s of signal, but the frozen window keeps the first 60 s -> 6 atoms.
    assert len(segment_bounds(91_000, 5_000, limit=30_000)) == 6


def test_boundaries_are_half_open_and_must_increase():
    with pytest.raises(ContractError, match="end_sample"):
        make_atom(subject="sub-01", label=0, index=0, atom_samples=0)
    atom = make_atom(subject="sub-01", label=0, index=2)
    assert atom.n_samples == 2560
    assert atom.start_sample == 5120 and atom.end_sample == 7680


def test_a_native_trial_atom_must_carry_a_trial_index():
    with pytest.raises(ContractError, match="trial_index"):
        AtomRecord(
            atom_id="a",
            source_id="s",
            dataset="neuro2021",
            scenario="neuro_difficulty3",
            subject_id="sub-01",
            session_id="S1",
            record_id="MATBeasy",
            start_sample=0,
            end_sample=500,
            start_seconds=0.0,
            end_seconds=2.0,
            raw_label="MATBeasy",
            label=0,
            atom_type=AtomType.TRIAL_2S,
            construct_group=ConstructGroup.INDUCED_DIFFICULTY,
            label_record_confounded=True,
        )


def test_the_construct_and_record_flags_survive_a_csv_round_trip():
    atom = make_atom(subject="sub-01", label=1, index=0)
    restored = AtomRecord.from_row(atom.to_row())
    assert restored == atom
    assert restored.label_record_confounded is True
    assert restored.construct_group is ConstructGroup.INDUCED_DIFFICULTY


def test_quality_fields_round_trip_and_never_change_the_label():
    atom = make_atom(subject="sub-01", label=2, index=0)
    enriched = atom.with_quality(
        {
            "robust_outlier_fraction": 0.01,
            "max_flatline_seconds": 0.0,
            "high_corr_pair_fraction": 0.0,
            "channel_collapse_flag": False,
            "mad_zero_channel_count": 0,
        }
    )
    assert enriched.label == atom.label
    assert enriched.atom_id == atom.atom_id
    assert AtomRecord.from_row(enriched.to_row()) == enriched


def test_validate_atoms_rejects_a_duplicate_id(config):
    duplicate = synthetic_atoms(n_subjects=2)
    with pytest.raises(ContractError, match="duplicate atom_id"):
        validate_atoms([*duplicate, duplicate[0]], config, [])


def test_flatline_detection_counts_samples_in_the_longest_constant_run():
    signal = np.zeros((1, 20))
    signal[0] = np.arange(20, dtype=np.float64) * 10.0
    signal[0, 5:13] = 999.0  # 8 constant samples, so 7 zero differences
    record_mad = np.asarray([1.0])
    # The indicator is a duration, so it counts samples (differences + 1), not gaps.
    assert _longest_flat_run(signal, record_mad, 0.01) == 8


def test_a_varying_signal_reports_no_flat_run():
    signal = np.arange(40, dtype=np.float64).reshape(2, 20)
    assert _longest_flat_run(signal, np.asarray([1.0, 1.0]), 0.01) == 0


def test_identical_channels_raise_the_collapse_flag():
    base = np.random.default_rng(5).normal(size=256)
    duplicated = np.stack([base, base, base, base])
    quality = _quality_indicators(
        duplicated, record_mad=np.ones(4), sampling_rate=128.0, settings=QUALITY
    )
    assert quality["high_corr_pair_fraction"] == pytest.approx(1.0)
    assert quality["channel_collapse_flag"] is True


def test_independent_channels_do_not_raise_the_collapse_flag():
    independent = np.random.default_rng(6).normal(size=(4, 256))
    quality = _quality_indicators(
        independent, record_mad=np.ones(4), sampling_rate=128.0, settings=QUALITY
    )
    assert quality["high_corr_pair_fraction"] == pytest.approx(0.0)
    assert quality["channel_collapse_flag"] is False
    assert quality["mad_zero_channel_count"] == 0


def test_a_constant_channel_is_counted_but_not_removed():
    signal = np.random.default_rng(8).normal(size=(3, 256))
    signal[1] = 7.0
    quality = _quality_indicators(
        signal, record_mad=np.ones(3), sampling_rate=128.0, settings=QUALITY
    )
    assert quality["mad_zero_channel_count"] == 1
    assert np.isfinite(quality["robust_outlier_fraction"])
