"""Signal processing: exact lengths, band shapes and train-only standardization."""

from __future__ import annotations

import numpy as np
import pytest

from cogloadbench.contracts import ContractError
from cogloadbench.features import (
    apply_broadband,
    apply_filter_bank,
    apply_standardizer,
    band_log_variance,
    fit_standardizer,
    resample_ratio,
    resample_signal,
    window_atom,
)

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


@pytest.mark.parametrize(
    ("original_fs", "expected"),
    [(256.0, (1, 2)), (500.0, (32, 125)), (250.0, (64, 125)), (128.0, (1, 1))],
)
def test_resample_ratios_match_the_frozen_table(original_fs, expected):
    assert resample_ratio(original_fs, 128.0) == expected


@pytest.mark.parametrize(
    ("original_fs", "native_points", "expected_points"),
    [
        (256.0, 2560, 1280),  # CL-Drive / CLARE 10 s atom
        (500.0, 5000, 1280),  # COG-BCI / EEGMAT 10 s atom
        (128.0, 1280, 1280),  # STEW is already at the target rate
        (250.0, 500, 256),    # one native Neuro2021 2 s trial
    ],
)
def test_one_atom_resamples_to_the_exact_expected_length(
    original_fs, native_points, expected_points
):
    signal = np.random.default_rng(2025).normal(size=(4, native_points))
    resampled = resample_signal(
        signal, original_fs, 128.0, expected_points=expected_points
    )
    assert resampled.shape == (4, expected_points)


def test_a_wrong_length_is_an_error_rather_than_a_truncation():
    signal = np.zeros((4, 2560))
    with pytest.raises(ContractError, match="expected"):
        resample_signal(signal, 256.0, 128.0, expected_points=999)


def test_broadband_and_filter_bank_shapes():
    atom = np.random.default_rng(1).normal(size=(14, 1280))
    wide = apply_broadband(atom, 1.0, 45.0, 4, sampling_rate=128.0)
    banded = apply_filter_bank(atom, BANDS, 4, sampling_rate=128.0)
    assert wide.shape == (14, 1280)
    assert banded.shape == (5, 14, 1280)
    assert np.isfinite(wide).all() and np.isfinite(banded).all()


def test_a_ten_second_atom_cuts_into_exactly_five_windows():
    assert window_atom(np.zeros((14, 1280)), 256).shape == (5, 14, 256)
    assert window_atom(np.zeros((5, 14, 1280)), 256).shape == (5, 5, 14, 256)


def test_a_native_trial_yields_exactly_one_window():
    assert window_atom(np.zeros((61, 256)), 256).shape == (1, 61, 256)


def test_an_incomplete_tail_window_can_never_be_produced():
    with pytest.raises(ContractError, match="whole number"):
        window_atom(np.zeros((14, 1300)), 256)


def test_windowing_preserves_sample_order():
    atom = np.arange(2 * 512, dtype=np.float64).reshape(2, 512)
    windows = window_atom(atom, 256)
    assert np.array_equal(windows[0, 0], atom[0, :256])
    assert np.array_equal(windows[1, 0], atom[0, 256:])


def test_standardizer_is_fitted_on_train_only_and_merely_applied_elsewhere():
    generator = np.random.default_rng(7)
    train = generator.normal(loc=5.0, scale=2.0, size=(40, 4, 256))
    test = generator.normal(loc=50.0, scale=9.0, size=(10, 4, 256))

    mean, std = fit_standardizer(train)
    standardized_train = apply_standardizer(train, mean, std)
    standardized_test = apply_standardizer(test, mean, std)

    assert standardized_train.mean() == pytest.approx(0.0, abs=1e-5)
    assert standardized_train.std() == pytest.approx(1.0, abs=1e-2)
    # The test role keeps the shift the training statistics could not know about.
    assert abs(standardized_test.mean()) > 5.0


def test_a_flat_channel_passes_through_instead_of_exploding():
    train = np.zeros((10, 3, 256))
    mean, std = fit_standardizer(train)
    assert np.all(std == 1.0)
    assert np.isfinite(apply_standardizer(train, mean, std)).all()


def test_band_log_variance_flattens_bands_times_channels():
    features = band_log_variance(np.random.default_rng(3).normal(size=(8, 5, 14, 256)))
    assert features.shape == (8, 70)
    assert np.isfinite(features).all()


def test_band_log_variance_is_deterministic():
    data = np.random.default_rng(11).normal(size=(4, 5, 4, 256))
    assert np.array_equal(band_log_variance(data), band_log_variance(data))


def test_standardizing_never_promotes_a_large_array_to_float64():
    """A float64 statistic would promote the whole array first.

    For a 62-channel filter-bank P1 fold that temporary is about 15 GB, which is what
    made COG-BCI's Poly-SVM folds fail with MemoryError.
    """

    x = np.zeros((4, 5, 62, 256), dtype=np.float32)
    mean = np.zeros((1, 5, 62, 1), dtype=np.float64)
    std = np.ones((1, 5, 62, 1), dtype=np.float64)

    out = apply_standardizer(x, mean, std)
    assert out.dtype == np.float32
    assert mean.dtype == np.float64  # the caller's statistics are left untouched
