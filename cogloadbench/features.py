"""Shared signal processing.

For each atom: remove channel DC, resample, filter, then cut windows. Padding uses
only the current atom. These transforms are independent of labels and split roles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

from .contracts import ContractError


def resample_ratio(original_fs: float, target_fs: float) -> tuple[int, int]:
    """Return the exact integer up/down ratio for a sample-rate pair."""

    ratio = Fraction(target_fs / original_fs).limit_denominator(10_000)
    if abs(float(ratio) * original_fs - target_fs) > 1e-9:
        raise ContractError(
            f"no exact integer ratio maps {original_fs} Hz to {target_fs} Hz"
        )
    return ratio.numerator, ratio.denominator


def remove_channel_dc(signal: np.ndarray) -> np.ndarray:
    """Subtract each channel mean before resampling.
    
    This reduces boundary transients caused by zero padding a signal with a DC offset."""

    if signal.ndim != 2:
        raise ContractError(f"remove_channel_dc expects [channels, samples], got {signal.shape}")
    centred = np.asarray(signal, dtype=np.float64) - np.mean(
        signal, axis=1, keepdims=True, dtype=np.float64
    )
    if not np.isfinite(centred).all():
        raise ContractError("removing the channel mean produced non-finite values")
    return np.ascontiguousarray(centred)


def resample_signal(
    signal: np.ndarray,
    original_fs: float,
    target_fs: float,
    *,
    expected_points: int | None = None,
) -> np.ndarray:
    """Anti-aliased resampling of one complete atom, ``[channels, samples]``.

    The whole atom is resampled in one call, so there is no per-atom start/stop rounding
    and therefore no length drift. A length that misses ``expected_points`` is an error;
    the signal is never truncated or zero-padded to fit.
    """

    if signal.ndim != 2:
        raise ContractError(f"resample_signal expects [channels, samples], got {signal.shape}")
    up, down = resample_ratio(original_fs, target_fs)
    resampled = signal if (up == 1 and down == 1) else resample_poly(signal, up, down, axis=1)
    resampled = np.ascontiguousarray(resampled, dtype=np.float64)
    if expected_points is not None and resampled.shape[1] != expected_points:
        raise ContractError(
            f"resampling {signal.shape[1]} samples at {up}/{down} produced "
            f"{resampled.shape[1]} points, expected {expected_points}"
        )
    if not np.isfinite(resampled).all():
        raise ContractError("resampling produced non-finite values")
    return resampled


def _sos(low: float, high: float, order: int, sampling_rate: float) -> np.ndarray:
    nyquist = sampling_rate / 2.0
    if not 0 < low < high < nyquist:
        raise ContractError(
            f"band {low}-{high} Hz is not inside (0, {nyquist}) Hz at {sampling_rate} Hz"
        )
    return butter(order, [low / nyquist, high / nyquist], btype="bandpass", output="sos")


def apply_broadband(
    signal: np.ndarray,
    low: float,
    high: float,
    order: int,
    *,
    sampling_rate: float,
    notch: float | None = None,
) -> np.ndarray:
    """Apply a zero-phase fourth-order Butterworth band-pass to one atom.
    
    Apply a notch only when configured from the dataset line-noise measurement."""

    if signal.ndim != 2:
        raise ContractError(f"apply_broadband expects [channels, samples], got {signal.shape}")
    filtered = sosfiltfilt(_sos(low, high, order, sampling_rate), signal, axis=1)
    if notch is not None:
        numerator, denominator = iirnotch(notch, Q=30.0, fs=sampling_rate)
        filtered = filtfilt(numerator, denominator, filtered, axis=1)
    result = np.ascontiguousarray(filtered, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ContractError("broadband filtering produced non-finite values")
    return result


def apply_filter_bank(
    signal: np.ndarray,
    bands: Mapping[str, Sequence[float]],
    order: int,
    *,
    sampling_rate: float,
) -> np.ndarray:
    """Derive the five-band view ``[n_bands, channels, samples]`` from the same atom."""

    if signal.ndim != 2:
        raise ContractError(f"apply_filter_bank expects [channels, samples], got {signal.shape}")
    stacked = np.stack(
        [
            sosfiltfilt(_sos(float(low), float(high), order, sampling_rate), signal, axis=1)
            for low, high in bands.values()
        ],
        axis=0,
    )
    result = np.ascontiguousarray(stacked, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ContractError("filter-bank filtering produced non-finite values")
    return result


def window_atom(signal: np.ndarray, window_points: int) -> np.ndarray:
    """Cut one filtered atom into non-overlapping windows along the last axis.

    ``[C, T]`` becomes ``[n_windows, C, window_points]`` and ``[B, C, T]`` becomes
    ``[n_windows, B, C, window_points]``. The atom length must be an exact multiple of
    the window length, so no incomplete tail window can be produced.
    """

    total = signal.shape[-1]
    if window_points <= 0 or total % window_points != 0:
        raise ContractError(
            f"atom length {total} is not a whole number of {window_points}-point windows"
        )
    n_windows = total // window_points
    reshaped = signal.reshape(*signal.shape[:-1], n_windows, window_points)
    moved = np.moveaxis(reshaped, -2, 0)
    return np.ascontiguousarray(moved, dtype=np.float32)


def fit_standardizer(
    x_train: np.ndarray, epsilon: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel, per-band mean and standard deviation on training windows.
    
    Pool over windows and time; replace standard deviations below epsilon with 1."""

    if x_train.ndim < 3:
        raise ContractError(f"standardizer expects at least [windows, C, T], got {x_train.shape}")
    axes = (0, x_train.ndim - 1)
    mean = x_train.mean(axis=axes, keepdims=True)
    std = x_train.std(axis=axes, keepdims=True)
    std = np.where(std < epsilon, 1.0, std)
    return (
        np.ascontiguousarray(mean, dtype=np.float64),
        np.ascontiguousarray(std, dtype=np.float64),
    )


def apply_standardizer(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply training statistics to any role. Never refits.

    The arithmetic stays in float32 and happens in place. Subtracting float64
    statistics from a float32 array would promote the whole array to float64 first,
    which for a 62-channel filter-bank P1 fold means a 15 GB temporary that simply does
    not fit; the statistics are cast down instead.
    """

    if x.shape[1:-1] != mean.shape[1:-1]:
        raise ContractError(
            f"standardizer shape {mean.shape} does not match data shape {x.shape}"
        )
    result = np.ascontiguousarray(x, dtype=np.float32)
    result -= mean.astype(np.float32)
    result /= std.astype(np.float32)
    return result


def band_log_variance(x_filterbank: np.ndarray) -> np.ndarray:
    """Convert [N, B, C, T] signals to [N, B * C] log-variance features.
    
    Floor variance before taking the logarithm."""

    if x_filterbank.ndim != 4:
        raise ContractError(
            f"band_log_variance expects [N, bands, channels, time], got {x_filterbank.shape}"
        )
    variance = x_filterbank.var(axis=-1)
    return np.ascontiguousarray(
        np.log(np.maximum(variance, 1e-12)).reshape(variance.shape[0], -1), dtype=np.float32
    )
