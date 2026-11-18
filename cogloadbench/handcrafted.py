"""CL-Drive, CLARE and energy/EoE feature extractors.

Each extractor uses its source frequency bands and feature ordering. See docs/models.md
for source references and input adaptations."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
from scipy.signal import welch
from scipy.stats import entropy

from .contracts import ContractError

#: ``CLDrive_EEG_original_model/cldrive_features.py``: the paper Table V band edges.
CLDRIVE_BANDS: tuple[tuple[float, float], ...] = (
    (0.5, 4.0),
    (4.0, 8.0),
    (8.0, 12.0),
    (12.0, 31.0),
    (31.0, 75.0),
)
CLDRIVE_FEATURES_PER_CHANNEL = 40

#: ``CLARE_EEG_original_model/clare_features.py``.
CLARE_BANDS: tuple[tuple[float, float], ...] = (
    (0.4, 4.0),
    (4.0, 8.0),
    (8.0, 12.0),
    (12.0, 31.0),
    (31.0, 128.0),
)
CLARE_FEATURES_PER_CHANNEL = 41

#: ``eegmat_energy_eoe_mlp.py``: the Jahadi et al. band table, beta and gamma split at 32.
ENERGY_EOE_BANDS: OrderedDict[str, tuple[float, float]] = OrderedDict(
    delta=(1.0, 4.0),
    theta=(4.0, 8.0),
    alpha=(8.0, 13.0),
    beta=(13.0, 32.0),
    gamma=(32.0, 45.0),
)


# ---------------------------------------------------------------------------
# shared per-channel descriptors
# ---------------------------------------------------------------------------


def hjorth_features(x: np.ndarray) -> tuple[float, float, float]:
    """Activity, mobility and complexity, as in both source feature files."""

    activity = float(np.var(x))
    dx = np.diff(x)
    ddx = np.diff(dx)
    var_dx = float(np.var(dx))
    mobility = float(np.sqrt(var_dx / max(activity, 1e-12)))
    mobility_dx = float(np.sqrt(np.var(ddx) / max(var_dx, 1e-12)))
    complexity = float(mobility_dx / max(mobility, 1e-12))
    return activity, mobility, complexity


def lz_complexity(x: np.ndarray) -> float:
    """Median-threshold Lempel-Ziv complexity, normalized by ``n / log2(n)``.

    This is the exact loop of the source files, including both of its break conditions.
    A tidier LZ76 variant would return different numbers for the same window, so the
    control flow is kept rather than rewritten.
    """

    bits = (x > np.median(x)).astype(np.uint8)
    s = bits.tobytes().translate(bytes.maketrans(b"\x00\x01", b"01")).decode("ascii")
    i, c, n = 0, 1, len(s)
    length, k, k_max = 1, 1, 1
    if n == 0:
        return 0.0
    while True:
        if i + k == n or length + k == n:
            c += 1
            break
        if s[i + k] == s[length + k]:
            k += 1
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == length:
                c += 1
                length += k_max
                if length + 1 > n:
                    break
                i, k, k_max = 0, 1, 1
            else:
                k = 1
    return float(c / max(n / np.log2(max(n, 2)), 1e-12))


def higuchi_fd(x: np.ndarray, kmax: int = 8) -> float:
    """Higuchi fractal dimension with the sources' ``kmax = 8``."""

    n = len(x)
    lengths = []
    ks = np.arange(1, kmax + 1)
    for k in ks:
        lm = []
        for m in range(k):
            idx = np.arange(m, n, k)
            if len(idx) < 2:
                continue
            dist = np.sum(np.abs(np.diff(x[idx])))
            norm = (n - 1) / (len(idx) * k)
            lm.append(dist * norm)
        lengths.append(np.mean(lm) if lm else np.nan)
    values = np.asarray(lengths, dtype=np.float64)
    valid = np.isfinite(values) & (values > 0)
    if valid.sum() < 2:
        return 0.0
    # Closed-form OLS avoids loading another LAPACK/OpenMP runtime through np.polyfit.
    log_k = np.log(1.0 / ks[valid].astype(np.float64))
    log_l = np.log(values[valid])
    centered_k = log_k - log_k.mean()
    denominator = float(np.dot(centered_k, centered_k))
    if denominator <= 0.0:
        return 0.0
    return float(np.dot(centered_k, log_l - log_l.mean()) / denominator)


def _welch(channel: np.ndarray, sampling_rate: float) -> tuple[np.ndarray, np.ndarray]:
    nperseg = min(int(sampling_rate * 2), channel.size)
    return welch(channel, fs=sampling_rate, nperseg=nperseg)


# ---------------------------------------------------------------------------
# CL-Drive: 40 values per channel (Angkan et al., Table V)
# ---------------------------------------------------------------------------


def cldrive_channel_features(channel: np.ndarray, sampling_rate: float) -> list[float]:
    """25 band PSD statistics, 5 band spectral entropies, 10 time-domain descriptors."""

    freqs, psd = _welch(channel, sampling_rate)
    band_psd_stats: list[float] = []
    band_entropies: list[float] = []
    for low, high in CLDRIVE_BANDS:
        mask = (freqs >= low) & (freqs < high)
        band_psd = psd[mask]
        band_freqs = freqs[mask]
        if band_psd.size == 0:
            band_psd_stats.extend([0.0] * 5)
            band_entropies.append(0.0)
            continue
        band_psd_stats.extend(
            [
                float(np.trapezoid(band_psd, band_freqs)),
                float(np.mean(band_psd)),
                float(np.max(band_psd)),
                float(np.min(band_psd)),
                float(np.median(band_psd)),
            ]
        )
        psd_sum = float(np.sum(band_psd))
        if psd_sum <= 1e-12 or band_psd.size <= 1:
            band_entropies.append(0.0)
        else:
            normalized = band_psd / psd_sum
            band_entropies.append(float(entropy(normalized) / np.log(normalized.size)))
    activity, mobility, complexity = hjorth_features(channel)
    return [
        *band_psd_stats,
        *band_entropies,
        mobility,
        complexity,
        lz_complexity(channel),
        higuchi_fd(channel),
        float(np.mean(channel)),
        float(np.min(channel)),
        float(np.max(channel)),
        float(np.median(channel)),
        activity,
        float(np.std(channel)),
    ]


# ---------------------------------------------------------------------------
# CLARE: 41 values per channel (Bhatti et al.)
# ---------------------------------------------------------------------------


def clare_channel_features(channel: np.ndarray, sampling_rate: float) -> list[float]:
    """30 band power statistics including relative power, then 11 descriptors."""

    freqs, psd = _welch(channel, sampling_rate)
    nyquist = sampling_rate / 2.0
    full_mask = (freqs >= 0.4) & (freqs <= nyquist)
    total_power = float(np.trapezoid(psd[full_mask], freqs[full_mask]))
    rows: list[float] = []
    for low, high in CLARE_BANDS:
        mask = (freqs >= low) & (freqs < min(high, nyquist + 1e-6))
        band_psd = psd[mask]
        band_freqs = freqs[mask]
        if band_psd.size == 0:
            rows.extend([0.0] * 6)
            continue
        absolute = float(np.trapezoid(band_psd, band_freqs))
        rows.extend(
            [
                absolute,
                float(np.mean(band_psd)),
                float(np.max(band_psd)),
                float(np.min(band_psd)),
                float(np.median(band_psd)),
                absolute / max(total_power, 1e-12),
            ]
        )
    normalized = psd / max(float(np.sum(psd)), 1e-12)
    spectral_entropy = float(entropy(normalized) / np.log(normalized.size))
    activity, mobility, complexity = hjorth_features(channel)
    rows.extend(
        [
            spectral_entropy,
            activity,
            mobility,
            complexity,
            lz_complexity(channel),
            higuchi_fd(channel),
            float(np.mean(channel)),
            float(np.min(channel)),
            float(np.max(channel)),
            float(np.median(channel)),
            float(np.std(channel)),
        ]
    )
    return rows


def handcrafted_window_features(
    x_broadband: np.ndarray, sampling_rate: float, family: str
) -> np.ndarray:
    """``[N, C, T]`` -> ``[N, C * F]`` with the channel-major ordering of the sources."""

    if x_broadband.ndim != 3:
        raise ContractError(
            f"handcrafted features expect [N, channels, time], got {x_broadband.shape}"
        )
    extractors = {"cldrive": cldrive_channel_features, "clare": clare_channel_features}
    widths = {
        "cldrive": CLDRIVE_FEATURES_PER_CHANNEL,
        "clare": CLARE_FEATURES_PER_CHANNEL,
    }
    if family not in extractors:
        raise ContractError(
            f"unknown handcrafted family {family!r}; use one of {sorted(extractors)}"
        )
    extract = extractors[family]
    n_windows, n_channels, _ = x_broadband.shape
    output = np.empty((n_windows, n_channels * widths[family]), dtype=np.float32)
    data = np.asarray(x_broadband, dtype=np.float64)
    for index in range(n_windows):
        row: list[float] = []
        for channel in data[index]:
            row.extend(extract(channel, sampling_rate))
        output[index] = row
    if not np.isfinite(output).all():
        raise ContractError(f"{family} handcrafted features produced non-finite values")
    return output


# ---------------------------------------------------------------------------
# Energy / entropy-of-entropy (Jahadi et al.)
# ---------------------------------------------------------------------------


def _entropy_from_counts(counts: np.ndarray) -> float:
    counts = counts[counts > 0]
    if counts.size == 0:
        return 0.0
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log(probabilities)))


def entropy_of_entropy(phase_series: np.ndarray, tau: int, state_count: int) -> float:
    """Two-stage entropy of a band phase series, migrated from the source file."""

    if tau < 2 or state_count < 2:
        raise ContractError("tau and state_count must be at least 2")
    values = np.asarray(phase_series, dtype=np.float64).ravel()
    window_count = values.size // tau
    if window_count < 2:
        raise ContractError(
            f"a band with {values.size} bins cannot be split into two windows of tau={tau}; "
            "the 2 s unified window gives fewer spectral bins than the paper record"
        )
    values = values[: window_count * tau]
    lower, upper = float(values.min()), float(values.max())
    if np.isclose(lower, upper):
        return 0.0
    edges = np.linspace(lower, upper, state_count + 1)
    states = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, state_count - 1)
    states = states.reshape(window_count, tau)
    first = np.asarray(
        [_entropy_from_counts(np.bincount(window, minlength=state_count)) for window in states]
    )
    _, counts = np.unique(np.round(first, decimals=12), return_counts=True)
    return _entropy_from_counts(counts)


def energy_eoe_features(
    x_broadband: np.ndarray, sampling_rate: float, *, tau: int, state_count: int
) -> np.ndarray:
    """``[N, C, T]`` -> ``[N, 2 * 5 * C]``: per band, EoE for every channel then energy.

    The ordering is the source file ``eoe + energy`` with band-major, channel-minor
    blocks inside each half, so a feature index means the same thing here as there. The
    paper fixes 19 channels; the channel count is taken from the data instead, which
    only changes the vector width.
    """

    if x_broadband.ndim != 3:
        raise ContractError(f"energy_eoe_features expects [N, C, T], got {x_broadband.shape}")
    data = np.asarray(x_broadband, dtype=np.float64)
    spectrum = np.fft.rfft(data - data.mean(axis=2, keepdims=True), axis=2)
    frequencies = np.fft.rfftfreq(data.shape[2], d=1.0 / sampling_rate)
    eoe_blocks: list[np.ndarray] = []
    energy_blocks: list[np.ndarray] = []
    for low, high in ENERGY_EOE_BANDS.values():
        include_high = bool(np.isclose(high, 45.0))
        mask = (frequencies >= low) & (
            (frequencies <= high) if include_high else (frequencies < high)
        )
        band = spectrum[:, :, mask]
        power = np.abs(band) ** 2
        energy_blocks.append(np.sum(power**2, axis=2))
        phase = np.angle(band)
        eoe_blocks.append(
            np.asarray(
                [
                    [
                        entropy_of_entropy(phase[n, c], tau, state_count)
                        for c in range(phase.shape[1])
                    ]
                    for n in range(phase.shape[0])
                ]
            )
        )
    eoe = np.concatenate(eoe_blocks, axis=1)
    energy = np.concatenate(energy_blocks, axis=1)
    return np.ascontiguousarray(np.concatenate([eoe, energy], axis=1), dtype=np.float32)


# ---------------------------------------------------------------------------
# graph and manifold inputs
# ---------------------------------------------------------------------------


def spd_covariance_stack(
    x_broadband: np.ndarray, *, sub_windows: int, overlap: float, shrinkage: float = 1e-3
) -> np.ndarray:
    """``[N, C, T]`` -> ``[N, W, C, C]`` sample covariances, each made strictly positive.

    One window is cut into ``sub_windows`` equal pieces at the requested overlap, and
    each piece contributes one covariance matrix. Every matrix is estimated from its own
    piece only, so nothing is pooled across rows and nothing can cross a fold boundary.
    The shrinkage toward the identity is what keeps the matrix invertible for the
    Riemannian metric; without it a rank-deficient piece makes the matrix logarithm
    undefined.
    """

    if x_broadband.ndim != 3:
        raise ContractError(f"spd_covariance_stack expects [N, C, T], got {x_broadband.shape}")
    if sub_windows < 1:
        raise ContractError("sub_windows must be at least 1")
    if not 0.0 <= overlap < 1.0:
        raise ContractError(f"overlap must lie in [0, 1), got {overlap}")
    n_windows, n_channels, n_times = x_broadband.shape
    step_divisor = 1 + (sub_windows - 1) * (1.0 - overlap)
    length = int(n_times / step_divisor)
    if length < n_channels:
        raise ContractError(
            f"{sub_windows} sub-windows of {n_times} points give {length} samples each, "
            f"which cannot support a {n_channels}-channel covariance"
        )
    step = int(round(length * (1.0 - overlap))) if sub_windows > 1 else length
    starts = [index * step for index in range(sub_windows)]
    starts = [min(start, n_times - length) for start in starts]
    data = np.asarray(x_broadband, dtype=np.float64)
    identity = np.eye(n_channels)
    output = np.empty((n_windows, sub_windows, n_channels, n_channels), dtype=np.float32)
    for position, start in enumerate(starts):
        piece = data[:, :, start : start + length]
        piece = piece - piece.mean(axis=2, keepdims=True)
        covariance = piece @ piece.transpose(0, 2, 1) / (length - 1)
        trace = np.trace(covariance, axis1=1, axis2=2)[:, None, None] / n_channels
        output[:, position] = covariance + shrinkage * np.maximum(trace, 1e-12) * identity
    return output


def correlation_connectivity(x_band: np.ndarray) -> np.ndarray:
    """``[N, C, T]`` -> ``[N, C, C]`` absolute-correlation graph with MST reinforcement.

    This is the connectivity the Bayesian-FC-GCN reproduction documents as its edge
    weighting (absolute-correlation edge weights plus MST connectivity). It is *not* the
    paper Bayesian structure learning, which is why that model is registered without
    fidelity acceptance; see its ``unverified_reason``.
    """

    if x_band.ndim != 3:
        raise ContractError(f"correlation_connectivity expects [N, C, T], got {x_band.shape}")
    from scipy.sparse.csgraph import minimum_spanning_tree

    data = np.asarray(x_band, dtype=np.float64)
    centered = data - data.mean(axis=2, keepdims=True)
    deviation = np.sqrt((centered**2).sum(axis=2))
    deviation = np.where(deviation < 1e-12, 1.0, deviation)
    correlation = (centered @ centered.transpose(0, 2, 1)) / (
        deviation[:, :, None] * deviation[:, None, :]
    )
    weights = np.abs(np.clip(correlation, -1.0, 1.0))
    n_channels = weights.shape[1]
    diagonal = np.arange(n_channels)
    weights[:, diagonal, diagonal] = 0.0
    for index in range(weights.shape[0]):
        # The MST of 1 - |r| is the cheapest set of edges that keeps the graph connected,
        # so an isolated electrode cannot silently drop out of message passing.
        tree = minimum_spanning_tree(1.0 - weights[index]).toarray()
        backbone = (tree != 0) | (tree.T != 0)
        floor = float(weights[index].max()) if weights[index].size else 1e-6
        weights[index] = np.where(backbone, np.maximum(weights[index], 0.1 * floor), weights[index])
    return np.ascontiguousarray(weights, dtype=np.float32)
