"""Deterministic transforms from cached signals to model inputs.

Raw-view adapters run before signal standardization and can be cached across splits.
Feature standardization, where configured, is fitted by the trainer."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import signal
from scipy.stats import kurtosis

from ..contracts import ContractError
from ..features import band_log_variance
from ..handcrafted import (
    CLARE_FEATURES_PER_CHANNEL,
    correlation_connectivity,
    energy_eoe_features,
    handcrafted_window_features,
)

#: Sampling rate shared by spectral adapters and config.FROZEN.
TARGET_FS = 128.0

#: Beta index in the ordered delta/theta/alpha/beta/gamma filter bank.
BETA_BAND_INDEX = 3

#: Adapters operating before signal standardization. Scaling raw signals would remove
#: absolute powers, means and variances needed by handcrafted features. Their outputs
#: are split-independent and cacheable. Continuous features are scaled by the trainer;
#: BDeu adjacency matrices retain their discrete edges.
RAW_VIEW_ADAPTERS: frozenset[str] = frozenset(
    {
        "cldrive_handcrafted_40",
        "clare_handcrafted_41",
        "energy_eoe_tau2_states3",
        "beta_band_bdeu_v1",
        "dhpl_psd_statistics_9",
        "camft_psd_sampen_5bands",
    }
)


def _require_broadband(x: np.ndarray, where: str) -> np.ndarray:
    if x.ndim != 3:
        raise ContractError(f"{where} expects [N, C, T], got {x.shape}")
    return np.ascontiguousarray(x, dtype=np.float32)


def broadband_identity(x: np.ndarray) -> np.ndarray:
    """``[N, C, 256]`` unchanged, for end-to-end models that learn their own filters."""

    if x.ndim != 3:
        raise ContractError(f"broadband_identity expects [N, C, T], got {x.shape}")
    return np.ascontiguousarray(x, dtype=np.float32)


def band_log_variance_adapter(x: np.ndarray) -> np.ndarray:
    """``[N, 5, C, 256]`` -> ``[N, 5 * C]`` per-band per-channel log-variance."""

    return band_log_variance(x)


def cldrive_handcrafted_40(x: np.ndarray) -> np.ndarray:
    """``[N, C, 256]`` -> ``[N, C * 40]``, the CL-Drive paper's Table V vector.

    Bit-identical to ``CLDrive_EEG_original_model/cldrive_features.py`` for the same
    window and rate. The paper builds a 160-value vector from four channels; the width
    follows the real channel count here, which is an end-dimension adaptation only.
    """

    return handcrafted_window_features(
        _require_broadband(x, "cldrive_handcrafted_40"), TARGET_FS, "cldrive"
    )


def clare_handcrafted_41(x: np.ndarray) -> np.ndarray:
    """``[N, C, 256]`` -> ``[N, C, 41]``: one token per electrode, as the paper tokenizes.

    The flat vector is reshaped exactly as the source reproduction does
    (``scaler.transform(...).reshape(-1, 4, 41)``), so token ``c`` holds channel ``c``'s
    own 41 features and nothing is mixed across electrodes.
    """

    flat = handcrafted_window_features(
        _require_broadband(x, "clare_handcrafted_41"), TARGET_FS, "clare"
    )
    return np.ascontiguousarray(
        flat.reshape(flat.shape[0], -1, CLARE_FEATURES_PER_CHANNEL), dtype=np.float32
    )


def energy_eoe_tau2_states3(x: np.ndarray) -> np.ndarray:
    """``[N, C, 256]`` -> ``[N, 10 * C]`` EoE and energy per band and channel.

    ``tau`` and the first-stage state count are not reported by the paper and are
    mandatory inputs to the source reproduction, so they are frozen in the adapter id
    rather than left as tunable parameters: ``tau = 2``, ``state_count = 3``. A 2 s
    window gives the delta band six spectral bins, which is the smallest band that
    still admits two EoE windows at ``tau = 2``; this is the reason the model keeps its
    ``-2s`` suffix and must not be presented as equivalent to the paper's long records.
    """

    return energy_eoe_features(
        _require_broadband(x, "energy_eoe_tau2_states3"), TARGET_FS, tau=2, state_count=3
    )


def eeg_tnet_fragments_64(x: np.ndarray) -> np.ndarray:
    """``[N, C, 256]`` -> ``[N, 4, C, 64]``: four non-overlapping 0.5 s fragments.

    EEG-TNet consumes a short sequence of 0.5 s fragments, which is 64 points at the
    unified 128 Hz rate -- the paper's own fragment length. The 2 s window therefore
    divides into exactly four fragments with no overlap and no padding.
    """

    data = _require_broadband(x, "eeg_tnet_fragments_64")
    n_windows, n_channels, n_times = data.shape
    fragment = 64
    if n_times % fragment:
        raise ContractError(
            f"eeg_tnet_fragments_64 needs a window length divisible by {fragment}, got {n_times}"
        )
    reshaped = data.reshape(n_windows, n_channels, n_times // fragment, fragment)
    return np.ascontiguousarray(reshaped.transpose(0, 2, 1, 3), dtype=np.float32)


def beta_band_connectivity(x: np.ndarray) -> np.ndarray:
    """``[N, 5, C, 256]`` -> ``[N, C, C]`` beta-band absolute-correlation graph.

    The Bayesian-FC-GCN paper computes connectivity in the beta band, which is band
    index 3 of the frozen filter bank. Each window gets its own graph, matching the
    paper's *dynamic* connectivity, and no statistic is shared between rows.
    """

    if x.ndim != 4:
        raise ContractError(f"beta_band_connectivity expects [N, bands, C, T], got {x.shape}")
    if x.shape[1] <= BETA_BAND_INDEX:
        raise ContractError(
            f"beta_band_connectivity needs at least {BETA_BAND_INDEX + 1} bands, got {x.shape[1]}"
        )
    return correlation_connectivity(np.ascontiguousarray(x[:, BETA_BAND_INDEX], dtype=np.float32))



def beta_band_bdeu_v1(x: np.ndarray) -> np.ndarray:
    """Raw per-window beta signal -> source three-state BDeu graph; split-independent."""
    from ..bdeu import learn_bayesian_graph
    if x.ndim != 4 or x.shape[1] <= BETA_BAND_INDEX:
        raise ContractError(f"beta_band_bdeu_v1 expects [N,5,C,T], got {x.shape}")
    return np.ascontiguousarray(np.stack([
        learn_bayesian_graph(np.asarray(window, dtype=np.float64), n_states=3,
                             equivalent_sample_size=1.0, max_parents=2, max_steps=8)
        for window in x[:, BETA_BAND_INDEX]
    ]), dtype=np.float32)


def topological_fc_landscape(x: np.ndarray) -> np.ndarray:
    """4 s EEG -> H0/H1 persistence landscapes (100 fixed bins each).

    The source chooses its landscape grid from all samples before splitting. CogLoadBench
    fixes the mathematically valid distance domain [0, 1] instead, so test examples never
    influence a fitted representation.
    """

    data = _require_broadband(x, "topological_fc_landscape")
    try:
        from ripser import ripser
    except ImportError as exc:
        raise ContractError("topological_fc_landscape requires the 'ripser' package") from exc
    grid = np.linspace(0.0, 1.0, 100, dtype=np.float64)
    output = np.zeros((len(data), 200), dtype=np.float32)
    for row, epoch in enumerate(np.asarray(data, dtype=np.float64)):
        distance = 1.0 - np.abs(np.corrcoef(epoch))
        distance = np.nan_to_num(distance, nan=1.0, posinf=1.0, neginf=1.0)
        distance = np.clip((distance + distance.T) / 2.0, 0.0, 1.0)
        np.fill_diagonal(distance, 0.0)
        diagrams = ripser(distance, distance_matrix=True, maxdim=1)["dgms"]
        for dimension in (0, 1):
            pairs = diagrams[dimension]
            pairs = pairs[np.isfinite(pairs[:, 1])]
            if len(pairs):
                output[row, dimension * 100 : (dimension + 1) * 100] = np.maximum(
                    np.minimum(grid[:, None] - pairs[:, 0], pairs[:, 1] - grid[:, None]),
                    0.0,
                ).max(axis=1)
    return output


def dhpl_psd_statistics_9(x: np.ndarray) -> np.ndarray:
    """2 s EEG -> four PSD bands plus five statistics per electrode."""

    data = np.asarray(_require_broadband(x, "dhpl_psd_statistics_9"), dtype=np.float64)
    frequencies, power = signal.welch(data, fs=TARGET_FS, nperseg=data.shape[-1], axis=-1)
    bands = ((4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))
    spectral = []
    for low, high in bands:
        mask = (frequencies >= low) & (frequencies < high)
        spectral.append(np.trapezoid(power[..., mask], frequencies[mask], axis=-1))
    mean = data.mean(axis=-1)
    variance = data.var(axis=-1)
    std = data.std(axis=-1)
    rmse = np.sqrt(np.mean(np.square(data), axis=-1))
    cliff_kurtosis = kurtosis(data, axis=-1, fisher=False, bias=False)
    features = np.stack((*spectral, mean, variance, std, rmse, cliff_kurtosis), axis=-1)
    return np.ascontiguousarray(np.nan_to_num(features), dtype=np.float32)


def camft_psd_sampen_5bands(x: np.ndarray) -> np.ndarray:
    """One 2 s CAMFT token: PSD and sample entropy for five bands x channels."""

    data = np.asarray(_require_broadband(x, "camft_psd_sampen_5bands"), dtype=np.float64)
    try:
        import antropy
    except ImportError as exc:
        raise ContractError("camft_psd_sampen_5bands requires the 'antropy' package") from exc
    bands = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))
    psd_rows: list[np.ndarray] = []
    entropy_rows: list[np.ndarray] = []
    for epoch in data:
        epoch_psd: list[float] = []
        epoch_entropy: list[float] = []
        for low, high in bands:
            sos = signal.butter(4, (low, high), btype="bandpass", fs=TARGET_FS, output="sos")
            filtered = signal.sosfiltfilt(sos, epoch, axis=-1)
            _, power = signal.welch(
                filtered, fs=TARGET_FS, window="hann", nperseg=filtered.shape[-1], axis=-1
            )
            epoch_psd.extend(np.log(power.mean(axis=-1) + 1e-12).tolist())
            for channel in filtered:
                tolerance = float(0.2 * np.std(channel))
                value = antropy.sample_entropy(
                    np.ascontiguousarray(channel, dtype=np.float64),
                    order=2,
                    tolerance=tolerance,
                )
                epoch_entropy.append(float(value) if np.isfinite(value) else 0.0)
        psd_rows.append(np.asarray(epoch_psd))
        entropy_rows.append(np.asarray(epoch_entropy))
    return np.ascontiguousarray(np.stack((psd_rows, entropy_rows), axis=1), dtype=np.float32)


_ADAPTERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "broadband_identity": broadband_identity,
    "band_log_variance": band_log_variance_adapter,
    "cldrive_handcrafted_40": cldrive_handcrafted_40,
    "clare_handcrafted_41": clare_handcrafted_41,
    "energy_eoe_tau2_states3": energy_eoe_tau2_states3,
    "eeg_tnet_fragments_64": eeg_tnet_fragments_64,
    "beta_band_connectivity": beta_band_connectivity,
    "beta_band_bdeu_v1": beta_band_bdeu_v1,
    "topological_fc_landscape": topological_fc_landscape,
    "dhpl_psd_statistics_9": dhpl_psd_statistics_9,
    "camft_psd_sampen_5bands": camft_psd_sampen_5bands,
}


def get_adapter(adapter_id: str) -> Callable[[np.ndarray], np.ndarray]:
    if adapter_id not in _ADAPTERS:
        raise ContractError(
            f"unknown adapter {adapter_id!r}; registered adapters: {sorted(_ADAPTERS)}"
        )
    return _ADAPTERS[adapter_id]


def adapter_ids() -> tuple[str, ...]:
    return tuple(sorted(_ADAPTERS))


def consumes_raw_view(adapter_id: str) -> bool:
    """True when the adapter must see the signal before the standardizer.

    See ``RAW_VIEW_ADAPTERS`` for the measurement that motivates the set. Equivalently:
    true when the adapter's output is split-independent and therefore cacheable.
    """

    get_adapter(adapter_id)  # reject an unknown id here rather than at training time
    return adapter_id in RAW_VIEW_ADAPTERS
