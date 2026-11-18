"""Memory-mapped signal and feature caches, with training-only fold statistics.

Signal and raw-feature caches are shared across splits. Fitted statistics are stored
separately for each split."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.format import open_memmap

from .config import Config, ScenarioConfig
from .contracts import AtomRecord, ContractError, FoldData, Role, SplitRecord
from .datasets import get_dataset_reader
from .features import (
    apply_broadband,
    apply_filter_bank,
    apply_standardizer,
    fit_standardizer,
    remove_channel_dc,
    resample_ratio,
    resample_signal,
    window_atom,
)
from .manifest import read_manifest
from .utils import (
    get_logger,
    local_code_hash,
    preprocessing_code_hash,
    read_csv,
    read_json,
    sha256_mapping,
    write_csv,
    write_json,
)

LOGGER = get_logger(__name__)

WINDOW_INDEX_FIELDS = (
    "window_index",
    "atom_id",
    "source_id",
    "subject_id",
    "session_id",
    "record_id",
    "label",
    "window_in_atom",
)

BROADBAND_FILE = "X_broadband.npy"
FILTERBANK_FILE = "X_filterbank.npy"
ADAPTED_FILE = "X_adapted.npy"

#: Windows adapted per batch while building. Large enough to keep the extractor loop
#: busy, small enough that a 62-channel chunk stays well inside a few hundred megabytes.
ADAPTED_CHUNK = 512


# ---------------------------------------------------------------------------
# signal cache
# ---------------------------------------------------------------------------


def signal_cache_dir(config: Config, scenario_id: str) -> Path:
    return config.path_for("signal_cache") / scenario_id


def build_signal_cache(
    config: Config,
    scenario_id: str,
    atoms: Sequence[AtomRecord],
    *,
    overwrite: bool = False,
) -> Path:
    """Materialize both fixed views for one scenario."""

    scenario = config.scenario(scenario_id)
    preprocessing = config.preprocessing
    target_fs = float(preprocessing["target_fs"])
    window_points = int(preprocessing["window_points"])
    bands = dict(preprocessing["bands"])
    broadband = dict(preprocessing["broadband"])
    notch = dict(preprocessing.get("notch_hz", {})).get(scenario.dataset_id)

    up, down = resample_ratio(scenario.original_fs, target_fs)
    if (up, down) != (scenario.resample_up, scenario.resample_down):
        raise ContractError(
            f"{scenario_id}: derived resample ratio {up}/{down} disagrees with the configured "
            f"{scenario.resample_up}/{scenario.resample_down}"
        )

    directory = signal_cache_dir(config, scenario_id)
    if directory.exists() and any(directory.iterdir()) and not overwrite:
        raise ContractError(
            f"{directory} already holds a cache. Pass overwrite to rebuild it; caches from "
            "different configurations must never be mixed in one directory."
        )
    directory.mkdir(parents=True, exist_ok=True)

    ordered = sorted(atoms, key=_atom_order)
    windows_per_atom = [_expected_windows(atom, target_fs, window_points) for atom in ordered]
    total_windows = int(sum(windows_per_atom))
    n_channels = len(scenario.channels)
    n_bands = len(bands)

    broadband_array = open_memmap(
        directory / BROADBAND_FILE,
        mode="w+",
        dtype=np.float32,
        shape=(total_windows, n_channels, window_points),
    )
    filterbank_array = open_memmap(
        directory / FILTERBANK_FILE,
        mode="w+",
        dtype=np.float32,
        shape=(total_windows, n_bands, n_channels, window_points),
    )

    index_rows: list[dict[str, Any]] = []
    sources = {record.source_id: record for record in read_manifest(config)}
    reader = get_dataset_reader(scenario.dataset_id, config.raw_root(scenario.dataset_id))

    by_source: dict[str, list[tuple[int, AtomRecord, int]]] = defaultdict(list)
    cursor = 0
    for atom, n_windows in zip(ordered, windows_per_atom, strict=True):
        by_source[atom.source_id].append((cursor, atom, n_windows))
        cursor += n_windows

    processed = 0
    for source_id in sorted(by_source):
        source = sources.get(source_id)
        if source is None:
            raise ContractError(f"{scenario_id}: atom references unknown source {source_id}")
        container = reader.load_container(source)
        for start_row, atom, n_windows in by_source[source_id]:
            native = remove_channel_dc(reader.extract_atom(container, atom))
            expected_points = n_windows * window_points
            resampled = resample_signal(
                native, scenario.original_fs, target_fs, expected_points=expected_points
            )
            wide = window_atom(
                apply_broadband(
                    resampled,
                    float(broadband["low"]),
                    float(broadband["high"]),
                    int(broadband["order"]),
                    sampling_rate=target_fs,
                    notch=notch,
                ),
                window_points,
            )
            banded = window_atom(
                apply_filter_bank(
                    resampled, bands, int(broadband["order"]), sampling_rate=target_fs
                ),
                window_points,
            )
            if wide.shape != (n_windows, n_channels, window_points):
                raise ContractError(f"{atom.atom_id}: broadband shape {wide.shape} is wrong")
            if banded.shape != (n_windows, n_bands, n_channels, window_points):
                raise ContractError(f"{atom.atom_id}: filter-bank shape {banded.shape} is wrong")
            broadband_array[start_row : start_row + n_windows] = wide
            filterbank_array[start_row : start_row + n_windows] = banded
            for offset in range(n_windows):
                index_rows.append(
                    {
                        "window_index": start_row + offset,
                        "atom_id": atom.atom_id,
                        "source_id": atom.source_id,
                        "subject_id": atom.subject_id,
                        "session_id": atom.session_id,
                        "record_id": atom.record_id,
                        "label": atom.label,
                        "window_in_atom": offset,
                    }
                )
            processed += 1
        del container
        LOGGER.info("%s: cached %d/%d atoms", scenario_id, processed, len(ordered))

    broadband_array.flush()
    filterbank_array.flush()
    if not np.isfinite(np.asarray(broadband_array[:64])).all():
        raise ContractError(f"{scenario_id}: broadband cache begins with non-finite values")

    index_rows.sort(key=lambda row: row["window_index"])
    if [row["window_index"] for row in index_rows] != list(range(total_windows)):
        raise ContractError(f"{scenario_id}: window_index is not contiguous and unique")
    write_csv(directory / "window_index.csv", index_rows, WINDOW_INDEX_FIELDS)

    meta = {
        "dataset": scenario.dataset_id,
        "scenario": scenario_id,
        "class_names": list(scenario.class_names),
        "n_classes": scenario.n_classes,
        "label_mapping": dict(scenario.label_mapping),
        "channel_names": list(scenario.channels),
        "target_fs": target_fs,
        "original_fs": scenario.original_fs,
        "resample": {"up": up, "down": down},
        "broadband": broadband,
        "bands": {name: list(edges) for name, edges in bands.items()},
        "notch_hz": notch,
        "window_points": window_points,
        "n_atoms": len(ordered),
        "n_windows": total_windows,
        "views": {
            "broadband": {"file": BROADBAND_FILE, "shape": list(broadband_array.shape)},
            "filterbank": {"file": FILTERBANK_FILE, "shape": list(filterbank_array.shape)},
        },
        "config_hash": config.hash,
        # Without this a change to the signal path left every cache looking current, so a
        # job would read numbers produced by different code and still count as done.
        "preprocessing_code_hash": preprocessing_code_hash(),
        "atom_id_digest": sha256_mapping({"atom_ids": [atom.atom_id for atom in ordered]}),
    }
    meta["cache_hash"] = sha256_mapping(meta)
    write_json(directory / "cache_meta.json", meta)
    LOGGER.info(
        "%s: cache ready (%d atoms, %d windows) in %s",
        scenario_id,
        len(ordered),
        total_windows,
        directory,
    )
    return directory


class SignalCache:
    """Read-only, memory-mapped access to one scenario's fixed views."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.meta = read_json(self.directory / "cache_meta.json")
        rows = read_csv(self.directory / "window_index.csv")
        self.window_index = np.asarray([int(row["window_index"]) for row in rows], dtype=np.int64)
        self.atom_id = np.asarray([row["atom_id"] for row in rows])
        self.subject_id = np.asarray([row["subject_id"] for row in rows])
        self.source_id = np.asarray([row["source_id"] for row in rows])
        self.y = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
        self.window_in_atom = np.asarray([int(row["window_in_atom"]) for row in rows])
        if int(self.meta["n_windows"]) != len(rows):
            raise ContractError(f"{self.directory}: cache_meta n_windows disagrees with the index")
        forbidden = {"protocol", "split_id", "role", "group_id"}
        if forbidden & set(self.meta):
            raise ContractError(
                f"{self.directory}: the shared signal cache must not carry protocol information"
            )
        stored_code = self.meta.get("preprocessing_code_hash")
        current_code = preprocessing_code_hash()
        if stored_code != current_code:
            raise ContractError(
                f"{self.directory} was built by preprocessing code "
                f"{str(stored_code)[:12]} but the current code is {current_code[:12]}. "
                "Rebuild it with `signal-cache --overwrite`; reading it would mean training "
                "on numbers this code did not produce while the run identity claims it did."
            )
        self._rows_by_atom: dict[str, list[int]] = defaultdict(list)
        for position, atom_id in enumerate(self.atom_id):
            self._rows_by_atom[str(atom_id)].append(position)

    @property
    def cache_hash(self) -> str:
        return str(self.meta["cache_hash"])

    @property
    def n_classes(self) -> int:
        return int(self.meta["n_classes"])

    def view(self, name: str) -> np.ndarray:
        views = self.meta["views"]
        if name not in views:
            raise ContractError(f"unknown cache view {name!r}; available: {sorted(views)}")
        return np.load(self.directory / views[name]["file"], mmap_mode="r", allow_pickle=False)

    def rows_for_atoms(self, atom_ids: Sequence[str]) -> np.ndarray:
        positions: list[int] = []
        missing: list[str] = []
        for atom_id in atom_ids:
            rows = self._rows_by_atom.get(str(atom_id))
            if not rows:
                missing.append(str(atom_id))
            else:
                positions.extend(rows)
        if missing:
            raise ContractError(
                f"{self.directory}: cache has no windows for {len(missing)} atoms "
                f"(first: {missing[0]})"
            )
        return np.asarray(sorted(positions), dtype=np.int64)

    def take(self, view_name: str, rows: np.ndarray) -> np.ndarray:
        data = np.asarray(self.view(view_name)[rows], dtype=np.float32)
        if not np.isfinite(data).all():
            raise ContractError(f"{self.directory}: selected cache rows hold non-finite values")
        return data


# ---------------------------------------------------------------------------
# adapted-feature cache
# ---------------------------------------------------------------------------


def adapted_cache_dir(config: Config, scenario_id: str, adapter_id: str) -> Path:
    return config.path_for("signal_cache") / scenario_id / "adapted" / adapter_id


def build_adapted_cache(
    config: Config,
    scenario_id: str,
    adapter_id: str,
    *,
    cache: SignalCache | None = None,
    overwrite: bool = False,
) -> Path:
    """Materialize one split-independent adapter's output for one scenario.

    Only an adapter in ``RAW_VIEW_ADAPTERS`` may be cached. The restriction is not a
    convenience: every other adapter runs after the per-split standardizer, so its output
    varies by fold and a shared cache of it would quietly serve one fold's numbers to
    another. The check below is therefore a contract, not a guard against typos.
    """

    from .models.adapters import consumes_raw_view, get_adapter

    if not consumes_raw_view(adapter_id):
        raise ContractError(
            f"{adapter_id} runs after the per-split standardizer, so its output depends on "
            "the split and must never be cached across folds"
        )
    signals = cache if cache is not None else SignalCache(signal_cache_dir(config, scenario_id))
    directory = adapted_cache_dir(config, scenario_id, adapter_id)
    meta_path = directory / "adapted_meta.json"
    if meta_path.is_file() and not overwrite:
        meta = read_json(meta_path)
        current_code = preprocessing_code_hash()
        if (
            meta.get("signal_cache_hash") == signals.cache_hash
            and meta.get("preprocessing_code_hash") == current_code
        ):
            LOGGER.info("adapted cache for %s/%s is current", scenario_id, adapter_id)
            return directory
        if meta.get("preprocessing_code_hash") != current_code:
            LOGGER.warning(
                "adapted cache for %s/%s was built by different preprocessing code; rebuilding",
                scenario_id,
                adapter_id,
            )
        LOGGER.warning(
            "adapted cache for %s/%s was built from signal cache %s but the cache is now "
            "%s; rebuilding",
            scenario_id,
            adapter_id,
            meta.get("signal_cache_hash"),
            signals.cache_hash,
        )

    adapter = get_adapter(adapter_id)
    view_name = "filterbank" if adapter_id == "beta_band_bdeu_v1" else "broadband"
    view = signals.view(view_name)
    n_windows = int(view.shape[0])
    if n_windows != int(signals.meta["n_windows"]):
        raise ContractError(f"{scenario_id}: broadband view and window index disagree")

    probe = adapter(np.asarray(view[:1], dtype=np.float32))
    feature_shape = tuple(int(value) for value in probe.shape[1:])
    directory.mkdir(parents=True, exist_ok=True)
    target = open_memmap(
        directory / ADAPTED_FILE,
        mode="w+",
        dtype=np.float32,
        shape=(n_windows, *feature_shape),
    )
    try:
        for start in range(0, n_windows, ADAPTED_CHUNK):
            stop = min(start + ADAPTED_CHUNK, n_windows)
            block = adapter(np.asarray(view[start:stop], dtype=np.float32))
            if tuple(int(v) for v in block.shape[1:]) != feature_shape:
                raise ContractError(
                    f"{adapter_id} returned {block.shape[1:]} for rows {start}:{stop} but "
                    f"{feature_shape} for the probe; an adapter must be shape-stable"
                )
            target[start:stop] = block
            if (start // ADAPTED_CHUNK) % 20 == 0:
                LOGGER.info(
                    "%s/%s: %d/%d windows adapted", scenario_id, adapter_id, stop, n_windows
                )
        target.flush()
    finally:
        del target

    stored = np.load(directory / ADAPTED_FILE, mmap_mode="r", allow_pickle=False)
    if not np.isfinite(stored[: min(n_windows, 4096)]).all():
        raise ContractError(
            f"{scenario_id}/{adapter_id}: the adapted cache holds non-finite values"
        )
    meta = {
        "scenario": scenario_id,
        "adapter_id": adapter_id,
        "file": ADAPTED_FILE,
        "n_windows": n_windows,
        "feature_shape": list(feature_shape),
        "dtype": "float32",
        "signal_cache_hash": signals.cache_hash,
        "local_code_hash": local_code_hash(),
        "standardized": False,
        "note": (
            f"Built from the unstandardized {view_name} view, so it is independent of "
            "protocol, split, role and model. The per-feature standardizer is fitted per "
            "split inside train.py and is not part of this cache."
        ),
    }
    meta["preprocessing_code_hash"] = preprocessing_code_hash()
    meta["cache_hash"] = sha256_mapping(
        {
            key: meta[key]
            for key in (
                "adapter_id",
                "n_windows",
                "feature_shape",
                "signal_cache_hash",
                "preprocessing_code_hash",
            )
        }
    )
    write_json(meta_path, meta)
    LOGGER.info(
        "adapted cache built: %s/%s, %d windows, feature shape %s -> %s",
        scenario_id,
        adapter_id,
        n_windows,
        feature_shape,
        directory,
    )
    return directory


class AdaptedCache:
    """Read-only, memory-mapped access to one scenario's adapted features."""

    def __init__(self, directory: str | Path, signal_cache: SignalCache) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.meta = read_json(self.directory / "adapted_meta.json")
        if self.meta.get("standardized"):
            raise ContractError(f"{self.directory}: an adapted cache must not be standardized")
        if self.meta["signal_cache_hash"] != signal_cache.cache_hash:
            raise ContractError(
                f"{self.directory} was built from signal cache "
                f"{self.meta['signal_cache_hash']} but the scenario now has "
                f"{signal_cache.cache_hash}; rebuild it with --overwrite"
            )
        current_code = preprocessing_code_hash()
        if self.meta.get("preprocessing_code_hash") != current_code:
            raise ContractError(
                f"{self.directory} was built by preprocessing code "
                f"{str(self.meta.get('preprocessing_code_hash'))[:12]} but the current code "
                f"is {current_code[:12]}; rebuild it with --overwrite rather than reading "
                "numbers this code did not produce"
            )
        if int(self.meta["n_windows"]) != len(signal_cache.atom_id):
            raise ContractError(f"{self.directory}: window count disagrees with the signal cache")

    @property
    def cache_hash(self) -> str:
        return str(self.meta["cache_hash"])

    def take(self, rows: np.ndarray) -> np.ndarray:
        values = np.load(self.directory / self.meta["file"], mmap_mode="r", allow_pickle=False)
        data = np.asarray(values[rows], dtype=np.float32)
        if not np.isfinite(data).all():
            raise ContractError(f"{self.directory}: selected rows hold non-finite values")
        return data


def load_fold_data_adapted(
    signal_cache: SignalCache, split_records: Sequence[SplitRecord], adapted: AdaptedCache
) -> dict[Role, FoldData]:
    """Join the adapted cache and one assignment into per-role tensors.

    No standardizer is applied here. These adapters' models declare
    ``fit_transform: feature_standardizer``, which ``train.py`` fits on the training role
    after this point -- the same place the source reproductions z-score their features.
    """

    by_role: dict[Role, list[str]] = defaultdict(list)
    for record in split_records:
        by_role[record.role].append(record.atom_id)
    result: dict[Role, FoldData] = {}
    for role, atom_ids in by_role.items():
        rows = signal_cache.rows_for_atoms(atom_ids)
        result[role] = FoldData(
            role=role,
            x=adapted.take(rows),
            y=signal_cache.y[rows],
            atom_id=signal_cache.atom_id[rows],
            subject_id=signal_cache.subject_id[rows],
        )
    return result


# ---------------------------------------------------------------------------
# fold statistics
# ---------------------------------------------------------------------------


def fold_stats_dir(
    config: Config, scenario_id: str, protocol: str, split_id: str, adapter_id: str
) -> Path:
    return config.path_for("fold_stats") / scenario_id / protocol / split_id / adapter_id


def build_fold_stats(
    config: Config,
    scenario_id: str,
    protocol: str,
    split_id: str,
    adapter_id: str,
    split_records: Sequence[SplitRecord],
    cache: SignalCache,
    view_name: str,
) -> Path:
    """Fit the standardizer on the training role only and persist it."""

    train_atoms = [record.atom_id for record in split_records if record.role is Role.TRAIN]
    if not train_atoms:
        raise ContractError(f"{split_id}: no training atoms to fit statistics on")
    rows = cache.rows_for_atoms(train_atoms)
    mean, std = fit_standardizer(
        cache.take(view_name, rows), float(config.training["standardizer_epsilon"])
    )

    directory = fold_stats_dir(config, scenario_id, protocol, split_id, adapter_id)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / "stats.npz", mean=mean, std=std)
    meta = {
        "input_view": view_name,
        "adapter_id": adapter_id,
        "scenario": scenario_id,
        "protocol": protocol,
        "split_id": split_id,
        "train_atom_count": len(set(train_atoms)),
        "train_window_count": int(rows.size),
        "signal_cache_hash": cache.cache_hash,
        "mean_shape": list(mean.shape),
        "std_shape": list(std.shape),
    }
    meta["assignment_hash"] = sha256_mapping({"atom_ids": sorted(train_atoms)})
    meta["stats_hash"] = sha256_mapping(
        {"mean": mean.ravel().tolist(), "std": std.ravel().tolist()}
    )
    write_json(directory / "stats_meta.json", meta)
    return directory


def load_fold_data(
    cache: SignalCache,
    split_records: Sequence[SplitRecord],
    view_name: str,
    stats_dir: Path,
) -> dict[Role, FoldData]:
    """Join the shared cache, one assignment and its statistics into per-role tensors."""

    statistics = np.load(stats_dir / "stats.npz", allow_pickle=False)
    mean, std = statistics["mean"], statistics["std"]
    by_role: dict[Role, list[str]] = defaultdict(list)
    for record in split_records:
        by_role[record.role].append(record.atom_id)

    result: dict[Role, FoldData] = {}
    for role, atom_ids in by_role.items():
        rows = cache.rows_for_atoms(atom_ids)
        result[role] = FoldData(
            role=role,
            x=apply_standardizer(cache.take(view_name, rows), mean, std),
            y=cache.y[rows],
            atom_id=cache.atom_id[rows],
            subject_id=cache.subject_id[rows],
        )
    return result


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _atom_order(atom: AtomRecord) -> tuple[Any, ...]:
    """Deterministic cache row order, so the same inventory rebuilds identically."""

    return (
        atom.subject_id,
        atom.session_id,
        atom.record_id,
        atom.trial_index if atom.trial_index is not None else -1,
        atom.start_sample,
        atom.atom_id,
    )


def _expected_windows(atom: AtomRecord, target_fs: float, window_points: int) -> int:
    """How many complete windows one atom yields after resampling."""

    duration = atom.end_seconds - atom.start_seconds
    points = int(round(duration * target_fs))
    if points % window_points != 0:
        raise ContractError(
            f"{atom.atom_id}: {duration:.6f} s becomes {points} points at {target_fs} Hz, "
            f"which is not a whole number of {window_points}-point windows"
        )
    return points // window_points


def expected_windows_for_scenario(scenario: ScenarioConfig, config: Config) -> int:
    """5 for a 10 s atom, 1 for a native 2 s trial."""

    return 1 if scenario.atom_type == "2s_trial" else int(
        config.preprocessing["windows_per_10s_atom"]
    )
