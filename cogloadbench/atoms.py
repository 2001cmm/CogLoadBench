"""Index and validate evaluation atoms in data/atoms.csv."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .config import Config, ScenarioConfig
from .contracts import ATOM_FIELDS, AtomRecord, ContractError, SignalContainer, SourceRecord
from .datasets import get_dataset_reader
from .manifest import read_manifest
from .utils import get_logger, read_csv, write_csv, write_json, write_sidecar_hash

LOGGER = get_logger(__name__)


def build_atoms(
    config: Config,
    *,
    scenarios: Sequence[str] | None = None,
    sources: Sequence[SourceRecord] | None = None,
) -> list[AtomRecord]:
    """Index every evaluation atom of the selected scenarios and write ``atoms.csv``."""

    all_scenarios = config.scenarios()
    selected = list(scenarios) if scenarios else list(all_scenarios)
    unknown = [name for name in selected if name not in all_scenarios]
    if unknown:
        raise ContractError(f"unknown scenarios: {unknown}")

    manifest = list(sources) if sources is not None else read_manifest(config)
    included = [record for record in manifest if record.status == "included"]
    quality_config = dict(config.preprocessing["quality"])

    kept: list[AtomRecord] = []
    exclusions: list[dict[str, Any]] = []
    reader_issues: list[dict[str, Any]] = []

    # Group by dataset so a container is read once even when two scenarios share it
    # (CL-Drive, COG-BCI and STEW each define two scenarios over the same sources).
    dataset_ids = sorted({all_scenarios[name].dataset_id for name in selected})
    for dataset_id in dataset_ids:
        reader = get_dataset_reader(dataset_id, config.raw_root(dataset_id))
        dataset_scenarios = [
            all_scenarios[name] for name in selected if all_scenarios[name].dataset_id == dataset_id
        ]
        dataset_sources = [record for record in included if record.dataset == dataset_id]
        LOGGER.info(
            "indexing %s: %d sources x %d scenarios",
            dataset_id,
            len(dataset_sources),
            len(dataset_scenarios),
        )
        for source in dataset_sources:
            candidates: list[tuple[ScenarioConfig, AtomRecord]] = []
            for scenario in dataset_scenarios:
                for atom in reader.build_atoms(source, scenario):
                    candidates.append((scenario, atom))
            if not candidates:
                continue
            container = reader.load_container(source)
            _assert_container_matches(container, source)
            record_mad = _record_mad(container)
            for scenario, atom in candidates:
                signal = reader.extract_atom(container, atom)
                if not np.isfinite(signal).all():
                    exclusions.append(
                        {
                            "atom_id": atom.atom_id,
                            "scenario": scenario.scenario_id,
                            "source_id": source.source_id,
                            "reason": "non_finite_eeg_value",
                        }
                    )
                    continue
                kept.append(
                    atom.with_quality(
                        _quality_indicators(
                            signal,
                            record_mad=record_mad,
                            sampling_rate=container.sampling_rate_hz,
                            settings=quality_config,
                        )
                    )
                )
        reader_issues.extend(reader.issues)

    report = validate_atoms(kept, config, selected)
    report["exclusions"] = exclusions
    report["n_excluded_non_finite"] = len(exclusions)
    report["reader_issues"] = reader_issues
    report["config_hash"] = config.hash

    path = config.path_for("atoms")
    write_csv(path, [atom.to_row() for atom in kept], ATOM_FIELDS)
    _sidecar, digest = write_sidecar_hash(path)
    report["atoms_sha256"] = digest
    write_json(path.with_name("atoms_report.json"), report)
    LOGGER.info("wrote %d atoms to %s (%d excluded)", len(kept), path, len(exclusions))
    return kept


def validate_atoms(
    atoms: Sequence[AtomRecord], config: Config, scenarios: Sequence[str] | None = None
) -> dict[str, Any]:
    """Check identity, boundaries, labels and per-scenario coverage."""

    if not atoms:
        raise ContractError("no atoms were produced")
    all_scenarios = config.scenarios()
    selected = list(scenarios) if scenarios else sorted({atom.scenario for atom in atoms})

    seen: set[str] = set()
    slices: set[tuple[str, str, int, int, int | None]] = set()
    for atom in atoms:
        if atom.atom_id in seen:
            raise ContractError(f"duplicate atom_id: {atom.atom_id}")
        seen.add(atom.atom_id)
        key = (atom.scenario, atom.source_id, atom.start_sample, atom.end_sample, atom.trial_index)
        if key in slices:
            raise ContractError(f"two atoms address the same source slice: {atom.atom_id}")
        slices.add(key)

    per_scenario: dict[str, Any] = {}
    for scenario_id in selected:
        scenario = all_scenarios[scenario_id]
        subset = [atom for atom in atoms if atom.scenario == scenario_id]
        if not subset:
            raise ContractError(f"{scenario_id}: produced no atoms")
        labels = {atom.label for atom in subset}
        if not labels <= set(scenario.labels):
            raise ContractError(
                f"{scenario_id}: labels {sorted(labels)} escape 0..{scenario.n_classes - 1}"
            )
        expected_samples = _expected_atom_samples(scenario)
        wrong = [atom.atom_id for atom in subset if atom.n_samples != expected_samples]
        if wrong:
            raise ContractError(
                f"{scenario_id}: {len(wrong)} atoms are not {expected_samples} native samples "
                f"(first: {wrong[0]})"
            )
        if any(atom.atom_type != scenario.atom_type for atom in subset):
            raise ContractError(f"{scenario_id}: atom_type disagrees with the configuration")
        subjects = sorted({atom.subject_id for atom in subset})
        per_scenario[scenario_id] = {
            "n_atoms": len(subset),
            "n_subjects": len(subjects),
            "n_sources": len({atom.source_id for atom in subset}),
            "atom_type": scenario.atom_type,
            "label_record_confounded": scenario.label_record_confounded,
            "construct_group": scenario.construct_group.value,
            "class_support": {
                str(label): sum(1 for atom in subset if atom.label == label)
                for label in scenario.labels
            },
            "subjects_missing_a_class": [
                subject_id
                for subject_id in subjects
                if len({atom.label for atom in subset if atom.subject_id == subject_id})
                < scenario.n_classes
            ],
        }
    return {"n_atoms": len(atoms), "per_scenario": per_scenario}


def read_atoms(config: Config, scenario_id: str | None = None) -> list[AtomRecord]:
    rows = read_csv(config.path_for("atoms"))
    atoms = [AtomRecord.from_row(row) for row in rows]
    if scenario_id is None:
        return atoms
    subset = [atom for atom in atoms if atom.scenario == scenario_id]
    if not subset:
        raise ContractError(f"atoms.csv holds no rows for scenario {scenario_id!r}")
    return subset


# ---------------------------------------------------------------------------
# quality indicators
# ---------------------------------------------------------------------------


def _quality_indicators(
    signal: np.ndarray,
    *,
    record_mad: np.ndarray,
    sampling_rate: float,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Scale-free, report-only indicators for one ``[channels, samples]`` atom."""

    median = np.median(signal, axis=1, keepdims=True)
    mad = np.median(np.abs(signal - median), axis=1, keepdims=True)
    mad_zero = int(np.count_nonzero(mad.ravel() == 0.0))
    safe_mad = np.where(mad == 0.0, np.nan, mad)
    robust_z = np.abs(signal - median) / (1.4826 * safe_mad)
    threshold = float(settings["robust_z_threshold"])
    finite_z = np.isfinite(robust_z)
    outlier_fraction = (
        float(np.count_nonzero(robust_z[finite_z] > threshold) / max(1, np.count_nonzero(finite_z)))
        if finite_z.any()
        else 0.0
    )

    flat_ratio = float(settings["flatline_mad_ratio"])
    max_flat_samples = _longest_flat_run(signal, record_mad, flat_ratio)

    corr_threshold = float(settings["high_corr_threshold"])
    high_pair_fraction = _high_correlation_fraction(signal, corr_threshold)
    collapse = high_pair_fraction > float(settings["channel_collapse_fraction"])

    return {
        "robust_outlier_fraction": outlier_fraction,
        "max_flatline_seconds": max_flat_samples / sampling_rate,
        "high_corr_pair_fraction": high_pair_fraction,
        "channel_collapse_flag": bool(collapse),
        "mad_zero_channel_count": mad_zero,
    }


def _record_mad(container: SignalContainer) -> np.ndarray:
    """Per-channel MAD of the whole source, used to normalize the flatline measure."""

    data = container.data
    if data.ndim == 3:  # epoch container: pool trials along time
        data = data.transpose(1, 0, 2).reshape(data.shape[1], -1)
    finite = np.where(np.isfinite(data), data, np.nan)
    median = np.nanmedian(finite, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(finite - median), axis=1)
    return np.nan_to_num(mad, nan=0.0)


def _longest_flat_run(signal: np.ndarray, record_mad: np.ndarray, ratio: float) -> int:
    """Longest run of consecutive near-zero differences, over all channels.

    Vectorized with a running "index of the last non-flat sample": the run length at a
    position is its distance to that index. A per-sample Python loop would cost billions
    of iterations across the full COG-BCI inventory.
    """

    differences = np.abs(np.diff(signal, axis=1))
    tolerance = (record_mad * ratio).reshape(-1, 1)
    flat = differences <= tolerance
    if not flat.any():
        return 0
    positions = np.arange(flat.shape[1])
    last_non_flat = np.maximum.accumulate(np.where(flat, -1, positions), axis=1)
    longest = int((positions - last_non_flat).max())
    return longest + 1 if longest else 0


def _high_correlation_fraction(signal: np.ndarray, threshold: float) -> float:
    """Fraction of channel pairs whose |Spearman rho| exceeds ``threshold``."""

    n_channels = signal.shape[0]
    if n_channels < 2:
        return 0.0
    from scipy.stats import rankdata

    ranks = np.asarray(rankdata(signal, axis=1), dtype=np.float64)
    ranks = ranks - ranks.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(ranks, axis=1, keepdims=True)
    norms[norms == 0.0] = np.nan
    correlation = (ranks @ ranks.T) / (norms * norms.T)
    upper = np.triu_indices(n_channels, k=1)
    values = np.abs(correlation[upper])
    valid = np.isfinite(values)
    if not valid.any():
        return 0.0
    return float(np.count_nonzero(values[valid] > threshold) / np.count_nonzero(valid))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _expected_atom_samples(scenario: ScenarioConfig) -> int:
    """Atom length at the native rate, derived from the atom type and native rate."""

    if scenario.atom_type == "2s_trial":
        return int(round(2 * scenario.original_fs))
    return int(round(10 * scenario.original_fs))


def _assert_container_matches(container: SignalContainer, source: SourceRecord) -> None:
    if container.channel_names != source.channel_names:
        raise ContractError(f"{source.source_id}: container channels differ from the manifest")
    if float(container.sampling_rate_hz) != float(source.original_fs):
        raise ContractError(f"{source.source_id}: container rate differs from the manifest")
