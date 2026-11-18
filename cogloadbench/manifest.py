"""Index raw recordings in data/source_manifest.csv and validate record identities."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import Config
from .contracts import SOURCE_MANIFEST_FIELDS, ContractError, SourceRecord
from .datasets import get_dataset_reader
from .utils import get_logger, read_csv, write_csv, write_json, write_sidecar_hash

LOGGER = get_logger(__name__)

# The EEGLAB format carries no physical-unit field. MNE reads these releases under the
# microvolt convention; that assumption is reported here rather than left implicit.
_EEGLAB_UNIT_ASSUMPTION = ("cogbci", "neuro2021")


def build_manifest(config: Config, *, datasets: Sequence[str] | None = None) -> list[SourceRecord]:
    """Discover every source of the selected datasets and write the manifest."""

    selected = list(datasets) if datasets else list(config.datasets)
    unknown = [name for name in selected if name not in config.datasets]
    if unknown:
        raise ContractError(f"unknown dataset ids: {unknown}")

    records: list[SourceRecord] = []
    warnings: list[dict[str, Any]] = []
    for dataset_id in selected:
        reader = get_dataset_reader(dataset_id, config.raw_root(dataset_id))
        LOGGER.info("discovering %s under %s", dataset_id, reader.raw_root)
        discovered = reader.discover_sources()
        records.extend(discovered)
        if dataset_id in _EEGLAB_UNIT_ASSUMPTION:
            warnings.append(
                {
                    "code": "eeglab_unit_assumption",
                    "dataset": dataset_id,
                    "n_sources": len(discovered),
                    "message": (
                        "EEGLAB files declare no physical unit; values are read under "
                        "MNE's microvolt convention and reported as uV"
                    ),
                }
            )

    validate_manifest(records, config)
    path = config.path_for("source_manifest")
    write_csv(path, [record.to_row() for record in records], SOURCE_MANIFEST_FIELDS)
    _sidecar, digest = write_sidecar_hash(path)
    write_json(
        path.with_name("manifest_report.json"),
        {
            "n_sources": len(records),
            "n_included": sum(1 for record in records if record.status == "included"),
            "n_excluded": sum(1 for record in records if record.status == "excluded"),
            "per_dataset": {
                dataset_id: sum(1 for record in records if record.dataset == dataset_id)
                for dataset_id in selected
            },
            "exclusions": [
                {"source_id": record.source_id, "reason": record.exclusion_reason}
                for record in records
                if record.status == "excluded"
            ],
            "warnings": warnings,
            "manifest_sha256": digest,
            "config_hash": config.hash,
        },
    )
    LOGGER.info("wrote %s rows to %s", len(records), path)
    return records


def validate_manifest(records: Sequence[SourceRecord], config: Config) -> None:
    """Check identity, paths and declared signal facts against the configuration."""

    if not records:
        raise ContractError("the manifest is empty")
    seen: set[str] = set()
    for record in records:
        if record.source_id in seen:
            raise ContractError(f"duplicate source_id: {record.source_id}")
        seen.add(record.source_id)
        if record.dataset not in config.datasets:
            raise ContractError(f"{record.source_id}: unknown dataset {record.dataset!r}")
        dataset = config.datasets[record.dataset]
        expected_channels = tuple(str(name) for name in dataset["channels"])
        if record.status == "included":
            if record.channel_names != expected_channels:
                raise ContractError(
                    f"{record.source_id}: channel layout does not match the configured montage"
                )
            if float(record.original_fs) != float(dataset["original_fs"]):
                raise ContractError(
                    f"{record.source_id}: {record.original_fs} Hz does not match the configured "
                    f"native rate {dataset['original_fs']} Hz"
                )
            if record.amplitude_unit != str(dataset["amplitude_unit"]):
                raise ContractError(f"{record.source_id}: unexpected amplitude unit")
            if record.reference_scheme != str(dataset["reference_scheme"]):
                raise ContractError(f"{record.source_id}: unexpected reference scheme")


def read_manifest(config: Config) -> list[SourceRecord]:
    """Load the manifest back into typed records."""

    rows = read_csv(config.path_for("source_manifest"))
    return [_record_from_row(row) for row in rows]


def _record_from_row(row: dict[str, str]) -> SourceRecord:
    from .contracts import DataLayout, json_loads

    def optional_int(key: str) -> int | None:
        value = row.get(key, "")
        return None if value in {"", None} else int(value)

    def optional_float(key: str) -> float | None:
        value = row.get(key, "")
        return None if value in {"", None} else float(value)

    return SourceRecord(
        source_id=row["source_id"],
        dataset=row["dataset"],
        subject_id=row["subject_id"],
        session_id=row.get("session_id", ""),
        record_id=row["record_id"],
        source_type=row["source_type"],
        source_path=row["source_path"],
        source_sha256=row["source_sha256"],
        annotation_path=row.get("annotation_path", ""),
        original_fs=float(row["original_fs"]),
        n_channels=int(row["n_channels"]),
        channel_names=tuple(json_loads("channel_names", row["channel_names"])),
        data_layout=DataLayout(row["data_layout"]),
        amplitude_unit=row["amplitude_unit"],
        reference_scheme=row["reference_scheme"],
        n_samples=optional_int("n_samples"),
        duration_seconds=optional_float("duration_seconds"),
        n_trials=optional_int("n_trials"),
        samples_per_trial=optional_int("samples_per_trial"),
        trial_duration_seconds=optional_float("trial_duration_seconds"),
        record_label=row.get("record_label", ""),
        status=row.get("status", "included"),
        exclusion_reason=row.get("exclusion_reason", ""),
    )


def manifest_path(config: Config) -> Path:
    return config.path_for("source_manifest")
