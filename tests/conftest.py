"""Shared fixtures built from small hand-made arrays."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from cogloadbench.config import ScenarioConfig, load_config
from cogloadbench.contracts import AtomRecord, AtomType, ConstructGroup

PROJECT_CONFIG = Path(__file__).resolve().parents[1] / "config.example.yaml"


@pytest.fixture(scope="session")
def reproduction_root():
    """Optional source tree, explicitly mounted for source-equivalence checks."""
    value = os.environ.get("COGLOADBENCH_REPRODUCTION_ROOT")
    if not value:
        pytest.skip("set COGLOADBENCH_REPRODUCTION_ROOT to run source-equivalence checks")
    root = Path(value).resolve()
    if not root.is_dir():
        pytest.fail(f"source reproduction directory does not exist: {root}")
    return root


@pytest.fixture(scope="session")
def project_config_path(tmp_path_factory):
    """Keep every relative data/cache/result path inside a disposable sandbox."""
    path = tmp_path_factory.mktemp("project_config") / "config.yaml"
    path.write_bytes(PROJECT_CONFIG.read_bytes())
    return path


@pytest.fixture(scope="session")
def config(project_config_path):
    """The distributed example configuration, validated in formal mode."""

    return load_config(project_config_path, mode="formal")


@pytest.fixture(scope="session")
def smoke_config(project_config_path):
    return load_config(project_config_path, mode="smoke")


def make_atom(
    *,
    subject: str,
    label: int,
    index: int,
    session: str = "S1",
    record: str = "rec-1",
    scenario: str = "synthetic3",
    trial: int | None = None,
    atom_samples: int = 2560,
    fs: float = 256.0,
) -> AtomRecord:
    start = index * atom_samples
    return AtomRecord(
        atom_id=f"{scenario}::{subject}::{session}::{record}::{index:04d}",
        source_id=f"{subject}::{session}::{record}",
        dataset="synthetic",
        scenario=scenario,
        subject_id=subject,
        session_id=session,
        record_id=record,
        start_sample=start,
        end_sample=start + atom_samples,
        start_seconds=start / fs,
        end_seconds=(start + atom_samples) / fs,
        raw_label=str(label),
        label=label,
        atom_type=AtomType.STATIC_10S,
        construct_group=ConstructGroup.INDUCED_DIFFICULTY,
        label_record_confounded=True,
        trial_index=trial,
    )


def synthetic_atoms(
    n_subjects: int = 10,
    n_classes: int = 3,
    per_class: int = 6,
    *,
    missing_class_subjects: tuple[str, ...] = (),
) -> list[AtomRecord]:
    """``n_subjects`` subjects, each with ``per_class`` atoms of every class."""

    atoms: list[AtomRecord] = []
    for number in range(1, n_subjects + 1):
        subject = f"sub-{number:02d}"
        index = 0
        for label in range(n_classes):
            if subject in missing_class_subjects and label == n_classes - 1:
                continue
            for _ in range(per_class):
                atoms.append(make_atom(subject=subject, label=label, index=index))
                index += 1
    return atoms


def synthetic_scenario(
    *, n_classes: int = 3, expected_p1: int = 10, expected_p2: int = 10
) -> ScenarioConfig:
    """A ScenarioConfig matching ``synthetic_atoms``, independent of config.yaml."""

    return ScenarioConfig(
        scenario_id="synthetic3",
        dataset_id="synthetic",
        display_name="Synthetic3",
        n_classes=n_classes,
        class_names=tuple(f"class{index}" for index in range(n_classes)),
        atom_type="10s_static",
        construct_group=ConstructGroup.INDUCED_DIFFICULTY,
        label_record_confounded=True,
        label_mapping={str(index): index for index in range(n_classes)},
        expected_p1_subjects=expected_p1,
        expected_p2_subjects=expected_p2,
        channels=("C1", "C2", "C3", "C4"),
        original_fs=256.0,
        resample_up=1,
        resample_down=2,
        reference_scheme="synthetic",
        amplitude_unit="uV",
        reader="synthetic",
    )


@pytest.fixture
def atoms():
    return synthetic_atoms()


@pytest.fixture
def scenario():
    return synthetic_scenario()


@pytest.fixture
def rng():
    return np.random.default_rng(2025)
