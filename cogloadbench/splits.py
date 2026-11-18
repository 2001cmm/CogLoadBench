"""Deterministic P1/P2/P3 splits from evaluation atom metadata.

P1 separates subjects, P2 separates atoms within subjects, and P3 separates sessions.
P4 source and target assignments are handled by the transfer helpers."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config, ScenarioConfig
from .contracts import SPLIT_FIELDS, AtomRecord, ContractError, Protocol, Role, SplitRecord
from .utils import (
    get_logger,
    natural_subject_order,
    read_csv,
    write_csv,
    write_json,
    write_sidecar_hash,
)

LOGGER = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Assignment:
    """One split file: the rows plus why it is or is not applicable."""

    protocol: Protocol
    scenario_id: str
    split_id: str
    fold: int
    subject_id: str | None
    records: tuple[SplitRecord, ...]
    pna_reason: str = ""

    @property
    def is_pna(self) -> bool:
        return bool(self.pna_reason)


@dataclass(frozen=True, slots=True)
class SplitPlan:
    protocol: Protocol
    scenario_id: str
    assignments: tuple[Assignment, ...]
    audit: dict[str, Any]

    @property
    def applicable(self) -> tuple[Assignment, ...]:
        return tuple(item for item in self.assignments if not item.is_pna)


# ---------------------------------------------------------------------------
# P1
# ---------------------------------------------------------------------------


def build_p1_splits(atoms: Sequence[AtomRecord], scenario: ScenarioConfig) -> SplitPlan:
    groups, group_audit = assign_p1_groups(atoms, scenario)
    by_subject = _atoms_by_subject(atoms)
    official = set(scenario.labels)
    n_groups = len(groups)

    assignments: list[Assignment] = []
    for index in range(n_groups):
        fold = index + 1
        split_id = f"fold-{fold}"
        test_group = groups[index]
        val_group = groups[(index + 1) % n_groups]
        train_group = [
            subject_id
            for position, group in enumerate(groups)
            if position not in {index, (index + 1) % n_groups}
            for subject_id in group
        ]
        role_subjects = {
            Role.TEST: test_group,
            Role.VAL: val_group,
            Role.TRAIN: train_group,
        }
        missing = {
            role.value: sorted(official - _labels_of(role_subjects[role], by_subject))
            for role in (Role.TRAIN, Role.VAL, Role.TEST)
        }
        uncovered = {role: labels for role, labels in missing.items() if labels}
        if uncovered:
            assignments.append(
                Assignment(
                    protocol=Protocol.P1,
                    scenario_id=scenario.scenario_id,
                    split_id=split_id,
                    fold=fold,
                    subject_id=None,
                    records=(),
                    pna_reason=(
                        "a role does not cover every official class: "
                        + "; ".join(f"{role} misses {labels}" for role, labels in uncovered.items())
                    ),
                )
            )
            continue
        records: list[SplitRecord] = []
        for role, subjects in role_subjects.items():
            for subject_id in subjects:
                group_id = _group_of(subject_id, groups)
                for atom in by_subject[subject_id]:
                    records.append(_record(atom, Protocol.P1, split_id, fold, group_id, role))
        assignments.append(
            Assignment(
                protocol=Protocol.P1,
                scenario_id=scenario.scenario_id,
                split_id=split_id,
                fold=fold,
                subject_id=None,
                records=tuple(records),
                pna_reason="",
            )
        )

    audit = {
        "protocol": Protocol.P1.value,
        "scenario": scenario.scenario_id,
        "n_subjects": sum(len(group) for group in groups),
        "expected_subjects": scenario.expected_p1_subjects,
        "group_sizes": [len(group) for group in groups],
        "groups": {str(index + 1): list(group) for index, group in enumerate(groups)},
        "n_pna_folds": sum(1 for item in assignments if item.is_pna),
        **group_audit,
    }
    return SplitPlan(Protocol.P1, scenario.scenario_id, tuple(assignments), audit)


def assign_p1_groups(
    atoms: Sequence[AtomRecord], scenario: ScenarioConfig
) -> tuple[list[list[str]], dict[str, Any]]:
    """Assign subjects to five deterministic, class-covering groups.
    
    Group sizes differ by at most one."""

    n_groups = 5
    by_subject = _atoms_by_subject(atoms)
    official = set(scenario.labels)
    ordered = natural_subject_order(by_subject)

    complete = [
        subject_id
        for subject_id in ordered
        if {atom.label for atom in by_subject[subject_id]} == official
    ]
    incomplete = [subject_id for subject_id in ordered if subject_id not in set(complete)]

    if len(complete) < n_groups:
        raise PnaScenario(
            f"{scenario.scenario_id}: only {len(complete)} subjects cover all "
            f"{scenario.n_classes} classes, so five class-covering groups cannot be formed"
        )

    # Step 2: seed each group with one class-complete subject.
    groups: list[list[str]] = [[subject_id] for subject_id in complete[:n_groups]]

    # Steps 3 and 4: class-incomplete subjects first, then the remaining complete ones,
    # each into the currently smallest group, ties broken by the lowest group number.
    for subject_id in [*incomplete, *complete[n_groups:]]:
        target = min(range(n_groups), key=lambda position: (len(groups[position]), position))
        groups[target].append(subject_id)

    sizes = [len(group) for group in groups]
    if max(sizes) - min(sizes) > 1:
        raise ContractError(
            f"{scenario.scenario_id}: group sizes {sizes} differ by more than one subject"
        )
    return groups, {
        "n_class_complete_subjects": len(complete),
        "n_class_incomplete_subjects": len(incomplete),
        "class_incomplete_subjects": incomplete,
    }


class PnaScenario(ContractError):
    """The whole scenario cannot satisfy a protocol for data-availability reasons."""


# ---------------------------------------------------------------------------
# P2
# ---------------------------------------------------------------------------


def build_p2_splits(atoms: Sequence[AtomRecord], scenario: ScenarioConfig) -> SplitPlan:
    n_groups = 5
    minimum = 5
    official = set(scenario.labels)
    by_subject = _atoms_by_subject(atoms)

    assignments: list[Assignment] = []
    admitted: list[str] = []
    excluded: list[dict[str, Any]] = []

    for subject_id in natural_subject_order(by_subject):
        subject_atoms = by_subject[subject_id]
        by_label: dict[int, list[AtomRecord]] = defaultdict(list)
        for atom in subject_atoms:
            by_label[atom.label].append(atom)
        missing = sorted(official - set(by_label))
        too_small = {
            label: len(items) for label, items in sorted(by_label.items()) if len(items) < minimum
        }
        if missing or too_small:
            excluded.append(
                {
                    "subject_id": subject_id,
                    "missing_classes": missing,
                    "classes_below_minimum": too_small,
                }
            )
            continue
        admitted.append(subject_id)

        # Split each class into five deterministic contiguous chunks, then merge the
        # chunks that share an index into one group. All five windows of a 10 s atom
        # travel together because the atom, not the window, is the unit being split.
        group_atoms: list[list[AtomRecord]] = [[] for _ in range(n_groups)]
        for label in sorted(by_label):
            ordered = sorted(by_label[label], key=_p2_sort_key)
            chunks = np.array_split(np.asarray(ordered, dtype=object), n_groups)
            for index, chunk in enumerate(chunks):
                group_atoms[index].extend(chunk.tolist())

        for index in range(n_groups):
            fold = index + 1
            split_id = f"{subject_id}_fold-{fold}"
            test_ids = {atom.atom_id for atom in group_atoms[index]}
            records: list[SplitRecord] = []
            for group_index, group in enumerate(group_atoms):
                role = Role.TEST if group_index == index else Role.TRAIN
                for atom in group:
                    records.append(
                        _record(atom, Protocol.P2, split_id, fold, group_index + 1, role)
                    )
            _assert_roles_cover_classes(
                records,
                official,
                split_id,
                (Role.TRAIN, Role.TEST),
                {atom.atom_id: atom.label for atom in subject_atoms},
            )
            if len(test_ids) != len(group_atoms[index]):
                raise ContractError(f"{split_id}: duplicate atom inside the test group")
            assignments.append(
                Assignment(
                    protocol=Protocol.P2,
                    scenario_id=scenario.scenario_id,
                    split_id=split_id,
                    fold=fold,
                    subject_id=subject_id,
                    records=tuple(records),
                )
            )

    if not admitted:
        raise PnaScenario(
            f"{scenario.scenario_id}: no subject has at least {minimum} atoms in every class"
        )

    audit = {
        "protocol": Protocol.P2.value,
        "scenario": scenario.scenario_id,
        "n_subjects": len(admitted),
        "expected_subjects": scenario.expected_p2_subjects,
        "admitted_subjects": admitted,
        "excluded_subjects": excluded,
        "min_atoms_per_class": minimum,
        "n_pna_folds": 0,
    }
    return SplitPlan(Protocol.P2, scenario.scenario_id, tuple(assignments), audit)


def _p2_sort_key(atom: AtomRecord) -> tuple[Any, ...]:
    """Order atoms within each class by session, record and trial index or start time."""

    if atom.trial_index is not None:
        return (atom.session_id, atom.record_id, atom.trial_index, atom.atom_id)
    return (atom.record_id, atom.start_seconds, atom.atom_id)


# ---------------------------------------------------------------------------
# P3
# ---------------------------------------------------------------------------


def build_p3_splits(atoms: Sequence[AtomRecord], scenario: ScenarioConfig) -> SplitPlan:
    minimum_sessions = 3
    official = set(scenario.labels)
    by_subject = _atoms_by_subject(atoms)

    assignments: list[Assignment] = []
    admitted: list[str] = []
    excluded: list[dict[str, Any]] = []

    for subject_id in natural_subject_order(by_subject):
        subject_atoms = by_subject[subject_id]
        by_session: dict[str, list[AtomRecord]] = defaultdict(list)
        for atom in subject_atoms:
            by_session[atom.session_id].append(atom)
        complete = sorted(
            session_id
            for session_id, items in by_session.items()
            if {atom.label for atom in items} == official
        )
        if len(complete) < minimum_sessions:
            excluded.append(
                {
                    "subject_id": subject_id,
                    "n_complete_sessions": len(complete),
                    "reason": (
                        f"fewer than {minimum_sessions} sessions carry the full label set"
                    ),
                }
            )
            continue
        admitted.append(subject_id)
        n_sessions = len(complete)
        for index in range(n_sessions):
            fold = index + 1
            split_id = f"{subject_id}_sessionfold-{fold}"
            roles = {
                complete[index]: Role.TEST,
                complete[(index + 1) % n_sessions]: Role.VAL,
            }
            records = [
                _record(
                    atom,
                    Protocol.P3,
                    split_id,
                    fold,
                    complete.index(atom.session_id) + 1,
                    roles.get(atom.session_id, Role.TRAIN),
                )
                for session_id in complete
                for atom in by_session[session_id]
            ]
            _assert_roles_cover_classes(
                records,
                official,
                split_id,
                (Role.TRAIN, Role.VAL, Role.TEST),
                {atom.atom_id: atom.label for atom in subject_atoms},
            )
            assignments.append(
                Assignment(
                    protocol=Protocol.P3,
                    scenario_id=scenario.scenario_id,
                    split_id=split_id,
                    fold=fold,
                    subject_id=subject_id,
                    records=tuple(records),
                )
            )

    if not admitted:
        raise PnaScenario(
            f"{scenario.scenario_id}: no subject has {minimum_sessions} complete sessions"
        )
    audit = {
        "protocol": Protocol.P3.value,
        "scenario": scenario.scenario_id,
        "n_subjects": len(admitted),
        "admitted_subjects": admitted,
        "excluded_subjects": excluded,
        "n_pna_folds": 0,
    }
    return SplitPlan(Protocol.P3, scenario.scenario_id, tuple(assignments), audit)


# ---------------------------------------------------------------------------
# P4
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class P4Fold:
    """One fold's source-scenario half: four groups train, the fifth validates."""

    fold: int
    source_split_id: str
    source_records: tuple[SplitRecord, ...]


@dataclass(frozen=True, slots=True)
class P4Plan:
    """Five source folds and a shared target test assignment reused across all folds."""

    direction: str
    source_scenario_id: str
    target_scenario_id: str
    folds: tuple[P4Fold, ...]
    target_split_id: str
    target_records: tuple[SplitRecord, ...]
    audit: dict[str, Any]


def direction_name(source_scenario_id: str, target_scenario_id: str) -> str:
    return f"{source_scenario_id}_to_{target_scenario_id}"


def build_p4_splits(
    source_atoms: Sequence[AtomRecord],
    target_atoms: Sequence[AtomRecord],
    source_scenario: ScenarioConfig,
    target_scenario: ScenarioConfig,
) -> P4Plan:
    """Build zero-shot cross-dataset assignments.
    
    Source fold k validates on group k and trains on the other four groups. Every source
    model evaluates the full target test set. The caller checks compatible labels."""

    direction = direction_name(source_scenario.scenario_id, target_scenario.scenario_id)
    groups, group_audit = assign_p1_groups(source_atoms, source_scenario)
    by_subject = _atoms_by_subject(source_atoms)
    n_groups = len(groups)

    folds: list[P4Fold] = []
    for index in range(n_groups):
        fold = index + 1
        split_id = f"{direction}__fold-{fold}"
        val_group = groups[index]
        train_group = [
            subject_id
            for position, group in enumerate(groups)
            if position != index
            for subject_id in group
        ]
        records: list[SplitRecord] = []
        for role, subjects in ((Role.VAL, val_group), (Role.TRAIN, train_group)):
            for subject_id in subjects:
                group_id = _group_of(subject_id, groups)
                for atom in by_subject[subject_id]:
                    records.append(_record(atom, Protocol.P4, split_id, fold, group_id, role))
        folds.append(P4Fold(fold=fold, source_split_id=split_id, source_records=tuple(records)))

    target_split_id = f"{direction}__target"
    target_records = tuple(
        _record(atom, Protocol.P4, target_split_id, 1, 1, Role.TEST) for atom in target_atoms
    )

    audit = {
        "protocol": Protocol.P4.value,
        "direction": direction,
        "source_scenario": source_scenario.scenario_id,
        "target_scenario": target_scenario.scenario_id,
        "n_source_subjects": sum(len(group) for group in groups),
        "n_target_subjects": len({atom.subject_id for atom in target_atoms}),
        "n_target_atoms": len(target_records),
        "group_sizes": [len(group) for group in groups],
        **group_audit,
    }
    return P4Plan(
        direction=direction,
        source_scenario_id=source_scenario.scenario_id,
        target_scenario_id=target_scenario.scenario_id,
        folds=tuple(folds),
        target_split_id=target_split_id,
        target_records=target_records,
        audit=audit,
    )


def validate_p4_split(
    plan: P4Plan, source_atoms: Sequence[AtomRecord], target_atoms: Sequence[AtomRecord]
) -> None:
    """Every leakage/role check P4's shape needs that P1's does not already cover."""

    known_source = {atom.atom_id: atom for atom in source_atoms}
    known_target = {atom.atom_id: atom for atom in target_atoms}
    for fold in plan.folds:
        seen: set[str] = set()
        by_role: dict[Role, set[str]] = defaultdict(set)
        for record in fold.source_records:
            if record.atom_id not in known_source:
                raise ContractError(f"{fold.source_split_id}: unknown atom {record.atom_id}")
            if record.atom_id in seen:
                raise ContractError(
                    f"{fold.source_split_id}: atom {record.atom_id} appears in two roles"
                )
            if record.role is Role.TEST:
                raise ContractError(
                    f"{fold.source_split_id}: a P4 source fold must not carry a test role"
                )
            seen.add(record.atom_id)
            by_role[record.role].add(record.atom_id)
        if not by_role[Role.TRAIN] or not by_role[Role.VAL]:
            raise ContractError(f"{fold.source_split_id}: train or val is empty")
        subjects = {
            role: {known_source[atom_id].subject_id for atom_id in ids}
            for role, ids in by_role.items()
        }
        shared = subjects[Role.TRAIN] & subjects[Role.VAL]
        if shared:
            raise ContractError(
                f"{fold.source_split_id}: subject leakage between train and val: "
                f"{sorted(shared)[:5]}"
            )

    seen_target: set[str] = set()
    for record in plan.target_records:
        if record.atom_id not in known_target:
            raise ContractError(f"{plan.target_split_id}: unknown atom {record.atom_id}")
        if record.atom_id in seen_target:
            raise ContractError(f"{plan.target_split_id}: atom {record.atom_id} appears twice")
        if record.role is not Role.TEST:
            raise ContractError(f"{plan.target_split_id}: target records must all be role=test")
        seen_target.add(record.atom_id)
    if seen_target != {atom.atom_id for atom in target_atoms}:
        raise ContractError(
            f"{plan.target_split_id}: the target assignment does not cover every target atom "
            "exactly once"
        )


def build_p4_pair(
    config: Config,
    source_scenario_id: str,
    target_scenario_id: str,
    source_atoms: Sequence[AtomRecord],
    target_atoms: Sequence[AtomRecord],
) -> P4Plan:
    """Generate, validate and write one P4 source/target assignment pair."""

    pairs = {
        (str(pair["source"]), str(pair["target"]))
        for pair in config.protocols["P4"].get("pairs", [])
    }
    if (source_scenario_id, target_scenario_id) not in pairs:
        raise PnaScenario(
            f"{source_scenario_id}->{target_scenario_id} is not one of the configured "
            "protocols.P4.pairs"
        )
    source_scenario = config.scenario(source_scenario_id)
    target_scenario = config.scenario(target_scenario_id)
    if source_scenario.n_classes != target_scenario.n_classes:
        raise ContractError(
            f"{source_scenario_id}->{target_scenario_id}: source has "
            f"{source_scenario.n_classes} classes, target has {target_scenario.n_classes}"
        )
    if source_scenario.class_names != target_scenario.class_names:
        raise ContractError(
            f"{source_scenario_id}->{target_scenario_id}: class_names disagree "
            f"({source_scenario.class_names} vs {target_scenario.class_names})"
        )

    plan = build_p4_splits(source_atoms, target_atoms, source_scenario, target_scenario)
    validate_p4_split(plan, source_atoms, target_atoms)

    source_dir = config.path_for("splits") / source_scenario_id / Protocol.P4.value
    source_dir.mkdir(parents=True, exist_ok=True)
    for fold in plan.folds:
        path = source_dir / f"{fold.source_split_id}.csv"
        write_csv(path, [record.to_row() for record in fold.source_records], SPLIT_FIELDS)
        write_sidecar_hash(path)

    target_dir = config.path_for("splits") / target_scenario_id / Protocol.P4.value
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{plan.target_split_id}.csv"
    write_csv(target_path, [record.to_row() for record in plan.target_records], SPLIT_FIELDS)
    write_sidecar_hash(target_path)

    audit = dict(plan.audit)
    audit["config_hash"] = config.hash
    write_json(source_dir / f"{plan.direction}__split_audit.json", audit)
    LOGGER.info(
        "%s: %d source folds, %d target atoms",
        plan.direction,
        len(plan.folds),
        len(plan.target_records),
    )
    return plan


# ---------------------------------------------------------------------------
# validation, IO
# ---------------------------------------------------------------------------


def validate_split(assignment: Assignment, atoms: Sequence[AtomRecord]) -> None:
    """Every leakage check that does not depend on the protocol's own rotation."""

    if assignment.is_pna:
        if assignment.records:
            raise ContractError(f"{assignment.split_id}: a PNA assignment must hold no rows")
        return
    known = {atom.atom_id: atom for atom in atoms}
    seen: set[str] = set()
    by_role: dict[Role, set[str]] = defaultdict(set)
    for record in assignment.records:
        if record.atom_id not in known:
            raise ContractError(f"{assignment.split_id}: unknown atom {record.atom_id}")
        if record.atom_id in seen:
            raise ContractError(
                f"{assignment.split_id}: atom {record.atom_id} appears in two roles"
            )
        seen.add(record.atom_id)
        by_role[record.role].add(record.atom_id)
    if not by_role[Role.TRAIN] or not by_role[Role.TEST]:
        raise ContractError(f"{assignment.split_id}: train or test is empty")
    if assignment.protocol is Protocol.P2 and by_role[Role.VAL]:
        raise ContractError(f"{assignment.split_id}: P2 must not produce a validation role")

    if assignment.protocol is Protocol.P1:
        subjects = {
            role: {known[atom_id].subject_id for atom_id in ids} for role, ids in by_role.items()
        }
        for left, right in ((Role.TRAIN, Role.VAL), (Role.TRAIN, Role.TEST), (Role.VAL, Role.TEST)):
            shared = subjects.get(left, set()) & subjects.get(right, set())
            if shared:
                raise ContractError(
                    f"{assignment.split_id}: subject leakage between {left.value} and "
                    f"{right.value}: {sorted(shared)[:5]}"
                )
    if assignment.protocol is Protocol.P3:
        sessions = {
            role: {known[atom_id].session_id for atom_id in ids} for role, ids in by_role.items()
        }
        for left, right in ((Role.TRAIN, Role.VAL), (Role.TRAIN, Role.TEST), (Role.VAL, Role.TEST)):
            shared = sessions.get(left, set()) & sessions.get(right, set())
            if shared:
                raise ContractError(
                    f"{assignment.split_id}: session leakage between {left.value} and "
                    f"{right.value}: {sorted(shared)}"
                )


def validate_p2_coverage(plan: SplitPlan, atoms: Sequence[AtomRecord]) -> None:
    """Every admitted subject's atoms must be tested exactly once across the five folds."""

    admitted = set(plan.audit["admitted_subjects"])
    expected = {atom.atom_id for atom in atoms if atom.subject_id in admitted}
    tested: dict[str, int] = defaultdict(int)
    for assignment in plan.applicable:
        for record in assignment.records:
            if record.role is Role.TEST:
                tested[record.atom_id] += 1
    duplicated = {atom_id: count for atom_id, count in tested.items() if count != 1}
    missing = expected - set(tested)
    extra = set(tested) - expected
    if duplicated or missing or extra:
        raise ContractError(
            f"{plan.scenario_id}: P2 out-of-fold coverage is not exactly once "
            f"(duplicated={len(duplicated)}, missing={len(missing)}, unexpected={len(extra)})"
        )


def build_splits(
    config: Config,
    scenario_id: str,
    protocol: Protocol | str,
    atoms: Sequence[AtomRecord],
    *,
    strict_expected_counts: bool = True,
) -> SplitPlan:
    """Generate, validate and write one scenario/protocol assignment set."""

    selected = Protocol(str(protocol))
    scenario = config.scenario(scenario_id)
    builders = {
        Protocol.P1: build_p1_splits,
        Protocol.P2: build_p2_splits,
        Protocol.P3: build_p3_splits,
    }
    if selected not in builders:
        raise ContractError(
            f"{selected.value} has no split generator; P4 pairs are configured separately"
        )
    if selected is Protocol.P3:
        allowed = set(config.protocols["P3"].get("scenarios", []))
        if scenario_id not in allowed:
            raise PnaScenario(
                f"{scenario_id}: P3 runs only on {sorted(allowed)} (design document section 6.1)"
            )

    plan = builders[selected](atoms, scenario)
    for assignment in plan.assignments:
        validate_split(assignment, atoms)
    if selected is Protocol.P2:
        validate_p2_coverage(plan, atoms)
    _check_expected_counts(plan, scenario, strict=strict_expected_counts)

    directory = config.path_for("splits") / scenario_id / selected.value
    directory.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for assignment in plan.assignments:
        if assignment.is_pna:
            continue
        path = directory / f"{assignment.split_id}.csv"
        write_csv(path, [record.to_row() for record in assignment.records], SPLIT_FIELDS)
        write_sidecar_hash(path)
        written.append(path.name)
    audit = dict(plan.audit)
    audit["written_files"] = written
    audit["pna"] = [
        {"split_id": item.split_id, "reason": item.pna_reason}
        for item in plan.assignments
        if item.is_pna
    ]
    audit["config_hash"] = config.hash
    write_json(directory / "split_audit.json", audit)
    LOGGER.info(
        "%s/%s: %d applicable assignments, %d PNA",
        scenario_id,
        selected.value,
        len(plan.applicable),
        len(audit["pna"]),
    )
    return plan


def read_split(path: str | Path) -> list[SplitRecord]:
    return [SplitRecord.from_row(row) for row in read_csv(path)]


def split_path(config: Config, scenario_id: str, protocol: Protocol | str, split_id: str) -> Path:
    return (
        config.path_for("splits")
        / scenario_id
        / Protocol(str(protocol)).value
        / f"{split_id}.csv"
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _atoms_by_subject(atoms: Sequence[AtomRecord]) -> dict[str, list[AtomRecord]]:
    if not atoms:
        raise ContractError("cannot split an empty atom inventory")
    scenarios = {atom.scenario for atom in atoms}
    if len(scenarios) != 1:
        raise ContractError(f"split input mixes scenarios: {sorted(scenarios)}")
    grouped: dict[str, list[AtomRecord]] = defaultdict(list)
    for atom in atoms:
        grouped[atom.subject_id].append(atom)
    return dict(grouped)


def _labels_of(subjects: Sequence[str], by_subject: dict[str, list[AtomRecord]]) -> set[int]:
    return {atom.label for subject_id in subjects for atom in by_subject[subject_id]}


def _group_of(subject_id: str, groups: Sequence[Sequence[str]]) -> int:
    for index, group in enumerate(groups):
        if subject_id in group:
            return index + 1
    raise ContractError(f"subject {subject_id} is in no group")


def _record(
    atom: AtomRecord,
    protocol: Protocol,
    split_id: str,
    fold: int,
    group_id: int,
    role: Role,
) -> SplitRecord:
    return SplitRecord(
        atom_id=atom.atom_id,
        dataset=atom.dataset,
        scenario=atom.scenario,
        subject_id=atom.subject_id,
        protocol=protocol,
        split_id=split_id,
        fold=fold,
        group_id=group_id,
        role=role,
    )


def _assert_roles_cover_classes(
    records: Sequence[SplitRecord],
    official: set[int],
    split_id: str,
    roles: Sequence[Role],
    label_of: dict[str, int],
) -> None:
    """P2 and P3 admit a subject only when every role of every fold is class-complete.

    Unlike P1, an incomplete role here is a bug in admission rather than a PNA: the
    admission rule already guaranteed enough atoms per class.
    """

    labels_by_role: dict[Role, set[int]] = defaultdict(set)
    for record in records:
        labels_by_role[record.role].add(label_of[record.atom_id])
    for role in roles:
        missing = sorted(official - labels_by_role[role])
        if missing:
            raise ContractError(
                f"{split_id}: role {role.value} does not cover classes {missing}"
            )


def _check_expected_counts(plan: SplitPlan, scenario: ScenarioConfig, *, strict: bool) -> None:
    """Require the configured subject count after atom generation and label mapping."""

    expected = plan.audit.get("expected_subjects")
    if expected is None:
        return
    actual = plan.audit["n_subjects"]
    if int(actual) == int(expected):
        return
    message = (
        f"{scenario.scenario_id}/{plan.protocol.value}: {actual} qualified subjects but the "
        f"design document verified {expected}. Check atom generation and the label mapping "
        "before running anything formal."
    )
    if strict:
        raise ContractError(message)
    LOGGER.warning("%s", message)
