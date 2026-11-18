"""P1/P2/P3/P4 assignment rules."""

from __future__ import annotations

import copy
import dataclasses

import pytest
from conftest import make_atom, synthetic_atoms, synthetic_scenario

from cogloadbench.config import Config
from cogloadbench.contracts import ContractError, Protocol, Role
from cogloadbench.splits import (
    PnaScenario,
    assign_p1_groups,
    build_p1_splits,
    build_p2_splits,
    build_p3_splits,
    build_p4_pair,
    build_p4_splits,
    validate_p2_coverage,
    validate_p4_split,
    validate_split,
)

# --- P1 ---------------------------------------------------------------------


def test_p1_seeds_five_groups_then_fills_the_smallest_group_first():
    atoms = synthetic_atoms(n_subjects=21, missing_class_subjects=("sub-07",))
    scenario = synthetic_scenario(expected_p1=21, expected_p2=20)
    groups, audit = assign_p1_groups(atoms, scenario)

    assert [len(group) for group in groups] == [5, 4, 4, 4, 4]
    assert max(len(g) for g in groups) - min(len(g) for g in groups) <= 1
    assert audit["n_class_incomplete_subjects"] == 1
    # The class-incomplete subject is placed before the remaining complete ones, so it
    # lands in the first group that is still smallest.
    assert "sub-07" in groups[0]
    # Every group is seeded with a class-complete subject.
    assert [group[0] for group in groups] == [f"sub-{n:02d}" for n in (1, 2, 3, 4, 5)]


def test_p1_grouping_is_deterministic_without_a_seed():
    atoms = synthetic_atoms(n_subjects=13)
    scenario = synthetic_scenario(expected_p1=13, expected_p2=13)
    first, _ = assign_p1_groups(atoms, scenario)
    second, _ = assign_p1_groups(list(reversed(atoms)), scenario)
    assert first == second


def test_p1_rotation_tests_each_subject_once_and_validates_each_subject_once():
    atoms = synthetic_atoms(n_subjects=10)
    scenario = synthetic_scenario()
    plan = build_p1_splits(atoms, scenario)
    assert len(plan.applicable) == 5

    tested: list[str] = []
    validated: list[str] = []
    for assignment in plan.applicable:
        by_role = {role: set() for role in Role}
        for record in assignment.records:
            by_role[record.role].add(record.subject_id)
        tested.extend(by_role[Role.TEST])
        validated.extend(by_role[Role.VAL])
        assert not by_role[Role.TRAIN] & by_role[Role.VAL]
        assert not by_role[Role.TRAIN] & by_role[Role.TEST]
        assert not by_role[Role.VAL] & by_role[Role.TEST]
        validate_split(assignment, atoms)

    assert sorted(tested) == sorted({atom.subject_id for atom in atoms})
    assert sorted(validated) == sorted({atom.subject_id for atom in atoms})


def test_p1_reports_pna_when_five_class_complete_subjects_do_not_exist():
    atoms = synthetic_atoms(
        n_subjects=6, missing_class_subjects=("sub-01", "sub-02", "sub-03")
    )
    scenario = synthetic_scenario(expected_p1=6, expected_p2=3)
    with pytest.raises(PnaScenario, match="cover all"):
        assign_p1_groups(atoms, scenario)


# --- P2 ---------------------------------------------------------------------


def test_p2_tests_one_group_and_trains_on_the_other_four():
    atoms = synthetic_atoms(n_subjects=3, per_class=10)
    scenario = synthetic_scenario(expected_p1=3, expected_p2=3)
    plan = build_p2_splits(atoms, scenario)

    assert len(plan.applicable) == 15  # 3 subjects x 5 folds
    for assignment in plan.applicable:
        roles = {record.role for record in assignment.records}
        assert roles == {Role.TRAIN, Role.TEST}  # never a validation role
        test_atoms = {r.atom_id for r in assignment.records if r.role is Role.TEST}
        train_atoms = {r.atom_id for r in assignment.records if r.role is Role.TRAIN}
        assert not test_atoms & train_atoms
        assert len(test_atoms) == 6  # 3 classes x 10 atoms / 5 groups
        validate_split(assignment, atoms)


def test_p2_predicts_every_admitted_atom_exactly_once():
    atoms = synthetic_atoms(n_subjects=4, per_class=7)
    scenario = synthetic_scenario(expected_p1=4, expected_p2=4)
    plan = build_p2_splits(atoms, scenario)
    validate_p2_coverage(plan, atoms)  # raises unless coverage is exactly once


def test_p2_excludes_only_the_subject_that_fails_admission():
    atoms = synthetic_atoms(n_subjects=4, per_class=6)
    # sub-03 keeps only 4 atoms of class 0, one below the frozen minimum of 5.
    atoms = [
        atom
        for atom in atoms
        if not (atom.subject_id == "sub-03" and atom.label == 0 and atom.start_sample >= 4 * 2560)
    ]
    scenario = synthetic_scenario(expected_p1=4, expected_p2=3)
    plan = build_p2_splits(atoms, scenario)

    assert plan.audit["n_subjects"] == 3
    excluded = {row["subject_id"] for row in plan.audit["excluded_subjects"]}
    assert excluded == {"sub-03"}
    assert "sub-01" in plan.audit["admitted_subjects"]  # the others are untouched


def test_p2_windows_of_one_atom_never_split_across_roles():
    atoms = synthetic_atoms(n_subjects=2, per_class=5)
    scenario = synthetic_scenario(expected_p1=2, expected_p2=2)
    plan = build_p2_splits(atoms, scenario)
    for assignment in plan.applicable:
        seen = [record.atom_id for record in assignment.records]
        assert len(seen) == len(set(seen))  # one row per atom, so one role per atom


def test_p2_is_reproducible():
    atoms = synthetic_atoms(n_subjects=3, per_class=8)
    scenario = synthetic_scenario(expected_p1=3, expected_p2=3)
    first = build_p2_splits(atoms, scenario)
    second = build_p2_splits(list(reversed(atoms)), scenario)
    assert [a.records for a in first.assignments] == [a.records for a in second.assignments]


# --- P3 ---------------------------------------------------------------------


def _three_session_atoms(n_subjects: int = 2, per_class: int = 4) -> list:
    atoms = []
    for number in range(1, n_subjects + 1):
        subject = f"sub-{number:02d}"
        for session in ("S1", "S2", "S3"):
            index = 0
            for label in range(3):
                for _ in range(per_class):
                    atoms.append(
                        make_atom(subject=subject, label=label, index=index, session=session)
                    )
                    index += 1
    return atoms


def test_p3_rotates_sessions_and_keeps_them_mutually_exclusive():
    atoms = _three_session_atoms()
    scenario = synthetic_scenario(expected_p1=2, expected_p2=2)
    plan = build_p3_splits(atoms, scenario)

    assert len(plan.applicable) == 6  # 2 subjects x 3 session folds
    for assignment in plan.applicable:
        sessions = {role: set() for role in Role}
        for record in assignment.records:
            atom = next(a for a in atoms if a.atom_id == record.atom_id)
            sessions[record.role].add(atom.session_id)
        assert len(sessions[Role.TEST]) == 1
        assert len(sessions[Role.VAL]) == 1
        assert not sessions[Role.TRAIN] & sessions[Role.TEST]
        assert not sessions[Role.TRAIN] & sessions[Role.VAL]
        assert not sessions[Role.VAL] & sessions[Role.TEST]
        validate_split(assignment, atoms)


def test_p3_excludes_a_subject_with_fewer_than_three_complete_sessions():
    atoms = [atom for atom in _three_session_atoms() if
             not (atom.subject_id == "sub-02" and atom.session_id == "S3")]
    scenario = synthetic_scenario(expected_p1=2, expected_p2=2)
    plan = build_p3_splits(atoms, scenario)
    assert plan.audit["admitted_subjects"] == ["sub-01"]
    assert plan.audit["excluded_subjects"][0]["subject_id"] == "sub-02"


# --- P4 ---------------------------------------------------------------------


def _target_scenario(source_scenario):
    """A second scenario id with the same shape, as the two configured P4 pairs have."""

    return dataclasses.replace(
        source_scenario, scenario_id="synthetic3_target", dataset_id="synthetic_target"
    )


def test_p4_source_folds_train_four_groups_and_validate_the_fifth():
    source_atoms = synthetic_atoms(n_subjects=6)
    source_scenario = synthetic_scenario(expected_p1=6, expected_p2=6)
    target_scenario = _target_scenario(source_scenario)
    target_atoms = [
        make_atom(subject="sub-01", label=label, index=label, scenario=target_scenario.scenario_id)
        for label in range(3)
    ]

    plan = build_p4_splits(source_atoms, target_atoms, source_scenario, target_scenario)

    assert plan.direction == "synthetic3_to_synthetic3_target"
    assert len(plan.folds) == 5
    for fold in plan.folds:
        roles = {record.role for record in fold.source_records}
        assert roles == {Role.TRAIN, Role.VAL}
        val_subjects = {r.subject_id for r in fold.source_records if r.role is Role.VAL}
        train_subjects = {r.subject_id for r in fold.source_records if r.role is Role.TRAIN}
        assert not val_subjects & train_subjects
    # Every source subject validates in exactly one fold, same shape as P1's test role.
    validated_per_fold = [
        {r.subject_id for r in fold.source_records if r.role is Role.VAL} for fold in plan.folds
    ]
    all_validated = set().union(*validated_per_fold)
    assert all_validated == {atom.subject_id for atom in source_atoms}
    for left in range(len(validated_per_fold)):
        for right in range(left + 1, len(validated_per_fold)):
            assert not validated_per_fold[left] & validated_per_fold[right]


def test_p4_target_assignment_is_shared_across_folds_and_test_only():
    source_atoms = synthetic_atoms(n_subjects=6)
    source_scenario = synthetic_scenario(expected_p1=6, expected_p2=6)
    target_scenario = _target_scenario(source_scenario)
    target_atoms = [
        make_atom(
            subject=f"sub-{n:02d}", label=label, index=label, scenario=target_scenario.scenario_id
        )
        for n in (1, 2, 3)
        for label in range(3)
    ]

    plan = build_p4_splits(source_atoms, target_atoms, source_scenario, target_scenario)

    assert len(plan.target_records) == len(target_atoms)
    assert {record.role for record in plan.target_records} == {Role.TEST}
    assert {record.atom_id for record in plan.target_records} == {
        atom.atom_id for atom in target_atoms
    }
    validate_p4_split(plan, source_atoms, target_atoms)  # raises on any violation


def test_p4_source_fold_leakage_between_train_and_val_is_caught():
    source_atoms = synthetic_atoms(n_subjects=6)
    source_scenario = synthetic_scenario(expected_p1=6, expected_p2=6)
    target_scenario = _target_scenario(source_scenario)
    target_atoms = [
        make_atom(subject="sub-01", label=0, index=0, scenario=target_scenario.scenario_id)
    ]
    plan = build_p4_splits(source_atoms, target_atoms, source_scenario, target_scenario)

    leaking_fold = dataclasses.replace(
        plan.folds[0],
        source_records=(
            *plan.folds[0].source_records,
            dataclasses.replace(
                next(r for r in plan.folds[0].source_records if r.role is Role.VAL),
                role=Role.TRAIN,
            ),
        ),
    )
    broken = dataclasses.replace(plan, folds=(leaking_fold, *plan.folds[1:]))
    with pytest.raises(ContractError, match="appears in two roles"):
        validate_p4_split(broken, source_atoms, target_atoms)


def test_p4_pair_not_in_config_is_pna(config):
    with pytest.raises(PnaScenario, match="not one of the configured"):
        build_p4_pair(config, "stew_condition2", "stew_rating2", [], [])


def _sandboxed_splits_config(config: Config, tmp_path) -> Config:
    raw = copy.deepcopy(dict(config.raw))
    raw["paths"]["splits"] = str(tmp_path / "splits")
    return Config(path=config.path, raw=raw, mode=config.mode)


def test_p4_pair_writes_source_folds_and_target_assignment_to_disk(config, tmp_path):
    sandbox = _sandboxed_splits_config(config, tmp_path)
    source_atoms = [
        make_atom(subject=f"sub-{n:02d}", label=label, index=label, scenario="cldrive_rating3")
        for n in range(1, 7)
        for label in range(3)
    ]
    target_atoms = [
        make_atom(subject=f"sub-{n:02d}", label=label, index=label, scenario="clare_rating3")
        for n in range(1, 4)
        for label in range(3)
    ]

    plan = build_p4_pair(sandbox, "cldrive_rating3", "clare_rating3", source_atoms, target_atoms)

    assert plan.direction == "cldrive_rating3_to_clare_rating3"
    source_dir = tmp_path / "splits" / "cldrive_rating3" / "P4"
    target_dir = tmp_path / "splits" / "clare_rating3" / "P4"
    assert len(list(source_dir.glob("*__fold-*.csv"))) == 5
    assert (target_dir / f"{plan.direction}__target.csv").is_file()
    assert (source_dir / f"{plan.direction}__split_audit.json").is_file()


def test_p4_pair_refuses_mismatched_class_counts(config, tmp_path):
    sandbox = _sandboxed_splits_config(config, tmp_path)
    raw = copy.deepcopy(dict(sandbox.raw))
    # A pair the real design document never configures: cldrive_rating3 is 3-class,
    # eegmat_rest_math2 is 2-class. Fabricating it here is the only way to reach the
    # n_classes/class_names guard, since every pair config.yaml actually declares agrees.
    raw["protocols"]["P4"]["pairs"] = [{"source": "cldrive_rating3", "target": "eegmat_rest_math2"}]
    mismatched = Config(path=sandbox.path, raw=raw, mode=sandbox.mode)
    with pytest.raises(ContractError, match="classes"):
        build_p4_pair(mismatched, "cldrive_rating3", "eegmat_rest_math2", [], [])


# --- shared -----------------------------------------------------------------


def test_a_split_mixing_two_scenarios_is_refused():
    atoms = synthetic_atoms(n_subjects=5)
    other = make_atom(subject="sub-01", label=0, index=999, scenario="other3")
    with pytest.raises(ContractError, match="mixes scenarios"):
        build_p2_splits([*atoms, other], synthetic_scenario())


def test_p2_split_records_refuse_a_validation_role():
    from cogloadbench.contracts import SplitRecord

    with pytest.raises(ContractError, match="no validation role"):
        SplitRecord(
            atom_id="a",
            dataset="d",
            scenario="s",
            subject_id="sub-01",
            protocol=Protocol.P2,
            split_id="sub-01_fold-1",
            fold=1,
            group_id=1,
            role=Role.VAL,
        )
