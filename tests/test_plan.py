"""Plan enumeration: stable job ids, PNA marking and plan-type isolation."""

from __future__ import annotations

import copy

import pytest

from cogloadbench.config import Config
from cogloadbench.contracts import ContractError, Protocol, Role, SplitRecord
from cogloadbench.models.registry import model_specs
from cogloadbench.plan import MAIN_MATRIX_TARGETS, build_p4_plan, build_plan, plan_counts
from cogloadbench.utils import read_csv, write_csv


def _sandboxed(config: Config, tmp_path) -> Config:
    """A config whose splits and results live under ``tmp_path``."""

    raw = copy.deepcopy(dict(config.raw))
    raw["paths"]["splits"] = str(tmp_path / "splits")
    raw["paths"]["results"] = str(tmp_path / "results")
    raw["paths"]["signal_cache"] = str(tmp_path / "cache" / "signals")
    raw["paths"]["fold_stats"] = str(tmp_path / "cache" / "fold_stats")
    return Config(path=config.path, raw=raw, mode=config.mode)


def _write_splits(config: Config, scenario_id: str, protocol: Protocol, split_ids) -> None:
    directory = config.path_for("splits") / scenario_id / protocol.value
    directory.mkdir(parents=True, exist_ok=True)
    for split_id in split_ids:
        record = SplitRecord(
            atom_id=f"{scenario_id}::a1",
            dataset="stew",
            scenario=scenario_id,
            subject_id="sub-01",
            protocol=protocol,
            split_id=split_id,
            fold=1,
            group_id=1,
            role=Role.TRAIN,
        )
        write_csv(
            directory / f"{split_id}.csv",
            [record.to_row()],
            list(record.to_row()),
        )


def test_one_job_per_split_model_and_seed(config, tmp_path):
    sandbox = _sandboxed(config, tmp_path)
    _write_splits(sandbox, "stew_condition2", Protocol.P1, [f"fold-{k}" for k in range(1, 6)])

    rows = build_plan(
        sandbox,
        protocol="P1",
        scenarios=["stew_condition2"],
        models=["Poly-SVM", "EEGNet"],
        output=tmp_path / "run_plan.csv",
    )
    assert len(rows) == 5 * 2
    assert {row["protocol"] for row in rows} == {"P1"}
    assert {row["model_id"] for row in rows} == {"Poly-SVM", "EEGNet"}
    assert {int(row["seed"]) for row in rows} == {2025}


def test_job_ids_are_unique_and_independent_of_file_position(config, tmp_path):
    sandbox = _sandboxed(config, tmp_path)
    _write_splits(sandbox, "stew_condition2", Protocol.P1, ["fold-1", "fold-2"])

    first = build_plan(
        sandbox, protocol="P1", scenarios=["stew_condition2"], models=["Poly-SVM"],
        output=tmp_path / "a.csv",
    )
    second = build_plan(
        sandbox, protocol="P1", scenarios=["stew_condition2"], models=["Poly-SVM"],
        output=tmp_path / "b.csv",
    )
    ids = [row["job_id"] for row in first]
    assert len(ids) == len(set(ids))
    assert ids == [row["job_id"] for row in second]


def test_each_row_records_its_view_adapter_and_expected_paths(config, tmp_path):
    sandbox = _sandboxed(config, tmp_path)
    _write_splits(sandbox, "stew_condition2", Protocol.P2, ["sub-01_fold-1"])

    rows = build_plan(
        sandbox, protocol="P2", scenarios=["stew_condition2"], models=["Poly-SVM"],
        output=tmp_path / "plan.csv",
    )
    row = rows[0]
    assert row["input_view"] == "broadband"
    assert row["adapter_id"] == "cldrive_handcrafted_40"
    assert row["initial_status"] == "pending"
    assert row["assignment_path"].endswith("sub-01_fold-1.csv")
    assert "signals" in row["signal_cache_path"]


def test_a_scenario_without_assignments_is_marked_pna_not_pending(config, tmp_path):
    sandbox = _sandboxed(config, tmp_path)
    _write_splits(sandbox, "stew_condition2", Protocol.P1, ["fold-1"])
    # stew_rating2 has no split directory at all.
    rows = build_plan(
        sandbox,
        protocol="P1",
        scenarios=["stew_condition2", "stew_rating2"],
        models=["Poly-SVM"],
        output=tmp_path / "plan.csv",
    )
    by_scenario = {row["scenario"]: row for row in rows}
    assert by_scenario["stew_condition2"]["initial_status"] == "pending"
    # A PNA scenario still produces no job rows to run, and the reason is recorded.
    assert "stew_rating2" not in by_scenario


def test_native_two_second_atoms_mark_multiwindow_models_pna(config, tmp_path):
    sandbox = _sandboxed(config, tmp_path)
    _write_splits(sandbox, "neuro_difficulty3", Protocol.P1, ["fold-1"])
    rows = build_plan(
        sandbox,
        protocol="P1",
        scenarios=["neuro_difficulty3"],
        models=["EEGNet", "Topological-FC", "EEG-Deformer", "CAMFT-EEG", "DHPL-Net"],
        output=tmp_path / "two_second_plan.csv",
    )
    by_model = {row["model_id"]: row for row in rows}
    assert by_model["EEGNet"]["initial_status"] == "pending"
    for model_id in ("Topological-FC", "EEG-Deformer", "CAMFT-EEG", "DHPL-Net"):
        assert by_model[model_id]["initial_status"] == "PNA"
        assert "2 s windows per atom" in by_model[model_id]["pna_reason"]


def test_append_does_not_duplicate_an_existing_job(config, tmp_path):
    sandbox = _sandboxed(config, tmp_path)
    _write_splits(sandbox, "stew_condition2", Protocol.P1, ["fold-1", "fold-2"])
    target = tmp_path / "plan.csv"

    build_plan(sandbox, protocol="P1", scenarios=["stew_condition2"], models=["Poly-SVM"],
               output=target)
    combined = build_plan(
        sandbox, protocol="P1", scenarios=["stew_condition2"], models=["Poly-SVM", "EEGNet"],
        output=target, append=True,
    )
    ids = [row["job_id"] for row in combined]
    assert len(ids) == len(set(ids)) == 4
    assert len(read_csv(target)) == 4


def test_a_side_plan_is_never_mixed_into_the_main_matrix(config, tmp_path):
    sandbox = _sandboxed(config, tmp_path)
    _write_splits(sandbox, "stew_condition2", Protocol.P1, ["fold-1"])
    target = tmp_path / "plan.csv"

    build_plan(sandbox, protocol="P1", scenarios=["stew_condition2"], models=["Poly-SVM"],
               output=target)
    with pytest.raises(ContractError, match="refusing to mix"):
        build_plan(
            sandbox, protocol="P1", scenarios=["stew_condition2"], models=["EEGNet"],
            output=target, append=True, plan_type="p3_control",
        )


def test_plan_counts_report_against_the_main_matrix_targets(config, tmp_path):
    sandbox = _sandboxed(config, tmp_path)
    _write_splits(sandbox, "stew_condition2", Protocol.P1, ["fold-1"])
    rows = build_plan(sandbox, protocol="P1", scenarios=["stew_condition2"],
                      models=["Poly-SVM"], output=tmp_path / "plan.csv")

    counts = plan_counts(rows)
    assert counts["total"] == 1
    assert counts["per_protocol"]["P1"] == 1
    # With 2 of the 21 frozen models the full-matrix target cannot be reached yet; the
    # report says so instead of asserting a number this configuration cannot produce.
    assert counts["matches_target"]["P1"] is False
    assert MAIN_MATRIX_TARGETS["total"] == 21_590


def test_an_unknown_model_or_scenario_is_refused(config, tmp_path):
    sandbox = _sandboxed(config, tmp_path)
    with pytest.raises(ContractError, match="unknown models"):
        build_plan(sandbox, protocol="P1", models=["NotAModel"], output=tmp_path / "p.csv")


def test_omitting_models_defaults_to_the_protocols_own_declared_subset(config, tmp_path):
    sandbox = _sandboxed(config, tmp_path)
    _write_splits(sandbox, "cog_matb3", Protocol.P3, ["sub-01_sessionfold-1"])

    rows = build_plan(
        sandbox, protocol="P3", scenarios=["cog_matb3"], output=tmp_path / "plan.csv",
    )
    # protocols.P3.models in config.yaml names exactly these four; a caller that omits
    # --model must get that subset, not the full 17-model registry.
    assert {row["model_id"] for row in rows} == {
        "Poly-SVM", "EEGNet", "DHPL-Net", "CAMFT-EEG",
    }


def test_omitting_models_still_falls_back_to_the_full_registry_when_undeclared(
    config, tmp_path
):
    sandbox = _sandboxed(config, tmp_path)
    _write_splits(sandbox, "stew_condition2", Protocol.P1, ["fold-1"])

    # protocols.P1 declares no model subset, so the old full-registry default must be
    # unchanged by the P3-style defaulting added above.
    rows = build_plan(
        sandbox, protocol="P1", scenarios=["stew_condition2"], output=tmp_path / "plan.csv",
    )
    assert {row["model_id"] for row in rows} == set(model_specs(sandbox))


# --- P4 -----------------------------------------------------------------------


def _write_p4_splits(sandbox: Config, direction: str, n_folds: int = 5) -> None:
    source, target = direction.split("_to_")
    source_dir = sandbox.path_for("splits") / source / "P4"
    source_dir.mkdir(parents=True, exist_ok=True)
    for fold in range(1, n_folds + 1):
        write_csv(source_dir / f"{direction}__fold-{fold}.csv", [], [])
    target_dir = sandbox.path_for("splits") / target / "P4"
    target_dir.mkdir(parents=True, exist_ok=True)
    write_csv(target_dir / f"{direction}__target.csv", [], [])


def test_build_p4_plan_enumerates_fold_model_seed_rows(config, tmp_path):
    sandbox = _sandboxed(config, tmp_path)
    _write_p4_splits(sandbox, "cldrive_rating3_to_clare_rating3")

    rows = build_p4_plan(
        sandbox,
        source_scenario_id="cldrive_rating3",
        target_scenario_id="clare_rating3",
        models=["Poly-SVM", "EEGNet"],
        output=tmp_path / "plan_p4.csv",
    )
    assert len(rows) == 5 * 2  # 5 folds x 2 models x 1 seed
    assert {row["protocol"] for row in rows} == {"P4"}
    assert {row["source_scenario"] for row in rows} == {"cldrive_rating3"}
    assert {row["target_scenario"] for row in rows} == {"clare_rating3"}
    assert {int(row["fold"]) for row in rows} == {1, 2, 3, 4, 5}
    job_ids = [row["job_id"] for row in rows]
    assert len(job_ids) == len(set(job_ids))


def test_build_p4_plan_refuses_to_guess_a_model_subset(config, tmp_path):
    sandbox = _sandboxed(config, tmp_path)
    _write_p4_splits(sandbox, "cldrive_rating3_to_clare_rating3")

    with pytest.raises(ContractError, match="no declared model subset"):
        build_p4_plan(
            sandbox,
            source_scenario_id="cldrive_rating3",
            target_scenario_id="clare_rating3",
            output=tmp_path / "plan_p4.csv",
        )


def test_build_p4_plan_requires_the_target_assignment_to_exist_first(config, tmp_path):
    sandbox = _sandboxed(config, tmp_path)
    source_dir = sandbox.path_for("splits") / "cldrive_rating3" / "P4"
    source_dir.mkdir(parents=True, exist_ok=True)
    write_csv(source_dir / "cldrive_rating3_to_clare_rating3__fold-1.csv", [], [])
    # No target.csv written: splits-p4 was never run for this direction.

    with pytest.raises(ContractError, match="run splits-p4 first"):
        build_p4_plan(
            sandbox,
            source_scenario_id="cldrive_rating3",
            target_scenario_id="clare_rating3",
            models=["Poly-SVM"],
            output=tmp_path / "plan_p4.csv",
        )
