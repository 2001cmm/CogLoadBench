"""Execution bookkeeping: resume, continue-on-failure and explicit retry."""

from __future__ import annotations

import pytest

from cogloadbench.contracts import ContractError, RunStatus
from cogloadbench.execute import STATUS_FIELDS, execute_plan
from cogloadbench.plan import PLAN_FIELDS
from cogloadbench.utils import read_csv, write_csv


def _plan_row(job_id: str, **overrides) -> dict[str, object]:
    row = {
        "job_id": job_id,
        "plan_type": "main",
        "dataset": "stew",
        "scenario": "stew_condition2",
        "protocol": "P2",
        "split_id": f"sub-01_fold-{job_id[-1]}",
        "model_id": "Poly-SVM",
        "seed": 2025,
        "input_view": "filterbank",
        "adapter_id": "band_log_variance",
        "assignment_path": "",
        "signal_cache_path": "",
        "fold_stats_path": "",
        "low_resolution_expected": 0,
        "expected_output_dir": "",
        "initial_status": "pending",
        "pna_reason": "",
    }
    row.update(overrides)
    return row


class _FakeResult:
    def __init__(self, status: RunStatus, run_dir, error_type: str = "", message: str = "") -> None:
        self.status = status
        self.run_id = "run"
        self.run_dir = run_dir
        self.receipt = type(
            "R", (), {"error_type": error_type, "error_message": message}
        )()


@pytest.fixture
def plan_file(tmp_path):
    path = tmp_path / "run_plan.csv"
    write_csv(path, [_plan_row("job-1"), _plan_row("job-2"), _plan_row("job-3")], PLAN_FIELDS)
    return path


def test_a_failing_job_does_not_stop_the_rest_of_the_plan(config, plan_file, tmp_path, monkeypatch):
    calls: list[str] = []

    def fake_run_job(_config, **kwargs):
        calls.append(kwargs["split_id"])
        if kwargs["split_id"].endswith("2"):
            return _FakeResult(RunStatus.FAILED, tmp_path, "ContractError", "boom")
        return _FakeResult(RunStatus.SUCCESS, tmp_path)

    monkeypatch.setattr("cogloadbench.execute.run_job", fake_run_job)
    report = execute_plan(config, plan_path=plan_file)

    assert len(calls) == 3  # the failure did not abort the batch
    assert report["success"] == 2
    assert report["failed"] == 1


def test_a_completed_job_is_skipped_on_the_next_run(config, plan_file, tmp_path, monkeypatch):
    calls: list[str] = []

    def fake_run_job(_config, **kwargs):
        calls.append(kwargs["split_id"])
        return _FakeResult(RunStatus.SUCCESS, tmp_path)

    monkeypatch.setattr("cogloadbench.execute.run_job", fake_run_job)
    execute_plan(config, plan_path=plan_file)
    assert len(calls) == 3

    calls.clear()
    report = execute_plan(config, plan_path=plan_file)
    assert calls == []  # nothing rerun
    assert report["skipped"] == 3
    assert report["success"] == 0


def test_a_failed_job_is_retried_only_when_asked(config, plan_file, tmp_path, monkeypatch):
    outcomes = {"fail": True}

    def fake_run_job(_config, **kwargs):
        if outcomes["fail"]:
            return _FakeResult(RunStatus.FAILED, tmp_path, "ContractError", "boom")
        return _FakeResult(RunStatus.SUCCESS, tmp_path)

    monkeypatch.setattr("cogloadbench.execute.run_job", fake_run_job)
    execute_plan(config, plan_path=plan_file)

    # Without the flag the failure is preserved, not silently retried.
    report = execute_plan(config, plan_path=plan_file)
    assert report["skipped"] == 3 and report["success"] == 0

    outcomes["fail"] = False
    report = execute_plan(config, plan_path=plan_file, retry_failed=True)
    assert report["success"] == 3


def test_a_pna_job_never_starts_training(config, tmp_path, monkeypatch):
    path = tmp_path / "run_plan.csv"
    write_csv(
        path,
        [_plan_row("job-1", initial_status="PNA", pna_reason="no class-complete subjects")],
        PLAN_FIELDS,
    )

    def fail_if_called(_config, **_kwargs):
        raise AssertionError("a PNA job must not be trained")

    monkeypatch.setattr("cogloadbench.execute.run_job", fail_if_called)
    report = execute_plan(config, plan_path=path)

    assert report["pna"] == 1
    status = read_csv(path.with_name("run_status.csv"))[0]
    assert status["current_status"] == "PNA"
    assert "no class-complete subjects" in status["error_message"]


def test_status_is_written_after_every_job_so_an_interrupt_leaves_a_usable_file(
    config, plan_file, tmp_path, monkeypatch
):
    def fake_run_job(_config, **kwargs):
        if kwargs["split_id"].endswith("3"):
            raise KeyboardInterrupt
        return _FakeResult(RunStatus.SUCCESS, tmp_path)

    monkeypatch.setattr("cogloadbench.execute.run_job", fake_run_job)
    with pytest.raises(KeyboardInterrupt):
        execute_plan(config, plan_path=plan_file)

    rows = read_csv(plan_file.with_name("run_status.csv"))
    assert [row["current_status"] for row in rows] == ["success", "success"]


def test_a_gate_rejection_is_recorded_as_a_job_failure(config, plan_file, tmp_path, monkeypatch):
    def fake_run_job(_config, **_kwargs):
        raise ContractError("EEGNet is registered, not fidelity_verified")

    monkeypatch.setattr("cogloadbench.execute.run_job", fake_run_job)
    report = execute_plan(config, plan_path=plan_file)

    assert report["failed"] == 3
    rows = read_csv(plan_file.with_name("run_status.csv"))
    assert all(row["error_type"] == "ContractError" for row in rows)


def test_the_status_file_keeps_the_documented_columns(config, plan_file, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "cogloadbench.execute.run_job",
        lambda _config, **_kwargs: _FakeResult(RunStatus.SUCCESS, tmp_path),
    )
    execute_plan(config, plan_path=plan_file)
    rows = read_csv(plan_file.with_name("run_status.csv"))
    assert set(rows[0]) == set(STATUS_FIELDS)
    assert all(row["current_status"] in {"pending", "running", "success", "failed", "PNA"}
               for row in rows)


def test_the_compute_device_changes_the_run_identity(config, tmp_path):
    """CPU and CUDA jobs must have distinct environment hashes."""

    from cogloadbench.contracts import Protocol
    from cogloadbench.models.registry import get_model_spec
    from cogloadbench.train import _collect_hashes
    from cogloadbench.utils import collect_environment
    from cogloadbench.cache import signal_cache_dir
    from cogloadbench.splits import split_path
    from cogloadbench.utils import write_json
    from dataclasses import replace

    # Hash inputs are synthetic artifacts, independent of any real cache or run.
    config = replace(config, path=tmp_path / "config.yaml")
    for path in (config.path_for("source_manifest"), config.path_for("atoms"),
                 split_path(config, "stew_condition2", Protocol.P2, "sub-01_fold-1")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic hash input\n", encoding="utf-8")
    write_json(signal_cache_dir(config, "stew_condition2") / "cache_meta.json",
               {"cache_hash": "synthetic-cache"})

    spec = get_model_spec(config, "EEGNet")
    base = collect_environment()
    digests = {
        device: _collect_hashes(
            config,
            "stew_condition2",
            Protocol.P2,
            "sub-01_fold-1",
            spec,
            {**base, "compute_device": device},
        )["environment_hash"]
        for device in ("cpu", "cuda")
    }
    assert digests["cpu"] != digests["cuda"]
