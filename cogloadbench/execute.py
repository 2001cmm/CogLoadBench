"""Execute planned jobs, resume completed runs and update run_status.csv."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import Config
from .contracts import ContractError, RunStatus
from .train import run_job
from .transfer import run_p4_job
from .utils import get_logger, read_csv, write_csv

LOGGER = get_logger(__name__)

STATUS_FIELDS = (
    "job_id",
    "scenario",
    "protocol",
    "split_id",
    "model_id",
    "seed",
    "current_status",
    "run_id",
    "started_at",
    "finished_at",
    "receipt_path",
    "error_type",
    "error_message",
)


def execute_plan(
    config: Config,
    *,
    plan_path: str | Path,
    device: str = "auto",
    retry_failed: bool = False,
    smoke: bool = False,
    limit: int | None = None,
    max_epochs: int | None = None,
) -> dict[str, Any]:
    from datetime import UTC, datetime

    rows = read_csv(plan_path)
    status_path = Path(plan_path).with_name("run_status.csv")
    recorded = read_csv(status_path) if status_path.is_file() else []
    previous = {row["job_id"]: row for row in recorded}

    report = {"total": len(rows), "success": 0, "failed": 0, "skipped": 0, "pna": 0}
    status_rows: list[dict[str, Any]] = []
    executed = 0

    for row in rows:
        job_id = row["job_id"]
        state = dict(previous.get(job_id, {}))
        if row["initial_status"] == "PNA":
            report["pna"] += 1
            status_rows.append(_status_row(row, "PNA", reason=row.get("pna_reason", "")))
            continue
        if state.get("current_status") == "success":
            report["skipped"] += 1
            status_rows.append({**_status_row(row, "success"), **_carry(state)})
            continue
        if state.get("current_status") == "failed" and not retry_failed:
            report["skipped"] += 1
            status_rows.append({**_status_row(row, "failed"), **_carry(state)})
            continue
        if limit is not None and executed >= limit:
            status_rows.append(_status_row(row, "pending"))
            continue

        started_at = datetime.now(UTC).isoformat(timespec="seconds")
        LOGGER.info(
            "running %s %s/%s %s %s",
            job_id,
            row["scenario"],
            row["protocol"],
            row["split_id"],
            row["model_id"],
        )
        try:
            if row["protocol"] == "P4":
                result = run_p4_job(
                    config,
                    source_scenario_id=row["source_scenario"],
                    target_scenario_id=row["target_scenario"],
                    fold=int(row["fold"]),
                    model_id=row["model_id"],
                    seed=int(row["seed"]),
                    smoke=smoke,
                    device=device,
                    max_epochs=max_epochs,
                )
            else:
                result = run_job(
                    config,
                    scenario_id=row["scenario"],
                    protocol=row["protocol"],
                    split_id=row["split_id"],
                    model_id=row["model_id"],
                    seed=int(row["seed"]),
                    smoke=smoke,
                    device=device,
                    max_epochs=max_epochs,
                )
        except ContractError as error:
            # A gate rejection (for example an unverified model in a formal run) is a
            # failure of this job, not of the plan.
            report["failed"] += 1
            status_rows.append(
                _status_row(
                    row,
                    "failed",
                    started_at=started_at,
                    finished_at=datetime.now(UTC).isoformat(timespec="seconds"),
                    error_type=type(error).__name__,
                    error_message=str(error),
                )
            )
            executed += 1
            continue

        executed += 1
        finished_at = datetime.now(UTC).isoformat(timespec="seconds")
        if result.status is RunStatus.SUCCESS:
            report["success"] += 1
        else:
            report["failed"] += 1
        status_rows.append(
            _status_row(
                row,
                result.status.value,
                run_id=result.run_id,
                started_at=started_at,
                finished_at=finished_at,
                receipt_path=str(result.run_dir / "run_receipt.json"),
                error_type=result.receipt.error_type,
                error_message=result.receipt.error_message,
            )
        )
        # Rewrite after every job so an interrupted batch still leaves a usable status.
        write_csv(status_path, status_rows, STATUS_FIELDS)

    write_csv(status_path, status_rows, STATUS_FIELDS)
    LOGGER.info(
        "plan finished: %d success, %d failed, %d skipped, %d PNA",
        report["success"],
        report["failed"],
        report["skipped"],
        report["pna"],
    )
    report["status_path"] = str(status_path)
    return report


def _status_row(row: dict[str, str], status: str, **extra: Any) -> dict[str, Any]:
    if status not in {"pending", "running", "success", "failed", "PNA"}:
        raise ContractError(f"invalid job status {status!r}")
    base = {
        "job_id": row["job_id"],
        "scenario": row["scenario"],
        "protocol": row["protocol"],
        "split_id": row["split_id"],
        "model_id": row["model_id"],
        "seed": row["seed"],
        "current_status": status,
        "run_id": "",
        "started_at": "",
        "finished_at": "",
        "receipt_path": "",
        "error_type": "",
        "error_message": "",
    }
    reason = extra.pop("reason", None)
    if reason:
        base["error_message"] = reason
    base.update({key: value for key, value in extra.items() if value is not None})
    return base


def _carry(state: dict[str, str]) -> dict[str, Any]:
    return {
        key: state.get(key, "")
        for key in ("run_id", "started_at", "finished_at", "receipt_path", "error_type",
                    "error_message")
    }
