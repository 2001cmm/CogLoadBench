"""CLI for data preparation, training and evaluation.

Exit codes: 0 success, 1 contract/data error, 2 argument error."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .config import Config, load_config
from .contracts import ContractError, Protocol
from .utils import get_logger

LOGGER = get_logger("cogloadbench")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cogloadbench.run",
        description="CogLoadBench: manifest -> atoms -> splits -> cache -> train -> evaluate",
    )
    parser.add_argument("--config", default="config.yaml", help="path to config.yaml")
    parser.add_argument(
        "--mode",
        choices=("formal", "smoke"),
        default="formal",
        help="formal applies the frozen-value checks; smoke relaxes them",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("validate-config", help="load and validate config.yaml, then stop")

    manifest = sub.add_parser("manifest", help="discover raw sources")
    manifest.add_argument("--dataset", action="append", dest="datasets")

    atoms = sub.add_parser("atoms", help="index evaluation atoms and quality indicators")
    atoms.add_argument("--scenario", action="append", dest="scenarios")

    splits = sub.add_parser("splits", help="generate P1/P2/P3 assignments")
    splits.add_argument("--protocol", required=True, choices=("P1", "P2", "P3"))
    splits.add_argument("--scenario", action="append", dest="scenarios")
    splits.add_argument(
        "--allow-subject-count-mismatch",
        action="store_true",
        help="warn instead of failing when the qualified subject count differs from the "
        "configured value",
    )

    cache = sub.add_parser("signal-cache", help="materialize the shared broadband/filterbank views")
    cache.add_argument("--scenario", action="append", dest="scenarios", required=True)
    cache.add_argument("--overwrite", action="store_true")

    features = sub.add_parser(
        "feature-cache",
        help=(
            "cache split-independent model features"
        ),
    )
    features.add_argument("--scenario", action="append", dest="scenarios", required=True)
    features.add_argument(
        "--adapter",
        action="append",
        dest="adapters",
        help="default: every adapter in RAW_VIEW_ADAPTERS that a registered model uses",
    )
    features.add_argument("--overwrite", action="store_true")

    acceptance = sub.add_parser(
        "acceptance",
        help=(
            "measure filter edges, short-epoch fidelity and line noise"
        ),
    )
    acceptance.add_argument("--scenario", action="append", dest="scenarios")
    acceptance.add_argument("--dataset", action="append", dest="datasets")
    acceptance.add_argument(
        "--max-records",
        type=int,
        default=3,
        help="records per scenario for filter-edge measurements",
    )
    acceptance.add_argument("--output", default="data/preprocessing_acceptance.json")
    acceptance.add_argument(
        "--from-report",
        action="store_true",
        help="freeze the report already at --output instead of measuring again",
    )
    acceptance.add_argument(
        "--freeze",
        action="store_true",
        help=(
            "save measurements, thresholds, report digest and notch settings in config.yaml"
        ),
    )

    train = sub.add_parser("train", help="run one scenario-protocol-split-model-seed job")
    train.add_argument("--scenario", required=True)
    train.add_argument("--protocol", required=True, choices=("P1", "P2", "P3"))
    train.add_argument("--split", required=True, help="split_id, e.g. fold-1 or sub-01_fold-3")
    train.add_argument("--model", required=True)
    train.add_argument("--seed", type=int, default=None)
    train.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--max-epochs", type=int, default=None)

    splits_p4 = sub.add_parser(
        "splits-p4", help="generate one P4 source/target assignment pair"
    )
    splits_p4.add_argument("--source", required=True, dest="source_scenario")
    splits_p4.add_argument("--target", required=True, dest="target_scenario")

    plan_p4 = sub.add_parser("plan-p4", help="write a deterministic P4 transfer plan")
    plan_p4.add_argument("--source", required=True, dest="source_scenario")
    plan_p4.add_argument("--target", required=True, dest="target_scenario")
    plan_p4.add_argument("--model", action="append", dest="models")
    plan_p4.add_argument("--output", default="results/run_plan_p4.csv")
    plan_p4.add_argument("--append", action="store_true")
    plan_p4.add_argument("--plan-type", default="p4_transfer")

    train_transfer = sub.add_parser(
        "train-transfer", help="run one P4 source-fold/target-scenario/model/seed job"
    )
    train_transfer.add_argument("--source", required=True, dest="source_scenario")
    train_transfer.add_argument("--target", required=True, dest="target_scenario")
    train_transfer.add_argument("--fold", required=True, type=int, choices=range(1, 6))
    train_transfer.add_argument("--model", required=True)
    train_transfer.add_argument("--seed", type=int, default=None)
    train_transfer.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    train_transfer.add_argument("--smoke", action="store_true")
    train_transfer.add_argument("--max-epochs", type=int, default=None)

    plan = sub.add_parser("plan", help="write a deterministic run plan")
    plan.add_argument("--protocol", required=True, choices=("P1", "P2", "P3"))
    plan.add_argument("--scenario", action="append", dest="scenarios")
    plan.add_argument("--model", action="append", dest="models")
    plan.add_argument("--output", default="results/run_plan.csv")
    plan.add_argument("--append", action="store_true")
    plan.add_argument(
        "--plan-type",
        default="main",
        help="tag for a side matrix (e.g. p3_control) so it can never merge into the "
        "main-matrix plan file",
    )

    execute = sub.add_parser("execute", help="run every pending job of a plan")
    execute.add_argument("--plan", default="results/run_plan.csv")
    execute.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    execute.add_argument("--retry-failed", action="store_true")
    execute.add_argument("--smoke", action="store_true")
    execute.add_argument("--limit", type=int, default=None)

    status = sub.add_parser("status", help="summarize plan progress from receipts")
    status.add_argument("--plan", default="results/run_plan.csv")

    pipeline = sub.add_parser(
        "pipeline",
        help="run the whole chain for one or more scenarios: manifest, atoms, splits, "
        "cache, plan, execute, evaluate",
    )
    pipeline.add_argument("--scenario", action="append", dest="scenarios", required=True)
    pipeline.add_argument(
        "--model", action="append", dest="models",
        help="run only these registered models; default: the configured protocol model set",
    )
    pipeline.add_argument(
        "--protocol", action="append", dest="protocols", choices=("P1", "P2", "P3")
    )
    pipeline.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    pipeline.add_argument("--smoke", action="store_true")
    pipeline.add_argument(
        "--force",
        action="store_true",
        help="rebuild artifacts that already exist instead of reusing them",
    )
    pipeline.add_argument(
        "--stop-before-execute",
        action="store_true",
        help="prepare everything and write the plan, but start no training",
    )

    evaluate = sub.add_parser("evaluate", help="rebuild result tables from saved predictions")
    evaluate.add_argument("--results", default="results/runs")
    evaluate.add_argument("--output", default="results")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config, mode=args.mode)
        return _dispatch(args, config)
    except ContractError as error:
        LOGGER.error("%s: %s", type(error).__name__, error)
        return 1


def _dispatch(args: argparse.Namespace, config: Config) -> int:
    if args.command == "validate-config":
        print(f"config OK ({args.mode}); hash={config.hash[:16]}")
        print(f"scenarios: {', '.join(sorted(config.scenarios()))}")
        return 0

    if args.command == "manifest":
        from .manifest import build_manifest

        records = build_manifest(config, datasets=args.datasets)
        print(f"{len(records)} sources written to {config.path_for('source_manifest')}")
        return 0

    if args.command == "atoms":
        from .atoms import build_atoms

        atoms = build_atoms(config, scenarios=args.scenarios)
        print(f"{len(atoms)} atoms written to {config.path_for('atoms')}")
        return 0

    if args.command == "splits":
        return _run_splits(args, config)

    if args.command == "signal-cache":
        from .atoms import read_atoms
        from .cache import build_signal_cache

        for scenario_id in args.scenarios:
            directory = build_signal_cache(
                config, scenario_id, read_atoms(config, scenario_id), overwrite=args.overwrite
            )
            print(f"{scenario_id}: cache at {directory}")
        return 0

    if args.command == "feature-cache":
        return _run_feature_cache(args, config)

    if args.command == "acceptance":
        from .acceptance import run_acceptance
        from .utils import write_json

        path = config.resolve(args.output)
        if args.from_report:
            from .utils import read_json

            report = read_json(path)
            print(f"reusing the report at {path}")
        else:
            report = run_acceptance(
                config,
                scenarios=args.scenarios,
                datasets=args.datasets,
                max_records=args.max_records,
            )
            write_json(path, report)
        verdicts = {
            "item1 continuous vs per-atom": report["item1_continuous_vs_per_atom"]["passed"],
            "item2 narrow-band fidelity": report["item2_narrow_band_fidelity"]["passed"],
            "item3 line noise": report["item3_line_noise"]["passed"],
        }
        for name, ok in verdicts.items():
            print(f"  {'PASS' if ok else 'FAIL':4s}  {name}")
        exceeded = report["item3_line_noise"]["datasets_exceeding_threshold"]
        if exceeded:
            print(
                f"  datasets over the {report['item3_line_noise']['threshold_db']:g} dB "
                f"threshold: {', '.join(exceeded)}"
            )
            print(
                "  the frozen band-pass already attenuates 50 Hz by "
                f"{report['item3_line_noise']['frozen_filter_attenuation_at_50hz_db']:.1f} dB, "
                "so decide the notch on the post-filter residual, not on this number alone"
            )
        print(f"  item4 representation audit: {report['item4_representation_audit']['status']}")
        print(f"report -> {path}")
        if args.freeze:
            if not all(verdicts.values()):
                print("refusing to freeze a failed acceptance; revise the input scheme first")
                return 1
            from .acceptance import freeze_acceptance

            block = freeze_acceptance(config.path, report, path)
            print(f"frozen into {config.path} under preprocessing.acceptance")
            print(f"  status: {block['status']}  report digest {block['report_sha256'][:12]}")
            print(f"  notch_hz: {block['measured']['item3_datasets_exceeding_threshold'] or '{}'}")
        return 0 if all(verdicts.values()) else 1

    if args.command == "train":
        from .train import run_job

        result = run_job(
            config,
            scenario_id=args.scenario,
            protocol=args.protocol,
            split_id=args.split,
            model_id=args.model,
            seed=args.seed,
            smoke=args.smoke,
            device=args.device,
            max_epochs=args.max_epochs,
        )
        print(f"{result.status.value}: {result.run_id} -> {result.run_dir}")
        if result.status is not result.status.SUCCESS:
            print(f"  {result.receipt.error_type}: {result.receipt.error_message}")
            return 1
        return 0

    if args.command == "splits-p4":
        from .atoms import read_atoms
        from .splits import PnaScenario, build_p4_pair

        try:
            plan = build_p4_pair(
                config,
                args.source_scenario,
                args.target_scenario,
                read_atoms(config, args.source_scenario),
                read_atoms(config, args.target_scenario),
            )
        except PnaScenario as reason:
            print(f"{args.source_scenario}->{args.target_scenario}: PNA - {reason}")
            return 0
        print(
            f"{plan.direction}: {len(plan.folds)} source folds, "
            f"{len(plan.target_records)} target atoms"
        )
        return 0

    if args.command == "plan-p4":
        from .plan import build_p4_plan

        rows = build_p4_plan(
            config,
            source_scenario_id=args.source_scenario,
            target_scenario_id=args.target_scenario,
            models=args.models,
            output=args.output,
            append=args.append,
            plan_type=args.plan_type,
        )
        print(f"{len(rows)} jobs written to {args.output}")
        return 0

    if args.command == "train-transfer":
        from .transfer import run_p4_job

        result = run_p4_job(
            config,
            source_scenario_id=args.source_scenario,
            target_scenario_id=args.target_scenario,
            fold=args.fold,
            model_id=args.model,
            seed=args.seed,
            smoke=args.smoke,
            device=args.device,
            max_epochs=args.max_epochs,
        )
        print(f"{result.status.value}: {result.run_id} -> {result.run_dir}")
        if result.status is not result.status.SUCCESS:
            print(f"  {result.receipt.error_type}: {result.receipt.error_message}")
            return 1
        return 0

    if args.command == "plan":
        from .plan import build_plan

        rows = build_plan(
            config,
            protocol=args.protocol,
            scenarios=args.scenarios,
            models=args.models,
            output=args.output,
            append=args.append,
            plan_type=args.plan_type,
        )
        print(f"{len(rows)} jobs written to {args.output}")
        # A scenario with no assignments contributes nothing, which would otherwise be
        # visible only as a smaller matrix. Say so on stdout, not just in the log.
        planned = {row["scenario"] for row in rows if row["protocol"] == args.protocol}
        for scenario_id in sorted(set(args.scenarios or config.scenarios()) - planned):
            print(f"  SKIPPED {scenario_id}: no {args.protocol} assignments; run splits first")
        return 0

    if args.command == "execute":
        from .execute import execute_plan

        report = execute_plan(
            config,
            plan_path=args.plan,
            device=args.device,
            retry_failed=args.retry_failed,
            smoke=args.smoke,
            limit=args.limit,
        )
        print(
            f"{report['success']} success, {report['failed']} failed, "
            f"{report['skipped']} skipped, {report['pna']} PNA"
        )
        return 0 if report["failed"] == 0 else 1

    if args.command == "status":
        from .status import collect_status

        for line in collect_status(config, args.plan):
            print(line)
        return 0

    if args.command == "pipeline":
        return _run_pipeline(args, config)

    if args.command == "evaluate":
        from .status import summarize_results

        summary = summarize_results(config, args.results, args.output)
        print(f"{summary['n_runs']} receipts -> {summary['results_summary']}")
        return 0

    raise ContractError(f"unhandled command {args.command!r}")


def _run_pipeline(args: argparse.Namespace, config: Config) -> int:
    """Prepare data, build jobs, train and summarize the requested scenarios.
    
    Reuse existing artifacts unless --force is set. Report each completed or skipped step."""

    from .atoms import build_atoms, read_atoms
    from .cache import build_signal_cache, signal_cache_dir
    from .contracts import ContractError as _ContractError
    from .execute import execute_plan
    from .plan import build_plan
    from .splits import PnaScenario, build_splits
    from .status import summarize_results

    scenarios = list(args.scenarios)
    requested_models = getattr(args, "models", None)
    selected_models = list(dict.fromkeys(requested_models)) if requested_models else None
    unknown_models = set(selected_models or []) - set(config.models)
    if unknown_models:
        raise ContractError(f"unknown models: {sorted(unknown_models)}")
    protocols = [Protocol(name) for name in (args.protocols or ["P1", "P2"])]
    datasets = sorted({config.scenario(name).dataset_id for name in scenarios})
    steps: list[str] = []

    def step(name: str, state: str, detail: str = "") -> None:
        line = f"  {state:5s} {name}" + (f"  ({detail})" if detail else "")
        steps.append(line)
        print(line, flush=True)

    print(f"pipeline: {', '.join(scenarios)}")

    # 1. manifest
    manifest_path = config.path_for("source_manifest")
    if args.force or not manifest_path.is_file():
        from .manifest import build_manifest

        records = build_manifest(config, datasets=datasets)
        step("manifest", "DONE", f"{len(records)} sources")
    else:
        step("manifest", "SKIP", f"{manifest_path.name} exists; use --force to rebuild")

    # 2. atoms
    missing = []
    for scenario_id in scenarios:
        try:
            read_atoms(config, scenario_id)
        except _ContractError:
            missing.append(scenario_id)
    if args.force or missing:
        # atoms.csv is written whole, so rebuilding must keep the scenarios already in it.
        try:
            existing = {atom.scenario for atom in read_atoms(config)}
        except _ContractError:
            existing = set()
        wanted = sorted(existing | set(scenarios)) if not args.force else sorted(set(scenarios))
        atoms = build_atoms(config, scenarios=wanted)
        step("atoms", "DONE", f"{len(atoms)} atoms over {len(wanted)} scenarios")
    else:
        step("atoms", "SKIP", "every requested scenario is already indexed")

    # 3. splits
    for scenario_id in scenarios:
        for protocol in protocols:
            directory = config.path_for("splits") / scenario_id / protocol.value
            if not args.force and directory.is_dir() and any(directory.glob("*.csv")):
                step(f"splits {scenario_id}/{protocol.value}", "SKIP", "assignments exist")
                continue
            try:
                plan = build_splits(
                    config, scenario_id, protocol, read_atoms(config, scenario_id)
                )
            except PnaScenario as reason:
                step(f"splits {scenario_id}/{protocol.value}", "PNA", str(reason))
                continue
            step(
                f"splits {scenario_id}/{protocol.value}",
                "DONE",
                f"{len(plan.applicable)} assignments, {plan.audit['n_subjects']} subjects",
            )

    # 4. signal cache
    for scenario_id in scenarios:
        directory = signal_cache_dir(config, scenario_id)
        if not args.force and (directory / "cache_meta.json").is_file():
            step(f"cache {scenario_id}", "SKIP", "cache_meta.json exists")
            continue
        build_signal_cache(
            config, scenario_id, read_atoms(config, scenario_id), overwrite=args.force
        )
        step(f"cache {scenario_id}", "DONE", str(directory))

    # Cache split-independent raw-view features once per scenario and adapter.
    from .cache import adapted_cache_dir, build_adapted_cache

    for scenario_id in scenarios:
        for adapter_id in _required_feature_adapters(config, selected_models):
            target = adapted_cache_dir(config, scenario_id, adapter_id)
            if not args.force and (target / "adapted_meta.json").is_file():
                step(f"features {scenario_id}/{adapter_id}", "SKIP", "adapted_meta.json exists")
                continue
            build_adapted_cache(config, scenario_id, adapter_id, overwrite=args.force)
            step(f"features {scenario_id}/{adapter_id}", "DONE", str(target))

    # Rewrite this invocation's plan; matching completed jobs are reused during execution.
    plan_path = config.path_for("results") / "run_plan.csv"
    if plan_path.is_file():
        plan_path.unlink()
    total = 0
    for scenario_id in scenarios:
        for protocol in protocols:
            directory = config.path_for("splits") / scenario_id / protocol.value
            if not directory.is_dir() or not any(directory.glob("*.csv")):
                step(f"plan {scenario_id}/{protocol.value}", "SKIP", "no assignments")
                continue
            rows = build_plan(
                config,
                protocol=protocol,
                scenarios=[scenario_id],
                models=selected_models,
                output=plan_path,
                append=plan_path.is_file(),
            )
            total = len(rows)
    step("plan", "DONE", f"{total} jobs in {plan_path}")

    if args.stop_before_execute:
        step("execute", "SKIP", "--stop-before-execute")
        return 0

    # 7. execute
    report = execute_plan(
        config, plan_path=plan_path, device=args.device, smoke=args.smoke
    )
    step(
        "execute",
        "DONE" if report["failed"] == 0 else "FAIL",
        f"{report['success']} success, {report['failed']} failed, "
        f"{report['skipped']} skipped, {report['pna']} PNA",
    )
    if report["failed"]:
        print(f"see {report['status_path']} for the failed jobs")
        return 1

    # 8. evaluate
    root = config.path_for("results") / ("smoke" if args.smoke else "runs")
    summary = summarize_results(config, root, config.path_for("results"))
    step("evaluate", "DONE", f"{summary['n_result_units']} result units")
    return 0

def _required_feature_adapters(config: Config, models: Sequence[str] | None = None) -> list[str]:
    """Every raw-view adapter a registered model actually uses, in a stable order."""

    from .models.adapters import consumes_raw_view
    from .models.registry import model_specs

    return sorted(
        {
            spec.adapter for name, spec in model_specs(config).items()
            if (models is None or name in models) and consumes_raw_view(spec.adapter)
        }
    )


def _run_feature_cache(args: argparse.Namespace, config: Config) -> int:
    """Build the adapted-feature caches, reporting cost as it goes.

    This is the one preparation step whose cost is worth printing per scenario: the
    handcrafted extractors run a Welch periodogram, a Lempel-Ziv pass and a Higuchi fit
    per channel per window, so a 62-electrode scenario takes over an hour while a
    4-electrode one takes two minutes. Printing it makes a long run legible instead of
    looking hung.
    """

    import time

    from .cache import SignalCache, adapted_cache_dir, build_adapted_cache, signal_cache_dir

    adapters = list(args.adapters) if args.adapters else _required_feature_adapters(config)
    if not adapters:
        print("no registered model uses a cacheable adapter; nothing to do")
        return 0
    failures = 0
    for scenario_id in args.scenarios:
        directory = signal_cache_dir(config, scenario_id)
        if not (directory / "cache_meta.json").is_file():
            print(f"{scenario_id}: SKIP, no signal cache; run signal-cache first")
            failures += 1
            continue
        signals = SignalCache(directory)
        for adapter_id in adapters:
            target = adapted_cache_dir(config, scenario_id, adapter_id)
            started = time.perf_counter()
            try:
                build_adapted_cache(
                    config, scenario_id, adapter_id, cache=signals, overwrite=args.overwrite
                )
            except ContractError as error:
                print(f"{scenario_id}/{adapter_id}: ERROR - {error}")
                failures += 1
                continue
            size = sum(path.stat().st_size for path in target.glob("*")) / 1e9
            print(
                f"{scenario_id}/{adapter_id}: {time.perf_counter() - started:.0f}s, "
                f"{size:.2f} GB -> {target}",
                flush=True,
            )
    return 1 if failures else 0


def _run_splits(args: argparse.Namespace, config: Config) -> int:
    from .atoms import read_atoms
    from .splits import PnaScenario, build_splits

    scenarios = args.scenarios or sorted(config.scenarios())
    failures = 0
    for scenario_id in scenarios:
        try:
            plan = build_splits(
                config,
                scenario_id,
                Protocol(args.protocol),
                read_atoms(config, scenario_id),
                strict_expected_counts=not args.allow_subject_count_mismatch,
            )
        except PnaScenario as reason:
            print(f"{scenario_id}/{args.protocol}: PNA - {reason}")
            continue
        except ContractError as error:
            print(f"{scenario_id}/{args.protocol}: ERROR - {error}")
            failures += 1
            continue
        print(
            f"{scenario_id}/{args.protocol}: {len(plan.applicable)} assignments, "
            f"{plan.audit['n_subjects']} subjects"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
