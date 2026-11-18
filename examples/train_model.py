"""Run one method using the existing data, split, training and evaluation pipeline."""

import argparse

from cogloadbench.api import run_experiment


def main(default_model=None, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", default=default_model, required=default_model is None)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--protocol", choices=("P1", "P2", "P3"), default="P1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    return run_experiment(
        config_path=args.config, scenario=args.scenario, protocol=args.protocol,
        model=args.model, device=args.device, prepare_only=args.prepare_only,
    )


if __name__ == "__main__":
    raise SystemExit(main())
