"""Public entry points backed by the existing registry and experiment pipeline."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import Config, load_config
from .datasets.registry import DATASET_IDS, get_dataset_reader
from .models.registry import build_model, get_model_spec, list_models

__all__ = [
    "DATASET_IDS",
    "create_model",
    "get_dataset_reader",
    "get_model_spec",
    "list_models",
    "load_config",
    "run_experiment",
]


def create_model(
    name: str,
    input_shape: Sequence[int],
    n_classes: int,
    *,
    config: Config,
    channel_names: Sequence[str] | None = None,
) -> Any:
    """Construct the registered module/estimator with its configured parameters.

    ``input_shape`` excludes the batch axis and describes the model adapter's
    output. It is not necessarily a raw EEG shape. DHPL-Net requires actual
    electrode names in input order. This call fits no data or normalization.
    """
    spec = get_model_spec(config, name)
    return build_model(spec, input_shape, n_classes, channel_names=channel_names)


def run_experiment(
    *,
    config_path: str | Path,
    scenario: str,
    protocol: str,
    model: str,
    device: str = "cpu",
    prepare_only: bool = False,
) -> int:
    """Run one selected method through the existing P1/P2/P3 pipeline.

    Raw recordings must be available at the configured locations. Formal model
    admission, fitting boundaries and evaluation rules remain enforced. The
    return value is the CLI exit code. P4 uses the dedicated transfer commands.
    """
    from .run import main

    if protocol not in ("P1", "P2", "P3"):
        raise ValueError("run_experiment supports P1/P2/P3; use the transfer commands for P4")
    arguments = [
        "--config", str(config_path), "pipeline", "--scenario", scenario,
        "--protocol", protocol, "--model", model, "--device", device,
    ]
    if prepare_only:
        arguments.append("--stop-before-execute")
    return main(arguments)
