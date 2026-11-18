"""Shared seeding, hashing, environment capture and atomic file writes."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import platform
import random
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import ContractError, json_dumps

_LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"

# cuBLAS reads this when its handle is created, which happens at the first CUDA matmul.
# Setting it here, before anything imports torch, is what makes deterministic algorithms
# usable on GPU at all; setting it later is silently too late.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format=_LOG_FORMAT)
    return logger


def set_global_seed(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch and require deterministic kernels."""

    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch
    except ImportError:  # torch is optional for manifest/atoms/splits work
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def sha256_file(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_mapping(value: Mapping[str, Any]) -> str:
    return sha256_text(json_dumps(value))


def sha256_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def local_code_hash(package_root: str | Path | None = None) -> str:
    """Hash package Python files and pyproject.toml in path order."""

    root = Path(package_root) if package_root else Path(__file__).resolve().parent
    project_root = root.parent
    files = sorted(root.rglob("*.py"), key=lambda path: path.relative_to(project_root).as_posix())
    digest = hashlib.sha256()
    for path in files:
        if "__pycache__" in path.parts:
            continue
        digest.update(path.relative_to(project_root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    pyproject = project_root / "pyproject.toml"
    if pyproject.is_file():
        digest.update(b"pyproject.toml")
        digest.update(pyproject.read_bytes())
    return digest.hexdigest()


#: Cache hashes cover preprocessing modules; model-only edits do not invalidate signals.
PREPROCESSING_MODULES: tuple[str, ...] = (
    "features.py",
    "cache.py",
    "handcrafted.py",
    "models/adapters.py",
    "bdeu.py",
    "datasets",
)


def preprocessing_code_hash(package_root: str | Path | None = None) -> str:
    """Hash only the modules that decide what a cached view contains.

    ``local_code_hash`` covers the whole package and belongs in the run identity. This
    one belongs in a cache's metadata, so a cache is rebuilt when -- and only when -- the
    code that produced its numbers changed. ``models/adapters.py`` is included because
    the adapted-feature cache stores an adapter's output; ``datasets`` because a reader
    decides what a native atom even is.
    """

    root = Path(package_root) if package_root else Path(__file__).resolve().parent
    paths: list[Path] = []
    for name in PREPROCESSING_MODULES:
        target = root / name
        if target.is_dir():
            paths.extend(target.rglob("*.py"))
        elif target.is_file():
            paths.append(target)
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        if "__pycache__" in path.parts:
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def collect_environment() -> dict[str, Any]:
    """Collect package versions and hardware information for the run receipt."""

    environment: dict[str, Any] = {
        "python": sys.version.split()[0],
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine(),
        "numpy": np.__version__,
    }
    for module_name, key in (("scipy", "scipy"), ("sklearn", "sklearn")):
        try:
            module = __import__(module_name)
        except ImportError:
            environment[key] = None
        else:
            environment[key] = module.__version__
    try:
        import torch
    except ImportError:
        environment.update(
            {
                "torch": None,
                "cuda": None,
                "cudnn": None,
                "gpu": None,
                "deterministic_algorithms": None,
                "cudnn_benchmark": None,
            }
        )
        return environment
    environment["torch"] = torch.__version__
    environment["cuda"] = torch.version.cuda
    environment["cudnn"] = (
        str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None
    )
    environment["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    environment["deterministic_algorithms"] = bool(torch.are_deterministic_algorithms_enabled())
    environment["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
    return environment


def environment_hash(environment: Mapping[str, Any] | None = None) -> str:
    return sha256_mapping(dict(environment if environment is not None else collect_environment()))


def ensure_parent(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _replace_atomically(temporary: Path, target: Path) -> Path:
    temporary.replace(target)
    return target


def write_json(path: str | Path, payload: Mapping[str, Any] | Sequence[Any]) -> Path:
    """Write JSON through a temporary file so a crash never leaves a half-written artifact."""

    target = ensure_parent(path)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        handle.write("\n")
    return _replace_atomically(temporary, target)


def read_json(path: str | Path) -> Any:
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read JSON artifact {source}: {exc}") from exc


def write_csv(
    path: str | Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]
) -> Path:
    target = ensure_parent(path)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    return _replace_atomically(temporary, target)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    source = Path(path)
    if not source.is_file():
        raise ContractError(f"required artifact does not exist: {source}")
    with source.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ContractError(f"artifact is empty: {source}")
    return rows


def write_sidecar_hash(path: str | Path) -> tuple[Path, str]:
    """Write ``<path>.sha256`` next to an artifact and return the digest."""

    target = Path(path)
    digest = sha256_file(target)
    sidecar = target.with_name(f"{target.name}.sha256")
    sidecar.write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    return sidecar, digest


def unique(values: Iterable[Any]) -> list[Any]:
    """Deduplicate while preserving first-seen order."""

    seen: set[Any] = set()
    result: list[Any] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def natural_subject_order(subject_ids: Iterable[str]) -> list[str]:
    """Sort subject identifiers by their embedded integer when present."""

    def key(subject_id: str) -> tuple[int, Any]:
        digits = "".join(character for character in subject_id if character.isdigit())
        return (0, (int(digits), subject_id)) if digits else (1, subject_id)

    return sorted(set(subject_ids), key=key)


def resolve_device(requested: str = "auto") -> str:
    """Turn ``auto`` into ``cuda`` when a GPU is actually usable, else ``cpu``.

    An explicit ``cuda`` that cannot be honoured is an error rather than a silent
    fallback: a run that was meant for the GPU must not quietly become a CPU run with a
    different wall time in its receipt.
    """

    if requested != "auto" and not requested.startswith("cuda"):
        return requested
    try:
        import torch
    except ImportError as exc:
        if requested == "auto":
            return "cpu"
        raise ContractError(f"device {requested!r} requested but torch is unavailable") from exc
    if torch.cuda.is_available():
        return "cuda" if requested == "auto" else requested
    if requested == "auto":
        return "cpu"
    raise ContractError(
        f"device {requested!r} requested but torch reports no usable CUDA device "
        f"(installed build: {torch.__version__}). Install a CUDA build of torch, or "
        "pass --device cpu."
    )


def reset_peak_memory(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.reset_peak_memory_stats()


def peak_memory_mb(device: str) -> dict[str, float | None]:
    """Return peak CPU/GPU memory usage in megabytes."""

    gpu: float | None = None
    if device.startswith("cuda"):
        import torch

        gpu = torch.cuda.max_memory_allocated() / 1e6
    cpu: float | None = None
    try:
        import psutil
    except ImportError:
        pass  # reported as null rather than guessed
    else:
        cpu = psutil.Process().memory_info().rss / 1e6
    return {"peak_cpu_memory_mb": cpu, "peak_gpu_memory_mb": gpu}
