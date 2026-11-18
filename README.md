# CogLoadBench

EEG cognitive workload models and evaluation across **17 methods, six datasets,
nine classification scenarios and four protocols**.

[中文](README_zh-CN.md) · [Models](docs/models.md) · [Datasets](docs/datasets.md) ·
[Protocols](docs/protocols.md) · [Python API](docs/api.md) · [Tests](docs/testing.md)

## Install

Requires Python 3.11 or later. From the repository root:

```bash
python -m venv .venv
# Activate .venv for your shell, then:
python -m pip install ".[dev]"
```

For CPU-only PyTorch and the tested Windows/Python 3.13 dependency versions, see
[installation and tests](docs/testing.md).

## Quick start

Run a model on synthetic input:

```bash
python examples/use_model.py --config config.example.yaml
```

The example prints `EEGNet logits: (2, 2)` and needs no dataset.

For an experiment, copy `config.example.yaml` to `config.yaml`, set `paths.raw` to your
local dataset folders, and follow [data preparation](docs/datasets.md):

```bash
python examples/EEGNet_train.py --config config.yaml --scenario stew_condition2 --protocol P1 --device cpu
```

All 17 methods have an entry in [examples/](examples/README.md). The shared CLI also
supports model selection, data preparation, transfer experiments and result aggregation.

## Use a model in Python

```python
from cogloadbench.api import create_model, load_config

config = load_config("config.example.yaml")
model = create_model("EEGNet", (14, 256), 2, config=config)
```

Input shapes describe adapter outputs and exclude the batch axis. Model inputs and
training calls are described in the [API guide](docs/api.md).

## Evaluation

P1 evaluates unseen subjects, P2 unseen atoms within subjects, P3 unseen sessions,
and P4 transfer across datasets. Fitted transforms use training data only. Window
probabilities are aggregated into evaluation atoms before subject-level metrics.
See [protocols](docs/protocols.md) for checkpoint selection and aggregation rules.

## Project layout

- `cogloadbench/datasets/`: dataset readers.
- `cogloadbench/models/`: classifiers, neural networks and input adapters.
- `cogloadbench/`: signal processing, splits, training, transfer and evaluation.
- `examples/`: standalone model calls and training scripts.
- `docs/`: data layouts, model sources, protocols and API usage.
- `tests/`: synthetic tests and optional source comparisons.

To add a method, implement its model and input adapter, then register the constructor,
parameters and training hooks in the configuration. See [models](docs/models.md).
Datasets, generated caches and trained weights are stored locally.

## License and citation

Original framework code uses the scoped [MIT license](LICENSE). Model-source terms,
including EEG-Deformer's non-commercial CBCR license and unresolved redistribution
permissions, are listed in [third-party notices](THIRD_PARTY_NOTICES.md).

When using this code, cite the relevant [model papers](docs/models.md#参考文献)
and identify the CogLoadBench version or commit used.
