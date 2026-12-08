# CogLoadBench

A benchmark and algorithm library for EEG-based cognitive workload classification.

[中文](README_zh-CN.md) · [Models](docs/models.md) · [Results and reproduction](docs/reproduction.md)

## Project description

CogLoadBench provides a common workflow for **17 methods, six datasets and nine
classification scenarios**, covering classical classifiers, feature-based methods,
convolutional networks, graph networks and Transformers.

- **Unified evaluation:** cross-subject, within-subject, cross-session and cross-dataset protocols.
- **Shared processing:** dataset readers, signal processing, input adapters, training and evaluation.
- **Ready-to-use models:** Python model calls and a training script for every method.

## Models and source papers

Model names link to the source studies used by this library. Benchmark adaptations are described in the [model index](docs/models.md). LSQR-LDA retains the legacy model ID `Shrinkage-LDA` in commands, configurations and result files.

| Model (paper link) | Family |
|---|---|
| [Poly-SVM](https://doi.org/10.1109/TITS.2023.3345846) | Classical |
| [LSQR-LDA](https://doi.org/10.1109/TITS.2023.3345846) | Classical |
| [Random-Forest](https://doi.org/10.1109/TITS.2023.3345846) | Classical |
| [Topological-FC](https://doi.org/10.1109/TIM.2023.3265114) | Topological |
| [MLP-Torch](https://doi.org/10.1109/TITS.2023.3345846) | MLP |
| [Energy-EoE-MLP](https://doi.org/10.1038/s41598-024-69919-x) | Classical |
| [ResNet-Feature](https://doi.org/10.1109/TITS.2023.3345846) | CNN |
| [EEGNet](https://doi.org/10.1038/s41598-026-52330-z) | CNN |
| [ShallowConvNet](https://doi.org/10.1109/SMC58881.2025.11343651) | CNN |
| [Lightweight-1D-CNN](https://doi.org/10.1016/j.bspc.2022.103494) | CNN |
| [EEG-TNet](https://doi.org/10.3389/fnins.2022.869522) | Hybrid |
| [DHPL-Net](https://doi.org/10.1016/j.eswa.2025.127563) | Hybrid |
| [Bayesian-FC-GCN](https://doi.org/10.3390/signals5020016) | Graph |
| [HINSS-MDM](https://doi.org/10.1038/s41597-022-01898-y) | Riemannian |
| [CLARE-Transformer](https://doi.org/10.1109/TCDS.2025.3555517) | Transformer |
| [EEG-Deformer](https://doi.org/10.1109/JBHI.2024.3504604) | Hybrid |
| [CAMFT-EEG](https://doi.org/10.1016/j.bspc.2026.110666) | Transformer |

## Installation

Requires Python 3.11 or later. From the repository root:

```bash
python -m venv .venv
# Activate the environment, then install:
python -m pip install .
```

For PyTorch builds and tested dependency versions, see [installation notes](docs/installation.md).

## Benchmark results

The reference results include Poly-SVM and the repaired DHPL-Net, Bayesian-FC-GCN,
EEG-Deformer and CAMFT-EEG implementations. Results were last updated on 2026-12-02, including ShallowConvNet P3/P4 supplements.

| Protocol | Evaluation | Scored combinations | PNA |
|---|---|---:|---:|
| P1 | Cross-subject | 149 | 4 |
| P2 | Within-subject | 149 | 4 |
| P3 | Cross-session, COG-BCI main experiments | 10 | 0 |
| P3 | Cross-session, CLARE supplementary experiments | 5 | 0 |
| P4 | Cross-dataset | 10 | 0 |

A combination is one scenario, protocol, model and seed. PNA marks combinations
that do not meet the method's applicability requirements.

[Result table](docs/reproduction/results.csv) · [Configurations, versions and reproduction commands](docs/reproduction.md)

BACC (%, subject-level mean ± SD); PNA means not applicable. The linked CSV also includes BACC-adj, Macro-F1 and ACC.

Columns: R = rating, D = difficulty, C = condition; COG-M/N = MATB/N-back. Suffixes give class counts. EEGMAT is rest/math (2 classes); Neuro is difficulty (3 classes).

<details>
<summary>P1: cross-subject</summary>

| Model | CLDrive-R3 | CLDrive-D3 | CLARE-R3 | COG-M3 | COG-N3 | EEGMAT | Neuro | STEW-C2 | STEW-R2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Poly-SVM | 36.48 ± 6.66 | 35.49 ± 5.96 | 35.97 ± 6.64 | 40.02 ± 7.21 | 35.36 ± 3.61 | 53.94 ± 9.23 | 39.08 ± 7.45 | 49.58 ± 7.80 | 53.48 ± 14.34 |
| LSQR-LDA | 41.61 ± 12.15 | 44.59 ± 10.69 | 35.49 ± 5.33 | 50.30 ± 8.90 | 39.78 ± 7.13 | 68.75 ± 16.71 | 43.54 ± 6.15 | 78.19 ± 16.23 | 74.00 ± 20.44 |
| Random-Forest | 38.14 ± 9.10 | 47.75 ± 9.37 | 35.62 ± 5.62 | 54.97 ± 11.53 | 36.65 ± 10.86 | 68.29 ± 22.08 | 47.26 ± 7.26 | 80.42 ± 16.81 | 75.56 ± 16.88 |
| Topological-FC | 36.58 ± 6.59 | 35.58 ± 5.95 | 35.75 ± 6.36 | 46.12 ± 6.10 | 35.66 ± 5.62 | 57.87 ± 15.16 | PNA | 60.07 ± 13.27 | 61.93 ± 15.58 |
| MLP-Torch | 44.82 ± 11.43 | 46.41 ± 10.61 | 32.02 ± 10.49 | 51.75 ± 10.32 | 38.98 ± 7.84 | 71.99 ± 17.61 | 46.64 ± 6.10 | 74.10 ± 19.77 | 71.19 ± 21.74 |
| Energy-EoE-MLP | 35.37 ± 7.32 | 36.75 ± 5.56 | 34.42 ± 5.12 | 43.66 ± 7.09 | 35.09 ± 5.85 | 66.20 ± 19.10 | 41.74 ± 5.65 | 53.68 ± 12.11 | 51.70 ± 10.51 |
| ResNet-Feature | 42.95 ± 11.95 | 46.60 ± 11.40 | 30.51 ± 8.09 | 51.21 ± 10.30 | 38.44 ± 8.19 | 65.74 ± 17.34 | 46.34 ± 8.22 | 71.94 ± 15.65 | 71.41 ± 22.26 |
| EEGNet | 42.68 ± 8.96 | 48.52 ± 13.31 | 31.47 ± 10.50 | 50.52 ± 12.54 | 39.03 ± 6.93 | 73.61 ± 20.46 | 44.61 ± 10.55 | 74.65 ± 17.77 | 66.37 ± 21.44 |
| ShallowConvNet | 45.44 ± 11.26 | 51.57 ± 13.09 | 31.97 ± 9.74 | 53.05 ± 9.75 | 39.67 ± 9.25 | 74.54 ± 20.31 | 49.28 ± 8.05 | 79.51 ± 16.97 | 77.78 ± 18.30 |
| Lightweight-1D-CNN | 42.10 ± 9.04 | 49.33 ± 13.18 | 36.18 ± 7.24 | 57.59 ± 10.15 | 38.39 ± 7.09 | 64.12 ± 19.40 | 47.38 ± 5.91 | 77.50 ± 17.56 | 70.52 ± 18.35 |
| EEG-TNet | 43.77 ± 12.87 | 53.00 ± 13.40 | 33.45 ± 10.15 | 55.00 ± 11.48 | 43.03 ± 9.13 | 70.60 ± 20.94 | 47.76 ± 6.66 | 80.49 ± 18.31 | 72.96 ± 23.19 |
| DHPL-Net | 42.05 ± 8.60 | 47.31 ± 10.82 | 33.39 ± 4.16 | 54.38 ± 11.37 | 38.20 ± 6.56 | 70.60 ± 18.63 | PNA | 70.21 ± 20.03 | 70.52 ± 18.64 |
| Bayesian-FC-GCN | 40.12 ± 11.47 | 43.40 ± 12.91 | 31.53 ± 8.80 | 45.54 ± 8.61 | 35.64 ± 5.68 | 57.87 ± 15.03 | 43.42 ± 4.16 | 69.58 ± 14.87 | 67.70 ± 17.99 |
| HINSS-MDM | 42.82 ± 12.82 | 48.71 ± 12.42 | 32.97 ± 6.38 | 40.43 ± 7.15 | 35.05 ± 4.15 | 66.90 ± 29.78 | 45.12 ± 4.43 | 71.25 ± 19.43 | 67.56 ± 18.85 |
| CLARE-Transformer | 43.64 ± 9.99 | 49.01 ± 12.52 | 33.01 ± 9.33 | 49.31 ± 10.97 | 33.30 ± 1.35 | 68.06 ± 18.85 | 43.89 ± 7.24 | 79.44 ± 16.69 | 72.52 ± 20.00 |
| EEG-Deformer | 44.79 ± 11.89 | 52.38 ± 12.71 | 34.79 ± 6.41 | 64.42 ± 6.04 | 38.94 ± 8.09 | 67.36 ± 17.75 | PNA | 79.65 ± 20.34 | 73.56 ± 20.37 |
| CAMFT-EEG | 39.63 ± 8.86 | 45.88 ± 8.37 | 34.62 ± 6.45 | 46.56 ± 6.53 | 33.21 ± 1.08 | 64.58 ± 18.51 | PNA | 79.58 ± 14.37 | 75.70 ± 19.25 |

</details>

<details>
<summary>P2: within-subject</summary>

| Model | CLDrive-R3 | CLDrive-D3 | CLARE-R3 | COG-M3 | COG-N3 | EEGMAT | Neuro | STEW-C2 | STEW-R2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Poly-SVM | 33.73 ± 1.15 | 34.72 ± 1.48 | 33.88 ± 1.71 | 41.89 ± 5.04 | 39.22 ± 5.43 | 51.85 ± 4.04 | 38.27 ± 1.88 | 53.82 ± 6.03 | 53.57 ± 5.12 |
| LSQR-LDA | 51.74 ± 14.87 | 73.62 ± 5.35 | 36.58 ± 5.60 | 64.80 ± 22.25 | 57.46 ± 18.61 | 51.62 ± 15.15 | 32.62 ± 1.53 | 64.17 ± 20.66 | 65.32 ± 20.72 |
| Random-Forest | 49.23 ± 14.40 | 74.18 ± 7.06 | 34.40 ± 4.10 | 91.50 ± 3.42 | 84.33 ± 9.27 | 99.31 ± 2.34 | 75.73 ± 6.86 | 99.38 ± 1.77 | 99.37 ± 1.84 |
| Topological-FC | 37.01 ± 3.87 | 41.95 ± 8.48 | 32.81 ± 2.35 | 57.60 ± 5.38 | 49.24 ± 7.24 | 77.31 ± 18.75 | PNA | 77.50 ± 15.49 | 77.14 ± 15.36 |
| MLP-Torch | 51.65 ± 13.55 | 74.50 ± 6.03 | 36.20 ± 5.04 | 91.91 ± 3.74 | 83.13 ± 8.33 | 99.31 ± 3.07 | 77.00 ± 5.80 | 99.31 ± 1.37 | 99.29 ± 1.38 |
| Energy-EoE-MLP | 43.09 ± 9.77 | 54.01 ± 8.40 | 35.02 ± 4.17 | 69.73 ± 10.61 | 49.47 ± 10.05 | 96.99 ± 4.94 | 64.30 ± 4.14 | 86.04 ± 14.02 | 84.84 ± 14.45 |
| ResNet-Feature | 50.30 ± 13.23 | 71.87 ± 6.46 | 34.54 ± 4.79 | 89.02 ± 4.44 | 78.50 ± 9.18 | 97.22 ± 5.27 | 74.69 ± 5.99 | 99.17 ± 1.75 | 99.21 ± 1.61 |
| EEGNet | 56.54 ± 13.12 | 70.38 ± 7.66 | 39.70 ± 7.70 | 91.41 ± 4.77 | 77.62 ± 10.89 | 84.72 ± 18.20 | 81.37 ± 6.37 | 91.81 ± 11.00 | 90.87 ± 11.43 |
| ShallowConvNet | 60.42 ± 12.02 | 77.00 ± 6.63 | 41.57 ± 8.46 | 95.51 ± 3.58 | 90.74 ± 6.38 | 99.54 ± 2.78 | 89.70 ± 4.90 | 99.72 ± 0.93 | 99.76 ± 0.87 |
| Lightweight-1D-CNN | 46.13 ± 8.88 | 65.61 ± 6.50 | 33.36 ± 2.07 | 68.09 ± 7.17 | 53.20 ± 10.96 | 71.06 ± 21.03 | 56.41 ± 7.93 | 95.69 ± 6.59 | 96.03 ± 6.47 |
| EEG-TNet | 51.36 ± 11.91 | 73.17 ± 5.91 | 35.53 ± 5.24 | 91.97 ± 4.61 | 81.55 ± 8.81 | 96.99 ± 4.52 | 74.11 ± 7.57 | 97.85 ± 6.58 | 97.62 ± 7.00 |
| DHPL-Net | 52.64 ± 13.31 | 69.66 ± 5.44 | 37.96 ± 6.99 | 89.18 ± 4.25 | 82.01 ± 6.83 | 98.38 ± 4.37 | PNA | 98.75 ± 2.63 | 98.65 ± 2.76 |
| Bayesian-FC-GCN | 50.41 ± 11.89 | 55.29 ± 8.84 | 38.98 ± 6.77 | 88.77 ± 6.60 | 84.87 ± 7.64 | 95.37 ± 7.57 | 76.23 ± 7.74 | 95.69 ± 5.14 | 95.79 ± 5.21 |
| HINSS-MDM | 59.71 ± 9.18 | 63.74 ± 8.46 | 40.13 ± 6.01 | 67.46 ± 13.76 | 57.90 ± 9.98 | 100.00 ± 0.00 | 55.38 ± 6.21 | 98.40 ± 4.40 | 98.89 ± 2.51 |
| CLARE-Transformer | 52.12 ± 12.54 | 73.96 ± 7.65 | 35.78 ± 5.95 | 92.35 ± 3.13 | 85.17 ± 8.85 | 96.30 ± 6.44 | 79.19 ± 5.53 | 98.96 ± 2.40 | 98.89 ± 2.51 |
| EEG-Deformer | 49.68 ± 13.58 | 71.09 ± 6.27 | 34.97 ± 6.00 | 79.90 ± 7.54 | 64.53 ± 12.04 | 91.67 ± 10.54 | PNA | 96.39 ± 4.76 | 96.27 ± 4.89 |
| CAMFT-EEG | 47.48 ± 9.21 | 66.01 ± 5.24 | 35.39 ± 4.99 | 74.74 ± 7.82 | 65.33 ± 12.70 | 97.69 ± 5.12 | PNA | 97.57 ± 4.17 | 97.46 ± 4.41 |

</details>

<details>
<summary>P3: cross-session (COG-BCI main; CLARE supplementary)</summary>

| Model | COG-M3 | COG-N3 | CLARE-R3 |
|---|---:|---:|---:|
| Poly-SVM | 35.17 ± 6.31 | 34.50 ± 5.14 | 33.20 ± 4.47 |
| EEGNet | 45.58 ± 8.14 | 35.98 ± 5.25 | 35.95 ± 5.52 |
| ShallowConvNet | 42.34 ± 8.31 | 36.14 ± 5.78 | 32.57 ± 3.13 |
| DHPL-Net | 51.14 ± 8.39 | 38.79 ± 4.85 | 37.97 ± 6.21 |
| CAMFT-EEG | 54.75 ± 9.68 | 40.64 ± 9.35 | 33.33 ± 5.66 |

</details>

<details>
<summary>P4: cross-dataset</summary>

| Model | CLDrive → CLARE | CLARE → CLDrive |
|---|---:|---:|
| Poly-SVM | 35.50 ± 5.35 | 36.52 ± 6.59 |
| EEGNet | 34.45 ± 4.99 | 29.51 ± 6.93 |
| ShallowConvNet | 34.14 ± 5.71 | 34.90 ± 6.84 |
| DHPL-Net | 35.46 ± 5.91 | 37.81 ± 5.02 |
| CAMFT-EEG | 33.69 ± 2.47 | 32.80 ± 3.29 |

</details>

## Dataset preparation

Obtain the data from the sources below, copy `config.example.yaml` to `config.yaml`, and set `paths.raw`.

| Dataset | Paper or original description | Data access |
|---|---|---|
| CLDrive | [Paper](https://doi.org/10.1109/TITS.2023.3345846) | [Official source](https://github.com/Prithila05/CL-Drive) |
| CLARE | [Paper](https://doi.org/10.1109/TCDS.2025.3555517) | [Official source](https://github.com/Prithila05/CLARE) |
| COG-BCI | [Paper](https://doi.org/10.1038/s41597-022-01898-y) | [Official source](https://doi.org/10.5281/zenodo.6874128) |
| EEGMAT | [Paper](https://doi.org/10.3390/data4010014) | [Official source](https://physionet.org/content/eegmat/1.0.0/) |
| Neuro2021 | [Description](https://doi.org/10.5281/zenodo.5055046) | [Official source](https://zenodo.org/records/5055046) |
| STEW | [Paper](https://doi.org/10.1109/TNSRE.2018.2872924) | [Official source](https://ieee-dataport.org/open-access/stew-simultaneous-task-eeg-workload-dataset) |

Neuro2021 uses the labelled S1/S2 competition release. See the [dataset guide](docs/datasets.md) for layouts and preparation.

## Quick start

Run a model without downloading data:

```bash
python examples/use_model.py --config config.example.yaml
```

Output: `EEGNet logits: (2, 2)`.

To train EEGNet on STEW after configuring the data paths:

```bash
python -m cogloadbench --config config.yaml manifest --dataset stew
python -m cogloadbench --config config.yaml atoms --scenario stew_condition2
python -m cogloadbench --config config.yaml acceptance --scenario stew_condition2 --dataset stew --freeze
python examples/EEGNet_train.py --config config.yaml --scenario stew_condition2 --protocol P1 --device cuda
```

Each model has a corresponding `*_train.py` script in [examples](examples/README.md).
Parameters are read from the configuration. The training entry prepares splits and
caches, runs training, and aggregates results. See [evaluation protocols](docs/protocols.md)
for split and metric definitions.

## Use a model in Python

```python
from cogloadbench.api import create_model, load_config

config = load_config("config.example.yaml")
model = create_model("EEGNet", (14, 256), 2, config=config)
```

Input shapes exclude the batch axis and describe adapter outputs.
See the [model index](docs/models.md) and [Python API](docs/api.md) for other models.

## License and citation

Original framework code uses the scoped [MIT license](LICENSE).
Model-specific licenses and unresolved redistribution permissions are listed in
[third-party notices](THIRD_PARTY_NOTICES.md).

When using the library, cite the relevant [model papers](docs/models.md#参考文献)
and record the CogLoadBench version or commit used.
