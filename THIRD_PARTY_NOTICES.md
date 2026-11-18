# Third-party sources and terms

Original framework code is covered by the scoped [MIT license](LICENSE).
Model implementations and source-derived feature/graph code are excluded from that
license; their applicable terms are identified below. Paper citations and local
reconstruction details are in [models](docs/models.md) and [model provenance](docs/model_provenance.csv).

| Component | Reference implementation | Applicable terms |
|---|---|---|
| EEG-Deformer | [yi-ding-cs/EEG-Deformer](https://github.com/yi-ding-cs/EEG-Deformer) | [CBCR 1.0](licenses/EEG-Deformer-CBCR.txt), non-commercial use and redistribution subject to its conditions |
| Topological-FC | [qiliang28-dev/gtda4MentalWorkload](https://github.com/qiliang28-dev/gtda4MentalWorkload) | [MIT](licenses/Topological-FC-MIT.txt) for the reference implementation |
| DHPL-Net | [CFSRgroup/NBACK-DHPL](https://github.com/CFSRgroup/NBACK-DHPL) | Redistribution permission unresolved |
| CAMFT-EEG | [Medbci/CAMFT](https://github.com/Medbci/CAMFT) | Redistribution permission unresolved |
| EEGNet | [213112003/EEG-Based-Mental-Workload-Classification](https://github.com/213112003/EEG-Based-Mental-Workload-Classification) | Redistribution permission unresolved |

EEG-Deformer copyright: 2022 Centre for Brain Computing Research (CBCR).
Topological reference copyright: (c) 2023 qiliang28-dev. Full notices and disclaimers
are retained in the linked license files. Configurable dimensions, tensor operations
and common training/evaluation settings are adaptations described in model provenance.

The remaining models have local paper-based reconstruction records. Those records
are method attribution, not a blanket third-party license grant; their implementation
provenance must be confirmed before they can receive an overall code license.
Components with unresolved redistribution permission are not covered by the framework
MIT license and should remain outside public releases until that permission is established.
Installed dependencies and datasets retain their respective licenses and use terms.
