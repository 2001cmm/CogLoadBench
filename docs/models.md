# 模型索引

模型通过配置中的构造函数和输入适配器注册。
LSQR-LDA 使用 LSQR 求解器，不启用显式收缩；历史模型 ID `Shrinkage-LDA` 保留用于命令、配置、检查点和结果文件兼容。
完整来源及适配说明见 [model_provenance.csv](model_provenance.csv)。
代码许可及第三方署名见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

| 模型 | 家族 | 输入适配器 | 参考文献 |
|---|---|---|---|
| Poly-SVM | classical | `cldrive_handcrafted_40` | [1](https://doi.org/10.1109/TITS.2023.3345846) |
| LSQR-LDA | classical | `cldrive_handcrafted_40` | [1](https://doi.org/10.1109/TITS.2023.3345846) |
| Random-Forest | classical | `cldrive_handcrafted_40` | [1](https://doi.org/10.1109/TITS.2023.3345846) |
| Topological-FC | topological | `topological_fc_landscape` | [2](https://doi.org/10.1109/TIM.2023.3265114) |
| MLP-Torch | mlp | `cldrive_handcrafted_40` | [1](https://doi.org/10.1109/TITS.2023.3345846) |
| Energy-EoE-MLP | classical | `energy_eoe_tau2_states3` | [3](https://doi.org/10.1038/s41598-024-69919-x) |
| ResNet-Feature | cnn | `cldrive_handcrafted_40` | [1](https://doi.org/10.1109/TITS.2023.3345846) |
| EEGNet | cnn | `broadband_identity` | [4](https://doi.org/10.1038/s41598-026-52330-z) |
| ShallowConvNet | cnn | `broadband_identity` | [5](https://doi.org/10.1109/SMC58881.2025.11343651) |
| Lightweight-1D-CNN | cnn | `broadband_identity` | [6](https://doi.org/10.1016/j.bspc.2022.103494) |
| EEG-TNet | hybrid | `eeg_tnet_fragments_64` | [7](https://doi.org/10.3389/fnins.2022.869522) |
| DHPL-Net | hybrid | `dhpl_psd_statistics_9` | [8](https://doi.org/10.1016/j.eswa.2025.127563) |
| Bayesian-FC-GCN | graph | `beta_band_bdeu_v1` | [9](https://doi.org/10.3390/signals5020016) |
| HINSS-MDM | riemannian | `broadband_identity` | [10](https://doi.org/10.1038/s41597-022-01898-y) |
| CLARE-Transformer | transformer | `clare_handcrafted_41` | [11](https://doi.org/10.1109/TCDS.2025.3555517) |
| EEG-Deformer | hybrid | `broadband_identity` | [12](https://doi.org/10.1109/JBHI.2024.3504604) |
| CAMFT-EEG | transformer | `camft_psd_sampen_5bands` | [13](https://doi.org/10.1016/j.bspc.2026.110666) |

`external_reproductions/` 表示可选的外部复现源码目录，用于本地来源对照。
来源实现与统一基准的输入、训练和评价差异记录在上方 CSV 中。

## 注册方法

模型条目定义 `constructor`、`backend`、`input_view`、`adapter` 和 `params`。
需要拟合特征变换时设置 `fit_transform`；多窗口模型设置 `collate_fn` 和
`min_windows_per_atom`。构造及训练接口见 [API 指南](api.md)。

## 参考文献

1. Angkan et al. *Multimodal Brain-Computer Interface for In-Vehicle Driver Cognitive Load Measurement: Dataset and Baselines*. [DOI](https://doi.org/10.1109/TITS.2023.3345846). CL-Drive 传统分类器、MLP 和特征 ResNet。
2. Yan et al. *Topological EEG-Based Functional Connectivity Analysis for Mental Workload State Recognition*. [DOI](https://doi.org/10.1109/TIM.2023.3265114).
3. Jahadi et al. (2024), EEG 能量与相位 Entropy-of-Entropy 特征方法。 [DOI](https://doi.org/10.1038/s41598-024-69919-x).
4. Chaturvedi and Ahirwal (2026). *SHAP analysis of an improved EEG-based mental workload classification framework: utilizing data augmentation and explainable AI*. [DOI](https://doi.org/10.1038/s41598-026-52330-z).
5. Ding et al. (2025). *Learnable Frequency-Weighting Layer for Improving EEG-Based BCI Performance*. [DOI](https://doi.org/10.1109/SMC58881.2025.11343651). 本库采用其中的普通 ShallowConvNet 基线。
6. Saini et al. *One-dimensional convolutional neural network architecture for classification of mental tasks from electroencephalogram*. [DOI](https://doi.org/10.1016/j.bspc.2022.103494).
7. Fan et al. (2022). *EEG-TNet: An End-To-End Brain Computer Interface Framework for Mental Workload Estimation*. [DOI](https://doi.org/10.3389/fnins.2022.869522).
8. Zhang et al. (2025). *Enhancing generic cognitive workload recognition with a dynamic hierarchical 3-D attention network and EEG features*. [DOI](https://doi.org/10.1016/j.eswa.2025.127563).
9. Gangapuram and Manian (2024), Bayesian functional connectivity 与 GCN 方法。 [DOI](https://doi.org/10.3390/signals5020016).
10. Hinss et al. (2023). *Open multi-session and multi-task EEG cognitive dataset for passive brain-computer interface applications*. [DOI](https://doi.org/10.1038/s41597-022-01898-y). 本库采用其中的 Riemannian MDM 方法。
11. Bhatti et al. *CLARE: Cognitive Load Assessment in Real-Time With Multimodal Data*. [DOI](https://doi.org/10.1109/TCDS.2025.3555517).
12. Ding et al. *EEG-Deformer: A Dense Convolutional Transformer for Brain-Computer Interfaces*. [DOI](https://doi.org/10.1109/JBHI.2024.3504604). 任务适配依据另见模型来源表。
13. Xue et al. (2026). *A cross-attention multimodal fusion transformer for ECG-guided EEG mental workload classification*. [DOI](https://doi.org/10.1016/j.bspc.2026.110666). 本库使用 EEG-only 分支。
