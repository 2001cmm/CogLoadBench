# 模型使用示例

无需真实数据的演示：

```bash
python examples/use_model.py --config config.example.yaml
```

实际训练先填写 `config.yaml` 的数据路径并完成数据验收，再从项目根目录运行：

```bash
python examples/EEGNet_train.py --config config.yaml --scenario stew_condition2 --protocol P1 --device cpu
python examples/train_model.py --model CAMFT-EEG --config config.yaml --scenario stew_condition2 --protocol P2
```

LSQR-LDA 的历史模型 ID 为 `Shrinkage-LDA`；旧脚本 `Shrinkage_LDA_train.py` 仍可使用。

各脚本共用同一个训练入口，支持 `--config`、`--scenario`、`--protocol P1/P2/P3`、
`--device`、`--prepare-only`。准备模式仍需要真实数据，会生成缓存和任务计划。
P4 使用原有专用迁移命令。详细输入要求和 API 说明见 [接口指南](../docs/api.md)。

| 模型名称 | 训练脚本 |
|---|---|
| Poly-SVM | [Poly_SVM_train.py](Poly_SVM_train.py) |
| LSQR-LDA | [LSQR_LDA_train.py](LSQR_LDA_train.py) |
| Random-Forest | [Random_Forest_train.py](Random_Forest_train.py) |
| Topological-FC | [Topological_FC_train.py](Topological_FC_train.py) |
| MLP-Torch | [MLP_Torch_train.py](MLP_Torch_train.py) |
| Energy-EoE-MLP | [Energy_EoE_MLP_train.py](Energy_EoE_MLP_train.py) |
| ResNet-Feature | [ResNet_Feature_train.py](ResNet_Feature_train.py) |
| EEGNet | [EEGNet_train.py](EEGNet_train.py) |
| ShallowConvNet | [ShallowConvNet_train.py](ShallowConvNet_train.py) |
| Lightweight-1D-CNN | [Lightweight_1D_CNN_train.py](Lightweight_1D_CNN_train.py) |
| EEG-TNet | [EEG_TNet_train.py](EEG_TNet_train.py) |
| DHPL-Net | [DHPL_Net_train.py](DHPL_Net_train.py) |
| Bayesian-FC-GCN | [Bayesian_FC_GCN_train.py](Bayesian_FC_GCN_train.py) |
| HINSS-MDM | [HINSS_MDM_train.py](HINSS_MDM_train.py) |
| CLARE-Transformer | [CLARE_Transformer_train.py](CLARE_Transformer_train.py) |
| EEG-Deformer | [EEG_Deformer_train.py](EEG_Deformer_train.py) |
| CAMFT-EEG | [CAMFT_EEG_train.py](CAMFT_EEG_train.py) |
