# Python API 与模型入口

在项目根目录运行，先安装本项目及所需依赖。独立环境安装与依赖验证见 [安装与测试指南](testing.md)。

## 无需数据的调用

```bash
python examples/use_model.py --config config.example.yaml
```

输出 `EEGNet logits: (2, 2)`。示例使用合成输入，只验证调用，不产生实验成绩。

```python
from cogloadbench.api import load_config, list_models, create_model

config = load_config("config.example.yaml")
print(list_models(config))
model = create_model("EEGNet", (14, 256), 2, config=config)
```

`create_model(name, input_shape, n_classes, *, config, channel_names=None)` 返回注册表
构造的原生模块或分类器包装对象。神经网络支持 PyTorch 前向调用；传统分类器采用
`fit(x, y, n_classes=..., seed=...)` 和 `predict_proba(x)`。该函数不拟合数据或标准化器。

`input_shape` 不含批次轴，表示**输入适配器输出**，各模型的输入并不相同，见
[模型索引](models.md)。例如 DHPL-Net 使用频带统计特征，还必须传入与输入通道顺序
一致的真实电极名称 `channel_names`；Bayesian-FC-GCN 使用构图后的邻接矩阵。
独立构造模型不会自动执行信号处理、特征提取或 BDeu 构图。

还可从 `cogloadbench.api` 导入 `get_model_spec`、`get_dataset_reader` 和 `DATASET_IDS`；
它们直接使用原有注册表。

## 运行一个模型

先复制 `config.example.yaml` 为 `config.yaml`，填写真实数据路径，按
[数据说明](datasets.md) 完成准备与验收，再执行：

```python
from cogloadbench.api import run_experiment

exit_code = run_experiment(
    config_path="config.yaml", scenario="stew_condition2", protocol="P1",
    model="EEGNet", device="cpu", prepare_only=False,
)
```

`run_experiment` 调用 pipeline，执行清单、评价原子、划分、信号与特征缓存、任务计划、
训练和汇总。它返回 CLI 退出码，配置与数据异常沿用原有处理；不绕过正式模型准入规则。
支持 P1/P2/P3，P4 继续使用专用迁移命令，见 [协议说明](protocols.md)。
`prepare_only=True` 仍会准备数据和缓存、生成计划，只跳过训练与汇总；它不是无数据演示。

也可以使用每模型脚本：

```bash
python examples/EEGNet_train.py --config config.yaml --scenario stew_condition2 --protocol P1 --device cpu
python examples/DHPL_Net_train.py --config config.yaml --scenario stew_condition2 --protocol P2 --device cuda
python examples/train_model.py --model CAMFT-EEG --config config.yaml --scenario stew_condition2 --protocol P1
```

所有脚本共用 `train_model.py`，支持 `--prepare-only`。完整脚本映射见
[examples/README.md](../examples/README.md)。模型名来自配置，参数也使用配置值。

CLI 支持重复传入 `--model`；省略时使用协议配置的模型集合：

```bash
python -m cogloadbench --config config.yaml pipeline --scenario stew_condition2 --protocol P1 --model EEGNet
```

运行前应设置独立的缓存和结果路径。pipeline 会重写该结果目录中的
`run_plan.csv`；已完成任务仍根据运行标识与成功记录决定复用。

