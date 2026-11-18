# CogLoadBench

用于 EEG 认知负荷研究的模型与评价工具，包含 **17 种方法、6 个数据集读取器、
9 个分类场景和 P1–P4 四种评价协议**。

[模型](docs/models.md) · [数据准备](docs/datasets.md) · [评价协议](docs/protocols.md) ·
[Python API](docs/api.md) · [安装与测试](docs/testing.md)

## 安装

需要 Python 3.11 或更高版本。从项目根目录执行：

```bash
python -m venv .venv
# 激活新环境后安装：
python -m pip install ".[dev]"
```

CPU 版 PyTorch 和 Windows/Python 3.13 已测依赖组合见[安装说明](docs/testing.md)。

## 快速开始

无需数据即可调用 EEGNet：

```bash
python examples/use_model.py --config config.example.yaml
```

输出 `EEGNet logits: (2, 2)`。

实际训练前，将 `config.example.yaml` 复制为 `config.yaml`，填写 `paths.raw`，
按[数据说明](docs/datasets.md)准备数据，再执行：

```bash
python examples/EEGNet_train.py --config config.yaml --scenario stew_condition2 --protocol P1 --device cpu
```

每种模型都有对应的[训练脚本](examples/README.md)，共用数据处理、训练和评价流程。

## Python 调用

```python
from cogloadbench.api import create_model, load_config

config = load_config("config.example.yaml")
model = create_model("EEGNet", (14, 256), 2, config=config)
```

输入形状不含批次轴，表示模型适配器的输出；各模型的输入要求见 [API 指南](docs/api.md)。

## 评价与扩展

P1–P4 分别评价跨被试、被试内、跨会话和跨数据集表现。拟合变换只使用训练数据；
窗口概率先聚合到评价原子，再计算被试指标。具体规则见[评价协议](docs/protocols.md)。

增加方法时，实现模型及输入适配器，在配置中登记构造函数、参数和训练钩子。
代码按数据读取、模型、预处理、划分、训练和评价组织，来源与适配说明见[模型索引](docs/models.md)。
数据、缓存和训练权重保存在本地。

## 许可与引用

原创框架代码采用限定范围的 [MIT 许可证](LICENSE)。模型源码适用的第三方条款、
EEG-Deformer 的非商业限制及待确认的再分发权限见[第三方说明](THIRD_PARTY_NOTICES.md)。

使用时请引用对应的[模型论文](docs/models.md#参考文献)，并注明使用的 CogLoadBench 版本或提交号。
