# 安装

需要 Python 3.11 或更高版本。以下为 PowerShell 命令，在仓库根目录执行。
`constraints-tested-py313.txt` 记录 Windows/Python 3.13 已验证的直接依赖版本。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -c constraints-tested-py313.txt .
.venv\Scripts\python.exe -m pip check
```

上面使用 CPU 版 PyTorch。复现报告成绩时，请按[复现入口](reproduction.md)安装 GPU 版本。
HINSS-MDM 所需的 PyRiemann 已包含在项目依赖中；自定义 `riemannian_adam`
优化器分支另需 geoopt，当前配置未使用它。

安装后可以运行无需数据的示例：

```powershell
.venv\Scripts\python.exe examples/use_model.py --config config.example.yaml
```

输出：`EEGNet logits: (2, 2)`。实际训练的数据准备见[数据说明](datasets.md)。
