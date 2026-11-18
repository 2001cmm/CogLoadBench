# 安装与测试

## 独立环境

以下为 PowerShell 命令。普通安装需要 Python 3.11 或更高版本；
`constraints-tested-py313.txt` 记录 Windows/Python 3.13 已测的直接依赖版本。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -c constraints-tested-py313.txt ".[dev]"
.venv\Scripts\python.exe -m pip check
```

上面使用 CPU 版 PyTorch。GPU 环境应先安装适合设备的 PyTorch 构建。
HINSS-MDM 的 PyRiemann 已包含在项目依赖中；自定义 `riemannian_adam`
优化器分支另需 geoopt，当前模型配置未使用它。

## 测试

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
.venv\Scripts\python.exe -B -m pytest tests -q -ra -p no:cacheprovider
```

测试配置复制到临时目录，数据、缓存和结果路径与本地实验分开。
合成数据测试可以独立运行；需要真实数据的用例在缺少输入时跳过。

## 来源对照

外部复现源码通过环境变量指定：

```powershell
$env:COGLOADBENCH_REPRODUCTION_ROOT = 'X:/your/reproduction_sources'
.venv\Scripts\python.exe -B -m pytest tests/test_restored_cores.py tests/test_model_integration.py tests/test_registry.py -q -k 'source or matches_its or reproduction_references_resolve'
Remove-Item Env:COGLOADBENCH_REPRODUCTION_ROOT
```

目录需包含相应的来源文件，例如 `paper_faithful_single_file_models/`、
`paper_faithful_single_file_results/` 和 `Bayesian_FC_GCN_EEGMAT_reproduction/`。
模型来源与输入差异见[模型索引](models.md)。
