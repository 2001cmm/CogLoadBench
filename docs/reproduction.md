# 结果与复现

截至 **2026-12-02**：17 个模型、323 个有效结果单元、8 个 PNA，来自 22,365 次成功运行。
已纳入 ShallowConvNet 的 COG-BCI 主 P3、CLARE 补充 P3 和双向 P4；新增 219 次成功运行，原 318 项成绩保持不变。SVM 使用 Poly-SVM。

- [参考成绩](reproduction/results.csv)：BACC、BACC-adj、Macro-F1、ACC 的被试均值和标准差，数值为比例。
- [逐项版本](reproduction/versions.csv)：331 个组合的状态、预期/完成折数、原始配置及代码 hash。
- [版本与环境](reproduction/reference.json)：代码基线提交、配置校验值、原运行环境和文件校验值。
- [实验配置](../config.example.yaml)：数据、划分、训练和模型参数；只需按下文填写本地路径并完成数据验收。

| 协议 | 有效结果单元 | PNA |
|---|---:|---:|
| P1 跨被试 | 149 | 4 |
| P2 被试内 | 149 | 4 |
| P3 COG-BCI 主实验 | 10 | 0 |
| P3 CLARE 补充实验 | 5 | 0 |
| P4 跨数据集 | 10 | 0 |

## 版本与环境

包版本为 `0.1.0`，本入口对应的计算代码基线为
`b542c81eaf42c5e741c7f7df06746f4da21c575f`。使用时也请记录自己 checkout 的提交号。
历史成绩分别来自原有 12 个模型、Poly-SVM 重跑和四个修复模型重跑，真实来源见版本表。
当前配置的数据集定义、训练参数、模型构造器及参数已与这 17 个模型的来源配置核对；
旧配置 P3 模型清单中的 `SVM-RBF` 已由新的 `Poly-SVM` 运行取代。
ShallowConvNet 沿用现有实现，通过 P3/P4 的通用入口运行；无需额外模型文件。
本地路径、验收记录及代码整理会改变 hash，历史 hash 不等于当前提交号或新运行的 hash。

原训练环境为 Windows 11、Python 3.13.9、PyTorch 2.9.0+cu128、CUDA 12.8、
cuDNN 91002、RTX 5060 Ti；NumPy 2.1.3、SciPy 1.15.3、scikit-learn 1.6.1。
以下命令在仓库根目录用 PowerShell 执行，使用独立环境和独立数据/结果路径。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c constraints-tested-py313.txt .
python -m pip check
git rev-parse HEAD

$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
Copy-Item config.example.yaml config.yaml
```

## 数据与训练

先按[数据准备](datasets.md)取得六个数据集，编辑 `config.yaml` 中的 `paths.raw`。
保留数据记录范围、通道、标签及场景定义；其余输出路径使用本副本的独立目录。
以下步骤处理全部数据并将本次环境的预处理验收写入配置；验收通过后再开始训练。

```powershell
python -m cogloadbench --config config.yaml validate-config
python -m cogloadbench --config config.yaml manifest
python -m cogloadbench --config config.yaml atoms
python -m cogloadbench --config config.yaml acceptance --freeze
```

完整 P1/P2：

```powershell
python -m cogloadbench --config config.yaml pipeline --scenario cldrive_rating3 --scenario cldrive_difficulty3 --scenario clare_rating3 --scenario cog_matb3 --scenario cog_nback3 --scenario eegmat_rest_math2 --scenario neuro_difficulty3 --scenario stew_condition2 --scenario stew_rating2 --protocol P1 --protocol P2 --device cuda
```

P3：默认使用配置中的 Poly-SVM、EEGNet、ShallowConvNet、DHPL-Net、CAMFT-EEG 五个模型。COG-BCI 每个模型、每个场景 87 折，CLARE 补充实验每个模型 35 折、纳入 10 名符合条件的受试者。

```powershell
python -m cogloadbench --config config.yaml pipeline --scenario cog_matb3 --scenario cog_nback3 --scenario clare_rating3 --protocol P3 --device cuda
```

只运行一项时，显式指定场景、模型和协议，例如补跑的 CLARE 跨会话 DHPL-Net：

```powershell
python -m cogloadbench --config config.yaml pipeline --scenario clare_rating3 --model DHPL-Net --protocol P3 --device cuda
```

P4：CLDrive 与 CLARE 的三分类双向迁移，每个方向五个模型、各五折。配置中的默认模型清单与 P3 相同。
显式命令执行迁移实验，P1–P3 的 `pipeline` 不会启动 P4。

```powershell
python -m cogloadbench --config config.yaml splits-p4 --source cldrive_rating3 --target clare_rating3
python -m cogloadbench --config config.yaml plan-p4 --source cldrive_rating3 --target clare_rating3 --model Poly-SVM --model EEGNet --model ShallowConvNet --model DHPL-Net --model CAMFT-EEG --output results/p4_cldrive_to_clare.csv
python -m cogloadbench --config config.yaml execute --plan results/p4_cldrive_to_clare.csv --device cuda --retry-failed

python -m cogloadbench --config config.yaml splits-p4 --source clare_rating3 --target cldrive_rating3
python -m cogloadbench --config config.yaml plan-p4 --source clare_rating3 --target cldrive_rating3 --model Poly-SVM --model EEGNet --model ShallowConvNet --model DHPL-Net --model CAMFT-EEG --output results/p4_clare_to_cldrive.csv
python -m cogloadbench --config config.yaml execute --plan results/p4_clare_to_cldrive.csv --device cuda --retry-failed
```

完整训练保留种子 `2025`、batch size `32`、最多 `100` epoch 和协议规定的 checkpoint 选择。
P2 无验证集，固定训练 100 epoch。`--smoke` 与缩短 epoch 用于功能检查，不能用于生成参考成绩。

## 汇总与核对

```powershell
python -m cogloadbench --config config.yaml evaluate --results results/runs --output results/reproduced
```

将生成的 `results/reproduced/results_summary.csv` 与[参考成绩](reproduction/results.csv)
按 `scenario + protocol + model_id + seed` 对齐，先检查[预期折数与 PNA](reproduction/versions.csv)，
再比较均值和标准差。P1 被试等权；P2/P3 合并被试 OOF 原子预测；P4 先在目标被试内平均来源折。

保留生成的 `config.yaml`、split 文件、运行回执和软件版本。仓库附带轻量参考表，
原始数据、历史 split 文件、预测和权重由实验存档保存；生成的划分仍需与原实验核对。
相同参数和种子不保证跨设备、跨软件版本逐位一致，差异定位从数据、划分和设备环境开始。
