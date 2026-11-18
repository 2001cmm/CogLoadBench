# 数据准备

仓库只提供读取与处理代码。使用者自行取得相应数据，并按来源的数据使用条款管理。
以下路径相对于配置文件所在目录，可通过 `paths.raw` 自行修改。

| 数据集 ID | 示例数据根目录 | 读取器预期的主要文件 |
|---|---|---|
| `cldrive` | `data/raw/cldrive` | `EEG/EEG/<subject>/eeg_data_level_*.csv` |
| `clare` | `data/raw/clare` | `EEG/EEG/<subject>/eeg_data_exp_*.csv` |
| `cogbci` | `data/raw/cogbci` | `sub-*/ses-*/eeg/*.set` 及其配套文件 |
| `eegmat` | `data/raw/eegmat` | `SubjectXX_1.edf`、`SubjectXX_2.edf`、`subject-info.csv` |
| `neuro2021` | `data/raw/neuro2021` | `P*/P*/S*/eeg/alldata_*.set` 及其配套文件 |
| `stew` | `data/raw/stew` | `subXX_lo.txt`、`subXX_hi.txt`、`ratings.txt` |

使用者自行取得数据，并遵守对应数据集的使用条款。各读取器按表中目录结构加载文件。

配置好路径后，先检查配置，再生成清单和评价原子：

```bash
python -m cogloadbench --config config.yaml validate-config
python -m cogloadbench --config config.yaml manifest --dataset stew
python -m cogloadbench --config config.yaml atoms --scenario stew_condition2
python -m cogloadbench --config config.yaml acceptance --scenario stew_condition2 --dataset stew --freeze
```

`acceptance` 测量滤波和工频噪声情况，将报告与预处理配置关联。更换数据或预处理条件后重新测量。
