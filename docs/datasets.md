# 数据准备

仓库只提供读取与处理代码。使用者自行取得相应数据，并按来源的数据使用条款管理。
| 数据集 | 论文或原始数据说明 | 获取入口 |
|---|---|---|
| CLDrive | [论文](https://doi.org/10.1109/TITS.2023.3345846) | [官方入口](https://github.com/Prithila05/CL-Drive) |
| CLARE | [论文](https://doi.org/10.1109/TCDS.2025.3555517) | [官方入口](https://github.com/Prithila05/CLARE) |
| COG-BCI | [论文](https://doi.org/10.1038/s41597-022-01898-y) | [官方入口](https://doi.org/10.5281/zenodo.6874128) |
| EEGMAT | [论文](https://doi.org/10.3390/data4010014) | [官方入口](https://physionet.org/content/eegmat/1.0.0/) |
| Neuro2021 | [原始说明](https://doi.org/10.5281/zenodo.5055046) | [官方入口](https://zenodo.org/records/5055046) |
| STEW | [论文](https://doi.org/10.1109/TNSRE.2018.2872924) | [官方入口](https://ieee-dataport.org/open-access/stew-simultaneous-task-eeg-workload-dataset) |

Neuro2021 使用竞赛发布的有标签 S1/S2 文件。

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
