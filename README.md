# DFEI v643 —— "DOCA 修复"版本（可复现快照）

一个 DFEI（Decay-Finding with Edge Inference）剪枝模型的干净快照：**代码 + 训练配方 + 训练好的权重**，只保留跑起来需要的东西。

## 0. 一分钟了解

- **模型做什么**：把一个事件里的径迹当成图节点、径迹对当成边，对每条边判断"这两条径迹是否来自同一个母粒子、共同祖先多深"；同时给出节点/边的剪枝分和 PV 关联。用这些边把径迹连成**衰变链**，供下游重建使用。
- **这个版本**：v643。相对上一版（v640）只改了一处 —— 边特征加入 `derived_vertex_geom`（顶点几何的**绝对量**：径迹间最近距离、其对数、起点距离），并绕开上游 `calculate_doca` 的符号 bug（本地用最小二乘重算）。
- **训练数据**：inclusive 样本 `inclusive_00342451`，200 个训练 chunk（每 chunk 1000 事件）。
- **训练结果**（内部 0904 benchmark，固定分母 13,255 条真值链）：

| 版本 | AllParticles | PerfectReco | edge AUC | PV 关联 |
|---|---|---|---|---|
| v601（基线） | 14.5% | 9.5% | 0.972 | 8.61% |
| v640（上一版） | 22.6% | 14.8% | — | 8.68% |
| **v643（本快照）** | **26.04%** | **17.8%** | **0.924** | **8.66%** |

- **刻意不包含**：`derived_comp`（v648 的竞争/排他上下文，+6 维）和 `line_graph_attn`（v651 的线图注意力）。注意力模块的**代码还在**（`wmpgnn/model/line_graph_attn.py`），但本配置不构建它：实际加载权重后模型上没有 `_line_attn` 子模块，边打分就是 `边表征 → MLP → 分数`。

> **你需要自备两样东西才能跑**：① 与训练同 schema 的图数据（`data/MC_normed/...`，见第 3 节，约 8 GB，仓库不含）；② 一张 GPU 和匹配 CUDA 版本的 PyG 环境（见第 2 节）。只读代码或加载权重不需要数据。

## 1. 目录结构

```
config_files/
  train_v643.yaml          训练配方（必须改的只有 data_dir，见第 4 节）
  eval_v643.yaml           评估配方
wmpgnn/                    代码：数据加载、模型、训练、评估、重建
  analysis/trainer.py      训练入口
  analysis/evaluate.py     评估入口
LHCb_logs/DFEI/
  version_643/             训练好的模型
    checkpoints/best-epoch=36-val_prune_ap=0.770.ckpt
    input_config.yaml      这次运行实际使用的配置（评估时作为超参数来源）
    metrics.csv            这次训练/验证曲线
  version_601/             训练时的初始化权重（上一版基线：ckpt + hparams）
assets/
  normalization_dict.pt    dz 归一化字典（配置项 dz_norm_dict 指向它）
requirements.txt
```

## 2. 环境

Python 3.11 + PyTorch 2.6 + PyTorch Geometric（含 `torch_scatter` / `torch_sparse` 等），单卡即可。

```
pip install -r requirements.txt
```

`requirements.txt` 第一行的 `--find-links` 是 PyG 的预编译轮子源，**要改成与你本机 CUDA 版本匹配的地址**（默认写的是 cu126），否则 `torch_scatter` 等会编译失败。

## 3. 数据（不在仓库里）

训练/验证/测试数据是预处理后的图，本版本用了 200 个训练 chunk，全量约 **8.0 GB**，不随仓库提供。一个 sample 目录长这样：

```
data/MC_normed/<sample>/
  config.yaml
  trn_data_00000000_00000999.pt.zst     # 训练，取前 nfiles 个
  val_data_00000000_00000999.pt.zst     # 验证，永远只取前 5 个
  tst_data_00000000_00000999.pt.zst     # 测试，训练结束会自动跑一次
  ...
```

- 每个 chunk 是若干事件的 PyG `HeteroData`（节点=`tracks`，边=径迹对），已做过归一化并用 zstd 压缩。节点特征列序为 `px, py, pz, xProd, yProd, zProd, Charge` + 5 列 PID；另有 `ft`、`part_keys`、`sig_keys`、边上的 `y` / `lca` / `edges`。
- **三种前缀都要有**：`trn_data_*`、`val_data_*`、`tst_data_*`。训练脚本在最后一定会跑一次测试（`trainer.py` 末尾），缺 `tst_data_*` 会在训练结束后崩。
- 本项目实际的数据目录里有 200 个 `trn_data_*`、20 个 `val_data_*`、20 个 `tst_data_*`；注意代码里**验证永远只用前 5 个 `val_data_*`**，`nfiles` 只控制训练和测试的文件数。
- 建图与归一化的预处理流水线（ROOT tuple → 图 → 归一化 → 压包）**不在本仓库**；需要向上游仓库索取，或按上面的字段自行生成。
- `settings.data_dir` 的路径里**必须含 `MC_normed` 字样**：代码靠它选择 LHCb 数据加载器和日志根目录（`LHCb_logs/`）。

## 4. 训练

```
python wmpgnn/analysis/trainer.py --config config_files/train_v643.yaml
```

训练前要改的地方（都在 `config_files/train_v643.yaml`）：

| 配置项 | 说明 |
|---|---|
| `settings.data_dir` | 你的数据根目录（必须含 `MC_normed`） |
| `settings.model` | **输出目录名**，默认 643，会写进随仓库的 `LHCb_logs/DFEI/version_643/`，请改成别的数字 |
| `settings.log_version` | 同上，与 `settings.model` 保持一致地改 |
| `DFEI.cpt` | 初始化权重，默认指向仓库内 v601 的 ckpt；从零训练就写 `'None'` |

产物：`LHCb_logs/DFEI/version_<settings.model>/`（checkpoint、`metrics.csv`、TensorBoard、训练末尾的评估产物）。

## 5. 评估

```
python wmpgnn/analysis/evaluate.py --config config_files/eval_v643.yaml
```

- 权重定位：`settings.model: 643` → 读 `LHCb_logs/DFEI/version_643/input_config.yaml` 作为超参数 → 在 `LHCb_logs/DFEI/version_643/checkpoints/` 里按文件名自动挑最好的 `*best-epoch*.ckpt`（`*_ap` / `*_auc` 取最大）。
- 所以 **`LHCb_logs/DFEI/version_643/` 的目录名和 `input_config.yaml` 不要改**。
- 评估结束时还会读 `version_643/metrics.csv` 画曲线，这个文件已随仓库提供。
- `eval_v643.yaml` 里 `nfiles: [1]` 是**冒烟测试**用的（只跑 1 个文件）；换成你自己的数据量再跑正式结果。
- 输出写在同一个版本目录下，`over_write` 是文件名后缀。

两条命令都必须在仓库根目录执行（`LHCb_logs/`、`data/`、`assets/` 都是相对路径）。

### 5.1 只要前向输出（最小示例）

如果不想跑完整评估，只想拿几条边的分数看看，正确入口是 Lightning 模块的 `shared_step(..., mode="test")`，**不要**直接调 `module.model(batch)`：

- 推理前处理（PID 拼接、dz 归一化、7/12 维派生特征）全部在 `shared_step` 里做（`wmpgnn/lightning_module/dfei_lightning_module.py` 的 `shared_step`）；
- 直接调 `model.forward` 时这些步骤会被**静默跳过**，不报错但结果偏（实测：LCA 准确率 0.862 vs 正确的 0.884，edge AUC 0.971 vs 0.985）。

最小流程：

1. `adjust_config_evaluation(yaml.safe_load("config_files/eval_v643.yaml"))` 拿到合并后的超参；
2. `load_tst_loader(configs)` 得到测试 loader（`nfiles` 控制文件数，1 个文件 = 1000 事件）；
3. `load_module(configs, pos_weights)` 加载模型（自动挑 `best-epoch*.ckpt`）；
4. 对一个 batch 调 `module.shared_step(batch, batch_idx=0, mode="test")`，模型的原始输出在 `module.model` 里：
   - 每边的 4 类 LCA 概率、每边的剪枝分：`module.model._blocks[-1].edge_weights`；
   - 每节点的剪枝分：`module.model._blocks[-1].node_weights`。

参考量级（1 个测试文件的前 2 个 batch，CPU，32 事件/批）：约 1,766 个节点、1.16×10^5 条 tt 边；LCA 四类概率均值约 `[0.74, 0.14, 0.10, 0.02]`；edge AUC ≈ 0.985。

三个容易踩的点：

- 代码里**没有"只跑 N 个事件"的开关**：一个 chunk 会整块读 1000 事件，想少跑就自己限制 batch 数；
- 测试的 batch size 在加载器里是硬编码 32（`chunk_loader.py`）；
- `graph_mode` / `pv_model` 要写成字符串 `None`（YAML 里直接写 `None`，不要写成 `null`），否则会走错分支并报错。

## 6. 这个版本到底改了什么

配置里这些开关都在 `inference` 段：

| 项目 | 取值 |
|---|---|
| `derived_prune` | true（7 维剪枝派生特征） |
| `derived_triangle` | true（+2 维三角传递性） |
| `derived_vertex_geom` | **true（+3 维：doca/100、log(doca)、|Δ起点|/100）** |
| `derived_comp` | false（v648 才加） |
| `line_graph_attn` | false（v651 才加） |
| `extra_edge_dim` | 12 = 7 + 2 + 3 |

模型规模：832,757 个参数。仓库里的权重已在本机 CPU 上实际加载验证过：会打印"边 12 维（含顶点几何绝对量）"，并且模型上不存在 `_line_attn`。

关于两个 `normalization_dict.pt`：只有 `assets/normalization_dict.pt` 被配置引用（`dz_norm_dict`）；`wmpgnn/analysis/normalization_dict.pt` 是另一份、本配置不使用，别改错。

## 7. 指标口径（务必先看这里）

- 样本：0904 修正样本，**分母 = 13,255 条真值链**（不是事件数）。
- **AllParticles**：一条真值链的所有真值径迹都被收进同一个重建对象（允许对象里混有背景径迹）。
- **PerfectReco**：重建对象的径迹集合与真值链**完全一致**，不多不少。
- **带污染**：真值径迹都在，但混进了背景。**剪枝丢失**：至少一条真值径迹在剪枝阶段被删掉。
- **edge AUC**：边上"是否真边"的分类 AUC；**PV 关联**：径迹正确关联到主顶点的比例。

注意：这些数字来自 inclusive 样本的通用重建指标，**不能**直接和某个 exclusive 衰变（例如 B⁰→J/ψK\*⁰）上"给定末态后重建该衰变"的效率/纯度相比。

## 8. 已知限制

1. 训练只用了 200 个 chunk（验证/测试各只取前 5 / `nfiles` 个），**不是全样本**；要更大的数字需要扩文件。
2. 验证集规模被放大：代码只取前 5 个 `val_data_*`，却按训练 chunk 数量重复抽样（`chunk_loader.py` 的既有行为），因此每轮验证偏慢且样本重复。这是内部训练脚本的现状，本快照未改动代码。
3. 输入里没有逐径迹协方差，模型做不了顶点拟合，只能靠径迹动量和拓扑特征。
4. 本快照只含训练/评估所需的通用代码；下游的候选构造、质量谱、效率与纯度分析脚本不在其中。
5. 一些注释、`hparams.yaml` 和示例 docstring 里残留内部路径（`/lzufs/...`），不影响运行，但不要照着抄。

## 9. 与内部仓库的差异

这个分支是从内部仓库的 `9742894` 抽出来的**最小可用集**，删掉了：537 个实验配置、报告与画图脚本、日志、汇报材料、以及与本版本无关的一次性脚本。代码本身未做修改；配置只改了三处路径（`cpt`、`dz_norm_dict`、`data_dir`），改为仓库内相对路径。
