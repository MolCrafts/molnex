# Fugue 预试报告（2026-12-19）

任务书：[BRIEF.md](BRIEF.md)；逐项证据：[CHECKLIST.md](CHECKLIST.md)。目标（用户 2026-12-19 /goal）：边修问题边推进，跑完前期 100K 优化步。**已完成**：100K 步于 11:13:40 结束，候选已登记为 `model:molcrafts/fugue@0.0.1-pretrial`，并按坐标重新加载复现 dev 指标。

## 1. 交付

| 项 | 位置 |
|---|---|
| 模型 | `molzoo.fugue.Fugue`（spec `src/molzoo/specs/fugue.md`），1,303,195 参数，FP32 |
| 数据派生 | `dataset:molcrafts/fugue-pretrial@1`（molhub `c7ed2ee`，规则 `fugue-pretrial-split/1`，种子 `20261218`） |
| 训练运行 | `runs/fugue/pretrial-100k-lr3e-4/`（`log.jsonl`、`evaluation.json`、`best.pt`） |
| 模型版本 | `model:molcrafts/fugue@0.0.1-pretrial`：`$MOLHUB_HOME/registry/model/molcrafts/fugue/0.0.1-pretrial.yaml`，权重 sha256 `a68deec6…`，卡片含提交、配置、数据摘要、种子、指标、速度；仅本地，未上传 |
| 代码 | molnex `feat/fugue`、molhub `feat/fugue`（均已 push，未动 dev/master） |

复现命令（GH200）：

```bash
sbatch --export=NONE,RUN=$PWD/runs/fugue/<run>,LR=3e-4 .jobs/fugue/train_gh200.sbatch   # 每段 20 min，链式续训
sbatch --export=NONE,RUN=$PWD/runs/fugue/<run> .jobs/fugue/finalize_gh200.sbatch       # 评估一次 + 登记 + 重新加载
```

## 2. 结果

候选 = dev 分数最低的检查点（第 5000 步）。指标按分子计算后在来源内平均：能量为每个分子构象能量各自去均值后的误差（kcal/mol），力为逐原子分量误差（kcal/(mol·Å)）。"参照"是未训练模型（所有头都在物理参照值上：共价半径键长、UFF 量级力常数、109.47°、零扭转、零电荷、UFF LJ）。

| 划分 | 来源 | 分子 | E MAE | E RMSE | F MAE | F RMSE | 参照 E / F RMSE |
|---|---|---|---|---|---|---|---|
| train | PubChem | 380 | 2.25 | 2.85 | 4.26 | 6.28 | 27.5 / 64.6 |
| train | THEMol-042 | 373 | 0.86 | 1.04 | 1.83 | 2.58 | 5.6 / 46.3 |
| dev | PubChem | 256 | 2.78 | 3.51 | 5.36 | 8.33 | 43.4 / 86.6 |
| dev | THEMol-042 | 252 | 1.21 | 1.46 | 3.11 | 4.94 | 5.0 / 39.2 |
| **holdout** | PubChem（骨架不相交） | 351 | 2.97 | **3.78** | 5.54 | **8.68** | 21.1 / 50.5 |
| **holdout** | THEMol-046（身份不相交） | 236 | 1.13 | **1.35** | 3.03 | **4.77** | 4.9 / 38.8 |
| **holdout** | SPICE 二肽（身份不相交） | 206 | 4.79 | **5.71** | 5.11 | **7.95** | 33.2 / 51.3 |

THEMol-046 按骨架：训练中见过 1 个（E 0.92 / F 2.17），未见 235 个（E 1.35 / F 4.78）。二肽骨架训练中 0/206 见过。留出集只评估了一次（`evaluate.py` 在 `evaluation.json` 存在时拒绝重跑）。

速度（GH200，compiled fullgraph，FP32）：

| | 值 |
|---|---|
| 训练 | 45.6 步/s（中位），B=96 分子 × K=16 构象，峰值显存 1.62 GB；100K 步墙钟 45 分钟（含 3 段编译与 100 次 dev 评估） |
| 推理，训练批形状 | 5.5 ms / 批，27.5 万构象/s，1015 万原子/s |
| 推理，单构象 | 5.0 ms（启动开销受限） |

## 3. 训练曲线与过拟合

| 步 | train E / F RMSE | dev E / F RMSE | dev PubChem E / F | dev THEMol E / F |
|---|---|---|---|---|
| 1,000 | 4.99 / 10.85 | 3.48 / 9.01 | 5.03 / 11.35 | 1.94 / 6.66 |
| **5,000** | 2.46 / 5.34 | **2.49 / 6.64** | 3.51 / 8.33 | 1.46 / 4.94 |
| 10,000 | 1.67 / 4.27 | 3.15 / 7.07 | 4.77 / 9.55 | 1.52 / 4.59 |
| 50,000 | 1.16 / 3.92 | 4.44 / 8.56 | 6.95 / 11.90 | 1.94 / 5.22 |
| 100,000 | 1.09 / 3.88 | 5.11 / 9.45 | 7.86 / 12.95 | 2.36 / 5.95 |

（train 列是训练批上的滑动平均，候选在全部训练构象上的数见第 2 节。）5000 步之后训练误差继续下降而 dev 单调变差，PubChem（骨架不相交）最明显：753 个训练分子在 100K 步 × 96 分子/步（≈ 12,700 个 epoch）下被深度过拟合，后 95K 步对候选没有贡献。这是本轮最大的问题，见第 6 节。

## 4. 训练前门槛（AGENTS.md）

全部在训练前通过，证据在 CHECKLIST 05–08：
- 真实批上 FP64 有限差分力相对误差 6.4e-8，损失方向导数 4.1e-9；
- 刚体运动与原子置换不变，padded 与单独运行一致；
- GH200 FP32 对 FP64：力 1.8e-6，梯度 2.5e-6；
- compiled 对 eager：损失 1.4e-6，梯度 2.3e-6；训练体与推理各 1 图 0 break；
- 8 分子过拟合 400 步，损失降 40 倍；
- 断点恢复与 GPU 非确定性下限同级（2.5e-8 对 2.0e-8）；
- 批量标定、学习率筛选（3e-4 / 1e-3 / 3e-3）。

## 5. 过程中修掉的问题

| 问题 | 后果 | 修复 |
|---|---|---|
| molhub 派生合并同一身份的多条记录时不重排原子 | dev 分子 200 的 24 个构象"键长" 6.6 Å，dev THEMol 初始能量 MAE 1878 kcal/mol | 图同构重排到第一条记录（molhub `c7ed2ee`） |
| `train.py` 用裸 `torch.compile` | 力的 `autograd.grad` 断图（fullgraph 报错） | 改用 molix `Compiler`（打开 `trace_autograd_ops`） |
| `Derivative` 只 detach 两层列 | 嵌套 `topology.atoms.charge` 在推理编译里断图 | 遍历全部嵌套叶子（`d080cab`，含回归测试） |
| 续训时 `map_location=cuda` | 采样器 CPU RNG 状态被搬上 GPU，续训崩（CPU 上测不出） | checkpoint 读到 CPU |
| `activate.sh` 在 `set -e` 下 | worktree 无 CMakeCache 时作业静默退出 | `|| true`（`8dbf73c`） |
| GH200 构建作业每次 `rm -rf` 构建目录 | 两次超时 | 改为增量构建 |
| molhub `.venv-x86_64` 坏（editable molpy 无编译核心） | molhub 测试跑不了 | molpy / molrec 按 GitHub commit 钉住重建（`bbc063a`） |
| `charge_head.pre` 末层 bias | 反对称差中恒抵消、永远无梯度 | 去掉该参数 |

## 6. 未决与建议

1. **过拟合（最重要）**。100K 步与 753 个训练分子不匹配。建议下一轮择一或组合：① 扩训练集（任务书的配额是预试上限，正式训练应放开 SPICE PubChem 与 THEMol 全部 shard）；② 加正则（AdamW weight decay、更强的 LJ 先验、更窄的模型）并用 dev 早停；③ 步数按 epoch 定而不是固定 100K。在不放开数据的前提下，再跑 100K 步没有意义。
2. **二肽外推最弱**（E RMSE 5.71）：训练集没有这类骨架；需要数据覆盖，不是调参能解决的。
3. **步速受启动开销限制**（批量从 B48K8 到 B192K16 都是约 46 步/s）。CUDA graphs（`Compiler(cuda_graphs=True)`）应能明显提速；按"速度优化放最后"未做。
4. molhub 构建脚本不加 `--fetch` 时即使 shard-046 已缓存也拒绝运行（小毛病，未修）。
5. 冲突记录：/goal 的 100K 步取代了任务书"≤ 8 epoch、预试后停止"；数据配额仍按任务书。

## 7. 资源

GH200（naiss2026-1-53-gpu）今日 22 个作业，合计 3.06 GPU·h：环境构建 1.7 h（含两次因 `rm -rf` 超时）、门槛与标定 0.5 h、100K 训练 0.78 h、评估与登记 0.06 h。临时检查点已清理（`runs/fugue` 7.0 MB，只留候选 `best.pt` 与全部日志）。
