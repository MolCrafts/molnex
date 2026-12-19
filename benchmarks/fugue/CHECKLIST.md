# Fugue 预试进度

任务书：[BRIEF.md](BRIEF.md)。每项写明证据（提交 SHA、作业号、指标、日志位置），验证后勾选并 push。

**完成 3/12** · 运行中：GH200 数值门与批量标定 · 阻塞：无 · 目标（2026-12-19 用户 /goal）：前期 100K 优化步跑完；剩余时间待 GH200 标定后估算

- [x] 01. 拉取 `feat/fugue`，建 GH200 环境并重编原生库，核验硬件和三仓库 SHA
  - 2026-12-19 三仓库已对齐：molnex 本地 dev 与 `feat/general-ff-base-v0.1.0` 合并为 `590baa7`（x86 CPU 单测 4130 passed，镜像门禁、ruff、pre-commit 通过）；molhub 基线 `aa6c79b`；molpy 基线 `5381bd5`。
  - x86 `.venv-x86_64`：torch 2.16.0+cpu，原生库 CPU 版已编译。GH200 `.venv-aarch64` 构建中（作业 6932974；6932636、6932953 分别因 `module` 不可用、rustup 默认 x86 工具链失败，已修进作业脚本）。
  - 2026-12-19 GH200 作业 6945777（n511，NVIDIA GH200 120GB，CUDA 13.0 工具链，gcc 14.3.0）：`.venv-aarch64` torch 2.16.0+cu132、molpy `5381bd5`（git pin）；`build/csrc-aarch64/{molix,equivariance}` 全部 69 个目标编译完成；GH200 默认档 4131 passed、`-m gpu` 69 passed。此前两次超时的根因是作业脚本每次 `rm -rf` 构建目录（已改为增量）。
- [x] 02. MolHub 新增 SPICE，resolve/fetch SPICE 与 THEMol 042
  - molhub `feat/fugue` `757fe45`：`dataset:molcrafts/spice@2.0.1` manifest（md5 + 字节数钉住 Zenodo 10975225）与离线测试；顺带修了 `uv.lock` 失步（`24868f8`）和 registry 布局检查在 git hook 里读错仓库的问题（`944bd28`）。
  - resolve 核对：SPICE main 37,479,271,148 B；THEMol shard-042 6,842,060,936 B、shard-046 6,890,588,464 B（合计 51.2 GB）；`MOLHUB_HOME=workspaces/molhub-home`，盘余 387 GB。2026-12-19 `Molhub.fetch` 完成并按 manifest 校验：THEMol shard-042 → `files/dataset/themol/torsion-scan@1/shard-042`；SPICE main → `files/dataset/molcrafts/spice@2.0.1/main`（1390 s）。SPICE SHA-256 独立复核 = `33a2cb88…c54c7`，与任务书一致。shard-046 按 4.1 推迟到隔离检查。
- [ ] 03. MolPy 过滤、身份与骨架、划分登记，验证隔离
  - molhub `feat/fugue` `bbc063a`（molpy/molrec 改为 GitHub commit 钉住，修掉坏的 `.venv-x86_64`，全套 2501 passed）、`548727e`（`molhub.dataset.fugue_pretrial` + `build_fugue_pretrial`，派生 `dataset:molcrafts/fugue-pretrial@1`，规则 `fugue-pretrial-split/1`，种子 `20261218`）。
  - 配额全满足：train PubChem 380 / THEMol-042 373；dev 256 / 252；holdout PubChem 351、THEMol-046 236、二肽 206。隔离复核：train/dev/holdout-pubchem 两两骨架交集 0；train/dev 与外部留出身份交集 0；无重复身份。THEMol 力号检查 corr 0.788（8655 段），力 = −∇E。两次重建输出字节一致。
  - **2026-12-19 发现并修复派生缺陷**：同一身份的多条记录（两条 THEMol 扫描 / 多个 SPICE 组）只保留第一条的拓扑，后续记录却按自己的原子编号存坐标；拓扑检查对每条记录用它自己的图，所以没拦住。dev 分子 200 的 37 个构象里 13–36 键长 6.6 Å，初始 dev THEMol 能量 MAE 被拖到 1878 kcal/mol。修复：`MappedGraph.correspondence`（保元素与键型的图同构）把后续记录重排到第一条的原子顺序，再对最终拓扑做构象检查；networkx 升为直接依赖。molhub `c7ed2ee`。重建后分子表、排除表字节不变（划分与隔离不受影响），五个 npz 全变；全划分扫描无超共价极限的键（最长 C–I / Si–Cl / Si–Si）。
- [x] 04. 写 `fugue.md` spec，实现 Fugue（nn.Module、编译零 break）
  - molnex `feat/fugue`：`d080cab`（`Derivative` 只摘两层列的 detach 缺陷：嵌套的 `topology.atoms.charge` 在推理编译里造成 graph break，已修 + 回归测试）、`8e5ff4e`（`ConformerStore`、`ConformerObjective`）、`b82dbe5`（`molzoo.fugue`：CovalentGraphEncoder + 有界头 + molpot 六项，参数每分子一次、广播到 K 构象；1,303,195 参数）、`c0de9ba`（spec §4.1/§4.2 与代码一致，镜像到 docs）。
  - 单测：有限差分力、ghost 无力、刚体运动与原子置换不变、电荷守恒、同构象同能量、padded = 单独、每个参数有梯度、推理编译 1 图 0 break；x86 全套 4156 passed。
- [ ] 05. 无缓存从零初始化，验证种子和可训练参数
- [ ] 06. CPU FP64 数值验证，GH200 FP32 复现
  - `benchmarks/fugue/check_numerics.py`，x86 CPU FP64 真实 dev 批（4 分子 × 4 构象，参数扰动 0.02）：有限差分力相对误差 2.9e-8、损失方向导数 6.9e-10、刚体运动能量 3e-13 / 损失 6.5e-16、padded vs 单独 0。GH200 FP32 与编译一致性待作业。
- [ ] 07. 小批过拟合、梯度、断点恢复
- [ ] 08. 训练前优化门：剖析、批量标定、compiled 一致性
- [ ] 09. 学习率筛选与前期 100K 步联合训练（2026-12-19 /goal 取代任务书的 8 epoch：753 个训练分子 × 96/步 ≈ 12.7K epoch，必须靠 dev 选模 best.pt）
- [ ] 10. 开发集选模，独立留出评估
- [ ] 11. MolHub 本地版本登记与重新加载验收
- [ ] 12. 交付命令、报告和资源预算，清理临时文件
