# Fugue 预试进度

任务书：[BRIEF.md](BRIEF.md)。每项写明证据（提交 SHA、作业号、指标、日志位置），验证后勾选并 push。

**完成 0/12** · 运行中：无 · 阻塞：无 · 剩余时间：待实测吞吐后估算

- [ ] 01. 拉取 `feat/fugue`，建 GH200 环境并重编原生库，核验硬件和三仓库 SHA
  - 2026-12-19 三仓库已对齐：molnex 本地 dev 与 `feat/general-ff-base-v0.1.0` 合并为 `590baa7`（x86 CPU 单测 4130 passed，镜像门禁、ruff、pre-commit 通过）；molhub 基线 `aa6c79b`；molpy 基线 `5381bd5`。
  - x86 `.venv-x86_64`：torch 2.16.0+cpu，原生库 CPU 版已编译。GH200 `.venv-aarch64` 待建。
- [ ] 02. MolHub 新增 SPICE，resolve/fetch SPICE 与 THEMol 042
- [ ] 03. MolPy 过滤、身份与骨架、划分登记，验证隔离
- [ ] 04. 写 `fugue.md` spec，实现 Fugue（nn.Module、编译零 break）
- [ ] 05. 无缓存从零初始化，验证种子和可训练参数
- [ ] 06. CPU FP64 数值验证，GH200 FP32 复现
- [ ] 07. 小批过拟合、梯度、断点恢复
- [ ] 08. 训练前优化门：剖析、批量标定、compiled 一致性
- [ ] 09. 学习率筛选与 8 epoch 联合预试
- [ ] 10. 开发集选模，独立留出评估
- [ ] 11. MolHub 本地版本登记与重新加载验收
- [ ] 12. 交付命令、报告和资源预算，清理临时文件
