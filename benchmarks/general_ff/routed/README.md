# 从目标体系选择静态点电荷模型

实验 10 在 B5-all 冻结主干上比较 B7-S 和 B7-E。前者在所有元素上共享消息层。后者按实际元素调用独立的消息层。二者对共同主干的输入做相同裁剪。在一次建表之后关闭 Python，原生引擎读取电荷、拓扑、短程与其余参数。仅含电荷的模型不允许与另一套永久矩或诱导响应叠加。

## 读数

在完整包中先打开 `results.html`，也可直接查看 `analysis/route_report.json` 里的 `primary`。母模型基线、训练标签和评估使用的全量参考静电势分开报告。`preferred_direct` 决定直接出点电荷的路径，B5-all 投影法另由实验 09 确认。对离子或凝聚相的用途还需检查分组结果。静电分项的改善不保证总势能和动力学性质准确。

## 生成原生输入

建表见 `model-readme.md`，只执行原生 MD 见 `native-readme.md`。静态原子表按图和模板复用，推理不读取每一步坐标。一次体系级请求可有很多个不同的共价模板。一个模板须对应一个连通、带显氢和原子映射的分子。调用者给定分子归属，程序核对拓扑、原子次序、类型及分子总电荷。训练和推理覆盖 H、B、C、N、O、F、Si、P、S、Cl、Br、I。覆盖列表不等于精度保证。

原生目录独立运行，无需 GPU、Python、模型或插件。示例保留原输入中的 GAFF2 成键、短程项、混合规则和特定排除规则。测试为 22 Jul 2025 Update 4 版 LAMMPS 和固定的测试模板。新体系须先有相容的原生输入和模板清单。

## 重算

在新解压的完整实验包中执行。若在仓库树内工作，则使用相应时间戳的运行目录做 `RUN`。CPU 端使用 Python 3.12、PyTorch 2.14、NumPy 2.5.5、[配套的 MolPy](../MOLPY.md) 与配套 MolNex 源码，建议单线程复算。SHA256SUMS 应在复算或生成新输出前验证。设置 `MOLNEX` 指向配套仓库。只有独立验证器时只需 Python 和 NumPy，详见 `evidence-readme.md`。

```bash
sha256sum --check --quiet SHA256SUMS
export RUN=$PWD
export SRC=$RUN/src
export PYTHONPATH="$SRC/routed:$SRC/scaling:$SRC:$MOLNEX/src:$PYTHONPATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python src/routed/verify_routes.py . --references-only
python src/routed/route_report.py "$RUN"
python src/routed/verify_routes.py .
python src/routed/telemetry_report.py telemetry analysis/rechecked-telemetry.json
cmp analysis/rechecked-telemetry.json analysis/telemetry.json
```

`analysis/coverage` 保存全部留出侧的逐分子数据。设 `SCALE` 为 09 实验对应目录并为其补齐 evidence 包的 `analysis/coverage` 文件，执行 `python src/routed/route_coverage.py "$RUN" "$SCALE" --report-only` 重建分组结果。文件数较多，建议从本地临时目录复算。使用 `python src/routed/bench_routes.py benchmark "$RUN" "$RUN/examples"` 刷新计时，原始报告会被覆盖。延迟与平台、并发负载和缓存有关。

## 训练记录

权重和签发记录随包提供。完整缓存、全部 THEMol 原始分片、中间优化器状态、CUDA 环境和引擎二进制另存于共享存储。原始运行目录为 `corpora/runtime/general-ff-10-20261212T1245Z`，延续 09 的 `training.json` 与样本顺序。使用 `gpu-requirements.txt` 记录的独立环境。单张 A100 80GB PCIe 上预先装入全部训练数据，先跑 B7-S 再跑 B7-E。两者使用完全相同的样本顺序、批量、优化器计划与更新次数。校准及恢复分进程完成，签发证据附在各自的 `calibration` 目录下。新配置需要重新验证。任务模板留存原始路径，跨环境使用前应设置自己的目录，防止写入旧结果。

Lavas 作业的成功和失败后保留时间都用 1 分钟。提交前运行 `python src/lavas_job.py <任务清单>`。退出后核对 Finish Time、Pod 和配额。历史模板的保留时间已单独修正，清理记录见 `general-ff-gpu-reclamation.json`。`telemetry` 是同型卡上的短时复测，排除了会放大时间的 profiler 记录窗口。该计时不能替代完整训练的墙钟时间。
