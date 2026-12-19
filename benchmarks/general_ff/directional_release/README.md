# 可选的 55A 卤素接触项

`general-ff-55-native.zip` 直接包含可运行的输入。先在解压目录执行 `sha256sum -c --quiet SHA256SUMS`。浏览器离线打开 `general-ff-55.html` 可以逐点查看 624 个构型。`RESULTS.md` 为量化误差及适用范围。

## 已导出体系

使用通过验证的 LAMMPS 30 Sep 2026，需 MOLECULE、AMOEBA、RIGID 和相关表势。没有内嵌引擎。早期构建的角势切换区曾出现能量和力不一致。请勿在未经验证的版本上假定相同精度。两个比较脚本共用相同坐标和基础势表，默认的 `system.in` 开启 55A，`baseline.in` 关闭它。建议复制后运行，防止覆盖输出。

```bash
cp -R scans/Br4-p1 scan-on
cp -R scans/Br4-p1 scan-off
(cd scan-on && lmp -in system.in)
(cd scan-off && lmp -in baseline.in)
cp -R nve/I8-p4 trajectory
(cd trajectory && lmp -in system.in)
```

`scans` 下每个目录均为 39 个已给定构型的 `rerun`，最后一列 `v_interaction` 即相互作用能。它们没有时间积分。`nve` 下才是 LAMMPS 自身的 `fix rigid/nve molecule`，步长 0.1 fs。指定目录可通过 `python run_with_molpy.py nve/I8-p4 new-run --lmp /absolute/path/to/lmp` 启动，依赖 molcrafts-molpy 0.20.1。该启动器用于带 `deck.json` 的开启态 NVE。

## 自己导表

另解压 `general-ff-57-tables.zip`，其目录记为 `tables`。以下用的是同一个 150°、3.3 Å 的中心输入。当前源码的 `attach55.py` 由配套 MolPy 读取 LAMMPS 数据并审核拓扑和几何。按交付目录 `general-ff-classical/README.md` 配置 Python 3.12、NumPy 和 `molpy-runtime`。模型推理仅由前面的 `ff.py` 完成。每次使用未修改的 27A P2 原表作输入。

```bash
python tables/ff.py cluster requests/Br4-p1/nve.json --out clean
python attach55.py clean corrected --mode 55A
python attach55.py clean unchanged --mode off
(cd corrected && lmp -in system.in)
```

`requests/*/point.json` 为同一组中心几何的 `gas14` 单点。每份输入均给出两组按原子映射排列的显氢坐标。左侧须是中性、有唯一末端 C–Br 或 C–I 的小分子，右侧是中性的三配位 P，邻居仅含碳、氢且两者均存在。允许范围为 X–P 2.5–5 Å、C–X–P 100–180°。常规有限簇须保持全部原子间距离大于 0.45 Å 且小于 12 Å，`gas14` 单点上界为 14 Å。取向和化学环境仍影响误差，满足检查并不意味着处于训练分布。只研究了 16 个确认接触，未覆盖其他多分子、周期液体或柔性键合路径。

`directional.json` 给出 C、X、P 的一基编号和有效系数。短程的排斥项为 A exp(−β(r_XP−2.5))，由 `born` 执行。吸引项取 C–P 距离计算 Morse 径向因子 D(h²−2h)，其中 h = exp(−α(r_CP−r₀))。角因子为 max(−cos∠CXP,0)⁴，采用 `hbond/dreiding/morse`。所有曲线限定在 14 Å 内。参数表保持冻结，MD 步进不会加载网络。只需带 `system.in` 及它引用的文件到计算节点。

## 原生核验

已将全部 16 套中心请求在隔离的 57 包上重新导出。关闭时原文件逐字节一致，开启仅改动原生脚本并记录新摘要。扫描和开关各 16 套，共 1,248 帧，与签发时逐帧能量和力相同。32 个另行导出的单点能量、力与扫描中心偏差均小于 5×10⁻¹⁵。短轨迹 32 条、每条 128 步加初始帧，4,128 帧均逐帧复核。最大总能变化 3.24×10⁻⁷ kcal/mol，最大原子力偏差 8.41×10⁻¹⁰ kcal/(mol·Å)，刚性误差低于 5.7×10⁻¹⁴ Å。轨迹只在 X–P 3.300–3.316 Å 及约 149.97–150.20° 的狭小区域演化，不能由此推断长时稳定性。气相扫描与常规短轨迹的表截断区间不同，各自用相应解析势复核。

`evidence` 含原生开、关两档的审计摘要。`release` 保存已冻结的小型读出矩阵及签名，原生运行不需要这些文件。`energies.csv` 空白格表示该分支没有进行相应扫描。`sign-errors.csv` 只收录两套计分网格中 55A 与量化参考的异号行。
