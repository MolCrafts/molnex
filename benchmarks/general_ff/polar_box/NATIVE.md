# 从静态表运行周期极化

本目录是原生 LAMMPS 输入，单独复制算例中的 `system.*` 即可。使用 22 Jul 2025 Update 4，一个进程，一个线程。需启用 MOLECULE、RIGID、KSPACE、AMOEBA。建议解压到新目录。只运行可信的输入脚本。

```bash
sha256sum --check SHA256SUMS
cd 26A/mix
OMP_NUM_THREADS=1 lmp -in system.in
```

- `mix` 为 32 Å 立方周期盒，4 个水、2 个甲醇、铵根和甲酸根各 1 个。`water` 为 26 Å 盒中的 3 个水。这是零初速度、0.1 fs 步长、16 步的刚体 NVE 验算。`reference.log` 是直接运行的日志，`molpy.log` 是 MolPy LammpsEngine 的记录。可选的 `run_with_molpy.py` 可用这两种输入重放，积分仍由原生引擎完成。
- `system.data` 由 MolPy 写出并核读后附加 Tinker 类型。`system.prm` 给出永久单极、同分子极化组和固定极化率。诱导偶极在每步由原生 [AMOEBA](https://docs.lammps.org/pair_amoeba.html) 自洽求解。`system.key` 给出极化迭代、静电及极化的 PME 参数。`system.table` 为球形穿透、排斥和阻尼色散，对应 12 Å 截断。引擎读取的参数不随时间变化。无神经网络回调、定制积分器或插件。输出单位 Å、e、fs、kcal/mol。
- 不要将两个 table 合并或把两个分裂参数改成相同值。该版本中两种简化均观察到无警告的错误结果。输入使用此版本的 `amoeba include` 分项功能。更换引擎版本、MPI 进程数或并行方式，应重复验证。`proof/mesh.md` 有失败记录和源码位置，`proof` 中列出每版误差、收敛残差、平移和拷贝置换检查。这里的误差只反映模型到引擎的转译。
- 仅适用于经验证的刚体分子间相互作用。未验证周期极化下的恒压、长期稳定性、热力学精度或柔性分子内运动。不要用它替代 36 中的静态长程设置。数据来源包括 [DES370K](https://zenodo.org/records/5676266)，D. E. Shaw Research，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，以及本项目的量化结果。无其他力场的权重。
