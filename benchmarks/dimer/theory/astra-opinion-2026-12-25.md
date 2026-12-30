# 一、先给出我的判断

我认为这个项目最值得研究的方向，是把以下三个物理对象区分开来，然后建立它们之间有约束的联系：

1. **决定远场的电荷分布**，即永久多极矩及其响应。
2. **决定近场的电子空间分布**，尤其是那些从远场根本看不出来的自由度。
3. **决定短程能量的电子占据竞争**，包括成键、孤对电子、Pauli 排斥及局部电子重排。

目前大多数 MLIP 在第一个对象上投入较多，第二个对象通常被压缩成一个 Gaussian width，第三个对象交给通用神经网络。

你的方案试图用同一个二次密度泛函处理这三个对象。它的数学结构相当干净，但我认为它最大的风险是：**为了得到全局凸性和一次线性求解，牺牲了恰好最有可能带来精度提升的短程电子结构物理。**

我会优先研究下面的第一种方案，同时把你的方案作为一个非常有价值的线性响应对照模型。

关于新颖性需要先声明：以下是基于我已有的文献知识及你提供的调查所作的独立设计，没有进行实时文献检索。我不能确认截至 2026 年 12 月的首次发表权。下面会具体区分哪些部分已有先例，哪些组合或数学构造值得作为新颖性主张进一步检索。

---

# 二、独立方案 A：局部价态统计力学 + 静电不可见密度自由度

**这是我最推荐的方向。**

暂称为 Valence-State Ensemble with Electrostatic Null Modes。

它有两个相对独立的创新点：

- 短程用局部电子占据状态的配分函数表示多体能量。
- 长短程通过 Poisson 方程的零远场自由度耦合，显式区分可由远场确定的密度信息和只能由穿透区确定的密度信息。

## 2.1 短程：将局部电子环境表示为竞争的占据状态

考虑一个氧原子。

它有两个典型成键方向、两个孤对电子方向，以及受邻近电子供体、受体和空间拥挤影响的电子分布。

常规 MLIP 会把所有邻居的信息聚合成一个连续 descriptor，然后预测原子能量。

这里换一种方式：定义若干局部电子占据状态 \(s\in\mathcal S_i\)，每个状态代表一种局部价电子空间分配方式。

这些状态可以是：

- 不同的成键方向组合；
- 孤对电子的不同取向或杂化程度；
- 不同局部共振结构；
- 不同程度的局部压缩或电子云偏转。

不要求每个状态对应一个真实、可观测的量子本征态。

定义状态能量

\[
u_{is}(R)
=
\epsilon_{is}
+
\sum_j v_{is}(r_{ij},\Omega_{ij})
+
\sum_{j<k}w_{is}(r_{ij},r_{ik},\theta_{jik}).
\]

局部能量则为

\[
\boxed{
F_i(R)
=
-\tau_i\log
\sum_{s\in\mathcal S_i}
\pi_{is}\exp[-u_{is}(R)/\tau_i]
}
\]

其中 \(\pi_{is}\) 是归一化参考权重，\(\tau_i>0\) 是电子状态混合的能量尺度，不必等于 MD 温度。

等价变分形式为

\[
F_i
=
\min_{p_i\in\Delta}
\left[
\sum_s p_{is}u_{is}
+
\tau_iD_{\rm KL}(p_i\Vert\pi_i)
\right].
\]

最优占据概率有解析解：

\[
p_{is}
=
\frac{\pi_{is}e^{-u_{is}/\tau_i}}
{\sum_t\pi_{it}e^{-u_{it}/\tau_i}}.
\]

### 为什么这种表示值得研究

它给出了一种有明确数学来源的高阶多体作用。

假设每个微观状态中只有两体相互作用：

\[
u_s=\sum_j v_{sj}.
\]

消去状态变量以后，

\[
F
=
\langle u\rangle
-
\frac{1}{2\tau}\operatorname{Var}(u)
+
\frac{1}{6\tau^2}\kappa_3(u)
-\cdots .
\]

其中

\[
\operatorname{Var}(u)
=
\sum_{jk}\operatorname{Cov}(v_{sj},v_{sk}).
\]

所以：

- 一阶累积量提供两体项；
- 二阶累积量产生三体项；
- 三阶累积量产生四体项；
- 更高阶多体项自动存在。

这些多体作用来自同一组电子自由度的竞争，具有结构约束。

更具体地，

\[
\frac{\partial^2 F}
{\partial x_j\partial x_k}
=
\left\langle
\frac{\partial^2u}{\partial x_j\partial x_k}
\right\rangle
-
\frac{1}{\tau}
\operatorname{Cov}
\left(
\frac{\partial u}{\partial x_j},
\frac{\partial u}{\partial x_k}
\right).
\]

即使微观状态没有直接的 \(j,k\) 耦合，宏观能量中仍然会出现交叉响应。

这非常适合描述：

- 一个氢键形成后另一个氢键的增强或削弱；
- 多个邻居竞争同一个孤对电子方向；
- 局部压缩引起的各向异性电子云重排；
- 柔性分子内部的空间拥挤与局部构象耦合。

### 如何避免变成普通的 mixture-of-experts

这一点很重要。单纯地让一个网络输出八个能量再做 log-sum-exp，新颖性很弱。

我会要求状态具有**明确的占据约束**。

例如每个原子有 \(m_i\) 个价电子空间槽位，定义邻居与槽位的占据矩阵

\[
X_{ja}\in\{0,1\}.
\]

满足

\[
\sum_jX_{ja}\leq1,
\qquad
\sum_aX_{ja}\leq1.
\]

状态能量可以写成

\[
u_i(X)
=
\sum_{ja}X_{ja}c_{ija}
+
\sum_a
\left(1-\sum_jX_{ja}\right)c^{\rm free}_{ia}.
\]

其配分函数是一个小型匹配问题。

对于 \(m_i\leq4\)，可以通过槽位子集的动态规划计算：

\[
D_{j+1}(S)
=
D_j(S)
+
\sum_{a\in S}
e^{-c_{ija}/\tau}
D_j(S\setminus\{a\}).
\]

复杂度为

\[
O(z_i m_i2^{m_i}),
\]

其中 \(z_i\) 是参与占据竞争的局部邻居数。

这是固定小规模的组合计算，无需一般图上的迭代消息传递。

更实用的第一版可以只枚举分子拓扑允许的少量局部状态，例如每个重原子 4–8 个。

### 如何描述柔性分子的分子内能量

单原子星形环境不足以描述所有构象，特别是扭转和共轭。

我会加入以键为中心的电子占据状态：

\[
F_{ij}^{\rm bond}
=
-\tau_{ij}\log
\sum_s
\pi_s
\exp\left[
-\frac{
u_{ijs}^{\rm stretch}
+
u_{ijs}^{\rm bend}
+
u_{ijs}^{\rm torsion}
}{\tau_{ij}}
\right].
\]

其中扭转项可使用

\[
u_{ijs}^{\rm torsion}
=
\sum_{k,l}\sum_{m=1}^{M}
a_{sklm}\cos(m\phi_{kijl}).
\]

也可以利用绕键轴的复数相位和直接求和，避免显式枚举所有二面角。

这使成键、杂化、构象变化和非键接触共享电子状态变量。短程创新因此覆盖分子内能量，而不局限于非键排斥。

### 理论风险

这类模型有一个明确的限制：

\[
\nabla^2_uF
=
-\frac1\tau
(\operatorname{diag}p-pp^\top)
\preceq0.
\]

它对状态能量是凹函数。

因此，消去状态变量产生的响应总是降低相对于冻结状态的能量。真实的占据排斥、硬核和某些正的多体交换贡献，必须由微观状态能量或显式占据约束提供。

另外，电子基态的严格理论是量子叠加。这里的 KL 正则化是建模假设。不能直接将 \(\tau\) 宣称为真实电子温度。

## 2.2 耦合创新：利用静电不可见的密度自由度

这是整个方案中我认为最有理论价值的部分。

对于任意足够光滑、紧支撑的函数 \(\chi(\mathbf r)\)，定义

\[
\delta\rho(\mathbf r)
=
-\frac{1}{4\pi}
\nabla^2\chi(\mathbf r).
\]

以下采用原子单位制。

由 Poisson 方程，

\[
\delta\phi(\mathbf r)=\chi(\mathbf r).
\]

如果 \(\chi\) 在某个原子区域外严格为零，那么这部分密度在该区域外产生的静电势也严格为零。

而且，对于任意正则实心球谐函数 \(H_{\ell m}\)，

\[
\begin{aligned}
\int H_{\ell m}\delta\rho\,d\mathbf r
&=
-\frac1{4\pi}
\int H_{\ell m}\nabla^2\chi\,d\mathbf r\\
&=
-\frac1{4\pi}
\int\chi\nabla^2H_{\ell m}\,d\mathbf r\\
&=0.
\end{aligned}
\]

因为

\[
\nabla^2H_{\ell m}=0.
\]

**这部分密度的所有外部多极矩都严格为零。**

于是可以将每个原子的电荷密度表示为

\[
\boxed{
\rho_i
=
\rho_i^{\rm visible}(q_i,\boldsymbol\mu_i,Q_i)
-
\frac1{4\pi}\nabla^2
\sum_s p_{is}\chi_{is}
}
\]

其中：

- \(\rho_i^{\rm visible}\) 携带真实进入远场能量的多极矩；
- \(\chi_{is}\) 描述局部价电子状态对应的近场密度重排；
- \(p_{is}\) 来自上一节的占据模型。

这就建立了短程电子结构与静电穿透之间的直接耦合。

### 能量的精确分解

记

\[
\rho=\rho_V-\frac1{4\pi}\nabla^2\chi.
\]

则 Coulomb 能量满足

\[
\boxed{
E_C[\rho]
=
E_C[\rho_V]
+
\int\rho_V\chi\,d\mathbf r
+
\frac1{8\pi}\int|\nabla\chi|^2d\mathbf r
}
\]

这里没有减去一个经验切换函数，也没有让网络自行决定远场 Coulomb 应当扣掉多少。

分项具有非常清楚的含义：

| 项 | 物理含义 |
|---|---|
| \(E_C[\rho_V]\) | 永久多极矩及其有限尺寸静电 |
| \(\int\rho_V\chi\) | 可见密度与局部密度重排之间的穿透作用 |
| \(\int|\nabla\chi|^2/(8\pi)\) | 局部密度重排的静电自能及相互作用 |

对于两个原子，额外的交叉项为

\[
E_{ij}^{\rm pen}
=
\int\rho_{V,i}\chi_j
+
\int\rho_{V,j}\chi_i
+
\frac1{4\pi}
\int\nabla\chi_i\cdot\nabla\chi_j.
\]

当相关支撑区域不相交时，这些项消失。若可见密度使用非紧支撑 Gaussian，则前两项仍有指数衰减的尾部。

### 最简单的实现

取径向基

\[
\chi_{ia}(r)
=
A_{ia}
(1-r^2/a_{ia}^2)_+^{k},
\qquad k\geq 5.
\]

或者使用不同宽度的归一化球对称 Gaussian 之差：

\[
\delta\rho_i
=
a_i
\left[
g_{\sigma_1}(r)
-
g_{\sigma_2}(r)
\right].
\]

后者同样具有零总电荷和零外部多极矩，但由于 Gaussian 无限支撑，外部势只是指数小，并非严格为零。

它的一个优点是所有相互作用都能用 Gaussian Coulomb 积分表示。

### 怎么处理变分一致性

有两个版本。

**快速版本**

先由局部状态配分函数计算 \(p\)，再代入完整 Coulomb 能量：

\[
E(R)=
\sum_i F_i(R)
+
E_C[\rho(p(R))]
+
E_{\rm disp}.
\]

这是完全保守的势能面，但有

\[
\frac{dE_C}{dR}
=
\frac{\partial E_C}{\partial R}
+
\frac{\partial E_C}{\partial p}
\frac{dp}{dR}.
\]

必须保留第二项。

**变分版本**

\[
E(R)=
\min_{p_i\in\Delta}
\left[
\sum_{is}p_{is}u_{is}
+
\sum_i\tau_iD_{\rm KL}(p_i\Vert\pi_i)
+
E_C[\rho(p)]
\right].
\]

若密度关于 \(p\) 仿射，完整 Coulomb 自能保留，则目标函数严格凸。

Hessian 为

\[
H=
\operatorname{blockdiag}
\left(\tau_i\operatorname{diag}(1/p_i)\right)
+
B^\top CB.
\]

这给出一种**非线性、饱和、严格凸的电子响应泛函**。

与纯二次模型相比，状态占据天然有界，电子云不能无限退缩或过度极化。

如果只让 \(p\) 改变零远场模式，响应主要受局部近场驱动。真正的长程诱导则可以保留为独立的多极矩响应模块。

### 它解决了可辨识性问题吗？

部分解决。

它严格保证了一件事：

> 无论网络怎样调整 \(\chi\)，都无法通过它修改远场多极矩。

但它没有保证：

- 原子电荷分配唯一；
- 近场密度唯一；
- 短程化学能与穿透能之间没有补偿；
- 密度必然非负。

还需要参考静电势、分子多极矩、近场静电数据以及必要的密度约束。

此外，支撑半径 \(a_i\) 或 Gaussian 指数仍然是物理建模选择。可以用孤立原子或 ISA 密度确定它们，但不能声称彻底没有长度尺度。

## 2.3 对称性、守恒与计算成本

- 使用距离、夹角、二面角和随分子旋转的局部方向，保证平移和旋转不变性。
- 局部槽位在等价置换下求和，保证等价原子和等价槽位的置换对称性。
- 注意镜像对称性及局部坐标系退化，不能通过硬排序建立局部框架。
- 永久电荷使用反对称键电荷流：

\[
q_i=q_i^{\rm ref}+\sum_j f_{ij},
\qquad f_{ij}=-f_{ji}.
\]

- 零远场模式严格守恒电荷。
- 在固定分子拓扑下，所有跨分子永久电荷流默认关闭，保证分离极限。

预期局部成本：

\[
O(NzS+Nz_{\rm cov}^2S).
\]

这里 \(S\) 可以取 4–8。

近场密度修正使用少量径向表和解析导数，原则上可以与非键接触计算融合。

这三个方案中，它最有希望接近你的 GPU 目标。

## 2.4 最接近的先例

短程部分：

- Empirical Valence Bond；
- reactive force fields 中的价态与配位竞争；
- LEPS 类势能面；
- Wertheim association theory；
- 有限温度自由能与隐变量模型；
- 具有饱和占据的 patchy-particle models。

静电部分：

- PAW / compensation charge；
- Ewald 分解；
- electrostatic inverse problem 中的 silent sources；
- Gaussian 多极矩电荷穿透模型；
- GEM、DensIP。

我认为值得检索和主张的新颖性是：

**用受占据约束的局部电子状态配分函数，同时产生分子内多体势能和 Poisson 零远场密度模式，并将后者通过精确 Coulomb 恒等式接入永久静电。**

单独的零多极矩补偿密度肯定已有大量先例。

---

# 三、独立方案 B：局部反对称化的闭合交换路径展开

这个方案更接近真正的电子结构理论。

核心思想是直接利用 Pauli 原理产生的矩阵结构。

你的方案从密度重叠构建排斥。我会尝试从**占据轨道子空间之间的非正交性**出发。

## 3.1 短程：从重叠矩阵的闭合路径出发

设每个原子或化学键具有少量局域占据样轨道

\[
\{\varphi_a\}.
\]

它们可以是：

- 键中心轨道；
- 孤对电子；
- 局域 \(\pi\) 轨道；
- 原子价电子混合轨道。

定义

\[
S_{ab}=\langle\varphi_a|\varphi_b\rangle.
\]

假设各局部参考子空间内部已经正交化，

\[
S=I+X.
\]

Slater 行列式的范数平方与

\[
\det S
\]

有关。

于是定义一个短程排斥泛函

\[
\boxed{
E_{\rm excl}=-\gamma\log\det S
}
\]

对归一化轨道，Hadamard 不等式给出

\[
0<\det S\leq1.
\]

因此

\[
E_{\rm excl}\geq0.
\]

当轨道线性相关时，能量发散。

对于 \(\rho(X)<1\)，

\[
-\log\det(I+X)
=
\frac12\operatorname{Tr}X^2
-\frac13\operatorname{Tr}X^3
+\frac14\operatorname{Tr}X^4-\cdots .
\]

由于 \(\operatorname{Tr}X=0\)，领先项为

\[
E^{(2)}
=
\gamma\sum_{a<b}|S_{ab}|^2.
\]

第三阶则有

\[
E^{(3)}
=
-2\gamma
\sum_{a<b<c}
\operatorname{Re}(S_{ab}S_{bc}S_{ca}).
\]

### 这里最有价值的地方

它天然给出：

- 两中心排斥；
- 三中心交换；
- 四中心交换；
- 对轨道相位规范不敏感的闭合路径；
- 对轨道方向、节点和相对空间取向的敏感性。

纯标量密度重叠

\[
\int\rho_i\rho_j
\]

看不到很多轨道相位结构。

闭合交换路径可以看见这些结构，同时在单个轨道变号时保持不变。

这提供了一种有别于传统 equivariant message passing 的多体表示。

### 更物理的版本

\(-\log\det S\) 是占据空间拥挤程度的度量，并不等于真实 Pauli 能量。

可以直接考虑反对称化造成的动能变化：

\[
\boxed{
\Delta T
=
2\operatorname{Tr}
\left[
(S^{-1}-I)T
\right]
}
\]

其中

\[
T_{ab}
=
\left\langle\varphi_a\left|
-\frac12\nabla^2
\right|\varphi_b\right\rangle.
\]

再利用

\[
S^{-1}=I-X+X^2-X^3+\cdots
\]

得到具有物理系数的闭合路径展开。

这个表达式对非正交闭壳层占据轨道成立，但 \(\Delta T\) 本身未必为正，也不包含完整交换和轨道松弛贡献。

## 3.2 耦合创新：同一个正交化过程同时生成排斥和穿透修正

非正交占据轨道构造出的反对称化电子密度为

\[
\rho_{\rm AS}(\mathbf r)
=
2\sum_{ab}
\varphi_a(\mathbf r)
(S^{-1})_{ab}
\varphi_b^*(\mathbf r).
\]

冻结轨道密度为

\[
\rho_0(\mathbf r)
=
2\sum_a|\varphi_a(\mathbf r)|^2.
\]

因此

\[
\boxed{
\Delta\rho_{\rm orth}
=
2\sum_{ab}
\varphi_a
(S^{-1}-I)_{ab}
\varphi_b^*
}
\]

且

\[
\int\Delta\rho_{\rm orth}\,d\mathbf r
=
2\operatorname{Tr}[(S^{-1}-I)S]
=0.
\]

正交化引起的电子云重排严格守恒电子数。

由此可以构造

\[
E=
E_{\rm intra}
+
E_{\rm excl}(S,T)
+
E_C[\rho_{\rm core}-\rho_{\rm AS}]
+
E_{\rm disp}.
\]

同一套轨道重叠数据决定：

1. Pauli 排斥；
2. 电子云从重叠区退缩；
3. 穿透静电；
4. 部分交换诱导效应；
5. 多中心电子重排。

这里不存在独立拟合的排斥 damping 和静电 damping。

需要谨慎处理能量记账。若 \(E_{\rm excl}\) 已经拟合完整 SAPT exchange，就不能再把正交化引起的全部 Coulomb 变化无条件加入，否则会重复计算。

应先定义冻结参考态，再对一致的能量差进行分解。

## 3.3 怎么避免全局矩阵求逆

可以从二阶近似开始：

\[
Y=I-\frac12X+\frac38X^2
\approx S^{-1/2}.
\]

构造近似正交化轨道

\[
\widetilde\varphi_a
=
\sum_b\varphi_bY_{ba}.
\]

然后逐列归一化

\[
\widehat\varphi_a=
\frac{\widetilde\varphi_a}
{\|\widetilde\varphi_a\|}.
\]

由此构造

\[
\rho_{\rm approx}
=
2\sum_a|\widehat\varphi_a|^2.
\]

它至少保证：

- 密度非负；
- 总电子数严格守恒；
- 在弱重叠极限恢复冻结密度；
- 不需要全局逆矩阵。

它不保证严格的轨道正交和精确的多电子 \(N\)-representability。

更激进的近似是只保留三中心闭合路径，再用局部小矩阵精确处理强重叠区域。

## 3.4 对称性和成本

轨道基的空间旋转由解析轨道函数处理，闭合迹保证局部轨道相位不变性。完整矩阵表达式对各参考子空间内部的酉变换也可以保持不变。

在局域轨道数为 \(M\)、有效轨道邻居数为 \(z_o\) 时：

- 二阶路径：\(O(Mz_o)\)；
- 三阶路径：\(O(Mz_o^2)\)；
- 全局求逆：稠密情况下 \(O(M^3)\)。

主要困难是正交化密度包含双中心轨道乘积，直接做 Coulomb 积分成本很高。实际实现大概率需要对其进行矩守恒的局域投影。

**这是三个方案中理论解释能力最强、速度风险最大的一个。**

## 3.5 最接近的先例

- Löwdin symmetric orthogonalization；
- Murrell exchange-repulsion；
- SIBFA；
- EFP 的交换排斥；
- fragment molecular orbital 方法；
- 非正交 tight binding；
- bond-order potentials 的矩展开；
- 基于 overlap expansion 的 SAPT 与交换理论。

因此不能将“使用 \(S^{-1}\) 或 \(\log\det S\)”本身当作新颖性。

可能的创新点是面向柔性分子的、可学习的局域价轨道闭合路径势，以及由同一截断展开生成的守恒近场密度修正。

这个方向尤其需要认真检索非正交 tight-binding 和 EFP 文献。

---

# 四、独立方案 C：密度分区的局部排斥泛函 + 重叠区响应

第三种方案介于 A 和你的方案之间。

它保留密度泛函的基本思路，但放弃将短程非加和效应强制写成二次型。

## 4.1 短程：基于局部电子密度混合程度的非加和泛函

设

\[
\rho=\sum_i\rho_i,
\qquad
x_i=\frac{\rho_i}{\rho}.
\]

定义

\[
\boxed{
E_{\rm mix}
=
\int
a(\rho,\nabla\rho)
\rho^\gamma
\left(1-\sum_i x_i^\gamma\right)
d\mathbf r
}
\]

其中 \(\gamma>1\)，\(a\geq0\)。

当 \(a\) 为常数时，

\[
E_{\rm mix}
=
a\int
\left[
\left(\sum_i\rho_i\right)^\gamma
-
\sum_i\rho_i^\gamma
\right]d\mathbf r.
\]

几个特殊情况：

- \(\gamma=2\) 对应你的 contact overlap kernel；
- \(\gamma=5/3\) 对应 Thomas–Fermi 非加和动能的形式；
- 非整数 \(\gamma\) 天然产生不可约多体作用。

它提供非常直接的零重叠极限：

\[
E_{\rm mix}=0
\]

当且仅当没有不同子系统的正密度重叠，假设 \(a>0\)。

### 真正值得研究的扩展

引入局部方向张量

\[
M(\mathbf r)
=
\sum_i x_i
\mathbf g_i\mathbf g_i^\top,
\qquad
\mathbf g_i=\nabla\log\rho_i.
\]

以及中心化版本

\[
C_g=
\sum_i x_i
(\mathbf g_i-\bar{\mathbf g})
(\mathbf g_i-\bar{\mathbf g})^\top.
\]

其中

\[
\bar{\mathbf g}=\sum_i x_i\mathbf g_i.
\]

使用泛函

\[
E_{\rm mix}
=
\int
\rho^{5/3}
f_\theta
\left(
\sum_i x_i^2,\,
\sum_i x_i^3,\,
\frac{\operatorname{Tr}C_g}{\rho^{2/3}},\,
\frac{\operatorname{Tr}C_g^2}{\rho^{4/3}},
\dots
\right)d\mathbf r.
\]

通过构造

\[
f_\theta=(1-\sum_i x_i^2)\operatorname{softplus}(h_\theta)
\]

保证零重叠时能量消失。

这里的局部描述对象是空间中不同电子云混合的程度及几何结构。

它可以区分：

- 两个方向的正面对撞；
- 三个电子云同时汇聚；
- 各向同性压缩；
- 各向异性剪切；
- 梯度近似平行和反平行的接触。

而仅有

\[
\sum_{ij}K_{ij}S_{ij}^\alpha
\]

的模型很难表达这些差异。

## 4.2 耦合创新：用同一重叠泛函产生局部密度输运

令电子云发生局部位移

\[
\delta\rho_i
=
-\nabla\cdot(\rho_i\mathbf u_i).
\]

自动满足

\[
\int\delta\rho_i=0.
\]

考虑泛函

\[
\mathcal E[\mathbf u]
=
E_C[\rho_{\rm net}(\mathbf u)]
+
E_{\rm mix}[\{\rho_i(\mathbf u)\}]
+
\frac12\sum_i\int
\rho_i\mathbf u_i^\top K_i\mathbf u_i.
\]

线性化后，

\[
\mathbf u_i^*
\simeq
-K_i^{-1}\nabla
\left(
v_{{\rm mix},i}-\phi
\right),
\]

其中

\[
v_{{\rm mix},i}
=
\frac{\delta E_{\rm mix}}{\delta\rho_i}.
\]

这意味着同一个局部电子云位移，同时响应静电场和 Pauli 压力。

消去位移后，领先响应能量具有形式

\[
\Delta E
=
-\frac12
(\mathbf f_{\rm el}+\mathbf f_{\rm mix})^\top
H^{-1}
(\mathbf f_{\rm el}+\mathbf f_{\rm mix}).
\]

其中自然出现交叉项

\[
\boxed{
E_{\rm cross}
=
-\mathbf f_{\rm el}^\top
H^{-1}
\mathbf f_{\rm mix}
}
\]

这是一种非常明确的交换–诱导耦合机制。

需要强调，这只是模型内的交叉响应，不能直接等同于 SAPT exchange-induction。

## 4.3 主要障碍

最大的问题是空间积分。

直接使用 DFT 式网格会让项目失去速度竞争力。

可以考虑：

- 每个接触区域使用少量解析求积点；
- 在密度乘积中心建立局部求积；
- 对双中心贡献做预积分表；
- 只对三中心及以上修正使用稀疏求积。

如果必须使用几十到几百个求积点才能达到力精度，我会立即放弃这个方向。

另外，非加和项

\[
(\rho_1+\rho_2)^\gamma-\rho_1^\gamma-\rho_2^\gamma
\]

通常并不关于独立的 \(\rho_1,\rho_2\) 联合凸。不能直接继承你提出的 SPD 保证。

## 4.4 最接近的先例

- orbital-free DFT；
- frozen-density embedding；
- nonadditive kinetic energy functionals；
- Thomas–Fermi / von Weizsäcker；
- density overlap potentials；
- density deformation / fluctuating Gaussian models；
- continuum mechanics 中的守恒密度输运。

潜在新颖性集中在多中心密度混合几何不变量和通过同一泛函产生的低维守恒电子响应。

---

# 五、三个方案的横向比较

| 指标 | A：占据状态 + 零远场模式 | B：交换闭合路径 | C：密度混合泛函 | 你的二次泛函 |
|---|---|---|---|---|
| 分子内短程创新 | 强 | 强，但难实现 | 中等 | 弱，取决于 \(E_{\rm local}\) |
| 非键短程物理 | 较强 | 强 | 强 | 中等 |
| 耦合理论清晰度 | 很强 | 很强 | 强 | 强 |
| 非线性响应 | 天然存在 | 可扩展 | 天然存在 | 固定几何下没有 |
| 全局凸性 | 特定版本保证 | 通常没有 | 通常没有 | 可保证 |
| 严格电子数守恒 | 容易 | 容易 | 容易 | 容易 |
| 密度非负性 | 需额外处理 | 较容易 | 需额外处理 | 需额外处理 |
| GPU 潜力 | 最高 | 最低 | 中低 | 依赖求解器 |
| 与已有方法重叠 | 中等 | 较高 | 较高 | 很高 |
| 我会优先投入的程度 | 第一 | 第三 | 第二 | 作为理论基线 |

下面详细审查你的方案。

---

# 六、你的候选方案：先把数学形式写完整

设电子密度系数到实空间密度的映射为

\[
\rho_e=B(R)n.
\]

核心电荷密度记作 \(c(R)\)。

Coulomb 算子为 \(C\)，短程核为 \(L\)。

令

\[
A=\operatorname{blockdiag}(A_i).
\]

你的能量可以展开为

\[
W(n;R)
=
E_{\rm local}
+
\frac12(n-n_0)^\top A(n-n_0)
+
\frac12(c-Bn)^\top C(c-Bn)
+
\frac12n^\top B^\top LBn.
\]

整理得到

\[
W=
E_0(R)+\frac12n^\top Hn-b^\top n,
\]

其中

\[
\boxed{
H=A+B^\top(C+L)B
}
\]

以及

\[
\boxed{
b=An_0+B^\top Cc.
}
\]

这个形式已经揭示了它与广义 QEq、二阶 DFTB 和 Gaussian fluctuating density 模型的关系。

## 6.1 Claim (1)：严格凸、唯一解、稳定、包络定理

### 结论：在明确条件下成立，但需要收窄几个表述

如果对任意固定 \(R\)：

\[
A(R)\succ0,
\qquad C\succeq0,
\qquad L\succeq0,
\]

则对于任意非零 \(v\)，

\[
v^\top Hv
=
v^\top Av+
\langle Bv,(C+L)Bv\rangle>0.
\]

因此

\[
H\succ0.
\]

**\(n_0\) 和 \(A\) 依赖几何完全不破坏对 \(n\) 的凸性。**

这一点不用担心。

前提是它们不再通过局部电场、最终密度或其他派生量隐式依赖 \(n\)。

### 加入电荷约束

设

\[
D^\top n=N.
\]

KKT 系统为

\[
\begin{pmatrix}
H&D\\
D^\top&0
\end{pmatrix}
\begin{pmatrix}
n\\\lambda
\end{pmatrix}
=
\begin{pmatrix}
b\\N
\end{pmatrix}.
\]

在约束相容且独立的条件下解唯一。

但 KKT 矩阵本身不是 SPD。

可以通过零空间参数化

\[
n=n_p+Zx,
\qquad D^\top Z=0
\]

得到

\[
Z^\top HZx=Z^\top(b-Hn_p).
\]

这个约化系统是 SPD。

或者计算

\[
n^*
=
H^{-1}b-
H^{-1}D
(D^\top H^{-1}D)^{-1}
(D^\top H^{-1}b-N).
\]

所以“一次 SPD solve”更准确的说法是一次 SPD 分解或一次约化系统求解，可能有多个右端项。

### 包络定理

定义

\[
\mathcal L=
W+\lambda^\top(D^\top n-N).
\]

则

\[
\boxed{
\frac{dE^*}{dR}
=
\left.\frac{\partial W}{\partial R}\right|_{n^*}
+
\lambda^\top
\left(
\frac{\partial D^\top}{\partial R}n^*
-
\frac{\partial N}{\partial R}
\right).
}
\]

约束不依赖几何时，后面一项消失。

但以下导数全部必须计算：

- \(A(R)\)；
- \(n_0(R)\)；
- 基函数中心和宽度；
- Coulomb 积分；
- 短程核；
- 电荷转移门控；
- 局部参考坐标系。

包络定理只消除了显式求解 \(dn^*/dR\) 的需要。

### 是否绝对不会发生 polarization catastrophe？

对于任意固定几何、有限 \(b\)、严格正定 \(H\)，确实不存在电子自由度向无穷大发散的变分坍缩。

但还需要区分三个层次：

1. **数学有界性**；
2. **数值条件良好**；
3. **物理响应合理**。

严格正定只保证第一项。

如果

\[
\lambda_{\min}(A)\to0,
\]

则

\[
\|n^*\|\lesssim\frac{\|b\|}{\lambda_{\min}(H)}
\]

仍可能很大。

我会要求统一下界

\[
A_i=L_iL_i^\top+a_{\min}I,
\qquad a_{\min}>0,
\]

并对不同量纲的单极、偶极、四极系数做适当的无量纲化。

另外，电子变量有界也不保证核坐标的势能面稳定。模型仍可能出现错误的短程吸引井、扭转势垒和非物理构象。

### 对训练成本的判断

对能量标签，

\[
\frac{dE^*}{d\theta}
=
\frac{\partial W}{\partial\theta}
\]

通常不需要 adjoint solve。

对力、偶极矩、密度和其他依赖 \(n^*\) 的损失，一次标量损失反传可以通过一个约束伴随系统处理隐式导数。

因此你对训练路径有正确判断。

但是力训练仍然需要混合二阶导数。凸性也不会消除 Baldwin 等人讨论的参数优化 sharpness。

特别是

\[
\frac{\partial n^*}{\partial\theta}
\sim
H^{-1}
\left(
\frac{\partial b}{\partial\theta}
-
\frac{\partial H}{\partial\theta}n^*
\right).
\]

如果 \(H\) 条件差，响应梯度仍然可能非常尖锐。

---

# 七、Claim (2)：极化率就是逆 Hessian

### 结论：基本正确，但应改成约束逆 Hessian 的物理投影

外电场 \(\mathbf F\) 与偶极矩耦合：

\[
W_F(n)
=
W(n)-\mathbf F^\top(\mu_c+Mn).
\]

定义约束响应矩阵

\[
G=
H^{-1}
-
H^{-1}D
(D^\top H^{-1}D)^{-1}
D^\top H^{-1}.
\]

则

\[
\frac{\partial n^*}{\partial\mathbf F}
=
GM^\top.
\]

所以

\[
\boxed{
\boldsymbol\alpha=MGM^\top.
}
\]

这确实是一个优点：

- 极化率对称；
- 极化率半正定；
- 满足静态线性响应的互易性；
- 电荷流和局部偶极响应可以统一；
- 不需要独立训练一个与能量不一致的极化率输出。

不过有三个重要限制。

## 7.1 只能产生固定几何下的线性响应

如果 \(A,n_0,B,L\) 不依赖外场，则

\[
E^*(F)
=
E^*(0)-\mu_0^\top F-\frac12F^\top\alpha F.
\]

因此固定核坐标下

\[
\beta=0,\qquad\gamma_{\rm hyper}=0.
\]

所有高阶电子超极化率严格为零。

氢键压缩、强局部场、近距离受体–供体接触容易暴露这一点。

## 7.2 响应可能受到很强的上界限制

由于

\[
H=A+B^\top(C+L)B,
\]

有

\[
H\succeq B^\top CB.
\]

若后者可逆，

\[
H^{-1}\preceq(B^\top CB)^{-1}.
\]

因此

\[
\alpha
\preceq
M(B^\top CB)^{-1}M^\top.
\]

这给出了一个极有价值的、完全可以在训练前检查的可实现性上界。

**如果你选择的原子密度宽度和基函数使这个上界低于真实分子极化率，任何正定 \(A\) 或正核都无法修复。**

真实电子体系的交换关联核可以具有负曲率，它能部分抵消 Hartree 硬度。你的两个额外曲率项都被限制为正，模型可能系统性偏硬。

这是我认为你的方案最应该立即检查的问题之一。

## 7.3 全局电荷响应会导致错误的长链行为

如果允许全局 QEq 式电荷再分配，长绝缘分子的极化率可能呈现错误的尺寸标度，甚至出现类似导体的响应。

split-charge 或 ACKS2 类约束可以缓解，但必须针对长链和不同拓扑单独验证。

---

# 八、Claim (3)：正核是否真的能产生 Pauli 排斥和交换诱导？

### 结论：能产生某些相应机制，但物理等价性被明显高估了

这是你的方案最薄弱的理论部分。

## 8.1 PSD 核不保证原子间排斥

条件

\[
L\succeq0
\]

意味着

\[
\langle\rho,L\rho\rangle\geq0.
\]

它不意味着

\[
\langle\rho_i,L\rho_j\rangle\geq0.
\]

考虑

\[
L(k)=\lambda_0+\lambda_2k^2,
\qquad \lambda_0,\lambda_2>0.
\]

对应实空间能量为

\[
E_L
=
\frac12\int
\left[
\lambda_0\rho^2+\lambda_2|\nabla\rho|^2
\right]d\mathbf r.
\]

取两个相同宽度的归一化 Gaussian：

\[
\rho_i\propto
e^{-|\mathbf r-\mathbf R_i|^2/(2\sigma^2)}.
\]

其重叠为

\[
S(R)=C_0e^{-R^2/(4\sigma^2)}.
\]

梯度交叉项为

\[
\int\nabla\rho_i\cdot\nabla\rho_j
=
S(R)
\left(
\frac{3}{2\sigma^2}
-
\frac{R^2}{4\sigma^4}
\right).
\]

因此当

\[
R>\sqrt6\sigma
\]

时，这个梯度交叉项为负。

即使整个核严格正定，原子间短程作用仍可能出现吸引。

若要把它解释为 Pauli 排斥，你至少需要分别检验：

\[
E_{ij}^{\rm frozen}(R)\geq0,
\]

以及

\[
-\frac{dE_{ij}^{\rm frozen}}{dR}\geq0
\]

在物理相关区间内是否成立。

## 8.2 接触核的距离依赖不是自动正确的

对于同指数 Slater 型密度

\[
\rho(r)\propto e^{-\beta r},
\]

重叠满足

\[
S(R)\propto
e^{-\beta R}
\left[
1+\beta R+\frac13(\beta R)^2
\right].
\]

这确实有合理的短程排斥渐近形式，也解释了为什么 Slater-ISA、AVDO 和 DensIP 有效果。

但是：

- 不同元素具有不同尾部指数；
- 原子密度高度各向异性；
- 交换包含轨道节点及正交化信息；
- 核吸引、电子排斥、动能变化共同决定交换能；
- 不同接触类型的有效指数未必一致。

你的 contact kernel 对固定形状密度，本质上相当于

\[
E_{\rm rep}\propto S^1.
\]

DensIP 的 \(\alpha=0.93\) 看起来接近 1，但在跨越多个数量级的重叠范围内差别并不小。

例如

\[
(10^{-4})^{0.93}/10^{-4}
\approx1.9.
\]

因此不能单凭指数接近 1，就认定双线性近似足够。

另外，有限 Gaussian 和在严格远尾始终具有 Gaussian 衰减。它可以在训练相关范围很好地逼近指数尾，但没有正确的严格交换渐近律。

## 8.3 你的自能和局部硬度之间存在冲突

对于 contact kernel，

\[
E_L
=
\frac{\lambda}{2}
\sum_i\int\rho_i^2
+
\lambda\sum_{i<j}\int\rho_i\rho_j.
\]

第一项是内部自能。

如果这些内部自能保留，凸性很自然，但它同时改变孤立原子的电荷硬度、电子云形状和极化率。

如果为了获得纯交换排斥而减去自能，

\[
E_L^{\rm inter}
=
\lambda\sum_{i<j}\int\rho_i\rho_j,
\]

则相应 Hessian 一般不再半正定。

这是方案内部的真实取舍。

可以将自能吸收到局部 \(A_i\) 和线性参考势中，但必须确保重新参数化后仍然满足需要的物理曲率。

## 8.4 密度退缩不一定发生

更强的排斥核会促使模型寻找较低重叠的解，但它可以通过多种方式降低重叠：

- 诱导偶极矩；
- 改变四极矩；
- 把电子转移到其他原子；
- 牺牲局部电子人口；
- 使用具有负值的密度基函数组合。

只有第一、第二类中的一部分对应合理的电子云退缩。

如果你的基组只有固定径向形状的 population 和 dipole，它甚至可能无法描述局部压扁，只能把整个电子云推向一侧。

我会加入至少一个径向 breathing mode 和一个零多极矩的局部压缩模式。

## 8.5 交换诱导耦合确实存在，但不保证符号

围绕参考密度展开，记偏离为 \(x\)：

\[
W=
W_0+
\frac12x^\top Hx+
(g_C+g_L)^\top x.
\]

消元后

\[
\Delta W
=
-\frac12g_C^\top Gg_C
-\frac12g_L^\top Gg_L
-g_C^\top Gg_L.
\]

其中交叉项

\[
-g_C^\top Gg_L
\]

确实是同一电子响应变量传递的静电–重叠耦合。

这是你的方案真正有价值的物理机制。

但其符号没有普遍保证。也不能从这个公式推出它等于 SAPT 中的 exchange-induction。

SAPT 交换诱导来自反对称化与微扰响应的组合，包含这个模型可能遗漏的轨道结构。

## 8.6 多体交换非加和性只能得到一部分

对于冻结密度和固定双线性核，

\[
E_L^{\rm frozen}
=
\sum_i E_{ii}
+
\sum_{i<j}E_{ij}.
\]

严格没有不可约三体交换。

消去响应变量后，可以产生多体非加和性。

但真正的冻结三体交换，例如环状轨道交换，在没有密度松弛时也可以存在。

你的模型把所有这类多体效应都归因于响应，除非 \(n_0(R)\) 或 \(A(R)\) 已经额外编码它们。

这是容易通过 QM 数据证伪的结构性限制。

---

# 九、Claim (4)：没有 seam 参数，长程是 pole，短程是 regular part

### 结论：数学上有意义，物理上的唯一性不成立

在 Fourier 空间

\[
K(k)=\frac{4\pi}{k^2}+\Lambda(k)
\]

确实清晰地区分了 Coulomb 奇点和正则核。

这保证了正确的领先远场结构，前提是没有其他模块产生非局部尾部，并且响应变量在分离时也具有正确行为。

但正则部分存在很大的规范自由度。

## 9.1 有限尺寸 Coulomb 本身就包含正则短程部分

对于 Gaussian 电荷

\[
\widehat\rho(k)=q e^{-\sigma^2k^2/2},
\]

相互作用核为

\[
\frac{4\pi}{k^2}e^{-\sigma^2k^2}.
\]

展开得到

\[
\frac{4\pi}{k^2}e^{-\sigma^2k^2}
=
\frac{4\pi}{k^2}
-
4\pi\sigma^2
+
2\pi\sigma^4k^2
+O(k^4).
\]

这里的

\[
-4\pi\sigma^2
\]

恰好就是一个负的 contact-like 正则项。

因此改变密度宽度和改变局部核可以在一定阶数上互相补偿。

更一般地，对于标量密度形状因子 \(f(k)\)，

\[
K_{\rm eff}(k)
=
|f(k)|^2
\left[
\frac{4\pi}{k^2}+\Lambda(k)
\right].
\]

不同的 \(f,\Lambda\) 可以产生近似相同的 \(K_{\rm eff}\)。

若

\[
f'(0)=f(0)=1
\]

（这里撇号指另一组形状函数），则可形式地定义

\[
\Lambda'(k)
=
\frac{|f(k)|^2}{|f'(k)|^2}
\left[
\frac{4\pi}{k^2}+\Lambda(k)
\right]
-
\frac{4\pi}{k^2}.
\]

在原点附近，适当光滑条件下它仍是正则的。

这说明：

**Coulomb pole 可以确定长程的普适部分，无法唯一确定电子密度形状、穿透与局部排斥之间的分解。**

## 9.2 “parameter-free penetration”需要限定语境

给定：

- 核心电荷模型；
- 固定电子密度；
- 正确的 Coulomb 算子；

穿透积分确实无需额外经验 damping。

但是电子密度如何选取仍需决定：

- Gaussian 指数；
- 核心电荷有效半径；
- 价电子数；
- 原子密度分区；
- 是否显式包括芯电子；
- 允许的径向形变。

这些参数可以由独立 QM 数据决定，从而避免任意 range separation。

这比直接调一个 \(\sigma=1\) Å 更有物理依据，但仍然存在模型选择。

## 9.3 更根本的可辨识性问题

假设你有足够灵活的 \(E_{\rm local}\)，并将其他参数记为 \(\eta\)。

对于两个不同的电荷模型，局部能量可以在局域数据域上学习

\[
E_{\rm local}'(R)
=
E_{\rm local}(R)
+
E_{\rm el}^{\eta}(R)
-
E_{\rm el}^{\eta'}(R).
\]

如果能量差在训练域内近似局域，两种模型会给出几乎相同的能量和力。

凸性只保证**给定模型下电子最优解唯一**。

它不保证**从训练数据反推出的电子模型唯一**。

这两个唯一性问题完全不同。

---

# 十、Claim (5)：重叠门控 charge transfer 是否保证正确分离？

### 结论：可以保证指定的分离电荷，但条件比表述中更多

考虑两个分子 \(A,B\)，分离时的电荷转移量为 \(t\)。

设

\[
E(t)
=
\Delta\chi\,t
+
\frac12\eta_{\rm eff}(R)t^2
+
\frac{t^2}{2\kappa S(R)}.
\]

则

\[
t^*
=
-\frac{\Delta\chi}
{\eta_{\rm eff}+1/(\kappa S)}.
\]

当

\[
S(R)\rightarrow0
\]

时，

\[
t^*\sim-\kappa S(R)\Delta\chi\rightarrow0.
\]

因此，若参考分子已经具有正确整数电荷，确实恢复该整数电荷。

但是有几个条件。

## 10.1 全局 population 自由度不能绕过门控

如果你同时允许

\[
\sum_i n_i=N
\]

下的所有原子人口自由变化，又额外增加一个 gated split-charge channel，电子完全可能绕过这个 channel。

必须把所有跨片段电荷变化都限制在相应的转移变量中。

例如

\[
q=q^{\rm ref}+Dt,
\]

其中 \(D\) 是有向边关联矩阵。

再令

\[
W_{\rm CT}=\frac12t^\top K^{-1}t.
\]

当跨片段边全部关闭时，分子电荷严格守恒。

## 10.2 数值上不要直接使用 \(1/S\)

建议采用

\[
t_e=\sqrt{g_e(R)}\,u_e
\]

并写成

\[
q=q^{\rm ref}+D\sqrt G\,u,
\qquad
E_{\rm transfer}=\frac12u^\top u.
\]

这样当 \(g_e\to0\)：

- 无需产生无穷大的刚度；
- 变量自动解耦；
- 仍然保留 SPD 结构。

实际使用时应让 \(\sqrt{g_e}\) 本身足够光滑，例如直接参数化

\[
g_e=s_e^2.
\]

## 10.3 整数电荷恢复不同于正确的分段线性

对于有限分离距离，只要 \(g>0\)，最优转移电荷通常仍然是分数。

对于会发生真正氧化还原、电荷态变化的体系，正确问题是

\[
E=\min_{m\in\mathbb Z}
[E_A(N_A+m)+E_B(N_B-m)].
\]

严格光滑二次模型不能恢复完整的整数电荷扇区结构和导数不连续。

在你的初始目标，即固定拓扑、中性闭壳层有机分子中，这不是致命问题。

我的建议是第一版直接禁止跨分子净电荷转移，等到有独立证据证明其必要性后再加入。

许多所谓 charge-transfer 能量并不要求大量真实的净电子转移。可以先通过局部密度重排和短程供体–受体相互作用描述。

## 10.4 Size consistency 的真正条件

若

\[
R_{AB}\rightarrow\infty,
\]

你需要同时满足

\[
E_{\rm local}(A+B)
\to E_{\rm local}(A)+E_{\rm local}(B),
\]

\[
H_{AB}\to0,
\]

\[
b_A(A+B)\to b_A(A),
\]

以及可行域分解

\[
\mathcal F_{A+B}
\to
\mathcal F_A\times\mathcal F_B.
\]

最后一条最容易遗漏。

如果只有全局电子数约束，哪怕 Hessian 已经完全块对角化，两个不相同片段仍可能通过共享化学势发生分数电荷转移。

---

# 十一、几个你没有充分强调的理论问题

## 11.1 \(n_0\) 并不是参考态的实际密度

忽略约束，最优密度满足

\[
Hn^*=An_0+B^\top Cc.
\]

即

\[
n^*-n_0
=
H^{-1}B^\top
\left[
C(c-Bn_0)-LBn_0
\right].
\]

因此，即使是孤立分子，通常也有

\[
n^*\ne n_0.
\]

如果你希望 \(n_0\) 表示由 QM 参考密度得到的永久电子分布，需要使用参考态展开，而非直接加完整的二次项和完整 Coulomb 项。

令

\[
\delta n=n-n^{\rm ref}.
\]

定义孤立片段能量展开

\[
E_{\rm frag}(n)
=
E_{\rm frag}^{\rm ref}
+
\frac12\delta n^\top H_{\rm frag}\delta n
\]

在允许的电荷守恒子空间中展开。

片段之间再加

\[
E_{\rm inter}
=
\langle\rho_A(n_A),C\rho_B(n_B)\rangle
+
E_{\rm overlap}(n_A,n_B).
\]

或者对内部 Hartree 和 overlap 能量显式减去参考态的一阶导数。

这样可以保证无外扰时回到参考密度。

代价是需要重新证明包含交叉作用后的整体稳定性。

## 11.2 电子密度非负性

考虑

\[
\rho_i(\mathbf r)
=
g_i(r)
\left(
n_i+\mathbf d_i\cdot\mathbf r
\right).
\]

只要

\[
\mathbf d_i\ne0,
\]

就总能找到一个方向，使足够远处密度为负。

这是 Gaussian multipole 展开的常见问题。

若模型变量只被解释为有效电荷分布，可以接受有限的符号变化。

但如果你使用

\[
\int\rho_i\rho_j
\]

作为真实价电子重叠，并把它解释为 Pauli 排斥，负密度就成了严重问题。

可选处理方式包括：

- 非负局部 Gaussian lobes 加占据约束；
- 有界的径向角向基；
- 正半定局部密度矩阵；
- 正密度参考态加有界形变；
- 只对响应密度允许符号变化，同时限制总电子密度非负。

其中大部分都会让“一次无约束 SPD 求解”变成约束凸优化或非线性问题。

## 11.3 正的 kinetic+xc kernel 没有充分的 DFT 依据

精确密度泛函的整体凸性，并不推出

\[
\frac{\delta^2(T_s+E_{xc})}{\delta\rho\,\delta\rho'}
\succeq0.
\]

更不推出非加和部分相对于独立子系统密度联合凸。

例如 LDA exchange：

\[
E_x=-C_x\int\rho^{4/3},
\]

有

\[
\frac{\delta^2E_x}{\delta\rho^2}
=
-\frac49 C_x\rho^{-2/3}<0.
\]

非加和 kinetic functional 则是不同凸函数之差：

\[
T_s^{\rm nad}
=
T_s[\rho_A+\rho_B]
-
T_s[\rho_A]
-
T_s[\rho_B].
\]

它也不必联合凸。

因此：

> 可以把 \(L\succeq0\) 作为稳定性设计，但不能从 subsystem DFT 直接推导它是正确的物理条件。

更合理的条件是

\[
H_{\rm total}\succeq mI,
\]

允许某些局部或非加和核具有受限的负曲率。

## 11.4 Teller no-binding 的适用范围

你的担忧方向合理，但不应把 Teller 定理直接套到这个模型上。

Teller 定理针对特定 Thomas–Fermi 型理论及其假设。你的模型有离散局部参考、非局域核和几何依赖参数，并不自动满足那些假设。

不能断言它数学上不可能成键。

真正的问题是它没有明显、可迁移的共价稳定机制，例如：

- 成键与反键轨道能级分裂；
- 对应的占据变化；
- 共振；
- 共轭离域；
- 有方向性的轨道混合。

因此，共价化学大概率仍由 \(E_{\rm local}\) 或 \(n_0(R)\) 隐式承担。

如果 \(E_{\rm local}\) 最后采用普通 MACE，那么项目对短程创新的要求仍未解决。

---

# 十二、色散必须单独考虑

你的

\[
\min_n W(n;R)
\]

本质上给出静态电子自由度的最低能量。

静态线性响应本身不会自动产生 London dispersion。

两个无永久多极矩的球对称中性原子，在没有重叠时可以有

\[
n^*=n_0,
\]

没有诱导能，但真实体系仍有

\[
E_{\rm disp}\sim-\frac{C_6}{R^6}.
\]

即使知道静态极化率，也不知道完整的

\[
C_6^{AB}
=
\frac3\pi
\int_0^\infty
\alpha_A(i\omega)\alpha_B(i\omega)\,d\omega.
\]

需要动态响应信息。

## 12.1 与你的 Hessian 一致的扩展

可以给电子变量引入有效惯性矩阵 \(M_e\)：

\[
\chi(i\omega)
=
(H+\omega^2M_e)^{-1}
\]

并在约束子空间中求响应。

随后采用耦合振子零点能差，或适当定义的 RPA/MBD 相关能量。

这在理论上很自然，但 \(M_e\) 是新的物理信息。静态 Hessian 不足以决定它。

## 12.2 针对速度目标的实际选择

第一版我会使用

\[
E_{\rm disp}
=
-\sum_{i<j}
\left[
f_6(R_{ij})\frac{C_{6,ij}}{R_{ij}^6}
+
f_8(R_{ij})\frac{C_{8,ij}}{R_{ij}^8}
\right].
\]

由独立 QM 色散数据或原子体积极化率模型确定系数。

damping 尺度可以与电子密度尾部或交换衰减尺度共享物理输入，但不能无条件设成相同函数。

交换–色散是额外的短程物理。它不能从静态密度重叠中唯一推导。

如果项目目标是模块独立开关，还需要避免把色散残差重新训练进短程模块。

---

# 十三、你的方案究竟有多新？

我会非常保守地评价。

| 你的构件 | 最接近的已有思想 | 单独新颖性 |
|---|---|---|
| 密度参考态二阶展开 | SCC-DFTB、DFTB2、xTB | 很低 |
| 原子人口与多极响应 | multipolar QEq、polarizable force fields | 很低 |
| Gaussian 精确 Coulomb | GEM、Gaussian charge models | 很低 |
| 局部几何依赖硬度 | ML-QEq、4G、相关自洽 MLIP | 低 |
| 正定二次电子泛函 | convex QEq、稳定极化模型 | 低 |
| 电子重叠排斥 | GEM、Slater-ISA、AVDO、DensIP | 很低 |
| split-charge overlap gate | SQE、ACKS2、QTPIE 类思想 | 低 |
| 密度变量同时参与静电和短程 | FDE、density response models | 中低 |
| 同一正核产生穿透区排斥和响应耦合 | 与多类方法交叉 | 可能有一定新颖性 |
| 统一的严格凸可学习密度泛函及其稳定保证 | 需要具体检索 | 可能有方法学价值 |

### 与 DFTB 的关键区别

DFTB 的二阶展开通常围绕参考密度展开，仍有量子轨道 band energy，它负责很大一部分共价化学。

你的模型用 \(E_{\rm local}\) 代替 band energy，并增加显式电子重叠核。

这是一种合理的简化，但是从创新角度，容易被概括为 learned repulsive/band-energy surrogate 加广义二阶电荷响应。

### 与 ACKS2 的关键区别

ACKS2 最重要的物理动机之一是恢复适当的电荷响应局域性和解离行为。

你增加了：

- 空间分辨的价电子形状；
- 穿透 Coulomb；
- 电子重叠参与 Hessian；
- 同一密度的多种物理贡献。

这些确实扩展了模型。

但如果最终消元得到一个环境依赖的二次电荷–多极矩模型，那么从数学表达能力上，它仍然属于广义二次响应家族。

### 与 GEM、DensIP 的关键区别

比较值得强调的是柔性分子内外统一，以及密度在电子排斥和静电共同作用下自洽变化。

不过，柔性、可微、GPU 快速实现主要构成工程和适用范围创新。

如果项目坚持短程表示本身必须新颖，目前你的候选还不够。

---

# 十四、速度目标：先做一个数量级审计

你的两个性能指标分别是：

- 小 batch 延迟约 0.4–0.5 ms；
- 大 batch 约 \(5\times10^5\) dimers/s。

第二个意味着每个 dimer 的摊销 GPU 时间约为

\[
2\ \mu{\rm s}.
\]

这两个指标可以共存，但需要采用完全不同的性能分析。

假设一个小 dimer 共 30 个原子。

## 14.1 稠密 SPD 求解成本

每个原子有：

- 单极矩：1；
- 偶极矩：3；
- 无迹四极矩：5。

则：

| 每原子变量 | 总维数 \(d\) | Cholesky FLOPs \(\sim d^3/3\) |
|---|---:|---:|
| \(q\) | 30 | 9,000 |
| \(q,\mu\) | 120 | 576,000 |
| \(q,\mu,Q\) | 270 | 6,561,000 |

当吞吐量为 \(5\times10^5\) 时，仅四极矩版本的 Cholesky 就需要约

\[
3.3\ {\rm TFLOP/s}.
\]

在现代高端 GPU 上，单看算术量并不构成不可能。

真正的问题是小型变长矩阵分解效率、寄存器压力、数据搬运和矩阵构造。

对于 \(270\times270\) FP32 矩阵：

\[
270^2\times4\approx292\ {\rm kB}.
\]

每个 dimer 只完整读或写一次，就对应

\[
146\ {\rm GB/s}.
\]

多次读写、因子分解、几何导数以及构造中间量会快速推高带宽压力。

## 14.2 Coulomb 积分也可能比求解更贵

如果包含 \(q,\mu,Q\)，每对原子的相互作用块为 \(9\times9\)。

四极–四极能量需要四阶径向张量导数，力需要五阶。

若各密度由 3–6 个 Gaussian 组成，原始积分次数会进一步乘以 Gaussian primitive 对数。

这可能比 Cholesky 更早成为瓶颈。

## 14.3 实际建议

第一版只保留：

- 永久 \(q,\mu\)；
- 必要时固定预测的永久 \(Q\)；
- 1–2 个零远场径向模式；
- 诱导变量优先只使用 dipole。

将永久静电与可变响应变量分开，有助于控制维数。

如果需要自洽求解，优先检查

\[
H=H_0+V
\]

的预条件谱半径：

\[
\rho(H_0^{-1/2}VH_0^{-1/2}).
\]

若在全部物理相关构型上严格较小，可以用低阶矩阵多项式近似响应。

但必须注意：

> 固定步数的近似求解得到的能量，一般不能直接使用精确包络力。

要得到保守力，可以解析微分有限阶近似能量，或者构造显式的近似响应能量泛函。

---

# 十五、我最终会选择的单一研究方向

我会选择 **方案 A 的受约束局部价态模型，结合参考密度展开、零远场穿透模式和可选的稳定线性诱导。**

具体设计如下。

## 15.1 永久电子结构

固定分子拓扑，使用局部价态和键态产生：

\[
q_i=q_i^{\rm ref}+\sum_{j\in{\rm cov}}f_{ij},
\qquad f_{ij}=-f_{ji}.
\]

以及

\[
\mu_i=\sum_s p_{is}\mu_{is},
\]

\[
Q_i=\sum_s p_{is}Q_{is}.
\]

这些量直接进入能量中的永久静电密度。

第一版永久状态主要由分子内几何决定，避免把外部分子引起的响应提前混入 permanent head。

## 15.2 分子内短程能量

\[
E_{\rm chem}
=
\sum_iF_i^{\rm atom}
+
\sum_{ij\in{\rm cov}}F_{ij}^{\rm bond}
+
E_{\rm core}.
\]

其中

- 原子状态负责价态满足、局部夹角和孤对电子；
- 键状态负责伸缩、扭转和共轭；
- \(E_{\rm core}\) 是正确短程极限的硬核项。

非键接触进入微观状态代价：

\[
u_{is}
=
u_{is}^{\rm intra}
+
\sum_j c_{is,j}^{\rm contact}.
\]

冻结与允许局部重排的状态自由能差自然提供接触多体修正。

要避免对同一双中心接触重复计数，必须在微观代价中明确分配两端贡献。

## 15.3 穿透密度

\[
\rho_i^{\rm perm}
=
\rho_i^{\rm visible}
-
\frac1{4\pi}\nabla^2
\sum_a c_{ia}\chi_{ia}.
\]

其中

\[
c_{ia}
=
\sum_s p_{is}c_{isa}.
\]

最初每个元素只取 1–2 个径向零远场模式。

如果对近场方向性的 QM 检验不通过，再加入各向异性模式。

这些模式允许由接触状态调节。它们产生的响应限定在重叠区域，作为短程电子重排单独记账。

## 15.4 可选诱导

\[
E_{\rm ind}
=
\min_x
\left[
\frac12x^\top H_{\rm ind}x
-
x^\top F_{\rm perm}
+
x^\top g_{\rm overlap}
\right].
\]

其中 \(x\) 初期只包含诱导偶极矩。

令

\[
H_{\rm ind}
=
H_{\rm ref}
+
T_{\rm finite-density}
+
H_{\rm short}.
\]

需要显式证明总矩阵具有统一的稳定下界。

这里可以吸收你候选方案中正确的部分，即同一个响应变量同时受到静电场与接触压力驱动。

\[
E_{\rm ind}
=
-\frac12
(F_{\rm perm}-g_{\rm overlap})^\top
H_{\rm ind}^{-1}
(F_{\rm perm}-g_{\rm overlap}).
\]

定义诱导开关时关闭整个此项，包括交叉项，并保持参考永久密度一致。

## 15.5 最终能量

\[
\boxed{
E=
E_{\rm chem}
+
E_C[\rho^{\rm perm}]
+
s_{\rm ind}E_{\rm ind}
+
s_{\rm disp}E_{\rm disp}
}
\]

其中

\[
s_{\rm ind},s_{\rm disp}\in\{0,1\}.
\]

必须用一致的参考态处理静电内部自能和分子内 Coulomb。不能一边拟合完整分子内能量，一边再无条件加一次完整分子内静电。

这个方案最核心的科学命题是：

> 局部价电子占据竞争产生化学多体能量，并决定那些不改变远场多极矩、却显著影响穿透区静电的电子密度自由度。

这是一个可以被明确检验的命题。

---

# 十六、写代码之前必须完成的理论工作

我会要求至少完成以下八项推导。

## 16.1 对称性证明

证明

\[
E(PR+t)=E(R)
\]

对所有平移、正交变换及合法的原子置换成立。

特别检查：

- 等价氢原子交换；
- 局部配位变化；
- 近共线局部框架；
- 镜像构型；
- 共轭和等价价态的交换。

## 16.2 电荷及多极矩守恒证明

保证

\[
\sum_iq_i=Q_{\rm total}
\]

严格成立。

对于零远场模式证明

\[
\int H_{\ell m}\delta\rho=0
\]

并给出采用有限 Gaussian、数值截断、径向表时的误差界。

## 16.3 分离极限和 size consistency

证明

\[
E(A+B)-E(A)-E(B)
\]

在分离极限具有正确的永久多极矩展开，并在打开相应模块时具有正确的诱导和色散尾部。

特别检查：

- 中性非极性分子；
- 永久偶极分子；
- 两个异种中性片段；
- 长链片段；
- 如果未来支持离子，再检查离子–中性和离子–离子。

## 16.4 响应稳定性

要求

\[
H_{\rm ind}\succeq mI
\]

或具有对应的无量纲谱界。

不能只检查训练样本上的 Cholesky 是否成功。

同时推导

\[
\alpha=MGM^\top
\]

的可实现性上界，确认基组没有从根本上排除真实极化率。

## 16.5 非负密度或明确的有效密度解释

如果电子云被用来算真实空间重叠，必须对总电子密度非负性作出约束。

如果只能保证有效带符号密度，就应将它限定用于静电，并另行定义非负的排斥密度。

## 16.6 基态参考与双重计数

明确写出：

\[
E_{\rm monomer},
\quad
E_{\rm frozen},
\quad
E_{\rm relaxation},
\quad
E_{\rm dispersion}.
\]

定义每一项对应的参考态。

尤其明确：

- penetration 属于静电；
- 正交化引起的 Coulomb 变化归哪一项；
- 重排能是否包含诱导；
- 短程交换–色散归哪一项；
- 关闭物理模块时究竟删除什么。

## 16.7 力的连续性与守恒

至少保证势能面 \(C^2\)。

检查：

- 平滑邻居截断；
- 局部框架退化；
- 状态占据变化；
- 门控电荷流；
- 数值求解残差；
- 径向插值。

对于近似求解，应给出力误差与残差的关系。例如

\[
\|\delta n\|\leq\frac{\|r\|}{m}.
\]

再用混合导数估计

\[
\|\delta F\|
\lesssim
\|W_{Rn}\|
\frac{\|r\|}{m}
+
O(\|r\|^2).
\]

## 16.8 可辨识性边界

写清楚哪些信息能够由哪些参考数据确定。

| 物理量 | 最直接的参考信息 |
|---|---|
| 分子总电荷 | 精确约束 |
| 永久分子偶极、四极 | QM multipoles |
| 原子多极分配 | ISA / MBIS 等明确分区约定 |
| 远场静电 | ESP、冻结静电 |
| 穿透 | 近场 ESP、SAPT electrostatics |
| 排斥 | SAPT exchange、冻结反对称化参考 |
| 极化率 | 有限场响应、QM polarizability |
| 电荷转移 | 明确能量分解或约束 DFT 约定 |
| 色散 | SAPT dispersion、动态极化率 |
| 分子内化学能 | 一致扣除物理项后的 QM 能量和力 |

不存在一种无需任何额外参考信息就能从总能量和力唯一提取所有这些物理量的方法。

---

# 十七、最便宜的证伪实验：先分析 QM 数据，不训练模型

下面按我认为的投入产出比排序。

## 实验 1：你的正定二次泛函是否允许真实极化率？

**优先级最高。**

选取 20–50 个小分子，例如：

- 水；
- 氨；
- 甲醇；
- 甲醚；
- 甲醛；
- 甲酰胺；
- 乙烯；
- 乙炔；
- 苯；
- 乙腈；
- 不同长度的烷烃及共轭链。

利用拟采用的固定原子基组计算

\[
H_C=B^\top CB.
\]

在实际约束子空间中求

\[
\alpha_{\max}
=
MZ(Z^\top H_CZ)^{-1}Z^\top M^\top.
\]

然后与 QM 极化率比较。

检查矩阵不等式

\[
\alpha_{\rm QM}\preceq\alpha_{\max}.
\]

更直观地求

\[
\lambda_{\max}
\left[
\alpha_{\max}^{-1/2}
\alpha_{\rm QM}
\alpha_{\max}^{-1/2}
\right].
\]

若明显大于 1，则该基组和正曲率假设组合已经被证伪。

这个实验不需要训练，也不需要优化 \(A\)。

如果失败，我会优先考虑允许受约束的负局部曲率，或者重新设计参考态展开。

---

## 实验 2：Pauli 排斥是否真能用固定双线性重叠描述？

使用已有的 SAPT 分解数据，优先找具有距离扫描及多种取向的数据，例如具有适当分解标签的 DES 系列、S66x8 对应的补充分解数据，或自行选取少量代表性 SAPT 扫描。

由冻结 ISA 或其他一致分区的价电子密度计算

\[
S_{AB}=\int\rho_A^{\rm val}\rho_B^{\rm val}.
\]

直接分析

\[
K_{\rm eff}(R,\Omega)
=
\frac{E_{\rm exch}^{(1)}}{S_{AB}}.
\]

以及

\[
\alpha_{\rm eff}
=
\frac{
d\ln E_{\rm exch}^{(1)}/dR
}{
d\ln S_{AB}/dR
}.
\]

关注：

- \(\alpha_{\rm eff}\) 是否接近 1；
- 不同取向是否系统性偏离；
- 氢键、芳香堆积、卤素接触、烷烃接触有无统一规律；
- 压缩区域的力是否同步匹配。

由于目标包括力，第二个特别重要的量是

\[
\frac{dE_{\rm exch}/dR}{dS/dR}.
\]

能量比值相对稳定，并不保证力也正确。

如果相同元素组合的 \(K_{\rm eff}\) 随方向变化很大，简单标量 contact kernel 就不值得作为核心短程模型。

---

## 实验 3：穿透残差的有效维数有多大？

这是针对我推荐方案 A 的直接证伪。

从 QM 单体密度得到真实静电势

\[
\phi_{\rm QM}.
\]

用独立确定的永久原子多极矩构造

\[
\phi_{\rm visible}.
\]

计算

\[
\Delta\phi_{\rm pen}
=
\phi_{\rm QM}-\phi_{\rm visible}.
\]

在不同元素的原子周围，按局部化学框架对齐，分析残差的径向和角向结构。

可以做普通 SVD 或主成分分析。这属于数据分析，不需要训练势能模型。

要回答：

1. 每个元素 1–2 个径向模式能解释多少近场误差？
2. 氧、氮是否需要显式孤对电子方向模式？
3. 同一个原子在不同构象下的模式是否稳定？
4. 残差是否主要来自未包含的高阶永久多极矩？
5. 残差是否具有足够好的局域性？

必须先扣除足够阶数的永久多极矩，否则很容易把遗漏的远场四极、八极误认为 penetration。

如果每个元素需要十几个独立模式才能得到有用的近场精度，这条路线的速度优势就会明显减弱。

---

## 实验 4：冻结三体交换是否大到不能忽略？

选取：

- 水三聚体；
- 环状氢键三聚体；
- 三个烷烃压缩接触；
- 苯–水–水；
- 芳香三聚体；
- 一个受体同时接触两个供体的三聚体。

计算冻结排斥的不可约三体项

\[
\Delta E_{\rm exch}^{(3)}
=
E_{\rm exch}(ABC)
-
E_{\rm exch}(AB)
-
E_{\rm exch}(AC)
-
E_{\rm exch}(BC),
\]

这里各项需要使用一致的冻结参考和能量分解约定。

检查：

- 大小；
- 符号；
- 随压缩距离的变化；
- 与诱导非加和性的相关性；
- 是否能由电子响应解释。

如果冻结三体交换已经超过目标误差预算，那么你的固定双线性核从结构上就缺项。

这也可以检验方案 B 的闭合路径思想是否值得进一步投入。

---

## 实验 5：局部电子状态竞争是否真的存在低维结构？

针对方案 A。

选择一个中心原子及两个独立接触，例如水氧同时接受两个氢键。

定义两个接触强度变量 \(x,y\)，计算二维扫描：

\[
E(x,y).
\]

提取非加和量

\[
\Delta E(x,y)
=
E(x,y)-E(x,0)-E(0,y)+E(0,0).
\]

对不同能量分量分别分析混合曲率

\[
K_{xy}
=
\frac{\partial^2E}{\partial x\,\partial y}.
\]

如果接触主要通过少量局部电子状态竞争，响应耦合应具有较低的有效秩。

对于 \(S\) 个状态，

\[
K_{\rm relax}
=
-\frac1\tau
J^\top(\operatorname{diag}p-pp^\top)J
\]

满足

\[
\operatorname{rank}(K_{\rm relax})\leq S-1.
\]

这给出了一个可以直接证伪的定量预言。

对于扣除冻结直接曲率后的响应部分，如果 QM 数据表现为高秩、强烈非局域的耦合，那么少量局部电子状态无法承担这个任务。

反之，如果 3–6 个主响应模式已经解释绝大部分变化，这会成为该方法很有说服力的理论依据。

---

## 实验 6：线性响应什么时候失效？

对少量分子使用双向外场扫描，分析

\[
\mu(F)=
\mu_0+\alpha F+\frac12\beta F^2+\frac16\gamma F^3+\cdots.
\]

尤其研究接近真实分子接触时的局部场范围。

定义

\[
\epsilon_{\rm lin}(F)
=
\frac{
\|\mu(F)-\mu_0-\alpha F\|
}{
\|\mu(F)-\mu_0\|
}.
\]

同步比较能量误差。

一定要用真实二聚体环境估计有代表性的外场尺度。没有必要因为极端强场下的非线性，就过早否定线性响应模型。

若物理相关构型内的非线性已经超过目标误差预算，严格二次泛函就需要升级。

---

## 实验 7：直接检查交换–诱导交叉项的符号及相关性

利用已有分解数据检查

\[
E_{\rm exch-ind}^{\rm QM}
\]

与以下量的关系：

\[
\mathbf F_{\rm perm},
\qquad
\nabla S,
\qquad
\mathbf F_{\rm perm}\cdot\nabla S,
\qquad
\alpha.
\]

最简单的理论近似为

\[
E_{\rm cross}^{\rm model}
\propto
-\mathbf F_{\rm perm}^\top
\alpha
\nabla S.
\]

先检查符号正确率、相对排序和几何依赖。

如果连符号都没有稳定规律，那么共同最小化产生的交叉项可能只是形式上的类似，无法解释真实 exchange-induction。

---

# 十八、我会设定的研究决策门槛

在没有明确目标误差的情况下，我会先采用以下暂定门槛，随后根据 38k MACE 在完全相同测试集上的结果调整。

| 检验 | 继续研究的初步标准 |
|---|---|
| 正核极化率上界 | 物理相关分子无显著违反 |
| 远场永久多极矩 | 分子偶极与主要各向异性正确 |
| 近场零远场模式 | 少量模式显著降低穿透能和力误差 |
| 双线性排斥 | 无强烈的接触类型依赖残差，否则升级 |
| 冻结三体交换 | 低于分配的总误差预算，否则显式加入 |
| 占据竞争 | 少数主响应模式可以解释主要耦合 |
| 线性响应 | 在真实环境场下非线性误差可接受 |
| 计算复杂度 | 第一版避免空间密集求积和大规模稠密响应 |

最终 benchmark 还必须区分：

- 单体构象能；
- 单体原子力；
- 二聚体 interaction energy；
- 二聚体 interaction force；
- 短程排斥壁；
- 未见分子与未见接触类型；
- 远距离渐近；
- MD 稳定性；
- 小 batch 延迟与大 batch 吞吐。

只比较总能量 MAE，很容易掩盖真正的物理问题。

---

# 十九、最终结论

对你当前候选的五条主张，我的评价是：

| 主张 | 评价 |
|---|---|
| (1) 严格凸、稳定、包络力 | **基本成立**，需保证完整自能、固定几何下正定及正确约束 |
| (2) 极化率来自逆 Hessian | **成立**，准确形式为约束逆 Hessian 的物理投影 |
| (3) 自动获得 Pauli、交换诱导、多体交换 | **部分成立**，缺少冻结多体交换，符号和距离依赖无保证 |
| (4) 无 seam 参数 | **部分成立**，奇点结构清晰，但正则部分及密度形状不可唯一确定 |
| (5) 重叠门控保证整数解离 | **有条件成立**，要求所有跨片段电荷自由度均受门控且参考电荷正确 |

我认为你当前方案最值得保留的三项是：

1. 可证明稳定的变分电子响应；
2. 由同一电子变量产生的静电–重叠交叉响应；
3. 显式有限尺寸密度 Coulomb。

最应该重新考虑的三项是：

1. 将非加和 kinetic+xc 核整体限制为正；
2. 使用同一个固定形状、带符号的多极矩密度同时承担真实电子重叠和静电；
3. 把真正的共价短程化学完全留给未指定的 \(E_{\rm local}\)。

**如果只能先做两项工作，我会先检查正核模型的极化率可实现性上界，再分析近场静电残差的零远场模式有效维数。**

前者能够直接证伪你的核心数学假设，后者能够直接检验我最推荐的长短程耦合创新是否具有足够低的计算复杂度。两者都可以在训练任何 MLIP 之前完成。
