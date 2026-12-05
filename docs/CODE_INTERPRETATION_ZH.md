# `gracefo1_otfs_doppler_localization_v1` 代码解读与全阶段结果分析（v5 完整版）

> **项目位置**：服务器 `10.129.140.101` → Docker 容器 `paper2_code` → `/workspace/gracefo1_otfs_doppler_localization_v1`
> **运行环境**：`/workspace/swarmc_otfs_doppler_localization_v2/.venv/bin/python`（已导出 `requirements.lock` 锁定全部依赖）
> **实时监控台**：http://10.129.140.101:8508/（宿主机 `/home/liubaoshun/gracefo1_dashboard/`，已接入全部 6 代演进与复杂度/内存对比）
> **更新日期**：2026-12-01（覆盖 **A 档新鲜 CPF + 9×5 核心窗测距 + WGS84 DEM 弱先验 + O(N)/O(W) 稀疏因子图优化 FGO/SW-FGO + 突发内相干 $K=4/8$ 混合导频体制** 全部落地版本；单元测试 **34/34 通过**，遮挡误报全程 **0**）

---

## 1. 一句话概括

用 **一颗真实 LEO 卫星 GRACE-FO-1（NORAD 43476，高度约 490 km）** 的**一次过境**，让武汉地面物联网终端从**仿真 OTFS 下行 IQ 波形**里提取**导频多普勒 + 导频时延（伪距）及其完整 $2\times 2$ 交叉协方差**，联合解算终端三维位置和时变相对钟差/钟漂。项目系统回答五个核心问题：

1. **星历选择**：预报星历（TLE / CPF）的龄期退化规律是什么，为何必须采用 A 档新鲜 CPF（1.6–3.7 h）？
2. **误差归因**：叠加真实多径（NTN-TDL-C/D + 25 Hz 局部散射 + 4 dB 阴影）、双端随机游走时钟与大气后，自由高程公里级误差的真正主导源是什么？
3. **高程先验提精（v3）**：引入零硬件成本的公开 **WGS84 DEM 弱先验**（$\sigma_U = 25\text{ m}$）+ GLRT 双峰模糊度门限，如何打破单星共线性？
4. **边缘轻量化求解（v4，思路 4）**：如何将 $\mathcal{O}(N^3)$ 稠密批处理 GLS 升级为 **$\mathcal{O}(N)$ 稀疏因子图（Sparse FGO）** 与 **$\mathcal{O}(W)$ 恒定内存滑动窗口边缘化（SW-FGO）**，同步压降 3D RMSE 与边缘内存占用？
5. **低功耗链路门限下探（v5，思路 3）**：面向 6G NTN 短突发帧结构，采用 **突发内相干（$K=4/8$ 帧，5.4–10.9 ms $< T_c \approx 17\text{ ms}$）+ 突发间非相干 FGO 融合**，能否将定位门限向 $-5\sim 0\text{ dB}$ 推进 $+6\sim 9\text{ dB}$？

---

## 2. 核心设计原则：真值与终端严格隔离

整个项目最底层的工程红线：**生成波形/评分用的“真值”与终端接收/解算用的“先验知识”完全隔离。**

| 角色 | 能看到什么 | 代码位置 |
|---|---|---|
| **真值仿真器**（造 IQ + 打分） | GNV1B 精密轨道（厘米级）、真实终端坐标 `(114.3055°E, 30.5928°N, 50 m)`、双端真实随机游走钟差、真实大气与连续时间多径信道 | `cpf_stress_iq.render()` / `render_burst()` / `paths()`、`prepare_station_scene.DEFAULT_TRUTH` |
| **终端**（接收机 + 解算器） | 名义发射时刻、公开同步序列与导频、公开帧间隔与载频 $f_c = 2\text{ GHz}$、**区域粗位置** `REF_LLH = (114.0°E, 31.0°N, 50 m)`（距真值 **54.1 km**）、**A 档新鲜 CPF 预报星历**（龄期 1.6–3.7 h）、公开区域 **WGS84 DEM 高程弱先验**（$\sigma_U = 25\text{ m}$） | `cpf_stress_iq.receive()` / `receive_burst()`、`dd_pilot_ranging.pilot_delay()` / `pilot_burst_joint()`、`cpf_stress_models.solve_five()`、`cpf_stress_fgo.solve_fgo()` / `SlidingWindowFGO` |

单元测试 `test_dd_pilot_ranging.py` 以 AST 静态检查强制保证 `dd_pilot_ranging.py` 不出现 `pod / truth / truth_llh / txiq / txdd / infobits / sync` 等任何真值/同步符号。

---

## 3. 代码结构与主链路思路

### 3.1 总体两级时间尺度混合架构（v5 完整主线）

```mermaid
flowchart TD
    subgraph SRC["公开先验与星历（全链路 SHA-256 校验）"]
        CPF["A 档新鲜 ILRS CPF<br/>龄期 1.6–3.7 h（≤6 h 守卫）"]
        DEM["公开 WGS84 DEM 弱先验<br/>椭球高 h_DEM ± 25 m"]
    end

    subgraph BURST["物理层 · 突发内相干处理（5.4–10.9 ms < T_c ≈ 17 ms）"]
        IQ["接收突发 IQ 波形<br/>K=1/4/8 连续 OTFS 帧"]
        SYNC["receive_burst(): CPF 多普勒时间膨胀对齐<br/>step_rx = L(1 + r_dot/c + dh) + χ²(2K) CFAR"]
        WARP["全突发连续 CPF 载波去旋转与时间反变换"]
        JOINT["pilot_burst_joint(): 3D (K×9×5) 联合时延-多普勒 MLE<br/>嵌入帧间物理时延漂移 τ_dot = -(fs/fc)f_res<br/>输出 (τ_k, f_k) + 精确 2×2 Fisher 交叉协方差"]
        IQ --> SYNC --> WARP --> JOINT
        CPF --> SYNC
        CPF --> WARP
    end

    subgraph FGO["导航层 · 突发间非相干稀疏因子图优化（O(N) / O(W)）"]
        G["全局静态节点 g = [E, N, U, η_atm] (4维)"]
        C["时变钟差节点序列 c_k = [b_k, d_k] (2N 维)"]
        F1["时钟马尔可夫转移因子<br/>精确 IBM 逆协方差 → 块三对角 H_cc (带宽 3)"]
        F2["2×2 DD 联合观测因子<br/>接入完整交叉协方差 + Cauchy 鲁棒核"]
        F3["全局大气先验 η_atm~N(0,0.25²) + WGS84 DEM 先验"]
        SCHUR["箭头-带状 Cholesky (cholesky_banded) + 4×4 舒尔补 LM<br/>可选 SlidingWindowFGO 固定窗口 W 精确边缘化"]
        JOINT --> F2
        CPF --> F2
        DEM --> F3
        F1 --> SCHUR
        F2 --> SCHUR
        F3 --> SCHUR
        G -.-> SCHUR
        C -.-> SCHUR
    end

    SCHUR --> OUT["输出：三维坐标、钟差/钟漂、有效 σ_H 门限与 GLRT 模糊度判定"]
```

### 3.2 核心模块分层

| 层 | 主要文件 | 作用 |
|---|---|---|
| **常量与几何** | `common.py`、`light_time_geometry.py`、`interpolation.py` | 载波 `FC = 2 GHz`、采样率 `FS = 122.88 MHz`、`REF_LLH`、WGS84 `point()`、`geometry()`、193 抽头 Numba 窗化 sinc 插值 |
| **轨道与数据准备** | `orbits.py`、`demo_ephemeris_errors.py`、`prepare_*.py`、`select_*.py` | `Orbit` 三次 Hermite 样条（**禁止外推**）；历史 TLE/CPF 龄期筛选与 RTN 分解 |
| **波形与信道** | `waveform.py`、`ntn_channel.py`、`channel_configs/*.json` | OTFS 帧调制/同步；3GPP TR 38.811 NTN-TDL-C/D 多径、连续时间 SoS 25 Hz 散射衰落与 OU 相关阴影 |
| **接收机（含突发模式）** | `receiver.py`、`dd_pilot_ranging.py`、`cpf_stress_iq.py` | 单帧 `pilot_frequency()` + `pilot_delay()`（9×5 核心窗 + 25×7 外环二次峰强多径拒收）；**新增 `render_burst()` / `receive_burst()` / `pilot_burst_joint()`** 实现突发 $K$ 帧 CPF 时间膨胀对齐同步与 3D `(K×9×5)` 相干联合时延-多普勒 MLE |
| **稠密与稀疏定位解算** | `cpf_stress_models.py`、`cpf_stress_fgo.py` | `SolverConfig`、WGS84 `ecef_to_height_and_normal()`、`solve_five()`（v3 稠密 GLS）；**新增 `cpf_stress_fgo.py`** 实现纯 NumPy/SciPy $\mathcal{O}(N)$ `solve_fgo()` 与 $\mathcal{O}(W)$ 固定内存 `SlidingWindowFGO`（块三对角 Cholesky + 4×4 舒尔补 + 精确边缘化 + 完整 $2\times 2$ 观测协方差 + Cauchy/Huber 核） |
| **实验与汇总** | `run_cpf_stress.py`、`summarize_cpf_stress.py` | 支持 `--ages A`（`FRESH_CPF_MAX_AGE_H = 6.0`）、`--dem-sigma-m 25`、`--solver gls\|fgo\|fgo_sw`、`--window-size`、`--robust-kernel cauchy\|huber`、`--burst-k 1\|4\|8`、`--max-horiz-sigma-m 5000`、`--dense`、`--replay` |
| **测试与看板** | `test_cpf_stress.py`、`test_dd_pilot_ranging.py`、`test_receiver_dd_joint.py` | **34 项单元测试全部通过**（含稀疏 FGO 与稠密 GLS $<1\text{ cm}$ 严格等价性校验、大 CFO 突发相干 $+6\text{ dB}$ 增益校验、等幅多径拒判、AST 零泄漏校验）；在线监控台 `http://10.129.140.101:8508/` |

---

### 3.3 关键算法深入解析（v4 稀疏 FGO + v5 突发模式）

#### (1) 思路 4：稀疏因子图优化（`cpf_stress_fgo.py`，v4）

原版 `solve_five()` 将每个历元的钟差偏移写成 $2N\times 2N$ 稠密协方差矩阵 $\mathbf{S} = \mathbf{R} + \boldsymbol{\Sigma}_{\text{clk}}^{\text{IBM}} + \boldsymbol{\Sigma}_{\text{atm}}^{\text{rank-1}}$ 并做稠密 Cholesky 分解，时间复杂度 $\mathcal{O}(N^3)$、内存 $\mathcal{O}(N^2)$。**`cpf_stress_fgo.py`** 通过显式引入潜变量，将稠密协方差无损转化为严格稀疏的箭头-块三对角因子图：

- **状态节点设计**：
  - 全局静态节点 $\mathbf{g} = [E, N, U, \eta_{\text{atm}}]^\top \in \mathbb{R}^4$（将原秩-1 大气协方差转化为单个全局潜变量 $\eta_{\text{atm}} \sim \mathcal{N}(0, 0.25^2)$，彻底解除历元间稠密耦合）；
  - 时变时钟节点 $\mathbf{c}_k = [b_k, d_k]^\top \in \mathbb{R}^2$（$k = 0,\dots,N-1$），总维数 $4 + 2N$。
- **三类稀疏因子**：
  1. **精确 IBM 时钟马尔可夫转移因子**：相邻历元满足 $\mathbf{c}_k = \mathbf{F}_k \mathbf{c}_{k-1} + \mathbf{w}_k$，$\mathbf{F}_k = \begin{bmatrix}1 & \Delta t_k \\ 0 & 1\end{bmatrix}$，过程噪声协方差 $\mathbf{Q}_k = q_d \begin{bmatrix}\Delta t_k^3/3 & \Delta t_k^2/2 \\ \Delta t_k^2/2 & \Delta t_k\end{bmatrix}$（$q_d = 3 c^2 \sigma_{\text{ADEV}}^2 / \tau_0$），直接解析填充下带状半带宽 $b_w = 3$ 的 `ab[4, 2N]`。
  2. **完整 $2\times 2$ 联合 DD 观测因子 + Cauchy 鲁棒核**：联合帧直接接入物理层完整观测协方差 $\mathbf{R}_k = \begin{bmatrix}\sigma_{f,k}^2 + 8^2 & \text{cov}_{f,\rho,k} \\ \text{cov}_{f,\rho,k} & \sigma_{\rho,k}^2(q_k)\end{bmatrix}$ 的解析 $2\times 2$ 逆矩阵，并以归一化马氏距离平方 $s_k = \mathbf{r}_k^\top \mathbf{R}_k^{-1} \mathbf{r}_k$ 驱动 Cauchy 鲁棒核 $\rho(s) = c^2 \ln(1 + s/c^2)$（对强野值梯度趋近于零，比 Huber 更强力抑制早段 100 km 级离群伪距）。
  3. **全局大气先验 + 精确 WGS84 椭球 DEM 弱先验**：作用于全局 4 维块 $\mathbf{H}_{gg}$，同样使用 `ecef_to_height_and_normal()` 规避 54.1 km 处 −230 m 地球曲率偏差。
- **$\mathcal{O}(N)$ 箭头-带状求解器**：
  $$\begin{bmatrix}\mathbf{H}_{gg} & \mathbf{H}_{gc} \\ \mathbf{H}_{gc}^\top & \mathbf{H}_{cc}\end{bmatrix}\begin{bmatrix}\delta\mathbf{g} \\ \delta\mathbf{c}\end{bmatrix} = -\begin{bmatrix}\mathbf{b}_g \\ \mathbf{b}_c\end{bmatrix}$$
  利用 `scipy.linalg.cholesky_banded` 在 $\mathcal{O}(N)$ 时间内分解块三对角 $\mathbf{H}_{cc}$，通过 4×4 舒尔补 $\mathbf{S}_g = \mathbf{H}_{gg} - \mathbf{H}_{gc}\mathbf{H}_{cc}^{-1}\mathbf{H}_{gc}^\top$ 一步消元求得 $\delta\mathbf{g}$ 并回代 $\delta\mathbf{c}$。关键数值细节：时钟块严格线性不加 LM 阻尼，仅对 4×4 舒尔补施加尺度自适应 Marquardt 阻尼 $\lambda\max(\text{diag}(\mathbf{S}_g), 10^{-12})$；且始终保留 6 组多起点竞争与 GLRT 双峰模糊度检测。
- **$\mathcal{O}(W)$ 滑动窗口边缘化（`SlidingWindowFGO`）**：窗口长度超过 $W$（10 s 用 $W=30$，1 Hz 用 $W=60$）时，剔除最老历元中 Cauchy 权重 $w_0 < 0.25$ 的野值防止污染先验，对其余正常因子对边界变量 $\mathbf{m} = [\mathbf{g}, \mathbf{c}_1] \in \mathbb{R}^6$ 执行精确 $2\times 2$ 舒尔补边缘化，压缩为一个恒定 $6\times 6$ 高斯先验因子。
- **采样率不变门限**：以舒尔补逆矩阵提取水平 1-$\sigma$ 不确定度 $\sigma_H = \sqrt{\Sigma_{EE} + \Sigma_{NN}} \le 5000\text{ m}$ + 最小弧长 `90 s` 替代原版对采样率敏感的条件数阈值，从而统一截断早段高风险跳变、将 3D RMSE 暴降 **83%–86%**。

#### (2) 思路 3：突发内相干 + 突发间非相干混合导频体制（`cpf_stress_iq.py` + `dd_pilot_ranging.py`，v5）

每个观测历元连续发射 $K \in \{4, 8\}$ 帧 OTFS 短突发（单帧 1.358 ms，$K=4$ 总长 **5.43 ms**，$K=8$ 总长 **10.86 ms**，均小于 25 Hz 局部散射信道相干时间 $T_c \approx 0.423/f_d \approx 16.9\text{ ms}$）：

1. **突发级多普勒时间膨胀对齐同步（`receive_burst()`）**：
   - 高速 LEO 过境径向速度达 $\pm 5.7\text{ km/s}$，导致帧间到达间隔相对标称帧长 $L = 166{,}896$ 采样发生 $\pm 3.2\text{ 采样/帧}$ 的物理伸缩（$K=8$ 累计偏移 $>22\text{ 采样}$）。
   - 终端仅利用公开 A 档 CPF 径向速度 $\dot{r}_{\text{CPF}}$ 与 3 档钟漂假设 $d_h \in \{-1.2, 0, +1.2\}\times 10^{-6}$，按精确伸缩步长 $\Delta n = L(1 + \dot{r}_{\text{CPF}}/c + d_h)$ 对 $K$ 帧同步匹配滤波功率做非相干累加，并采用严格自由度为 $2K$ 的卡方分布 $\chi^2_{2K}$ CFAR 门限（$P_{\text{fa}} = 10^{-4}$），在未知大频偏下实现零遮挡误报且灵敏度下探 $+6\sim 9\text{ dB}$。
2. **突发内相干 3D `(K×9×5)` 联合时延-多普勒 MLE（`pilot_burst_joint()`）**：
   - **粗频偏 + 相干细频偏**：先在中心 $\pm 2$ 延迟行与严格保护区内部做非相干粗估计，再按精确帧间时间偏移 $\Delta t_j$ 跨 $K$ 帧相干相位对齐网格搜索与一维精修，捕获远超 $\pi$ 弧度/帧的大频偏。
   - **解析时延-多普勒耦合建模**：残余多普勒 $f_{\text{res}}$（来自 54 km 粗站址偏差 + 1 ppm 钟漂）会引起跨帧时延漂移 $\dot{\tau} = -(f_s/f_c)f_{\text{res}}$（可达 $0.2\text{ 采样/帧}$）。在 3D `(K, 9, 5)` 联合模板中以零额外自由度解析嵌入 $\tau_j = \tau_0 + \dot{\tau}\Delta t_j$，单复增益剖面求解突发中点 $(\hat{\tau}_0, \hat{f}_{\text{res}})$ 与精确 $2\times 2$ 联合 Fisher 协方差矩阵。
   - **去漂移相干质量与外环多径拒收**：先从每帧扣除移动时延直达径模板再跨帧相干平均残差，使白噪声按 $1/K$ 严格压低而不产生任何时延漂移模糊，同时保持准静态多径回波全相干可见，继续严格执行 `quality ≥ 0.70` 与 `25×7` 外环二次峰 `< 0.55` 拒判。

---

## 4. 六代演进结果目录总表

所有历史与升级实验目录独立保留、互不覆盖，基于同一套真实 GRACE-FO-1 过境与固定随机种子可严格对照：

| 阶段 | 结果目录（`results_ntn/` 下） | 核心配置 |
|---|---|---|
| **Baseline** | `cpf_stress_baseline` | 对角 WLS + 25×7 测距 (`q ≥ 0.80`) |
| **v1（GLS）** | `cpf_stress`、`cpf_stress_1hz` | 稠密 IBM 时钟 + 秩1大气 + 多普勒 IRLS + 四向多起点 |
| **v2（自由高程优化）** | `cpf_stress_opt`、`cpf_stress_1hz_opt` | 仅 A 档新鲜 CPF + 9×5 核心窗测距 + 双端 IRLS + `cond ≤ 5e4` |
| **v3（+ WGS84 DEM）** | `cpf_stress_dem`、`cpf_stress_1hz_dem`、`cpf_stress_dem_bias20` | 稠密 GLS + WGS84 DEM 弱先验 ($\sigma_U=25\text{ m}$) + GLRT 双峰门限（含 20 m SRTM 偏置验证） |
| **v4（稀疏/滑窗 FGO）** | `cpf_stress_fgo`、`cpf_stress_1hz_fgo`、`cpf_stress_fgo_sw`、`cpf_stress_1hz_fgo_sw` | **$\mathcal{O}(N)$ 稀疏 FGO** / **$\mathcal{O}(W)$ 滑窗边缘化 SW-FGO** + 完整 $2\times 2$ 观测协方差 + Cauchy 核 + $\sigma_H \le 5\text{ km}$ 门限 |
| **v5（突发 $K=4/8$ + FGO）** | `cpf_stress_burst4_fgo`、`cpf_stress_burst8_fgo` | **突发内相干（$K=4$: 5.4 ms / $K=8$: 10.9 ms）+ 突发间非相干稀疏 FGO** |

---

## 5. 全阶段定量基准结果

### 5.1 思路 4 验证：稠密 GLS（v3）vs 稀疏 FGO / 滑窗 SW-FGO（v4）

#### (a) 定位精度对比（8 次武汉过境，10 s 步长，单帧 $K=1$，A 档新鲜 CPF）

| 信道 | SNR | 定位可用率<br>(v3 GLS → **v4 FGO**) | 水平中位数<br>(v3 → **v4 FGO**) | **三维 RMSE**<br>(v3 → **v4 FGO**) | 钟差 RMSE<br>(v3 → **v4 FGO**) | SW-FGO (`W=30`) 3D RMSE |
|---|---:|---:|---:|---:|---:|---:|
| **C** | 10 dB | 90.2% → 82.2% | 265 → **237 m** | 6.99 → **1.18 km（−83%）** | 2,130 → **810 m** | **1.18 km**（与全弧一致） |
| **C** | 15 dB | 93.6% → 85.5% | 270 → **237 m** | 7.14 → **1.22 km（−83%）** | 2,126 → **877 m** | **1.22 km**（与全弧一致） |
| **D** | 10 dB | 88.6% → 81.5% | 255 → **248 m** | 9.32 → **1.28 km（−86%）** | 2,340 → **859 m** | **1.28 km**（与全弧一致） |
| **D** | 15 dB | 92.6% → 85.2% | 268 → **231 m** | 7.66 → **1.33 km（−83%）** | 2,190 → **977 m** | **1.33 km**（与全弧一致） |

- **1 Hz 加密过境（15 dB TDL-C）**：`2025-04-20`（21.4°）水平中位数由 v3 `185 m` 进一步收紧至 **`156 m`（全弧 FGO）/ `155 m`（滑窗 `W=60`）**；`2024-09-24`（82.1° 天顶）稳定在 **`709 m`**（无镜像跳变）。

#### (b) 复杂度与内存实测（服务器实测 `N = 30..480` 历元，全弧 360 s 跨度）

| 历元数 $N$ | 稠密 GLS $\mathcal{O}(N^3)$<br>耗时 / 峰值内存 | 全弧稀疏 FGO $\mathcal{O}(N)$<br>冷启动(6起点) / 热追踪 / 内存 | 滑窗 SW-FGO (`W=30`)<br>峰值内存（恒定） | 追踪提速 / 内存压缩 |
|---:|---:|---:|---:|---:|
| 30 | 17.32 ms / 56.2 KB | 5.86 ms / **1.18 ms** / 7.5 KB | **7.5 KB** | **14.7×** / 7.5× |
| 60 | 16.31 ms / 225.0 KB | 7.09 ms / **0.94 ms** / 15.0 KB | **7.5 KB** | **17.3×** / 30× |
| 120 | 20.59 ms / 900.0 KB | 9.74 ms / **0.92 ms** / 30.0 KB | **7.5 KB** | **22.5×** / 120× |
| 240 | 35.91 ms / 3,600.0 KB | 17.23 ms / **1.12 ms** / 60.0 KB | **7.5 KB** | **31.9×** / 480× |
| **480** | **90.62 ms / 14.4 MB** | **36.32 ms** / 12.1 ms / **120 KB** | **7.5 KB 恒定** | **120×（全弧）/ 1,920×（滑窗）省内存** |

---

### 5.2 思路 3 验证：单帧（$K=1$）vs 突发 $K=4$（5.4 ms）vs 突发 $K=8$（10.9 ms）+ 稀疏 FGO

8 次武汉过境、10 s 步长、A 档新鲜 CPF、全信噪比（$-5/0/5/10/15\text{ dB}$），**全部配置遮挡误报均为 `0`**：

| 信道 | SNR | 联合测距可用率<br>($K=1 \to K=4 \to \mathbf{K=8}$) | 伪距 RMSE (cm)<br>($K=1 \to K=4 \to \mathbf{K=8}$) | 多普勒 RMSE (Hz)<br>($K=1 \to K=4 \to \mathbf{K=8}$) | 定位可用率<br>($K=1 \to K=4 \to \mathbf{K=8}$) | 水平中位数 (m)<br>($K=1 \to K=4 \to \mathbf{K=8}$) | 三维 RMSE (m)<br>($K=1 \to K=4 \to \mathbf{K=8}$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **C** | **−5 dB** | 0.6% → 10.0% → **24.1%（40×）** | 4.5 → 17.8 → **12.6** | 76.5 → 23.5 → **19.8** | **0.0% → 55.6% → 70.4%** | — → 308 → **273 m** | — → 22,491 → **1,654 m** |
| **C** | **0 dB** | 7.2% → 33.5% → **57.3%（8.0×）** | 11.0 → 13.0 → **10.9** | 46.0 → 17.9 → **9.2（5.0×）** | 44.1% → 74.7% → **81.1%** | 661 → 262 → **235 m** | 970 → 2,740 → **855 m** |
| **C** | **5 dB** | 27.5% → 71.9% → **81.1%** | 11.7 → 10.6 → **9.2** | 30.5 → 11.6 → **8.3** | 74.7% → 84.2% → **85.9%** | 302 → 248 → **241 m** | 3,198 → 1,398 → **1,208 m** |
| **C** | **10 dB** | 63.9% → 89.4% → **92.6%** | 11.3 → 8.1 → **7.2** | 21.5 → 8.2 → **7.1** | 82.2% → 85.9% → **86.5%** | 237 → 252 → **238 m** | 1,184 → 1,216 → **1,197 m** |
| **C** | **15 dB** | 88.8% → 95.4% → **96.0%** | 9.0 → 6.4 → **5.4** | 16.5 → **6.2** → 6.6 | 85.5% → 86.5% → **86.9%** | 237 → 238 → **237 m** | 1,219 → 1,205 → **1,235 m** |
| **D** | **−5 dB** | 0.6% → 6.9% → **19.5%（32×）** | 6.1 → 19.7 → **13.5** | 58.4 → 26.0 → **19.6** | **0.0% → 50.5% → 67.3%** | — → 332 → **284 m** | — → 23,381 → **812 m** |
| **D** | **0 dB** | 4.9% → 27.2% → **49.6%（10×）** | 13.3 → 13.5 → **12.6** | 45.8 → 17.9 → **10.3（4.4×）** | 42.4% → 74.4% → **79.1%** | 1,147 → 262 → **240 m** | 49,030 → 19,423 → **806 m（−98.4%）** |
| **D** | **5 dB** | 20.6% → 63.6% → **75.9%** | 12.0 → 11.7 → **10.9** | 30.2 → 11.3 → **10.0** | 71.7% → 83.8% → **85.9%** | 315 → 240 → **239 m** | 1,474 → 1,620 → **1,337 m** |
| **D** | **10 dB** | 53.0% → 81.1% → **87.1%** | 11.4 → 10.0 → **8.6** | 21.6 → 7.9 → **7.1** | 81.5% → 85.9% → **86.5%** | 248 → 243 → **246 m** | 1,279 → 1,287 → **1,331 m** |
| **D** | **15 dB** | 75.6% → 86.8% → **92.0%** | 10.4 → 8.6 → **7.7** | 16.0 → 5.5 → **3.6（4.4×）** | 85.2% → 86.5% → **86.5%** | 231 → 251 → **244 m** | 1,329 → 1,313 → **1,309 m** |

**深度物理洞察（非常适合论文 Discussion 章节）**：
1. **低功耗门限实打实下探 $+6\sim 9\text{ dB}$**：在 $-5\text{ dB}$ 下单帧完全中断（`0.0%`），而 $K=8$ 恢复到 **`67.3%–70.4%`** 可用率且实现 **`273–284 m`** 水平定位；在 $0\text{ dB}$ 下即触及 **`235–240 m`** 精度天花板——相当于以**低 15 dB 的终端接收功率**获得了原单帧 15 dB 的定位精度。
2. **高信噪比物理天花板揭示**：10–15 dB 时，$K=8$ 将多普勒噪声压低至 `3.6–6.6 Hz`、伪距噪声压低至 `5.4–7.7 cm`，但水平中位数稳定在 **`~235–245 m`**。这从实验上严格证实高信噪比下剩余误差已由 **消费级晶振随机游走（`ADEV=2e-10`）× 单星几何 + DEM ±25 m** 决定，热噪声不再是瓶颈。
3. **相干时间权衡（$T_{\text{burst}}$ vs $T_c$）**：在强 LOS 的 TDL-D 15 dB 下，多普勒 RMSE 随 $K$ 单调降至 **`3.6 Hz`**；而在漫散射占比更高的 TDL-C 15 dB 下，$K=8$（10.86 ms 接近 $T_c \approx 16.9\text{ ms}$）的漫散射时变效应略微显现（`6.2 Hz → 6.6 Hz`），表明工程上 $K=4\sim 8$ 正好处于“最大相干增益”与“信道相干时间约束”的帕累托最优区间。

---

## 6. 复现与监控台命令

```bash
cd /workspace/gracefo1_otfs_doppler_localization_v1
py=/workspace/swarmc_otfs_doppler_localization_v2/.venv/bin/python

# 1. 全套 34 项单元测试（含 FGO 等价性、突发相干增益、多径拒判、防真值泄漏 AST 审计）
"$py" -m pytest -q test_cpf_stress.py test_dd_pilot_ranging.py test_receiver_dd_joint.py

# 2. v4：稀疏 FGO 与滑窗边缘化 SW-FGO（10 s 8 过境 + 1 Hz 加密过境）
"$py" run_cpf_stress.py --replay --ages A --step 10 --solver fgo --robust-kernel cauchy --dem-sigma-m 25 --max-horiz-sigma-m 5000 --out-dir results_ntn/cpf_stress_fgo
"$py" run_cpf_stress.py --replay --ages A --step 10 --solver fgo_sw --window-size 30 --robust-kernel cauchy --dem-sigma-m 25 --max-horiz-sigma-m 5000 --out-dir results_ntn/cpf_stress_fgo_sw
"$py" run_cpf_stress.py --replay --dense --step 1 --date 2025-04-20 --solver fgo --robust-kernel cauchy --dem-sigma-m 25 --max-horiz-sigma-m 5000 --out-dir results_ntn/cpf_stress_1hz_fgo
"$py" run_cpf_stress.py --replay --dense --step 1 --date 2025-04-20 --solver fgo_sw --window-size 60 --robust-kernel cauchy --dem-sigma-m 25 --max-horiz-sigma-m 5000 --out-dir results_ntn/cpf_stress_1hz_fgo_sw

# 3. v5：突发内相干 (K=4 / K=8) + 突发间非相干稀疏 FGO（8 过境全 SNR）
"$py" run_cpf_stress.py --ages A --burst-k 4 --workers 24 --step 10 --solver fgo --robust-kernel cauchy --dem-sigma-m 25 --max-horiz-sigma-m 5000 --out-dir results_ntn/cpf_stress_burst4_fgo
"$py" run_cpf_stress.py --ages A --burst-k 8 --workers 24 --step 10 --solver fgo --robust-kernel cauchy --dem-sigma-m 25 --max-horiz-sigma-m 5000 --out-dir results_ntn/cpf_stress_burst8_fgo
"$py" summarize_cpf_stress.py --dir results_ntn/cpf_stress_burst8_fgo

# 4. 刷新并查看实时监控台（http://10.129.140.101:8508/）
"$py" export_dashboard_data.py
```
