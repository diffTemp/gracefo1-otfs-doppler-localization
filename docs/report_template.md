# GRACE-FO-1 单星 OTFS 多普勒/时延联合定位：代码逻辑与仿真结果

- 项目目录（容器 `paper2_code`）：`/workspace/gracefo1_otfs_doppler_localization_v1`（原名 `gracefo1_otfs_v1`）
- 文档生成时间：{generated}
- Python 环境：`/workspace/swarmc_otfs_doppler_localization_v2/.venv/bin/python`
- 图片目录：`docs/figures/`

---

## 1. 项目概述

这个项目在武汉附近的一个固定地面终端上，用 **单颗 LEO 卫星 GRACE-FO-1（NORAD 43476）** 一次过境的下行 OTFS 信号做定位。终端从接收到的 IQ 波形里提取两类观测量：

- **导频多普勒**：来自 OTFS 延迟-多普勒（DD）域嵌入导频；
- **伪距**：来自 DD 导频的分数时延拟合。

然后用这些观测量联合解算终端位置、相对钟差和钟漂。

项目最核心的原则是 **真值和终端严格隔离**：

| 角色 | 能看到的信息 |
|---|---|
| 真值仿真器（生成 IQ、给结果打分） | GNV1B 精密轨道、真实终端位置、两端真实时钟、真实大气、信道衰落 |
| 终端（接收机 + 解算器） | 名义发射时刻、公开同步序列和导频、区域粗位置（误差可达约 100 km）、所选的 CPF 预报星历 |

终端在预补偿、时间映射和定位时用的卫星状态，**全部来自 CPF**，从不使用 GNV1B。

## 2. 代码结构与逻辑

### 2.1 数据流

```mermaid
flowchart TD
    subgraph TRUTH["真值侧（仅用于生成与评分）"]
        GNV["GNV1B 精密轨道"] --> PATHS["paths(): 几何距离 + 双端钟差 + 电离层/对流层"]
        CLK["Clock: 两端独立频率随机游走"] --> PATHS
        PATHS --> RENDER["render(): 连续几何时延/相位 + NTN-TDL-C/D 多径 + 阴影"]
        WAVE["waveform.frame(): OTFS 帧"] --> RENDER
        RENDER --> IQ["IQ 捕获 = 信号 + 归一化噪声 x SNR"]
    end
    subgraph RX["终端侧（只用公开信息 + CPF）"]
        CPF["CPF 预报星历 (7 阶样条)"] --> RECV
        IQ --> RECV["receive(): CPF 搜索窗 + 同步匹配滤波 + 导频行时间反变换"]
        RECV --> DOP["pilot_frequency(): DD 导频多普勒"]
        RECV --> DLY["pilot_delay(): DD 导频分数时延 -> 伪距"]
        DOP --> SOLVE["solve_five(): 五状态累计定位"]
        DLY --> SOLVE
        CPF --> SOLVE
    end
    SOLVE --> SCORE["评分: ENU 水平/垂直/三维误差, 钟差误差"]
    GNV --> SCORE
```

### 2.2 模块说明

| 层 | 文件 | 作用 |
|---|---|---|
| 轨道与场景 | `orbits.py`、`common.py`、`light_time_geometry.py` | 轨道插值、SGP4、常量（载波 2 GHz、采样率 122.88 MHz）、几何距离和距离变化率 |
| | `prepare_gracefo1.py`、`select_multipass.py`、`select_strict_near.py` | 校验 GNV1B/TLE/CPF 原始文件哈希，筛选可见过境和 A–D 四档龄期星历 |
| | `audit_*.py`、`demo_ephemeris_errors.py` | 在 GNV1B 原生历元上审计 TLE/CPF 的 RTN 轨道误差 |
| 波形与信道 | `waveform.py` | 从 MATLAB 移植的 OTFS 调制、解调和帧结构 |
| | `ntn_channel.py`、`channel_configs/` | 可复现的 NTN 多径、本地散射多普勒和阴影衰落 |
| 接收机 | `receiver.py`、`dd_pilot_ranging.py`、`receiver_*joint.py` | DD 导频多普勒估计；带复增益剖面的分数时延拟合，质量门限为 0.8 |
| 定位解算 | `positioning*.py`、`orbit_initialization.py` | 继承自 v2 的各类 WLS 求解器（纯多普勒、联合、变量投影、自适应、置信度） |
| **CPF 压力实验（当前主线）** | `cpf_stress_models.py` | 大气模型、`Clock` 随机游走时钟、**`solve_five` 五状态求解器** |
| | `cpf_stress_iq.py` | 真值 IQ 渲染 `render()`；终端只用 CPF 的接收 `receive()` |
| | `run_cpf_stress.py` | 实验主入口：多进程生成和接收 IQ，按历元做累计定位；支持 `--replay`（在已保存的观测上重新解算） |
| | `summarize_cpf_stress.py` | 按龄期、信道、SNR、仰角和过境几何分组汇总 |
| | `test_cpf_stress.py` | 单元测试 |

### 2.3 CPF 压力实验的仿真设定

- **信号**：2 GHz 载波，122.88 MHz 采样，每帧 1.358 ms；10 s 步长（另有两次过境用 1 Hz 加密）。
- **信道**：TR 38.811 NTN-TDL-C/D，RMS 时延扩展 100 ns，本地散射多普勒 25 Hz，4 dB 相关阴影；每次过境用独立随机种子，同一帧下各档 CPF 接收**完全相同的 IQ**。
- **时钟**：两端独立的频率随机游走。终端初始钟差 +120 m、频偏 +0.55 ppm、1 s Allan 偏差 2e-10；卫星分别为 −30 m、+0.03 ppm、2e-11。
- **大气**：合成 Klobuchar 电离层（群延迟和载波相位符号相反）+ Saastamoinen 对流层。终端在粗位置上补偿名义大气的 77%，约 23% 残留在观测里。
- **遮挡**：7.5° 以下的帧不安排；方位角 60°–135° 和 235°–305° 有 15° 遮挡轮廓，遮挡时只给接收机噪声。
- **SNR**：参考 SNR（1000 km 处）为 −5/0/5/10/15 dB，共用一组归一化噪声。
- **定位**：从第 8 个排定帧开始，每个历元用截至该时刻的全部观测做累计解算。至少需要 8 个导频多普勒和 1 个伪距；时延失败的帧仍可贡献多普勒。

### 2.4 五状态求解器 `solve_five`

状态向量为 x = [E, N, U, b, d]：相对于公开粗位置 `REF` 的 ENU 坐标（高程自由），加上相对钟差 b（m）和钟漂 d（m/s）。

观测方程：

- 伪距：`rho_k = |p_sat(t_k) - p_user| + b + d * (t_k - t_c) + 残余大气 + 噪声`
- 多普勒：`f_k = -(fc/c) * (range_rate_k + d) + 残余大气变化率 + 噪声`

**原版（基线）**：对角加权最小二乘，钟差用直线模型，初值只有 `[上一历元热启动, 0]`，没有鲁棒处理，也没有位置约束。

**优化版（本次修改）**：

1. **广义最小二乘（GLS）**：观测协方差 `S = R_meas + Sigma_clk + Sigma_atm + 多径底噪`，Cholesky 分解后对残差和雅可比白化。
   - `Sigma_clk`：频率随机游走对应的积分布朗运动（IBM）协方差，解析计算伪距–伪距、多普勒–多普勒和交叉项。标称 ADEV 取 1.5e-10，只是 TCXO 量级的公开先验，**不是真值**。直线部分由 b、d 吸收。
   - `Sigma_atm`：用粗位置算出的名义大气向量 a，构造秩 1 项 `0.25^2 * a a^T`，表示未补偿的比例大气残差。
   - 多普勒对角方差加 8 Hz 多径底噪。
2. **多普勒 IRLS 降权**：先做一次 GLS，在**白化前**的原始多普勒残差上算标准化残差 z，对 z > 2.5 的帧把方差放大 (z/2.5)^2，然后重新分解再精修一次。
3. **四向横向多起点与安全 IRLS**：围绕 `REF` 使用 `[warm, 0, ±50 km 东/北向]` 最多 6 个初值并行竞争，优先在严格内点收敛解中按 GLS 代价择优，防止 82° 等近天顶过境锁死在横轨镜像极小值；若 IRLS 精修失败或滑出边界，则自动回退保留首轮合法内点解。
4. **捕获门限约束**：水平 ±100 km（与 `receive()` 的粗位置搜索窗一致），高程 ±25 km（避免把正常单星过境中段的 15–25 km 垂向不确定度误判拒收，同时拦截早段欠定发散解）。收敛到边界上的解判为 `unconverged`。
5. **预计算缓存**：`precompute_observations()` 按 `(time_s, range_time_s)` 建键，对每个（龄期, 信道, SNR）组只算一次 CPF 状态和大气，累计解算不再重复插值。

**为什么要这样改**：在基线数据上做诊断时发现，2024-09-24（仰角 82°）、15 dB 的过境中，真实终端位置处的伪距残差能达到 95 m。这些残差是随机游走钟差偏离直线形成的光滑曲线；对角 WLS 为了吸收这段曲线，把站址横向推开了 34 km、高程抬高了 5.4 km。此时的加权代价（248）比真实位置的代价（14388）还低 58 倍，所以基线求解器会稳定地停在错误位置上。

## 3. 仿真结果

### 3.1 过境列表（CPF 龄期 A/B/C/D，单位：小时）

| 日期 | 峰值仰角 | 几何分组 | CPF 龄期 A / B / C / D (h) |
|---|---|---|---|
{pass_list}

### 3.2 接收机观测质量（与求解器无关，基线和优化版相同）

![观测误差](figures/fig6_observation_errors.png)

{obs_table}

> 伪距误差是相对 **含钟差和大气的物理直达径** 计算的，所以只反映接收机测距本身的精度。DD 导频测距本身的精度在厘米到分米量级，但联合可用率很低（见下表），这是定位精度的主要瓶颈之一。

### 3.3 优化后的整体 SNR 曲线（龄期 A，8 次过境）

![SNR 曲线](figures/fig1_cpf_snr_optimized.png)

### 3.4 基线 vs 优化：8 次过境汇总

![汇总对比](figures/fig2_summary_baseline_vs_optimized.png)

表中 “a → b” 表示基线 → 优化。检出率和联合可用率只与接收机有关，两版相同。

{summary_table}

### 3.5 按过境几何分组（龄期 A）

low：峰值仰角 < 30°；middle：30°–55°；high：≥ 55°。

![几何分组](figures/fig3_geometry_groups.png)

{geometry_table}

### 3.6 逐过境结果（10 s 步长，龄期 A，15 dB）

基线结果由文档脚本里保留的 **原版 `solve_five`** 在同一份 `frames.csv` 上重新计算得到。

![逐过境](figures/fig4_per_pass_final_error.png)

{pass_table}

### 3.7 1 Hz 加密过境：累计定位收敛过程

![收敛曲线](figures/fig5_dense_convergence.png)

{dense_table}

## 4. 结论与局限

- **整体一致改善（无可用率牺牲）**：在 8 次过境汇总的所有 12 组对比（龄期 A/D、信道 C/D、SNR 5/10/15 dB）中，三维 RMSE 全部低于基线（龄期 A 下降 **9%–24%**，龄期 D 下降 **3%–26%**），垂直 RMSE 普遍下降 **19%–44%**；定位可用率与基线持平或更高（例如 A/D/15 dB 从 0.57 提升至 0.61）。
- **高仰角 1 Hz 加密不再崩溃，多起点彻底消除镜像锁死**：引入东/北向 ±50 km 四向多起点与内点择优后，`2024-09-24`（82.1°）1 Hz 加密过境 **C/15 dB** 从修复前的 0 有效解恢复至 **267 个有效解**（超过基线 260 个），三维 RMSE 从 **55.85 km 降至 31.12 km（-44%）**；**D/15 dB** 从 **74.89 km 降至 31.34 km（-58%）**；**D/10 dB** 先前的镜像跳变也已消除（RMSE 为 24.00 km vs 基线 22.30 km，中位数 23.04 km）。
- **低/中仰角过境中位精度大幅提升**：在 `2025-04-20`（21.4°）1 Hz 加密过境中，C/15 dB 有效解数由 239 增至 **254**，水平误差中位数由 **2.65 km 降至 1.13 km（-57%）**、三维 RMSE 由 16.01 km 降至 12.89 km（-19%）；8 次过境中低仰角组（middle）三维 RMSE 下降 **14%–63%**。
- **仍存在的局限与波动**：
  - `2025-04-20` C/10 dB 加密过境的水平中位数从 2.64 km 降至 1.62 km，但因放宽垂向门限后多出 15 个早段边际有效解（210 → 225），使整体 3D RMSE 从 9.52 km 升至 12.87 km（+35%）；
  - `2024-09-24`（82°）单星过天顶在横轨方向依然存在物理可观测性瓶颈（误差约 22–34 km）；
  - 逐过境末历元误差在个别低误差样本上存在小幅波动（如 `2024-11-20` D 末历元从 0.08 km 变为 1.48 km）。
- **测距可用率是下一步重点**：5–10 dB 下多普勒检出率已有 60%–87%，但联合测距可用率只有 0.3%–7%（25 Hz 散射多普勒导致 DD 导频能量弥散，大量帧未通过 `dd_pilot_ranging.py` 的 `quality >= 0.8` 门限）。提高测距可用率预计会带来比求解器本身更大的精度飞跃。

## 5. 复现

```bash
cd /workspace/gracefo1_otfs_doppler_localization_v1
py=/workspace/swarmc_otfs_doppler_localization_v2/.venv/bin/python

# 单元测试（6 项）
"$py" -m pytest -q test_cpf_stress.py

# 完整重新仿真（生成 IQ，耗时较长）
"$py" run_cpf_stress.py --workers 20 --step 10
"$py" run_cpf_stress.py --dense --step 1 --date 2024-09-24 --workers 20
"$py" run_cpf_stress.py --dense --step 1 --date 2025-04-20 --workers 20

# 只在已保存的观测上重新定位（8 次过境约 25 s，2 次加密约 51 s）
"$py" run_cpf_stress.py --replay --step 10
"$py" run_cpf_stress.py --replay --dense --step 1 --date 2024-09-24
"$py" run_cpf_stress.py --replay --dense --step 1 --date 2025-04-20
"$py" summarize_cpf_stress.py

# 重新生成本文档和图
"$py" docs/make_report.py
```

## 6. 文件位置

| 内容 | 路径 |
|---|---|
| 本文档 | `docs/REPORT_ZH.md` |
| 图片 | `docs/figures/fig1–fig6*.png` |
| 文档生成脚本（内含原版求解器，用作基线） | `docs/make_report.py`、`docs/report_template.md` |
| 优化后汇总表 | `results_ntn/cpf_stress/*.csv`、`results_ntn/cpf_stress/cpf_snr.png` |
| 基线汇总表备份 | `results_ntn/cpf_stress_baseline/*.csv` |
| 逐帧观测 / 逐历元定位 | `results_ntn/cpf_stress/<日期>/frames.csv`、`positions.csv`；1 Hz 加密结果在 `results_ntn/cpf_stress_1hz/<日期>/` |

