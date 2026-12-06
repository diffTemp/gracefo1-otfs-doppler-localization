# 更新日志（CHANGELOG）

## [2026-12-06] — 连续 $K$ 帧 OTFS 突发封装消融与 $K \in \{1, 4, 8, 16, 32\}$ 选型完整论证

本次更新在不修改任何既有核心仿真文件（`cpf_stress_iq.py`、`dd_pilot_ranging.py`、`run_fine_sweep.py`、`results_ntn/fine_sweep_1db_5s/`）的前提下，新增三套独立物理层与端到端消融实验模块（共 11 个 Python 脚本、3 份数据驱动中文报告、6 张 300 DPI 中文结果图及对应 `summary.json`）。所有接收端算法均严格保持**零真值泄漏**（仅输入公开 CPF 星历与接收 IQ）。

---

### 一、突发物理层等能量 / 等时长消融（$K = 1 / 4 / 8$）

- **新增代码**：
  - `burst_ablation.py`：实现线性共享信道 `render_slot_bank`（消除独立切分接收时的跨帧同步串扰）、零真值 CPF 中心对齐与 IVW 融合（`align_obs_to_center_cpf` / `fuse_split_observations`）、稀疏步进突发接收（`stride=2`）、以及无损线性同步预计算加速（`precompute_sync_corr_bank` + `receive_fast`）。
  - `test_burst_ablation.py`：8 项单元测试（连同 `test_cpf_stress.py` 共 **21/21 通过**），验证线性叠加误差 `< 1e-4`、CPF 中心对齐 `< 0.1 Hz / < 1 mm`、快慢接收机逐比特等价。
  - `run_burst_ablation.py` / `generate_burst_ablation_report.py`：8 次真实 GRACE-FO-1 武汉过境（NTN-TDL-C/D，10 s 步长，349 个非遮挡帧 + 4 个遮挡窗）与 100% 数据驱动中文绘图脚本。
- **核心结论**：
  - **等总能量（`SNR_tot = 0..21 dB`）**：在 `NTN-TDL-C` `Pd = 80%` 处，非相干合并损耗为 `K=4: +0.90 dB`、`K=8: +2.11 dB`（证明连续多帧面向峰功受限的星载功放）；纯时间孔径带来 `2.6–2.7×` 多普勒 RMSE 压缩；稀疏 `stride=2` 出现栅瓣卷绕毛刺，验证连续 `stride=1` 的必要性；测距误差在 +21 dB 下服从能量守恒收敛至 `6–9 cm`。
  - **等时长（$8 T_f = 10.87\text{ ms}$）+ 等总能量 + 等峰值功率**：在 `-6 dB` 下联合测距可用率从 `8×(K=1)` 的 `1.1%` 跃升 `17×` 至 `1×(K=8)` 的 `18.9%`；在 `0 dB` 下多普勒 RMSE 从 `48.5 Hz` 压低 `5.3×` 至 `9.2 Hz`；所有模式遮挡窗 CFAR 虚警率为 `0/4`。
- **报告与图表**：
  - [`results_ntn/burst_ablation/ablation_report_zh.md`](results_ntn/burst_ablation/ablation_report_zh.md)
  - [`results_ntn/burst_ablation/figures_zh/fig_ablation1_equal_energy_zh.png`](results_ntn/burst_ablation/figures_zh/fig_ablation1_equal_energy_zh.png)
  - [`results_ntn/burst_ablation/figures_zh/fig_ablation2_equal_duration_zh.png`](results_ntn/burst_ablation/figures_zh/fig_ablation2_equal_duration_zh.png)

---

### 二、突发长度选型核心实验（$K \in \{1, 4, 8, 16, 32\}$：实验一 + 实验二 + 实验四 FGO 帕累托）

- **新增代码**：
  - `k_selection_ablation.py`：扩展 32 帧长突发 `render_slot_bank_ext`（含退行弧段防越界填充与静态 `AWGN` 对照）、`float32` 零分配同步搜索、`O(K)` 自适应同步漂移假设 + 零真值距离单元走动预补偿 `inverse_rcmc`（使 `K=16/32` 在 4.5 kHz 残余多普勒 / 11.7 采样点走动下实现 `< 0.12 Hz / < 2.1 cm` 零偏公平评测）、精确窗口切片 `_sample_window`（消除 3.07 GB 内存总线拷贝瓶颈），以及单线程真实 `fftconvolve + pilot_burst_joint` 耗时与 `tracemalloc` 峰值内存基准 `benchmark_receiver_cost`。
  - `test_k_selection_ablation.py`：5 项单元测试（连同 `test_burst_ablation.py` 共 **13/13 通过**）。
  - `run_k_selection_ablation.py` / `generate_k_selection_report.py`：8 次真实过境（波形 `frame(120)`，NTN-TDL-C/D + AWGN 静态参考，共 784 条端到端 `solve_fgo` 轨迹）。
- **核心结论（为什么 $K=8$ 是唯一帕累托拐点）**：
  - **下界证伪（为什么不选 $K=4$）**：`TDL-C 0 dB` 下 `K=4 -> K=8` 使联合可用率从 `34.7% -> 55.9%`、多普勒 RMSE 从 `23.15 -> 9.29 Hz`；`-3 dB` 下 FGO 水平中位数误差从 `276.7 -> 237.7 m`；`TDL-D -6 dB` 下 FGO 可用率从 `34.0% -> 53.5%`（+19.5%）。
  - **距离单元走动（RCM）边界**：在 53.8 km 粗定位先验下，标准接收机（无 RCMC）的 `k32_std` 在 +15 dB 联合可用率暴跌至 `54.4%`、FGO 中位数误差恶化至 `487.9 m`（`0 dB` 达 `703.7 m`），而 `K=8`（走动 $\le 2.63$ 采样点）无需 RCMC 即可稳定工作。
  - **等时长 32 帧（`43.46 ms`）高 SNR 退相干反弹**：+15 dB 下 `1×(K=32+RCMC)` 的多普勒 RMSE（TDL-C `1.92 Hz` / TDL-D `1.61 Hz`）反向劣化于 `2×(K=16+RCMC)`（`1.52 / 1.31 Hz`）。
  - **端到端定位平台期 + 系统代价爆炸**：即便公平加入 RCMC，+15 dB 下 `K=8 / K=16+RCMC / K=32+RCMC` 的 FGO 水平中位数误差均锁死在 `233.2 / 239.5 / 232.7 m`（受限于公开 CPF 星历与大气残差），但空口时长从 `10.87 ms`（契合 5G-NR 10 ms 帧长）膨胀至 `21.73 / 43.46 ms`（2× / 4×）、同步假设数从 `3` 档增至 `11 / 21` 档、峰值内存从 `125.3 MiB` 增至 `237.4 / 461.5 MiB`、单历元实测 CPU 耗时从 `227.4 ms` 飙升至 `422.3 ms`（1.9×）与 `866.8 ms`（3.8×）。
- **报告与图表**：
  - [`results_ntn/k_selection_ablation/k_selection_report_zh.md`](results_ntn/k_selection_ablation/k_selection_report_zh.md)
  - [`results_ntn/k_selection_ablation/figures_zh/fig_k_exp1_scaling_zh.png`](results_ntn/k_selection_ablation/figures_zh/fig_k_exp1_scaling_zh.png)
  - [`results_ntn/k_selection_ablation/figures_zh/fig_k_exp2_dur32_zh.png`](results_ntn/k_selection_ablation/figures_zh/fig_k_exp2_dur32_zh.png)
  - [`results_ntn/k_selection_ablation/figures_zh/fig_k_exp4_fgo_pareto_zh.png`](results_ntn/k_selection_ablation/figures_zh/fig_k_exp4_fgo_pareto_zh.png)

---

### 三、实验三：三大物理边界机理归因（`WORKERS = 24` 高并发）

- **新增代码**：
  - `run_k_boundary_exp3.py` / `test_k_boundary_exp3.py`（**8/8 通过**） / `generate_k_boundary_exp3_report.py`：在 `NTN-TDL-C` 上并行运行 21,108 条观测样本（耗时 `917.2 s`）。
- **核心结论**：
  - **实验 3A（信道动态性 `local_doppler_hz = 0..100 Hz`）**：揭示强 LOS 莱斯信道（$K_{\text{Rice}} \approx 10.2\text{ dB}$）下的散射径共振峰规律——在 `15–25 Hz` 典型 NTN 散射区，`1×(K=32)` 因跨越约 1 个衰落周期出现误差反弹（`1.73–1.74 Hz` > `2×K16` 的 `1.38–1.48 Hz` 与 `4×K8` 的 `1.59–1.61 Hz`）；当 `f_d,local = 50–100 Hz` 时，`K=32` 跨越 2–4 个周期反而窄带滤除了零均值散射径，而 `K=8` 进入共振区。
  - **实验 3B（冷启动站-参考点基线 `10 / 53.8 / 90 km` 与仰角压力）**：基线扩至 `90 km`（最大残余多普勒 `6879 Hz`）时，无 RCMC 的 `k32_std` 可用率暴跌至 `39.1%`（低仰角过境仅 `37.5%` / `20.00 Hz`），而 `K=8` 仍保持 `88.5%`（`10–53.8 km` 达 `98.9–100%`）；若强行适配 `90 km` 基线，`K=16 / K=32` 分别需要 `15 / 31` 档同步漂移假设。
  - **实验 3C（等总能量非相干合并损耗延伸至 $K=32$）**：在 `Pd = 80%` 下，同采用 RCMC 适配时 `K=16_adapt (+1.08 dB) -> K=32_adapt (+2.26 dB)` 额外付出 `+1.18 dB` 合并损耗；标准 3 档同步的 `K=8` 在 `53.8 km` 基线下总门限损耗为 `+2.39 dB`。
- **报告与图表**：
  - [`results_ntn/k_boundary_exp3/exp3_boundary_report_zh.md`](results_ntn/k_boundary_exp3/exp3_boundary_report_zh.md)
  - [`results_ntn/k_boundary_exp3/figures_zh/fig_k_exp3_boundaries_zh.png`](results_ntn/k_boundary_exp3/figures_zh/fig_k_exp3_boundaries_zh.png)

---

## [前期记录] — 1 dB 精细化仿真与 SW-FGO 复杂度基准（commit `4c2ceef`）

- 完成 1 dB SNR 步进（`-6..+15 dB`）、5 s 过境步长、2 s 加密收敛及 31 点真实内存/耗时复杂度基准，产出 [`results_ntn/fine_sweep_1db_5s/generated_report.md`](results_ntn/fine_sweep_1db_5s/generated_report.md) 及 4 张高清中文图。

