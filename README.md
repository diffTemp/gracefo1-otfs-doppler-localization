# GRACE-FO-1 单星 OTFS 联合定位仿真项目

基于 GRACE-FO-1 真实过境星历（CPF / POD）与 3GPP NTN-TDL-C/D 信道模型的单星 OTFS 多普勒与伪距联合定位仿真与稀疏因子图优化（FGO / SW-FGO）项目。

## 最终结果与文档

- **更新日志（2026-12-06 消融与选型 + 2026-12-07 星历误差下界完整记录）**：[`CHANGELOG.md`](CHANGELOG.md)
- **精细化主仿真报告（含 4 张高清中文图）**：[`results_ntn/fine_sweep_1db_5s/generated_report.md`](results_ntn/fine_sweep_1db_5s/generated_report.md)
- **物理层等能量 / 等时长突发消融报告（$K=1/4/8$，含 2 张中文图）**：[`results_ntn/burst_ablation/ablation_report_zh.md`](results_ntn/burst_ablation/ablation_report_zh.md)
- **突发帧数选型核心实验报告（$K=1/4/8/16/32$ + FGO 帕累托，含 3 张中文图）**：[`results_ntn/k_selection_ablation/k_selection_report_zh.md`](results_ntn/k_selection_ablation/k_selection_report_zh.md)
- **实验三：物理边界机理归因报告（信道动态性 / 基线走动 / 非相干合并损耗，含 1 张中文图）**：[`results_ntn/k_boundary_exp3/exp3_boundary_report_zh.md`](results_ntn/k_boundary_exp3/exp3_boundary_report_zh.md)
- **星历误差与定位下界实验报告（CPF vs POD 误差预算 / RTN 灵敏度 / 端到端收敛，含 3 张中文图）**：[`results_ntn/ephemeris_lower_bound/ephemeris_lower_bound_report_zh.md`](results_ntn/ephemeris_lower_bound/ephemeris_lower_bound_report_zh.md)
- **代码架构解读**：[`docs/CODE_INTERPRETATION_ZH.md`](docs/CODE_INTERPRETATION_ZH.md)
- **前期完整实验报告**：[`docs/REPORT_ZH.md`](docs/REPORT_ZH.md)

## 目录结构

- `*.py`：波形、NTN 信道、CPF 压力测试 IQ 仿真、稀疏 FGO / 滑窗 SW-FGO 求解器、精细扫描、突发消融与物理边界实验脚本、单元测试
- `channel_configs/`：无线信道配置文件
- `data/`：星历、过境筛选与协议输入数据（大体积缓存已通过 `.gitignore` 排除）
- `docs/`：中文代码解读与前期报告
- `results_ntn/fine_sweep_1db_5s/`：1 dB 步进、5 s 过境步长、2 s 加密收敛及 31 点复杂度基准的汇总数据、报告与中文图
- `results_ntn/burst_ablation/`：$K=1/4/8$ 等总能量与等时长（$8 T_f$）物理层消融汇总数据、报告与中文图
- `results_ntn/k_selection_ablation/`：$K=1/4/8/16/32$ 固定功率、等时长（$32 T_f$）、端到端 FGO 定位与接收机算力帕累托汇总数据、报告与中文图
- `results_ntn/k_boundary_exp3/`：信道动态性（`0..100 Hz`）、基线偏移（`10..90 km`）与等总能量非相干合并损耗机理归因汇总数据、报告与中文图
- `results_ntn/ephemeris_lower_bound/`：CPF 预报星历（A/B/C/D）与精密轨道（POD）对比误差预算、RTN 灵敏度解析下界及端到端 IQ+FGO 收敛汇总数据、报告与中文图

