# GRACE-FO-1 单星 OTFS 联合定位仿真项目

基于 GRACE-FO-1 真实过境星历（CPF / POD）与 3GPP NTN-TDL-C/D 信道模型的单星 OTFS 多普勒与伪距联合定位仿真与稀疏因子图优化（FGO / SW-FGO）项目。

## 最终结果与文档

- **最新精细化仿真报告（含 4 张高清中文图）**：[`results_ntn/fine_sweep_1db_5s/generated_report.md`](results_ntn/fine_sweep_1db_5s/generated_report.md)
- **高清中文结果图目录**：[`results_ntn/fine_sweep_1db_5s/figures_zh/`](results_ntn/fine_sweep_1db_5s/figures_zh/)
- **代码架构解读**：[`docs/CODE_INTERPRETATION_ZH.md`](docs/CODE_INTERPRETATION_ZH.md)
- **前期完整实验报告**：[`docs/REPORT_ZH.md`](docs/REPORT_ZH.md)

## 目录结构

- `*.py`：波形、NTN 信道、CPF 压力测试 IQ 仿真、稀疏 FGO / 滑窗 SW-FGO 求解器、精细扫描与动态出图脚本、单元测试
- `channel_configs/`：无线信道配置文件
- `data/`：星历、过境筛选与协议输入数据（大体积缓存已通过 `.gitignore` 排除）
- `docs/`：中文代码解读与前期报告
- `results_ntn/fine_sweep_1db_5s/`：1 dB 步进、5 s 过境步长、2 s 加密收敛及 31 点复杂度基准的最终汇总数据、报告与中文图
