"""Generate 300 DPI Chinese figures and data-driven Markdown report for ephemeris_lower_bound."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from common import ROOT

OUT_DIR = ROOT / "results_ntn/ephemeris_lower_bound"
FIG_DIR = OUT_DIR / "figures_zh"
FONT_PATH = Path("/usr/local/share/fonts/NotoSansSC-Regular.ttf")


def _setup_chinese_font():
    if FONT_PATH.exists():
        font_manager.fontManager.addfont(str(FONT_PATH))
        prop = font_manager.FontProperties(fname=str(FONT_PATH))
        plt.rcParams["font.family"] = prop.get_name()
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300


def _fmt(v, digits=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{digits}f}"


def plot_fig1_orbit_error(summary):
    e1 = summary["e1_orbit_errors"]
    per_pass = e1["per_pass"]
    by_tier = e1["by_tier"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    tier_colors = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#d62728", "D": "#7f3c8d"}
    tier_labels = {
        "A": "CPF-A（新鲜 1.6–3.7 h）",
        "B": "CPF-B（中期 7.8–10.7 h）",
        "C": "CPF-C（1 天 26.6–33.7 h）",
        "D": "CPF-D（2 天 50.8–60.0 h）",
    }

    med_ages, med_errs = [], []
    for tier in ("A", "B", "C", "D"):
        xs = [p["tiers"][tier]["age_h"] for p in per_pass]
        ys = [p["tiers"][tier]["pos_3d_m"]["median_abs"] for p in per_pass]
        ax1.scatter(xs, ys, color=tier_colors[tier], s=55, alpha=0.85, zorder=3, label=tier_labels[tier])
        med_ages.append(by_tier[tier]["age_h_median"])
        med_errs.append(by_tier[tier]["pos_3d_median_m"])

    ax1.plot(med_ages, med_errs, color="#222222", lw=2.0, ls="--", marker="D", ms=6, zorder=4, label="各档中位数趋势")
    for tier, mx, my in zip(("A", "B", "C", "D"), med_ages, med_errs):
        at_pct = by_tier[tier]["along_track_energy_fraction_median"] * 100.0
        ax1.annotate(
            f"{my:.1f} m\n(T占比 {at_pct:.1f}%)",
            xy=(mx, my),
            xytext=(0, 12 if tier != "D" else -26),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=tier_colors[tier], alpha=0.9),
        )
    ax1.set_yscale("log")
    ax1.set_xlabel("CPF 预报龄期（小时）", fontsize=10.5)
    ax1.set_ylabel("CPF 相对 POD 真实轨道 3D 误差（m，对数坐标）", fontsize=10.5)
    ax1.set_title("(a) 8 次 GRACE-FO-1 过境 CPF 轨道误差随预报龄期增长", fontsize=11)
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=8.3, framealpha=0.92)

    # Panel (b): Per-pass RTN breakdown for Fresh CPF-A (dominant along-track T vs R, N)
    dates = [p["date"][5:] for p in per_pass]
    x = np.arange(len(dates))
    w = 0.25
    r_vals = [p["tiers"]["A"]["pos_R_m"]["median_abs"] for p in per_pass]
    t_vals = [p["tiers"]["A"]["pos_T_m"]["median_abs"] for p in per_pass]
    n_vals = [p["tiers"]["A"]["pos_N_m"]["median_abs"] for p in per_pass]

    ax2.bar(x - w, r_vals, width=w, color="#2ca02c", label="径向 |ΔR|")
    ax2.bar(x, t_vals, width=w, color="#1f77b4", label="沿迹向 |ΔT|（主导）")
    ax2.bar(x + w, n_vals, width=w, color="#9467bd", label="法向 |ΔN|")
    for xi, tv in zip(x, t_vals):
        ax2.text(xi, tv * 1.12, f"{tv:.1f}", ha="center", va="bottom", fontsize=7.8, color="#1f77b4")
    ax2.set_yscale("log")
    ax2.set_ylim(0.02, max(t_vals) * 3.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(dates, fontsize=9)
    ax2.set_xlabel("武汉过境日期（MM-DD）", fontsize=10.5)
    ax2.set_ylabel("新鲜 CPF-A 各轴位置误差中位数（m）", fontsize=10.5)
    ax2.set_title("(b) 新鲜 CPF-A（1.6–3.7 h）逐次过境 RTN 分量分解", fontsize=11)
    ax2.grid(True, axis="y", which="both", ls=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.8, framealpha=0.92)

    fig.tight_layout()
    out = FIG_DIR / "fig_eph1_orbit_error_rtn_zh.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_lower_bound_budget(summary):
    e2a = summary["e2a_waterfall"]
    e2b = summary["e2b_phase_map"]
    e3 = summary["e3_sensitivity"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.0, 5.4))

    # Panel (a): Waterfall Error Budget (All-Epoch Median vs Final-Epoch Median)
    order = [
        ("POD_atm", "POD\n仅大气"),
        ("CPF_A_clean", "CPF-A\n净星历"),
        ("CPF_A_atm", "CPF-A\n+大气"),
        ("POD_atm+clk_ocxo", "POD\n+OCXO"),
        ("CPF_A_atm+clk_ocxo", "CPF-A\n+OCXO"),
        ("CPF_B_clean", "CPF-B\n净星历"),
        ("POD_atm+clk_tcxo", "POD\n+TCXO"),
        ("CPF_A_atm+clk_tcxo", "CPF-A\n+TCXO"),
        ("CPF_B_atm+clk_tcxo", "CPF-B\n+TCXO"),
        ("CPF_C_atm+clk_tcxo", "CPF-C\n+TCXO"),
        ("CPF_D_atm+clk_tcxo", "CPF-D\n+TCXO"),
    ]
    x = np.arange(len(order))
    w = 0.36
    all_v = [e2a[k]["all_epoch_median_m"] for k, _ in order]
    fin_v = [e2a[k]["final_epoch_median_m"] for k, _ in order]

    ax1.bar(x - w / 2, all_v, width=w, color="#4c78a8", label="全历元水平中位数")
    ax1.bar(x + w / 2, fin_v, width=w, color="#f58518", label="末历元水平中位数")
    for xi, fv in zip(x, fin_v):
        lbl = f"{fv:.1f}" if fv < 100 else (f"{fv:.0f}" if fv < 1000 else f"{fv/1000:.1f}k")
        ax1.text(xi + w / 2, fv * 1.12, lbl, ha="center", va="bottom", fontsize=7.0, color="#c45a00")
    ax1.set_yscale("log")
    ax1.set_ylim(1.0, max(all_v) * 2.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=7.6)
    ax1.set_ylabel("无噪声确定性定位下界（m，对数坐标）", fontsize=10)
    ax1.set_title("(a) 定位误差下界逐项归因（大气 / 星历 / 晶振）", fontsize=10.8)
    ax1.grid(True, axis="y", which="both", ls=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=8.3, framealpha=0.92)

    # Panel (b): 2D Regime Phase Map (Clock Grade x Orbit Tier)
    cg_order = ["ideal", "rb_2e-12", "ocxo_1e-11", "ocxo_2e-11", "htcxo_5e-11", "tcxo_1e-10", "tcxo_2e-10"]
    cg_labels = ["理想\n0", "铷钟\n2e-12", "OCXO\n1e-11", "OCXO\n2e-11", "高稳TCXO\n5e-11", "TCXO\n1e-10", "基线TCXO\n2e-10"]
    orb_styles = {
        "POD": ("#222222", "o", "-", "POD（真轨）"),
        "CPF_A": ("#1f77b4", "s", "-", "CPF-A（2.3 h）"),
        "CPF_B": ("#ff7f0e", "^", "-", "CPF-B（9.1 h）"),
        "CPF_C": ("#d62728", "v", "--", "CPF-C（29.4 h）"),
        "CPF_D": ("#7f3c8d", "D", "--", "CPF-D（52.7 h）"),
    }
    lookup = {(r["clock_grade"], r["orbit"]): r["final_epoch_median_m"] for r in e2b}
    xi = np.arange(len(cg_order))
    for orb, (col, mk, ls, lbl) in orb_styles.items():
        ys = [lookup[(cg, orb)] for cg in cg_order]
        ax2.plot(xi, ys, color=col, marker=mk, ls=ls, lw=2.0, ms=5.5, label=lbl)

    ax2.axvspan(-0.3, 2.3, color="#e8f4fd", alpha=0.55, zorder=0)
    ax2.axvspan(3.7, 6.3, color="#fff3e0", alpha=0.55, zorder=0)
    ax2.text(1.0, 2.0, "CPF-A 星历主导区", ha="center", fontsize=8.3, color="#1f77b4", fontweight="bold")
    ax2.text(5.0, 2.0, "TCXO 晶振主导区", ha="center", fontsize=8.3, color="#cc6600", fontweight="bold")
    ax2.set_yscale("log")
    ax2.set_ylim(1.2, 1.5e4)
    ax2.set_xticks(xi)
    ax2.set_xticklabels(cg_labels, fontsize=7.8)
    ax2.set_xlabel("用户晶振稳定度（1 s ADEV）", fontsize=10)
    ax2.set_ylabel("末历元水平定位下界（m）", fontsize=10)
    ax2.set_title("(b) 晶振稳定度 × 星历龄期二维下界相图", fontsize=10.8)
    ax2.grid(True, which="both", ls=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.8, ncol=2, framealpha=0.92)

    # Panel (c): Directional RTN Sensitivity (Empirical vs Analytical) + Real CPF scatter
    rtn_dem = [r for r in e3["rtn_axis"] if r["dem_mode"] == "DEM_25m"]
    ax_styles = {
        "T": ("#1f77b4", "o", "沿迹向 T（实测）"),
        "N": ("#9467bd", "^", "法向 N（实测）"),
        "R": ("#2ca02c", "s", "径向 R（实测）"),
    }
    for ax_name, (col, mk, lbl) in ax_styles.items():
        sub = sorted([r for r in rtn_dem if r["axis"] == ax_name], key=lambda r: r["offset_m"])
        xs = [r["offset_m"] for r in sub]
        ye = [r["emp_horiz_median_m"] for r in sub]
        ya = [r["ana_horiz_median_m"] for r in sub]
        eaf = np.median([r["emp_eaf"] for r in sub if r["emp_eaf"] is not None])
        ax3.plot(xs, ye, color=col, marker=mk, lw=2.0, ms=5.5, label=f"{lbl} (EAF={eaf:.2f})")
        ax3.plot(xs, ya, color=col, ls="--", lw=1.2, alpha=0.75)

    # Overlay real 32 CPF (pass x tier) points
    pp_val = e3["per_pass_validation"]
    rx = [r["orbit_3d_median_m"] for r in pp_val]
    ry = [r["emp_horiz_m"] for r in pp_val]
    ax3.scatter(rx, ry, color="#d62728", marker="x", s=34, zorder=5, label="真实 CPF 32 样本 (A–D)")
    ax3.plot([0.5, 1e4], [0.5, 1e4], color="#888888", ls=":", lw=1.1, label="1:1 参考线（虚线=解析解）")
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlim(0.4, 1.5e4)
    ax3.set_ylim(0.2, 1.5e4)
    ax3.set_xlabel("卫星轨道误差幅值（m）", fontsize=10)
    ax3.set_ylabel("FGO 水平定位误差下界（m）", fontsize=10)
    ax3.set_title("(c) RTN 单轴误差放大因子与解析下界验证", fontsize=10.8)
    ax3.grid(True, which="both", ls=":", alpha=0.45)
    ax3.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    fig.tight_layout()
    out = FIG_DIR / "fig_eph2_lower_bound_budget_zh.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_e2e_iq(summary):
    e2a = summary["e2a_waterfall"]
    tcxo = summary["e4_e2e_iq"]["tcxo"]
    ocxo = summary["e4_e2e_iq"]["ocxo"]
    snrs = summary["meta"]["snr_grid"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.0, 5.4))

    orb_styles = {
        "POD": ("#222222", "o", "POD（真轨）"),
        "CPF_A": ("#1f77b4", "s", "CPF-A（新鲜）"),
        "CPF_B": ("#ff7f0e", "^", "CPF-B（~9 h）"),
        "CPF_C": ("#d62728", "v", "CPF-C（~29 h）"),
        "CPF_D": ("#7f3c8d", "D", "CPF-D（~53 h）"),
    }

    def _plot_panel(ax, rows, tdl, orbit_list, lb_map, title):
        for orb in orbit_list:
            col, mk, lbl = orb_styles[orb]
            sub = sorted([r for r in rows if r["orbit"] == orb and r["tdl"] == tdl], key=lambda r: r["snr_db"])
            xs = [r["snr_db"] for r in sub]
            ys = [r["horizontal_median_m"] for r in sub]
            ax.plot(xs, ys, color=col, marker=mk, lw=2.0, ms=5.5, label=lbl)
            lb = lb_map.get(orb)
            if lb is not None:
                ax.axhline(lb, color=col, ls="--", lw=1.1, alpha=0.65)
        ax.set_yscale("log")
        ax.set_xticks(snrs)
        ax.set_xlabel("单帧信噪比 SNR（dB，K=8 突发）", fontsize=10)
        ax.set_ylabel("全历元 FGO 水平定位中位数误差（m）", fontsize=10)
        ax.set_title(title, fontsize=10.8)
        ax.grid(True, which="both", ls=":", alpha=0.45)
        ax.legend(loc="best", fontsize=8.0, framealpha=0.92)

    lb_tcxo = {
        "POD": e2a["POD_atm+clk_tcxo"]["all_epoch_median_m"],
        "CPF_A": e2a["CPF_A_atm+clk_tcxo"]["all_epoch_median_m"],
        "CPF_B": e2a["CPF_B_atm+clk_tcxo"]["all_epoch_median_m"],
        "CPF_C": e2a["CPF_C_atm+clk_tcxo"]["all_epoch_median_m"],
        "CPF_D": e2a["CPF_D_atm+clk_tcxo"]["all_epoch_median_m"],
    }
    _plot_panel(ax1, tcxo, "C", ("POD", "CPF_A", "CPF_B", "CPF_C", "CPF_D"), lb_tcxo, "(a) 端到端 IQ+FGO（TCXO 2e-10，TDL-C）")
    ax1.set_ylim(150, 1.2e4)
    ax1.text(0.03, 0.05, "虚线 = 无噪声确定性下界", transform=ax1.transAxes, fontsize=8.2,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#666666", alpha=0.9))

    _plot_panel(ax2, tcxo, "D", ("POD", "CPF_A", "CPF_B", "CPF_C", "CPF_D"), lb_tcxo, "(b) 端到端 IQ+FGO（TCXO 2e-10，TDL-D）")
    ax2.set_ylim(150, 1.2e4)
    # Receiver invariance note from +15 dB TDL-D
    r_pod = [r for r in tcxo if r["orbit"] == "POD" and r["tdl"] == "D" and r["snr_db"] == 15][0]
    r_ca = [r for r in tcxo if r["orbit"] == "CPF_A" and r["tdl"] == "D" and r["snr_db"] == 15][0]
    r_cd = [r for r in tcxo if r["orbit"] == "CPF_D" and r["tdl"] == "D" and r["snr_db"] == 15][0]
    ax2.text(
        0.03, 0.05,
        f"+15 dB 物理层对比:\n"
        f"POD vs CPF-A: 可用率 {r_pod['joint_availability']*100:.1f}% vs {r_ca['joint_availability']*100:.1f}%\n"
        f"CPF-D 溢出: 可用率降至 {r_cd['joint_availability']*100:.1f}%",
        transform=ax2.transAxes, fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#444444", alpha=0.92),
    )

    lb_ocxo = {
        "POD": e2a["POD_atm+clk_ocxo"]["all_epoch_median_m"],
        "CPF_A": e2a["CPF_A_atm+clk_ocxo"]["all_epoch_median_m"],
        "CPF_B": e2a["CPF_B_atm+clk_ocxo"]["all_epoch_median_m"],
        "CPF_C": e2a["CPF_C_clean"]["all_epoch_median_m"],
    }
    _plot_panel(ax3, ocxo, "C", ("POD", "CPF_A", "CPF_B", "CPF_C"), lb_ocxo, "(c) 端到端 IQ+FGO（OCXO 2e-11，TDL-C）")
    ax3.set_ylim(10, 6e3)
    ax3.text(
        0.03, 0.05,
        "降低晶振随机游走 10× 后\nPOD 与 CPF-A/B 下界清晰分离",
        transform=ax3.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.25", fc="#eef6fc", ec="#1f77b4", alpha=0.92),
    )

    fig.tight_layout()
    out = FIG_DIR / "fig_eph3_e2e_iq_convergence_zh.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_markdown(summary, fig_paths):
    meta = summary["meta"]
    e1 = summary["e1_orbit_errors"]
    e2a = summary["e2a_waterfall"]
    e2b = summary["e2b_phase_map"]
    e3 = summary["e3_sensitivity"]
    e4_tcxo = summary["e4_e2e_iq"]["tcxo"]
    e4_ocxo = summary["e4_e2e_iq"]["ocxo"]

    lines = []
    lines.append("# GRACE-FO-1 单星 OTFS 定位中 CPF 星历误差影响与定位下界实验报告\n")
    lines.append(
        f"> 本报告全部数据由 `run_ephemeris_lower_bound.py` 在全部 **{meta['n_passes']} 次真实 GRACE-FO-1 武汉过境**"
        f"（波形 `{meta['waveform']}`，`K={meta['burst_k']}`，`STEP={meta['step_s']} s`，总耗时 `{meta['total_wall_s']} s`）"
        f"上实测产出，严格从 `results_ntn/ephemeris_lower_bound/summary.json` 动态生成。\n"
    )

    # Section 1: E1
    lines.append("## 1. 实验 E1：真实 GRACE-FO-1 CPF 星历相对 POD 真轨误差特征\n")
    lines.append(f"![CPF轨道误差与RTN分解](figures_zh/{fig_paths[0].name})\n")
    lines.append("| CPF 龄期档 | 预报龄期中位数 (h) | 3D 误差中位数 (m) | 3D 误差范围 (m) | 径向 |ΔR| (m) | 沿迹向 |ΔT| (m) | 法向 |ΔN| (m) | 沿迹能量占比 | 视线伪距误差 (m) | 视线多普勒误差 (Hz) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for tier in ("A", "B", "C", "D"):
        r = e1["by_tier"][tier]
        lines.append(
            f"| **CPF-{tier}** | {r['age_h_median']:.1f} ({r['age_h_min']:.1f}–{r['age_h_max']:.1f}) "
            f"| **{r['pos_3d_median_m']:.2f}** | {r['pos_3d_min_m']:.2f}–{r['pos_3d_max_m']:.2f} "
            f"| {r['pos_R_median_m']:.2f} | **{r['pos_T_median_m']:.2f}** | {r['pos_N_median_m']:.2f} "
            f"| {r['along_track_energy_fraction_median']*100:.2f}% "
            f"| {r['los_range_median_m']:.2f} | {r['los_doppler_median_hz']:.2f} |"
        )
    lines.append("")

    # Section 2: E2A & E2B
    lines.append("## 2. 实验 E2：无噪声定位误差下界逐项归因与二维相图\n")
    lines.append(f"![定位下界瀑布分解与二维相图及RTN放大因子](figures_zh/{fig_paths[1].name})\n")
    lines.append("### 2.1 确定性误差下界瀑布表（无物理层 IQ 噪声，8 次过境汇总）\n")
    lines.append("| 配置名称 | 全历元水平中位数 (m) | 末历元水平中位数 (m) | 末历元范围 (m) | 末历元 3D 中位数 (m) | 有效定位率 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    show_keys = [
        "POD_clean", "POD_atm", "CPF_A_clean", "CPF_A_atm", "CPF_B_clean", "CPF_C_clean", "CPF_D_clean",
        "POD_atm+clk_ocxo", "CPF_A_atm+clk_ocxo", "CPF_B_atm+clk_ocxo",
        "POD_clk_tcxo", "POD_atm+clk_tcxo", "CPF_A_atm+clk_tcxo", "CPF_B_atm+clk_tcxo", "CPF_C_atm+clk_tcxo", "CPF_D_atm+clk_tcxo",
        "CPF_A_clean_noDEM", "CPF_A_atm+clk_noDEM",
    ]
    for k in show_keys:
        r = e2a[k]
        lines.append(
            f"| `{k}` | **{_fmt(r['all_epoch_median_m'])}** | **{_fmt(r['final_epoch_median_m'])}** "
            f"| {_fmt(r['final_epoch_min_m'])}–{_fmt(r['final_epoch_max_m'])} "
            f"| {_fmt(r['final_3d_median_m'])} | {r['fix_availability']*100:.1f}% |"
        )
    lines.append("")

    lines.append("### 2.2 晶振稳定度 × 星历龄期二维下界相表（末历元水平中位数，m）\n")
    cg_order = ["ideal", "rb_2e-12", "ocxo_1e-11", "ocxo_2e-11", "htcxo_5e-11", "tcxo_1e-10", "tcxo_2e-10"]
    lookup = {(r["clock_grade"], r["orbit"]): r["final_epoch_median_m"] for r in e2b}
    lines.append("| 晶振等级 (1 s ADEV) | POD 真轨 (m) | CPF-A (m) | CPF-B (m) | CPF-C (m) | CPF-D (m) | 主导误差源 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
    for cg in cg_order:
        vp, va, vb, vc, vd = (lookup[(cg, o)] for o in ("POD", "CPF_A", "CPF_B", "CPF_C", "CPF_D"))
        dom = "CPF-A 星历主导" if va > 1.5 * vp else "晶振随机游走主导（对新鲜 CPF-A）"
        lines.append(f"| `{cg}` | {_fmt(vp)} | **{_fmt(va)}** | {_fmt(vb)} | {_fmt(vc)} | {_fmt(vd)} | {dom} |")
    lines.append("")

    # Section 3: E3
    lines.append("## 3. 实验 E3：RTN 单轴误差放大因子与解析下界验证\n")
    rtn_dem = [r for r in e3["rtn_axis"] if r["dem_mode"] == "DEM_25m" and r["offset_m"] == 100.0]
    rtn_free = [r for r in e3["rtn_axis"] if r["dem_mode"] == "Free_Alt" and r["offset_m"] == 100.0]
    lines.append("| 轨道扰动轴（以 δ=100 m 为例） | DEM 25m 实测 EAF | DEM 25m 解析 EAF | 解析相对偏差 | 无 DEM 实测 EAF | 无 DEM 解析 EAF |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for ax_name in ("R", "T", "N"):
        rd = [r for r in rtn_dem if r["axis"] == ax_name][0]
        rf = [r for r in rtn_free if r["axis"] == ax_name][0]
        lines.append(
            f"| **{ax_name}** | {rd['emp_eaf']:.3f} | {rd['ana_eaf']:.3f} | {rd['rel_diff_pct']:.2f}% "
            f"| {rf['emp_eaf']:.3f} | {rf['ana_eaf']:.3f} |"
        )
    pp_val = e3["per_pass_validation"]
    rel_med = float(np.median([r["rel_diff_pct"] for r in pp_val if r["rel_diff_pct"] is not None]))
    rel_max = float(np.max([r["rel_diff_pct"] for r in pp_val if r["rel_diff_pct"] is not None]))
    eaf_med = float(np.median([r["eaf_horiz_vs_3d"] for r in pp_val if r["eaf_horiz_vs_3d"] is not None]))
    lines.append(
        f"\n- 在全部 **32 个真实 CPF 样本（8 过境 × 4 档）** 上，线性化 Gauss-Markov 解析下界与实测无噪声 FGO 的相对误差中位数为 **{rel_med:.2f}%**（最大 **{rel_max:.2f}%**），"
        f"真实 CPF 轨道误差向地面水平定位误差的传播系数中位数为 **`{eaf_med:.3f} m/m`**。\n"
    )

    # Section 4: E4
    lines.append("## 4. 实验 E4：端到端物理层 IQ + FGO 定位收敛验证（K=8）\n")
    lines.append(f"![端到端IQ+FGO定位收敛至确定性下界](figures_zh/{fig_paths[2].name})\n")
    lines.append("### 4.1 基线 TCXO（2e-10）下 +15 dB 物理层与端到端定位对比（NTN-TDL-C / D）\n")
    lines.append("| 信道 | 星历 | +15 dB 联合可用率 | +15 dB 多普勒 RMSE (Hz) | +15 dB 伪距 RMSE (cm) | +15 dB 全历元中位 (m) | 无噪声下界 (m) | +15 dB 末历元中位 (m) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    lb_tcxo_map = {
        "POD": e2a["POD_atm+clk_tcxo"]["all_epoch_median_m"],
        "CPF_A": e2a["CPF_A_atm+clk_tcxo"]["all_epoch_median_m"],
        "CPF_B": e2a["CPF_B_atm+clk_tcxo"]["all_epoch_median_m"],
        "CPF_C": e2a["CPF_C_atm+clk_tcxo"]["all_epoch_median_m"],
        "CPF_D": e2a["CPF_D_atm+clk_tcxo"]["all_epoch_median_m"],
    }
    for tdl in ("C", "D"):
        for orb in ("POD", "CPF_A", "CPF_B", "CPF_C", "CPF_D"):
            r = [x for x in e4_tcxo if x["tdl"] == tdl and x["orbit"] == orb and x["snr_db"] == 15][0]
            lines.append(
                f"| TDL-{tdl} | `{orb}` | {r['joint_availability']*100:.1f}% | {_fmt(r['doppler_rmse_hz'])} "
                f"| {_fmt(r['range_rmse_m']*100 if r['range_rmse_m'] else None)} "
                f"| **{_fmt(r['horizontal_median_m'])}** | {_fmt(lb_tcxo_map[orb])} | {_fmt(r['final_horizontal_median_m'])} |"
            )
    lines.append("")

    lines.append("### 4.2 高稳 OCXO（2e-11）下 +15 dB 端到端定位收敛（NTN-TDL-C）\n")
    lines.append("| 星历 | 0 dB 全历元中位 (m) | +15 dB 全历元中位 (m) | 无噪声 OCXO 下界 (m) | +15 dB 末历元中位 (m) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: |")
    lb_ocxo_map = {
        "POD": e2a["POD_atm+clk_ocxo"]["all_epoch_median_m"],
        "CPF_A": e2a["CPF_A_atm+clk_ocxo"]["all_epoch_median_m"],
        "CPF_B": e2a["CPF_B_atm+clk_ocxo"]["all_epoch_median_m"],
        "CPF_C": e2a["CPF_C_clean"]["all_epoch_median_m"],
    }
    for orb in ("POD", "CPF_A", "CPF_B", "CPF_C"):
        r0 = [x for x in e4_ocxo if x["tdl"] == "C" and x["orbit"] == orb and x["snr_db"] == 0][0]
        r15 = [x for x in e4_ocxo if x["tdl"] == "C" and x["orbit"] == orb and x["snr_db"] == 15][0]
        lines.append(
            f"| `{orb}` | {_fmt(r0['horizontal_median_m'])} | **{_fmt(r15['horizontal_median_m'])}** "
            f"| {_fmt(lb_ocxo_map[orb])} | **{_fmt(r15['final_horizontal_median_m'])}** |"
        )
    lines.append("")

    # Section 5: Key conclusions
    lines.append("## 5. 核心结论（定位下界确定与工程启示）\n")
    lines.append(
        f"1. **纯 CPF 星历误差下界**：新鲜 CPF-A（1.6–3.7 h）相对 POD 真轨 3D 误差中位数为 **{e1['by_tier']['A']['pos_3d_median_m']:.2f} m**"
        f"（沿迹向占比 **{e1['by_tier']['A']['along_track_energy_fraction_median']*100:.1f}%**），在理想晶振与无大气残差下对应纯星历水平定位下界为 "
        f"**{e2a['CPF_A_clean']['final_epoch_median_m']:.2f} m**（末历元）/ **{e2a['CPF_A_clean']['all_epoch_median_m']:.2f} m**（全历元），"
        f"遵循约 **`{eaf_med:.2f}×`** 的线性沿迹传播规律（与解析 Gauss-Markov 下界吻合误差仅 `{rel_med:.2f}%`）。\n"
    )
    lines.append(
        f"2. **基线 TCXO 系统平台期的真实主导因素**：在消费级 TCXO（`2e-10`）配置下，即便使用零误差 POD 真轨，全系统无噪声下界仍为 "
        f"**{e2a['POD_atm+clk_tcxo']['all_epoch_median_m']:.1f} m**（末历元 **{e2a['POD_atm+clk_tcxo']['final_epoch_median_m']:.1f} m**）；"
        f"换用新鲜 CPF-A 后仅增加 **+{e2a['CPF_A_atm+clk_tcxo']['all_epoch_median_m'] - e2a['POD_atm+clk_tcxo']['all_epoch_median_m']:.1f} m**（全历元）/ "
        f"**+{e2a['CPF_A_atm+clk_tcxo']['final_epoch_median_m'] - e2a['POD_atm+clk_tcxo']['final_epoch_median_m']:.1f} m**（末历元），"
        f"而大气残差仅贡献 **{e2a['POD_atm']['final_epoch_median_m']:.2f} m**。因此基线 `~230–240 m` 平台期主要由用户晶振随机游走主导。\n"
    )
    lines.append(
        f"3. **星历龄期边界与晶振升级的协同下界**：当晶振升级至 OCXO（`2e-11`）或铷钟（`2e-12`）后，POD 真轨下界降至 "
        f"**{e2a['POD_atm+clk_ocxo']['final_epoch_median_m']:.1f} m** / **{lookup[('rb_2e-12', 'POD')]:.1f} m**，此时新鲜 CPF-A（**{e2a['CPF_A_atm']['final_epoch_median_m']:.1f} m**）"
        f"成为不可逾越的定位下界；而若 CPF 龄期退化至 9 h（CPF-B）、1 天（CPF-C）或 2 天（CPF-D），星历误差将反超晶振，使定位下界迅速恶化至 "
        f"**{e2a['CPF_B_atm+clk_tcxo']['final_epoch_median_m']:.0f} m** / **{e2a['CPF_C_atm+clk_tcxo']['final_epoch_median_m']:.0f} m** / **{e2a['CPF_D_atm+clk_tcxo']['final_epoch_median_m']:.0f} m**，"
        f"且 CPF-D 的大频偏还会在高仰角过境引发 OTFS DD 导频保护带溢出。\n"
    )

    out_md = OUT_DIR / "ephemeris_lower_bound_report_zh.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def main():
    _setup_chinese_font()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))
    f1 = plot_fig1_orbit_error(summary)
    f2 = plot_fig2_lower_bound_budget(summary)
    f3 = plot_fig3_e2e_iq(summary)
    md = generate_markdown(summary, [f1, f2, f3])
    print("Generated figures:", f1.name, f2.name, f3.name)
    print("Generated report:", md)


if __name__ == "__main__":
    main()

