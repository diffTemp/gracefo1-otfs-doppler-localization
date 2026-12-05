"""Generate smooth Chinese publication-grade figures from the 1 dB SNR / 5 s / 2 s fine-grained sweep."""
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path("/workspace/gracefo1_otfs_doppler_localization_v1")
FINE = ROOT / "results_ntn/fine_sweep_1db_5s"
FIG_OUT = FINE / "figures_zh"
ART = Path("/root/.gemini/antigravity/brain/87158865-28c8-4598-b589-3738412ade45")
FIG_OUT.mkdir(parents=True, exist_ok=True)
ART.mkdir(parents=True, exist_ok=True)

# Register and configure Chinese font (Noto Sans SC)
FONT_PATH = "/usr/local/share/fonts/NotoSansSC-Regular.ttf"
font_manager.fontManager.addfont(FONT_PATH)
ZH_FONT = font_manager.FontProperties(fname=FONT_PATH).get_name()

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [ZH_FONT, "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10.5,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.fontsize": 8.8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_fine(rel_path, tdl="C"):
    rows = json.load((FINE / rel_path).open())
    rows = [r for r in rows if r["tdl"] == tdl]
    rows.sort(key=lambda r: r["snr_db"])
    return rows


def load_orig_summary(subdir, tdl="C"):
    p = ROOT / "results_ntn" / subdir / "summary.csv"
    out = {}
    with p.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["age"] == "A" and r["tdl"] == tdl:
                out[int(r["snr_db"])] = float(r["position_3d_rmse_m"]) / 1000.0 if r["position_3d_rmse_m"] else np.nan
    return out


def save_both(fig, filename):
    p1 = FIG_OUT / filename
    p2 = ART / filename
    fig.savefig(p1, dpi=220, bbox_inches="tight")
    shutil.copy2(p1, p2)
    plt.close(fig)
    print(f"Saved {p1} and {p2}")


# ==============================================================================
# 图 1：物理层精细 SNR 性能曲线（1 dB 步进，-6 ~ 15 dB，5 s 步长，8 次过境）
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4))

configs_phy = [
    ("K=1 单帧", "k1_5s/summary_fgo.json", "#0d9488", "o"),
    ("K=4 突发 (5.4 ms)", "k4_5s/summary_fgo.json", "#7c3aed", "s"),
    ("K=8 突发 (10.9 ms)", "k8_5s/summary_fgo.json", "#dc2626", "^"),
]

# (a) 正确导频检出概率
ax = axes[0, 0]
for label, rel, col, mk in configs_phy:
    rc = load_fine(rel, "C")
    rd = load_fine(rel, "D")
    xs = [r["snr_db"] for r in rc]
    ax.plot(xs, [100 * r["detection_probability"] for r in rc], "-", color=col, marker=mk, ms=4.2, lw=2.1, label=f"{label}（TDL-C）")
    ax.plot(xs, [100 * r["detection_probability"] for r in rd], "--", color=col, lw=1.4, alpha=0.65, label=f"{label}（TDL-D）")
ax.set_title("(a) 正确导频检出概率随信噪比变化")
ax.set_xlabel("1,000 km 处参考信噪比 (dB)")
ax.set_ylabel("正确检出概率 (%)")
ax.set_xlim(-6.5, 15.5)
ax.set_ylim(-2, 104)
ax.annotate("相同 50% 检出率\nK=8 较单帧增益约 +7.5 dB", xy=(-4.5, 50), xytext=(0.5, 22),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
            fontsize=9, color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#fca5a5"))
ax.legend(loc="lower right", ncol=2, fontsize=7.8, frameon=True, framealpha=0.94)

# (b) 联合测距+测速可用率
ax = axes[0, 1]
for label, rel, col, mk in configs_phy:
    rc = load_fine(rel, "C")
    rd = load_fine(rel, "D")
    xs = [r["snr_db"] for r in rc]
    ax.plot(xs, [100 * r["joint_availability"] for r in rc], "-", color=col, marker=mk, ms=4.2, lw=2.1, label=f"{label}（TDL-C）")
    ax.plot(xs, [100 * r["joint_availability"] for r in rd], "--", color=col, lw=1.4, alpha=0.65, label=f"{label}（TDL-D）")
ax.set_title("(b) 导频联合测距+测速可用率随信噪比变化")
ax.set_xlabel("1,000 km 处参考信噪比 (dB)")
ax.set_ylabel("联合可用率 (%)")
ax.set_xlim(-6.5, 15.5)
ax.set_ylim(-2, 104)
ax.annotate("0 dB 处：K=1 仅 8.0%\nK=8 跃升至 54.7%（6.8×）", xy=(0, 54.7), xytext=(-5.8, 74),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
            fontsize=9, color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#fca5a5"))
ax.legend(loc="lower right", ncol=2, fontsize=7.8, frameon=True, framealpha=0.94)

# (c) 导频多普勒估计 RMSE
ax = axes[1, 0]
for label, rel, col, mk in configs_phy:
    rc = load_fine(rel, "C")
    rd = load_fine(rel, "D")
    xs = [r["snr_db"] for r in rc]
    yc = [r["doppler_rmse_hz"] if r["doppler_rmse_hz"] is not None else np.nan for r in rc]
    yd = [r["doppler_rmse_hz"] if r["doppler_rmse_hz"] is not None else np.nan for r in rd]
    ax.plot(xs, yc, "-", color=col, marker=mk, ms=4.2, lw=2.1, label=f"{label}（TDL-C）")
    ax.plot(xs, yd, "--", color=col, lw=1.5, alpha=0.68, label=f"{label}（TDL-D）")
ax.set_title("(c) 导频多普勒估计均方根误差（RMSE）")
ax.set_xlabel("1,000 km 处参考信噪比 (dB)")
ax.set_ylabel("多普勒估计 RMSE (Hz)")
ax.set_xlim(-6.5, 15.5)
ax.set_ylim(0, 72)
ax.annotate("15 dB TDL-D: K=8 降至 3.6 Hz\n（较单帧压低 4.4×）", xy=(15, 3.8), xytext=(4.8, 36),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
            fontsize=9, color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#fca5a5"))
ax.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True, framealpha=0.94)

# (d) 导频伪距（分数时延）估计 RMSE
ax = axes[1, 1]
for label, rel, col, mk in configs_phy:
    rc = load_fine(rel, "C")
    rd = load_fine(rel, "D")
    xs = [r["snr_db"] for r in rc]
    # Filter SNR >= -4 for K=1 where only 1-2 outlier-free samples exist at -6/-5 dB
    yc = [100 * r["range_rmse_m"] if (r["range_rmse_m"] is not None and (label != "K=1 单帧" or r["snr_db"] >= -3)) else np.nan for r in rc]
    yd = [100 * r["range_rmse_m"] if (r["range_rmse_m"] is not None and (label != "K=1 单帧" or r["snr_db"] >= -3)) else np.nan for r in rd]
    ax.plot(xs, yc, "-", color=col, marker=mk, ms=4.2, lw=2.1, label=f"{label}（TDL-C）")
    ax.plot(xs, yd, "--", color=col, lw=1.5, alpha=0.68, label=f"{label}（TDL-D）")
ax.set_title("(d) DD 导频直达径伪距估计 RMSE（亚分米级）")
ax.set_xlabel("1,000 km 处参考信噪比 (dB)")
ax.set_ylabel("伪距估计 RMSE (cm)")
ax.set_xlim(-6.5, 15.5)
ax.set_ylim(4, 17.5)
ax.annotate("15 dB TDL-C: 5.4 cm\n（约 0.18 ns 定时精度）", xy=(15, 5.4), xytext=(5.5, 7.3),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
            fontsize=9, color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#fca5a5"))
ax.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True, framealpha=0.94)

fig.suptitle("GRACE-FO-1 单星 OTFS 物理层精细性能扫描（1 dB 步进、5 s 过境步长、8 次过境、A 档新鲜 CPF）",
             fontsize=13.5, fontweight="bold", y=0.988)
fig.tight_layout(rect=[0, 0, 1, 0.965])
save_both(fig, "fig1_zh_physical_layer_1db.png")


# ==============================================================================
# 图 2：导航层定位性能与六代演进对比（1 dB 步进、5 s 步长、全 8 次过境）
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))

nav_series = [
    ("v2 新鲜 CPF + 9×5（自由高程）", "k1_5s/summary_v2_opt.json", "#d97706", "-.", "s", 1.7),
    ("v3 稠密 GLS + WGS84 DEM", "k1_5s/summary_v3_dem.json", "#2563eb", ":", "^", 1.8),
    ("v4 单帧 K=1 + 稀疏 FGO", "k1_5s/summary_fgo.json", "#0d9488", "-", "D", 2.0),
    ("v5 突发 K=4 + 稀疏 FGO", "k4_5s/summary_fgo.json", "#7c3aed", "-", "v", 2.1),
    ("v5 突发 K=8 + 稀疏 FGO", "k8_5s/summary_fgo.json", "#dc2626", "-", "o", 2.5),
]

# (a) 定位可用率 vs SNR (TDL-C)
ax = axes[0, 0]
for label, rel, col, ls, mk, lw in nav_series:
    rows = load_fine(rel, "C")
    xs = [r["snr_db"] for r in rows]
    ys = [100 * r["fix_availability"] for r in rows]
    ax.plot(xs, ys, label=label, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw)
ax.set_title("(a) 导航层定位可用率随信噪比变化（NTN-TDL-C）")
ax.set_xlabel("1,000 km 处参考信噪比 (dB)")
ax.set_ylabel("定位可用率 (%)")
ax.set_xlim(-6.5, 15.5)
ax.set_ylim(-2, 102)
ax.annotate("−6 dB 下 K=8 仍保持 67.3% 可用率\n（单帧 K=1 骤降至 7.0%）", xy=(-6, 67.3), xytext=(-2.5, 36),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
            fontsize=8.8, color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#fca5a5"))
ax.legend(loc="lower right", fontsize=8.3, frameon=True, framealpha=0.94)

# (b) 水平中位误差 vs SNR (TDL-C)
ax = axes[0, 1]
for label, rel, col, ls, mk, lw in nav_series:
    rows = load_fine(rel, "C")
    xs = [r["snr_db"] for r in rows]
    # Only plot points with >= 15% fix availability so sparse lucky fixes at -6 dB don't mislead
    ys = [r["horizontal_median_m"] if (r["horizontal_median_m"] is not None and r["fix_availability"] >= 0.15) else np.nan for r in rows]
    ax.plot(xs, ys, label=label, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=lw)
ax.set_yscale("log")
ax.set_title("(b) 水平定位中位误差随信噪比变化（NTN-TDL-C）")
ax.set_xlabel("1,000 km 处参考信噪比 (dB)")
ax.set_ylabel("水平中位误差 (m，对数坐标)")
ax.set_xlim(-6.5, 15.5)
ax.set_ylim(150, 32000)
ax.axhline(240, color="#64748b", linestyle=":", lw=1.2)
ax.text(2.5, 172, "晶振随机游走 × 单星几何天花板（约 235–245 m）", fontsize=8.6, color="#475569")
ax.annotate("0 dB 即触及 231 m 精度平台\n−6 dB 仍达 286 m", xy=(0, 231), xytext=(-5.6, 1250),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
            fontsize=8.8, color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#fca5a5"))
ax.legend(loc="upper right", fontsize=8.1, frameon=True, framealpha=0.94)

# (c) 六代演进 3D RMSE 对比（10 dB，8 次过境）
ax = axes[1, 0]
gen_labels = ["基线\n对角 WLS", "v1\n稠密 GLS", "v2\n新鲜 CPF\n+9×5 窗", "v3\n+WGS84\nDEM 先验", "v4\n单帧稀疏\nFGO", "v5\n突发 K=8\n+稀疏 FGO"]
gen_dirs = ["cpf_stress_baseline", "cpf_stress", "cpf_stress_opt", "cpf_stress_dem", "cpf_stress_fgo", "cpf_stress_burst8_fgo"]
x = np.arange(len(gen_labels))
w = 0.36
c10 = [load_orig_summary(g, "C")[10] for g in gen_dirs]
d10 = [load_orig_summary(g, "D")[10] for g in gen_dirs]
b1 = ax.bar(x - w / 2, c10, width=w, label="NTN-TDL-C（10 dB）", color="#0284c7", alpha=0.92)
b2 = ax.bar(x + w / 2, d10, width=w, label="NTN-TDL-D（10 dB）", color="#ea580c", alpha=0.92)
for b in list(b1) + list(b2):
    val = b.get_height()
    ax.text(b.get_x() + b.get_width() / 2, val + 0.45, f"{val:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
ax.set_title("(c) 六代方案演进 3D 定位 RMSE 对比（10 dB，8 次过境）")
ax.set_ylabel("三维定位 RMSE (km)")
ax.set_xticks(x)
ax.set_xticklabels(gen_labels, fontsize=8.6)
ax.set_ylim(0, 26.5)
ax.legend(loc="upper right", frameon=True)

# (d) v5 (K=8, 5 s 加密) 逐过境水平定位误差（8 次过境按仰角排序）
ax = axes[1, 1]
pp = json.load((FINE / "k8_5s/per_pass_fgo.json").open())
dates = sorted({r["date"] for r in pp})
items = []
for dt in dates:
    r15 = [r for r in pp if r["date"] == dt and r["tdl"] == "C" and r["snr_db"] == 15][0]
    r0 = [r for r in pp if r["date"] == dt and r["tdl"] == "C" and r["snr_db"] == 0][0]
    items.append((r15["peak_deg"], dt, r15["median_m"], r15["final_m"], r0["final_m"]))
items.sort(key=lambda t: t[0])
px = np.arange(len(items))
pw = 0.27
ax.bar(px - pw, [t[2] for t in items], width=pw, label="15 dB 全弧中位数", color="#0f766e")
ax.bar(px, [t[3] for t in items], width=pw, label="15 dB 末历元误差", color="#14b8a6")
ax.bar(px + pw, [t[4] for t in items], width=pw, label="0 dB 末历元误差", color="#f59e0b")
for i, t in enumerate(items):
    top = max(t[2], t[3], t[4])
    ax.text(i, top + 16, f"末:{t[3]:.0f}m", ha="center", va="bottom", fontsize=8.0, color="#0f766e", fontweight="bold")
ax.set_title("(d) v5（突发 K=8 + 稀疏 FGO）8 次过境逐过境水平误差（TDL-C）")
ax.set_ylabel("水平定位误差 (m)")
ax.set_xticks(px)
ax.set_xticklabels([f"{t[1][5:]}\n({t[0]:.1f}°)" for t in items], fontsize=8.4)
ax.set_ylim(0, 860)
ax.legend(loc="upper left", frameon=True)

fig.suptitle("GRACE-FO-1 单星 OTFS 导航层定位精度与全代际演进（1 dB SNR × 5 s 精细仿真）",
             fontsize=13.5, fontweight="bold", y=0.988)
fig.tight_layout(rect=[0, 0, 1, 0.965])
save_both(fig, "fig2_zh_positioning_evolution_1db.png")


# ==============================================================================
# 图 3：单次过境 2 s 加密累计定位收敛曲线（低仰角 21.4° vs 天顶 82.1°）
# ==============================================================================
tracks = json.load((FINE / "dense_tracks.json").open())
fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

panels = [
    ("2025-04-20", "(a) 低仰角过境 2025-04-20（峰值仰角 21.4°，2 s 步长）", (70, 25000)),
    ("2024-09-24", "(b) 近天顶过境 2024-09-24（峰值仰角 82.1°，2 s 步长）", (450, 95000)),
]
curve_specs = [
    ("k1_gls_free_snr15", "v2 单帧自由高程 GLS（15 dB）", "#64748b", "--", 1.8),
    ("k1_fgo_snr0", "v4 单帧 K=1 + 稀疏 FGO（0 dB）", "#f59e0b", "-.", 1.9),
    ("k1_fgo_snr15", "v4 单帧 K=1 + 稀疏 FGO（15 dB）", "#0284c7", "-", 2.0),
    ("k8_fgo_snr0", "v5 突发 K=8 + 稀疏 FGO（0 dB）", "#7c3aed", "-", 2.2),
    ("k8_fgo_snr15", "v5 突发 K=8 + 稀疏 FGO（15 dB）", "#dc2626", "-", 2.2),
]

for ax, (dt, title, ylim) in zip(axes, panels):
    for suffix, label, col, ls, lw in curve_specs:
        tr = tracks[f"{dt}_{suffix}"]
        t_arr = np.array(tr["t"])
        h_arr = np.array(tr["h"])
        end_str = f"{h_arr[-1]/1000:.1f} km" if h_arr[-1] >= 2000 else f"{h_arr[-1]:.0f} m"
        ax.plot(t_arr, h_arr, linestyle=ls, color=col, lw=lw, label=f"{label} → 末历元 {end_str}")
    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("过境历时 (s)")
    ax.set_ylabel("水平定位误差 (m，对数坐标)")
    ax.set_ylim(*ylim)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.94)

fig.suptitle("单星过境累计定位收敛过程精细对比（2 s 步长，NTN-TDL-C，A 档新鲜 CPF）",
             fontsize=13.2, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.955])
save_both(fig, "fig3_zh_dense_convergence_2s.png")


# ==============================================================================
# 图 4：边缘内存与求解耗时扩展性（31 点细步长扫描，N = 30..480，步长 15）
# ==============================================================================
comp = json.load((FINE / "complexity_dense.json").open())
fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))

ns_all = [r["n"] for r in comp]
ax = axes[0]
ax.plot(ns_all, [r["mem_gls_kb"] for r in comp], "-o", color="#dc2626", ms=3.8, lw=2.2, label="稠密 GLS 内存 O(N²) [KB]")
ax.plot(ns_all, [r["mem_fgo_kb"] for r in comp], "-s", color="#0284c7", ms=3.8, lw=2.2, label="全弧稀疏 FGO 内存 O(N) [KB]")
ax.plot(ns_all, [r["mem_sw_kb"] for r in comp], "-^", color="#0f766e", ms=3.8, lw=2.4, label="滑窗边缘化 SW-FGO 内存 O(W) [恒定 7.5 KB]")
ax.set_yscale("log")
ax.set_title("(a) 求解器核心矩阵峰值内存扩展曲线（步长 ΔN = 15）")
ax.set_xlabel("累计历元数 N（360 s 过境弧段）")
ax.set_ylabel("峰值矩阵内存占用 (KB，对数坐标)")
ax.set_xlim(15, 495)
ax.annotate("N=480 时：14.4 MB → 7.5 KB\n内存压缩 1,920×", xy=(480, 7.5), xytext=(240, 28),
            arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.4),
            fontsize=9.2, fontweight="bold", color="#0f766e",
            bbox=dict(boxstyle="round,pad=0.35", fc="#f0fdfa", ec="#5eead4"))
ax.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.94)

ax = axes[1]
valid_t = [r for r in comp if r["t_gls_ms"] is not None]
nt = [r["n"] for r in valid_t]
ax.plot(nt, [r["t_gls_ms"] for r in valid_t], "-o", color="#dc2626", ms=4.2, lw=2.2, label="稠密 GLS 实测耗时 O(N³)")
ax.plot(nt, [r["t_fgo_cold_ms"] for r in valid_t], "-s", color="#0284c7", ms=4.0, lw=2.0, label="稀疏 FGO 冷启动（6 起点）O(N)")
ax.plot(nt, [r["t_fgo_track_ms"] for r in valid_t], "-D", color="#7c3aed", ms=4.0, lw=2.0, label="稀疏 FGO 热追踪迭代 O(N)")
ax.plot(nt, [r["t_sw_ms"] for r in valid_t], "-^", color="#0f766e", ms=4.0, lw=2.2, label="滑窗边缘化 SW-FGO (W=30) O(W)")
ax.set_title("(b) 单历元解算实测耗时随历元数扩展（3 次中位数）")
ax.set_xlabel("累计历元数 N")
ax.set_ylabel("单次解算耗时 (ms)")
ax.set_xlim(15, max(nt) + 15)
ax.set_ylim(-1, max(r["t_gls_ms"] for r in valid_t) * 1.15)
ax.annotate("热追踪 / 滑窗均 < 1.5 ms\n较稠密 GLS 提速 25×–100×+", xy=(345, valid_t[-1]["t_fgo_track_ms"]), xytext=(155, 7.5),
            arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.3),
            fontsize=8.8, fontweight="bold", color="#0f766e",
            bbox=dict(boxstyle="round,pad=0.35", fc="#f0fdfa", ec="#5eead4"))
ax.legend(loc="upper left", fontsize=8.3, frameon=True, framealpha=0.94)

fig.suptitle("边缘轻量化性能评估：稠密 GLS vs 稀疏 FGO / 滑窗边缘化 SW-FGO（31 点细步长扫描）",
             fontsize=13.2, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.955])
save_both(fig, "fig4_zh_complexity_scaling_31pt.png")
