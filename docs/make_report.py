"""Generate docs/REPORT_ZH.md + figures for gracefo1_otfs_doppler_localization_v1."""
import csv, json, shutil, sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.time import Time
from scipy.interpolate import make_interp_spline
from scipy.optimize import least_squares

ROOT = Path("/workspace/gracefo1_otfs_doppler_localization_v1")
sys.path.insert(0, str(ROOT))
from common import C, FC, REF_LLH, point, geometry
from orbits import Orbit
from demo_ephemeris_errors import read_cpf
from prepare_station_scene import DEFAULT_TRUTH
from cpf_stress_models import REF, BASIS, ATM_CORRECTION, atmosphere, axes

RES = ROOT / "results_ntn"
BASE = RES / "cpf_stress_baseline"
OPT = RES / "cpf_stress"
DENSE = RES / "cpf_stress_1hz"
DOCS = ROOT / "docs"
FIG = DOCS / "figures"
FIG.mkdir(parents=True, exist_ok=True)
ST = point(*DEFAULT_TRUTH)
BT = axes(*DEFAULT_TRUTH[:2])
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
CC = {"C": "#12647d", "D": "#b3432c"}


# ---------------------------------------------------------------- original solver (baseline)
def solve_five_baseline(obs, cpf, epoch, previous=None):
    ranges = [r for r in obs if r["joint"]]
    if len(obs) < 8 or not ranges:
        return None, previous
    t = np.array([r["time_s"] for r in obs]); tr = np.array([r["range_time_s"] for r in ranges])
    yf = np.array([r["observed_hz"] for r in obs]); yr = np.array([r["pseudorange_m"] for r in ranges])
    sf = np.sqrt(np.maximum(1., [r["variance_hz2"] for r in obs]))
    sr = np.sqrt(np.maximum(1., [r["variance_m2"] for r in ranges]))
    pr = cpf.state(tr)[0]; pf, vf = cpf.state(t)
    i, n = atmosphere(tr, pr, REF, BASIS, *REF_LLH[:2])
    ip, np_ = atmosphere(t + .25, cpf.state(t + .25)[0], REF, BASIS, *REF_LLH[:2])
    im, nm = atmosphere(t - .25, cpf.state(t - .25)[0], REF, BASIS, *REF_LLH[:2])
    yr = yr - ATM_CORRECTION * (i + n)
    yf = yf + FC / C * ATM_CORRECTION * ((np_ - ip) - (nm - im)) / .5
    center = np.mean(tr); dt = tr - center

    def residual(x):
        st = REF + x[:3] @ BASIS
        _, rate = geometry(pf, vf, st)
        return np.r_[(np.linalg.norm(pr - st, axis=1) + x[3] + dt * x[4] - yr) / sr, (-FC / C * (rate + x[4]) - yf) / sf]

    def jac(x):
        st = REF + x[:3] @ BASIS
        dr = pr - st; df = pf - st
        ur = dr / np.linalg.norm(dr, axis=1)[:, None]
        rf = np.linalg.norm(df, axis=1); uf = df / rf[:, None]
        rate = np.sum(uf * vf, axis=1); jrate = (-vf + uf * rate[:, None]) / rf[:, None]
        return np.vstack([np.column_stack([-ur @ BASIS.T, np.ones(len(dt)), dt]) / sr[:, None],
                          (-FC / C) * np.column_stack([jrate @ BASIS.T, np.zeros(len(t)), np.ones(len(t))]) / sf[:, None]])

    seeds = [np.zeros(5)]
    if previous is not None:
        last, tc = previous; w = last.copy(); w[3] += (center - tc) * w[4]; seeds.insert(0, w)
    fits = [v for v in (least_squares(residual, s, jac=jac, x_scale="jac", max_nfev=100) for s in seeds)
            if v.success and np.isfinite(v.x).all()]
    if not fits:
        return None, previous
    fit = min(fits, key=lambda v: v.cost)
    design = fit.jac / np.maximum(np.linalg.norm(fit.jac, axis=0), 1e-30)
    if np.linalg.matrix_rank(design) < 5:
        return None, previous
    return REF + fit.x[:3] @ BASIS, (fit.x, center)


# ---------------------------------------------------------------- helpers
def load_csv(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fv(r, k):
    v = (r or {}).get(k, "")
    return float(v) if v not in ("", None) else None


def pct(b, o):
    return "—" if b in (None, 0) or o is None else f"{(o - b) / b * 100:+.0f}%"


def km(v):
    return "—" if v is None else f"{v / 1000:.2f}"


def load_pass(folder):
    man = json.loads((folder / "manifest.json").read_text())
    s = datetime.fromisoformat(man["start_utc"])
    day = s.replace(hour=0, minute=0, second=0, microsecond=0)
    start = (s - day).total_seconds()
    name = man["cpf"]["A"]["name"]
    f = ROOT / "data/multipass/cpf" / name
    if not f.exists():
        f = ROOT / "data/age_nodes" / name
    _, _, nodes, xyz, _ = read_cpf(f, Time(day), np.array([start + 100]))
    sp = make_interp_spline(nodes, xyz, k=7)
    g = np.arange(np.floor(start) - 2, np.ceil(start) + 860, .5)
    frames = load_csv(folder / "frames.csv")
    for r in frames:
        r["pilot"] = r["pilot"] == "True"; r["joint"] = r["joint"] == "True"
        for k in ("time_s", "range_time_s", "pseudorange_m", "variance_m2", "observed_hz", "variance_hz2"):
            if r.get(k):
                r[k] = float(r[k])
    return man, start, Orbit(g, sp(g), sp(g, 1)), frames


def baseline_track(start, cpf, frames, tdl, snr):
    group = [r for r in frames if r["age"] == "A" and r["tdl"] == tdl and r["snr_db"] == str(snr)]
    times = sorted({int(float(r["elapsed_s"])) for r in group})
    out, prev = {}, None
    for t in times[7:]:
        epoch = start + t + .012
        obs = [r for r in group if r["pilot"] and max(r.get("range_time_s") or 0, r["time_s"]) <= epoch]
        pos, prev = solve_five_baseline(obs, cpf, epoch, prev)
        if pos is not None:
            enu = BT @ (pos - ST)
            out[t] = (np.hypot(*enu[:2]), enu[2])
    return out


def opt_track(folder, tdl, snr):
    out = {}
    for r in load_csv(folder / "positions.csv"):
        if r["age"] == "A" and r["tdl"] == tdl and r["snr_db"] == str(snr) and r["status"] == "ok":
            out[int(float(r["elapsed_s"]))] = (float(r["horizontal_m"]), float(r["vertical_m"]))
    return out


# ---------------------------------------------------------------- figures
shutil.copy2(OPT / "cpf_snr.png", FIG / "fig1_cpf_snr_optimized.png")

# Fig 2: summary comparison (age A, 3D & vertical RMSE vs SNR)
bs = {(r["sample"], r["age"], r["tdl"], r["snr_db"]): r for r in load_csv(BASE / "summary.csv")}
os_ = {(r["sample"], r["age"], r["tdl"], r["snr_db"]): r for r in load_csv(OPT / "summary.csv")}
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")
for tdl in ("C", "D"):
    snrs = [5, 10, 15]
    for j, key in enumerate(("horizontal_rmse_m", "vertical_rmse_m", "position_3d_rmse_m")):
        b = [fv(bs.get(("all", "A", tdl, str(s))), key) for s in snrs]
        o = [fv(os_.get(("all", "A", tdl, str(s))), key) for s in snrs]
        ax[j].plot(snrs, np.array(b, float) / 1e3, "o--", color=CC[tdl], alpha=.55, label=f"TDL-{tdl} baseline")
        ax[j].plot(snrs, np.array(o, float) / 1e3, "o-", color=CC[tdl], lw=2.2, label=f"TDL-{tdl} optimized")
for a, t in zip(ax, ("Horizontal RMSE", "Vertical RMSE", "3D RMSE")):
    a.set(title=t, xlabel="Reference SNR (dB)", ylabel="km", xticks=[5, 10, 15]); a.grid(alpha=.25)
ax[0].legend(frameon=False, fontsize=8)
fig.suptitle("Eight Wuhan passes, CPF age A: baseline WLS vs optimized GLS", fontsize=13)
fig.savefig(FIG / "fig2_summary_baseline_vs_optimized.png", dpi=150); plt.close(fig)

# Fig 3: geometry groups
bg = {(r["sample"], r["age"], r["tdl"], r["snr_db"]): r for r in load_csv(BASE / "geometry_summary.csv")}
og = {(r["sample"], r["age"], r["tdl"], r["snr_db"]): r for r in load_csv(OPT / "geometry_summary.csv")}
groups = [g for g in ("low", "middle", "high") if ("%s" % g, "A", "C", "15") in bg]
fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for a, tdl in zip(ax, ("C", "D")):
    x = np.arange(len(groups)); w = .2
    for k, (snr, shade) in enumerate((("10", .55), ("15", 1.))):
        b = [fv(bg.get((g, "A", tdl, snr)), "horizontal_rmse_m") or np.nan for g in groups]
        o = [fv(og.get((g, "A", tdl, snr)), "horizontal_rmse_m") or np.nan for g in groups]
        a.bar(x + (2 * k - 1.5) * w, np.array(b) / 1e3, w, color="#999999", alpha=shade, label=f"baseline {snr} dB")
        a.bar(x + (2 * k - .5) * w, np.array(o) / 1e3, w, color=CC[tdl], alpha=shade, label=f"optimized {snr} dB")
    a.set(xticks=x, xticklabels=[f"{g} arc" for g in groups], ylabel="Horizontal RMSE (km)", title=f"NTN-TDL-{tdl}, age A")
    a.set_yscale("log"); a.grid(alpha=.25, axis="y"); a.legend(frameon=False, fontsize=8)
fig.savefig(FIG / "fig3_geometry_groups.png", dpi=150); plt.close(fig)

# Fig 4 + table: per-pass final horizontal error (10 s, A, 15 dB), baseline recomputed with original solver
pass_rows = []
for folder in sorted(OPT.glob("20*")):
    if not (folder / "manifest.json").exists():
        continue
    man, start, cpf, frames = load_pass(folder)
    for tdl in ("C", "D"):
        bt = baseline_track(start, cpf, frames, tdl, 15)
        ot = opt_track(folder, tdl, 15)
        bh = np.array([v[0] for v in bt.values()]); oh = np.array([v[0] for v in ot.values()])
        pass_rows.append(dict(date=folder.name, peak=man["peak_deg"], tdl=tdl,
                              b_final=bh[-1] if len(bh) else None, o_final=oh[-1] if len(oh) else None,
                              b_med=float(np.median(bh)) if len(bh) else None, o_med=float(np.median(oh)) if len(oh) else None,
                              b_n=len(bh), o_n=len(oh)))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained", sharey=True)
for a, tdl in zip(ax, ("C", "D")):
    rows = [r for r in pass_rows if r["tdl"] == tdl]
    x = np.arange(len(rows))
    a.bar(x - .2, [(r["b_final"] or np.nan) / 1e3 for r in rows], .4, color="#999999", label="baseline")
    a.bar(x + .2, [(r["o_final"] or np.nan) / 1e3 for r in rows], .4, color=CC[tdl], label="optimized")
    a.set(xticks=x, xticklabels=[f"{r['date']}\n{r['peak']:.0f}°" for r in rows], title=f"Final-epoch horizontal error, TDL-{tdl}, 15 dB",
          ylabel="km"); a.set_yscale("log"); a.grid(alpha=.25, axis="y"); a.legend(frameon=False)
    a.tick_params(axis="x", labelsize=8)
fig.savefig(FIG / "fig4_per_pass_final_error.png", dpi=150); plt.close(fig)

# Fig 5: dense 1 Hz convergence curves
dense_rows = []
fig, ax = plt.subplots(2, 2, figsize=(13, 7.5), layout="constrained")
for i, date in enumerate(("2024-09-24", "2025-04-20")):
    folder = DENSE / date
    man, start, cpf, frames = load_pass(folder)
    for j, tdl in enumerate(("C", "D")):
        a = ax[i, j]
        for snr, ls in ((10, ":"), (15, "-")):
            bt = baseline_track(start, cpf, frames, tdl, snr); ot = opt_track(folder, tdl, snr)
            if bt:
                a.plot(list(bt), [v[0] / 1e3 for v in bt.values()], ls, color="#888888", lw=1.4, label=f"baseline {snr} dB")
            if ot:
                a.plot(list(ot), [v[0] / 1e3 for v in ot.values()], ls, color=CC[tdl], lw=2, label=f"optimized {snr} dB")
            dense_rows.append(dict(date=date, peak=man["peak_deg"], tdl=tdl, snr=snr,
                                   b_final=list(bt.values())[-1][0] if bt else None,
                                   o_final=list(ot.values())[-1][0] if ot else None))
        a.set(title=f"{date} (peak {man['peak_deg']:.1f}°), TDL-{tdl}, 1 Hz", xlabel="Elapsed time (s)", ylabel="Horizontal error (km)")
        a.set_yscale("log"); a.grid(alpha=.25); a.legend(frameon=False, fontsize=8)
fig.savefig(FIG / "fig5_dense_convergence.png", dpi=150); plt.close(fig)

# Fig 6: observation errors vs elevation (all 8 passes, age A, 15 dB)
el_d, er_d, el_r, er_r = {"C": [], "D": []}, {"C": [], "D": []}, {"C": [], "D": []}, {"C": [], "D": []}
for folder in sorted(OPT.glob("20*")):
    for r in load_csv(folder / "frames.csv"):
        if r["age"] != "A" or r["snr_db"] != "15" or r["blocked"] == "True":
            continue
        if r.get("doppler_error_hz") and r["correct_pilot"] == "True":
            el_d[r["tdl"]].append(float(r["elevation_deg"])); er_d[r["tdl"]].append(float(r["doppler_error_hz"]))
        if r.get("range_error_m"):
            el_r[r["tdl"]].append(float(r["elevation_deg"])); er_r[r["tdl"]].append(float(r["range_error_m"]))
fig, ax = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
for tdl in ("C", "D"):
    ax[0].scatter(el_d[tdl], er_d[tdl], s=9, alpha=.5, color=CC[tdl], label=f"TDL-{tdl}")
    ax[1].scatter(el_r[tdl], er_r[tdl], s=12, alpha=.6, color=CC[tdl], label=f"TDL-{tdl}")
ax[0].set(title="Pilot Doppler error (correct detections)", xlabel="Elevation (deg)", ylabel="Hz")
ax[1].set(title="DD-pilot pseudorange error vs physical path (incl. clock+atm)", xlabel="Elevation (deg)", ylabel="m")
for a in ax:
    a.grid(alpha=.25); a.legend(frameon=False)
fig.suptitle("Receiver observations, eight passes, CPF age A, 15 dB", fontsize=12)
fig.savefig(FIG / "fig6_observation_errors.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- tables for markdown
def summary_table():
    lines = ["| 龄期 | 信道 | SNR | 检出率 | 联合可用率 | 定位可用率 | 水平中位数 (km) | 水平 RMSE (km) | 垂直 RMSE (km) | 三维 RMSE (km) | 三维变化 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for age in ("A", "D"):
        for tdl in ("C", "D"):
            for snr in ("5", "10", "15"):
                b, o = bs.get(("all", age, tdl, snr)), os_.get(("all", age, tdl, snr))
                if not b or not o:
                    continue
                lines.append(
                    f"| {age} | {tdl} | {snr} | {fv(o,'detection_probability'):.2f} | {fv(o,'joint_availability'):.3f} | "
                    f"{fv(b,'fix_availability'):.2f} → {fv(o,'fix_availability'):.2f} | "
                    f"{km(fv(b,'horizontal_median_m'))} → {km(fv(o,'horizontal_median_m'))} | "
                    f"{km(fv(b,'horizontal_rmse_m'))} → {km(fv(o,'horizontal_rmse_m'))} | "
                    f"{km(fv(b,'vertical_rmse_m'))} → {km(fv(o,'vertical_rmse_m'))} | "
                    f"{km(fv(b,'position_3d_rmse_m'))} → {km(fv(o,'position_3d_rmse_m'))} | "
                    f"{pct(fv(b,'position_3d_rmse_m'), fv(o,'position_3d_rmse_m'))} |")
    return "\n".join(lines)


def geometry_table():
    lines = ["| 过境组 | 信道 | SNR | 水平 RMSE (km) | 垂直 RMSE (km) | 三维 RMSE (km) | 三维变化 |", "|---|---|---|---|---|---|---|"]
    for g in groups:
        for tdl in ("C", "D"):
            for snr in ("10", "15"):
                b, o = bg.get((g, "A", tdl, snr)), og.get((g, "A", tdl, snr))
                if fv(b, "horizontal_rmse_m") is None or fv(o, "horizontal_rmse_m") is None:
                    continue
                lines.append(f"| {g} | {tdl} | {snr} | {km(fv(b,'horizontal_rmse_m'))} → {km(fv(o,'horizontal_rmse_m'))} | "
                             f"{km(fv(b,'vertical_rmse_m'))} → {km(fv(o,'vertical_rmse_m'))} | "
                             f"{km(fv(b,'position_3d_rmse_m'))} → {km(fv(o,'position_3d_rmse_m'))} | "
                             f"{pct(fv(b,'position_3d_rmse_m'), fv(o,'position_3d_rmse_m'))} |")
    return "\n".join(lines)


def pass_table():
    lines = ["| 过境 | 峰值仰角 | 信道 | 有效解数 | 水平误差中位数 (km) | 末历元水平误差 (km) | 末历元变化 |", "|---|---|---|---|---|---|---|"]
    for r in pass_rows:
        lines.append(f"| {r['date']} | {r['peak']:.1f}° | {r['tdl']} | {r['b_n']} → {r['o_n']} | {km(r['b_med'])} → {km(r['o_med'])} | "
                     f"{km(r['b_final'])} → {km(r['o_final'])} | {pct(r['b_final'], r['o_final'])} |")
    return "\n".join(lines)


def dense_table():
    bd = {(r["date"], r["age"], r["tdl"], r["snr_db"]): r for r in load_csv(BASE / "dense_1hz_summary.csv")}
    od = {(r["date"], r["age"], r["tdl"], r["snr_db"]): r for r in load_csv(OPT / "dense_1hz_summary.csv")}
    lines = ["| 过境 | 信道 | SNR | 有效解数 | 水平中位数 (km) | 水平 RMSE (km) | 垂直 RMSE (km) | 三维 RMSE (km) | 三维变化 |", "|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(bd):
        if k[3] not in ("5", "10", "15"):
            continue
        b, o = bd[k], od.get(k)
        if fv(b, "horizontal_rmse_m") is None and fv(o, "horizontal_rmse_m") is None:
            continue
        lines.append(f"| {k[0]} | {k[2]} | {k[3]} | {b['valid_fixes']} → {o['valid_fixes']} | {km(fv(b,'horizontal_median_m'))} → {km(fv(o,'horizontal_median_m'))} | "
                     f"{km(fv(b,'horizontal_rmse_m'))} → {km(fv(o,'horizontal_rmse_m'))} | "
                     f"{km(fv(b,'vertical_rmse_m'))} → {km(fv(o,'vertical_rmse_m'))} | "
                     f"{km(fv(b,'position_3d_rmse_m'))} → {km(fv(o,'position_3d_rmse_m'))} | "
                     f"{pct(fv(b,'position_3d_rmse_m'), fv(o,'position_3d_rmse_m'))} |")
    return "\n".join(lines)


def obs_stats():
    out = []
    for tdl in ("C", "D"):
        d = np.abs(er_d[tdl]); r = np.abs(er_r[tdl])
        out.append(f"| {tdl} | {len(d)} | {np.median(d):.1f} | {np.percentile(d,95):.1f} | {d.max():.1f} | {len(r)} | "
                   f"{np.median(r):.3f} | {np.percentile(r,95):.3f} |")
    return "| 信道 | 正确检出帧 | 多普勒误差中位数 (Hz) | P95 (Hz) | 最大 (Hz) | 测距帧 | 伪距误差中位数 (m) | P95 (m) |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(out)


passes_meta = load_csv(OPT / "passes.csv")
pass_list = "\n".join(f"| {p['date']} | {float(p['peak_deg']):.1f}° | {p['arc']} | " +
                      " / ".join(f"{float(p[f'cpf_{a}_age_h']):.1f}" for a in "ABCD" if p.get(f"cpf_{a}_age_h")) + " |"
                      for p in passes_meta)

TEMPLATE_TEXT = (DOCS / "report_template.md").read_text(encoding="utf-8")
md = TEMPLATE_TEXT.format(
    generated=datetime.now().strftime("%Y-%m-%d %H:%M"),
    pass_list=pass_list,
    summary_table=summary_table(),
    geometry_table=geometry_table(),
    pass_table=pass_table(),
    dense_table=dense_table(),
    obs_table=obs_stats(),
)
(DOCS / "REPORT_ZH.md").write_text(md, encoding="utf-8")
print("REPORT_OK", DOCS / "REPORT_ZH.md")
print(sorted(p.name for p in FIG.glob("*.png")))

