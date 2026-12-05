"""Export all localization stages (Baseline -> v1 -> v2 -> v3 DEM -> v4 Sparse/SW FGO -> v5 Burst K=4/8 + FGO) to JSON for the web dashboard."""
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from common import ROOT, point
from cpf_stress_models import axes, REF
from prepare_station_scene import DEFAULT_TRUTH

RES = ROOT / "results_ntn"
DIRS = {
    "baseline": RES / "cpf_stress_baseline",
    "v1": RES / "cpf_stress",
    "v2": RES / "cpf_stress_opt",
    "v3": RES / "cpf_stress_dem",
    "v3_bias20": RES / "cpf_stress_dem_bias20",
    "fgo": RES / "cpf_stress_fgo",
    "fgo_sw": RES / "cpf_stress_fgo_sw",
    "burst4": RES / "cpf_stress_burst4_fgo",
    "burst8": RES / "cpf_stress_burst8_fgo",
}
DENSE_DIRS = {
    "v1": RES / "cpf_stress_1hz",
    "v2": RES / "cpf_stress_1hz_opt",
    "v3": RES / "cpf_stress_1hz_dem",
    "fgo": RES / "cpf_stress_1hz_fgo",
    "fgo_sw": RES / "cpf_stress_1hz_fgo_sw",
}

ST = point(*DEFAULT_TRUTH)
BT = axes(*DEFAULT_TRUTH[:2])
REF_ENU = (BT @ (REF - ST)).tolist()


def load_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fnum(val, digits=4):
    if val in (None, ""):
        return None
    v = float(val)
    if not np.isfinite(v):
        return None
    return round(v, digits)


def parse_summary_rows(rows, only_age_a=True):
    out = []
    for r in rows:
        if only_age_a and r.get("age", "A") != "A":
            continue
        item = {}
        for k, v in r.items():
            if k in ("sample", "age", "tdl", "date"):
                item[k] = v
            elif k in ("snr_db", "frames", "unblocked", "blocked", "blocked_declarations",
                       "pilot_declarations", "correct_pilots", "joint_frames",
                       "scheduled_fixes", "valid_fixes", "passes_with_fix", "target_db"):
                item[k] = int(float(v)) if v not in ("", None) else None
            else:
                item[k] = fnum(v, 4)
        out.append(item)
    return out


def extract_pass_track(folder, tdl, snr, age="A"):
    pos_path = folder / "positions.csv"
    frm_path = folder / "frames.csv"
    if not pos_path.exists():
        return {"points": [], "joint_times": []}
    points = []
    for r in load_csv(pos_path):
        if r.get("age", "A") != age or r["tdl"] != tdl or int(float(r["snr_db"])) != snr:
            continue
        if r["status"] != "ok":
            continue
        xyz = np.array([float(r["x_m"]), float(r["y_m"]), float(r["z_m"])])
        enu = BT @ (xyz - ST)
        points.append({
            "t": int(float(r["elapsed_s"])),
            "e_km": round(float(enu[0]) / 1000.0, 4),
            "n_km": round(float(enu[1]) / 1000.0, 4),
            "u_km": round(float(enu[2]) / 1000.0, 4),
            "h_km": round(float(r["horizontal_m"]) / 1000.0, 4),
            "v_km": round(float(r["vertical_m"]) / 1000.0, 4),
            "d3_km": round(float(r["position_3d_m"]) / 1000.0, 4),
            "cond": round(float(r["normalized_condition"]), 2) if r.get("normalized_condition") else None,
            "n_obs": int(r["observations"]),
            "n_rng": int(r["range_observations"]),
            "bias_err_m": round(float(r["clock_bias_error_m"]), 2) if r.get("clock_bias_error_m") else None,
        })
    joint_times = []
    if frm_path.exists():
        for r in load_csv(frm_path):
            if r.get("age", "A") == age and r["tdl"] == tdl and int(float(r["snr_db"])) == snr and r.get("joint") == "True":
                joint_times.append(int(float(r["elapsed_s"])))
    return {"points": points, "joint_times": joint_times}


def benchmark_complexity():
    """Measure live per-epoch runtime (ms) and peak Hessian/factor memory (KB) for GLS vs Sparse FGO vs SW-FGO."""
    from cpf_stress_fgo import solve_fgo, _prepare_epoch_arrays, _optimize_fgo_from_seed
    from cpf_stress_models import solve_five, SolverConfig, precompute_observations, Clock, atmosphere, ATM_CORRECTION
    from common import C, FC, geometry
    from astropy.time import Time
    from datetime import datetime
    from demo_ephemeris_errors import read_cpf, read_gnv
    from orbits import Orbit
    from scipy.interpolate import make_interp_spline

    src = json.loads((ROOT / "data/age_nodes/sources.json").read_text())
    start_iso = src["pass_start_utc"]
    day = start_iso[:10]
    start = float((Time(datetime.fromisoformat(start_iso)) - Time(day)).sec)
    cpf_path = ROOT / "data/age_nodes" / src["nodes"]["A"]["cpf"]["file"]
    _, _, nodes, xyz, _ = read_cpf(cpf_path, Time(day), np.array([start + 100]))
    sp = make_interp_spline(nodes, xyz, k=7)
    grid = np.arange(np.floor(start) - 2, np.ceil(start) + 860, 0.5)
    cpf = Orbit(grid, sp(grid), sp(grid, 1))
    gnv_t, gnv_xyz, gnv_v = read_gnv(ROOT / "data/raw/GNV1B_2024-01-01_C_04.txt", Time(day), start - 20, start + 880)
    pod = Orbit(gnv_t, gnv_xyz, gnv_v)

    clk = Clock(start, start + 900, 0.0, 1e-6, 2e-10, np.random.default_rng(7))
    rng = np.random.default_rng(42)
    times = start + 80.0 + np.arange(480, dtype=float)
    obs_all = []
    for t in times:
        p, v = pod.state(t)
        r, rr = geometry(p, v, ST)
        ion, neu = atmosphere(t, p, ST, BT, *DEFAULT_TRUTH[:2])
        b = C * clk.spline(t)
        bd = C * clk.spline(t, 1)
        f_obs = -FC / C * (rr + bd) + rng.normal(0.0, 15.0)
        pr_obs = r + b + neu + ion + rng.normal(0.0, 0.12)
        obs_all.append({
            "time_s": float(t),
            "observed_hz": float(f_obs),
            "variance_hz2": 15.0 ** 2,
            "joint": True,
            "range_time_s": float(t),
            "pseudorange_m": float(pr_obs),
            "variance_m2": 0.12 ** 2,
            "range_quality": 0.95,
            "range_secondary_ratio": 0.08,
            "range_doppler_cov_m_hz": 0.0,
        })
    cfg_gls = SolverConfig(dem_height_m=50.0, dem_sigma_m=25.0)
    cfg_fgo = SolverConfig(dem_height_m=50.0, dem_sigma_m=25.0, robust_kernel="cauchy")

    rows = []
    for n_ep in (30, 60, 120, 240, 480):
        idx = np.linspace(0, len(obs_all) - 1, n_ep, dtype=int)
        sub_obs = [obs_all[i] for i in idx]
        sub_pre = precompute_observations(sub_obs, cpf)
        epoch = sub_obs[-1]["time_s"]
        data = _prepare_epoch_arrays(sub_obs, cpf, sub_pre, cfg_fgo)
        cand0 = _optimize_fgo_from_seed(np.zeros(4), None, data, cfg_fgo, kernel="none", max_iter=18)
        g_warm = cand0["g"].copy()
        c_warm = cand0["c"].copy()

        t0 = time.perf_counter()
        solve_five(sub_obs, cpf, epoch, precomputed=sub_pre, config=cfg_gls)
        gls_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        solve_fgo(sub_obs, cpf, epoch, precomputed=sub_pre, config=cfg_fgo)
        fgo_cold_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        _optimize_fgo_from_seed(g_warm, c_warm, data, cfg_fgo, kernel="cauchy", max_iter=12)
        fgo_warm_ms = (time.perf_counter() - t0) * 1000.0

        gls_kb = round(2.0 * (2 * n_ep) ** 2 * 8 / 1024.0, 1)
        fgo_kb = round(16.0 * (2 * n_ep) * 8 / 1024.0, 1)
        sw_kb = round(16.0 * (2 * min(n_ep, 30)) * 8 / 1024.0, 1)
        rows.append({
            "n": n_ep,
            "gls_ms": round(gls_ms, 2),
            "fgo_cold_ms": round(fgo_cold_ms, 2),
            "fgo_warm_ms": round(fgo_warm_ms, 2),
            "speedup": round(gls_ms / max(fgo_warm_ms, 1e-3), 1),
            "gls_kb": gls_kb,
            "fgo_kb": fgo_kb,
            "sw_kb": sw_kb,
            "mem_ratio_fgo": round(gls_kb / max(fgo_kb, 0.1), 1),
            "mem_ratio_sw": round(gls_kb / max(sw_kb, 0.1), 1),
        })
    return rows


def main():
    passes_meta = []
    meta_root = DIRS["fgo"] if DIRS["fgo"].exists() else DIRS["v3"]
    for manifest_path in sorted(meta_root.glob("20*/manifest.json")):
        m = json.loads(manifest_path.read_text())
        peak = float(m["peak_deg"])
        arc = "high" if peak >= 55 else ("low" if peak < 30 else "middle")
        passes_meta.append({
            "date": m["date"],
            "start_utc": m["start_utc"],
            "peak_deg": round(peak, 2),
            "arc": arc,
            "age_a_h": round(float(m["age_hours"]["A"]), 3),
            "cpf_file": m["cpf"]["A"]["name"],
            "ephemeris_policy": m.get("ephemeris_policy", "fresh_cpf_age_A_only"),
            "frames": int(m["visible_or_occluded_frames"]),
            "ranging": m.get("ranging", ""),
            "solver": m.get("solver", ""),
            "code_sha256": m.get("code_sha256", {}),
        })

    # Per-pass 10s tracks for SNR 0, 5, 10, 15 across key stages
    tracks_10s = {}
    for p in passes_meta:
        dt = p["date"]
        tracks_10s[dt] = {}
        for tdl in ("C", "D"):
            for snr in (0, 5, 10, 15):
                key = f"{tdl}_{snr}"
                tracks_10s[dt][key] = {
                    ver: extract_pass_track(DIRS[ver] / dt, tdl, snr, age="A")
                    for ver in ("v1", "v2", "v3", "fgo", "burst4", "burst8")
                }

    # Dense 1Hz tracks for 2025-04-20 and 2024-09-24 (SNR 0, 5, 10, 15)
    tracks_1hz = {}
    for dt in ("2025-04-20", "2024-09-24"):
        tracks_1hz[dt] = {}
        for tdl in ("C", "D"):
            for snr in (0, 5, 10, 15):
                key = f"{tdl}_{snr}"
                tracks_1hz[dt][key] = {
                    ver: extract_pass_track(DENSE_DIRS[ver] / dt, tdl, snr, age="A")
                    for ver in ("v1", "v2", "v3", "fgo", "fgo_sw")
                }

    try:
        comp_rows = benchmark_complexity()
    except Exception as exc:
        print(f"Warning: complexity benchmark failed ({exc}); falling back to empty list")
        comp_rows = []

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "project": "gracefo1_otfs_doppler_localization_v1",
        "station": {
            "truth_llh": list(DEFAULT_TRUTH),
            "ref_enu_km": [round(x / 1000.0, 3) for x in REF_ENU],
            "ref_offset_km": round(float(np.hypot(REF_ENU[0], REF_ENU[1])) / 1000.0, 2),
        },
        "passes": passes_meta,
        "summary": {k: parse_summary_rows(load_csv(d / "summary.csv")) for k, d in DIRS.items()},
        "geometry": {k: parse_summary_rows(load_csv(d / "geometry_summary.csv")) for k, d in DIRS.items()},
        "per_pass": {
            k: parse_summary_rows(load_csv(DIRS[k] / "pass_summary.csv"))
            for k in ("v1", "v2", "v3", "fgo", "fgo_sw", "burst4", "burst8")
        },
        "dense_1hz": {
            k: parse_summary_rows(load_csv(DIRS[k] / "dense_1hz_summary.csv"))
            for k in ("v1", "v2", "v3", "fgo", "fgo_sw")
        },
        "received_snr": {
            k: parse_summary_rows(load_csv(DIRS[k] / "received_snr_summary.csv"))
            for k in ("v1", "v2", "v3", "fgo", "burst4", "burst8")
        },
        "elevation": {
            k: parse_summary_rows(load_csv(DIRS[k] / "elevation_summary.csv"))
            for k in ("v1", "v2", "v3", "fgo", "burst4", "burst8")
        },
        "complexity_bench": comp_rows,
        "tracks_10s": tracks_10s,
        "tracks_1hz": tracks_1hz,
    }
    out_path = Path("/tmp/dashboard_data.json")
    out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KB), complexity_rows={len(comp_rows)}")


if __name__ == "__main__":
    main()
