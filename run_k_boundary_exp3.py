"""Experiment 3: Physical Boundary Stress Tests & Mechanism Attribution (WORKERS=24).

Sub-experiments (all on waveform frame(120), NTN-TDL-C, zero ground-truth leakage):
  - Exp 3A (Channel Dynamics / Coherence Time T_c):
      local_doppler_hz in (0, 5, 15, 25, 50, 100) Hz across all 8 passes (STEP=30s),
      SNR_frame in (0, 15) dB, comparing fixed-peak-power (k4, k8, k16_adapt, k32_adapt)
      and equal-duration 32*T_f split fusion (8xK4, 4xK8, 2xK16_adapt, 1xK32_adapt).
  - Exp 3B (Station-to-REF Baseline Offset & Elevation Stress):
      baseline_km in (10, 54, 90) km on 2025-04-20 (21.4deg), 2024-11-20 (40.7deg),
      2024-09-24 (82.1deg) at STEP=15s, SNR_frame in (0, 15) dB, comparing std vs adapt
      (max_ppm=3.6e-6) across K in {4, 8, 16, 32}.
  - Exp 3C (Equal Total Energy Non-Coherent Combining Loss):
      SNR_tot in (0, 3, 6, 9, 12, 15, 18, 21) dB across all 8 passes (STEP=20s)
      for K in {1, 4, 8, 16_adapt, 32_adapt}.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

import run_cpf_stress as rcs
from burst_ablation import compute_nominal_center_time, fuse_split_observations
from common import C, FC, FS, REF_LLH, ROOT, dump, geometry, point
from cpf_stress_iq import paths
from cpf_stress_models import REF, axes, look
from k_selection_ablation import (
    make_drift_hyps,
    precompute_noise_corr,
    precompute_slot_corrs,
    receive_k_fast,
    render_slot_bank_ext,
)
from prepare_station_scene import DEFAULT_TRUTH
from run_fine_sweep import _build_pass_context
from waveform import frame, protocol

OUT_DIR = ROOT / "results_ntn/k_boundary_exp3"
WORKERS = 24

FD_GRID = (0, 5, 15, 25, 50, 100)
EXP3A_SNRS = (0, 15)
EXP3A_STEP_S = 30

BASELINE_KM_GRID = (10.0, 53.8, 90.0)
EXP3B_PASSES = ("2025-04-20", "2024-11-20", "2024-09-24")
EXP3B_SNRS = (0, 15)
EXP3B_STEP_S = 15

EXP3C_SNR_TOT = (0, 3, 6, 9, 12, 15, 18, 21)
EXP3C_STEP_S = 20
EXP3C_MODES = (
    ("k1_eqE", 1, False),
    ("k4_eqE", 4, False),
    ("k8_eqE", 8, False),
    ("k16_adapt_eqE", 16, True),
    ("k32_adapt_eqE", 32, True),
)

STATE = {}


def _log(msg):
    print(msg, flush=True)
    with open(OUT_DIR / "run.log", "a", encoding="utf-8") as lf:
        lf.write(msg + "\n")


def build_scaled_truth(ctx, baseline_km):
    """Build a truth dict whose station lies at exact baseline_km from REF along DEFAULT_TRUTH azimuth."""
    d_ref = float(np.linalg.norm(point(*DEFAULT_TRUTH) - REF) / 1.0e3)
    # 2-iteration refinement on geographic (lon, lat) scale to match exact ECEF baseline_km
    sc = float(baseline_km) / d_ref
    for _ in range(3):
        ll = (
            float(REF_LLH[0] + sc * (DEFAULT_TRUTH[0] - REF_LLH[0])),
            float(REF_LLH[1] + sc * (DEFAULT_TRUTH[1] - REF_LLH[1])),
            float(DEFAULT_TRUTH[2]),
        )
        d_cur = float(np.linalg.norm(point(*ll) - REF) / 1.0e3)
        if d_cur > 1e-6:
            sc *= float(baseline_km) / d_cur
    st = point(*ll)
    bas = axes(*ll[:2])
    t_new = dict(ctx["truth"])
    t_new["station"] = st
    t_new["basis"] = bas
    t_new["ll"] = ll
    t_new["phase_ref"] = geometry(*ctx["pod"].state(ctx["start"]), st)[0]
    return t_new


def _add_slots_inplace(iq_buf, bank, slot_indices):
    first = bank["first"]
    for idx in slot_indices:
        lo, sig_j = bank["slots"][int(idx)]
        pos = first + lo
        iq_buf[pos : pos + len(sig_j)] += sig_j


def _sub_slots_inplace(iq_buf, bank, slot_indices):
    first = bank["first"]
    for idx in slot_indices:
        lo, sig_j = bank["slots"][int(idx)]
        pos = first + lo
        iq_buf[pos : pos + len(sig_j)] -= sig_j


def _true_doppler_hz(t_s, truth):
    return float(-FC / C * (paths(t_s + 0.1, truth)[1] - paths(t_s - 0.1, truth)[1]) / 0.2)


def _sync_error_samples(sync_t, launch_ref, sync_off, truth):
    return float(((sync_t - launch_ref) - sync_off / FS - paths(sync_t, truth)[0] / C) * FS)


def _eval_obs(obs, reason, launch, truth, blocked, bin_hz, sync_off):
    rec = dict(pilot=False, joint=False, correct_pilot=False, reason=reason)
    if obs is None:
        return rec
    rec["pilot"] = bool(obs.get("pilot", False))
    rec["joint"] = bool(obs.get("joint", False))
    if not blocked and rec["pilot"]:
        tf = float(obs["time_s"])
        ftrue = _true_doppler_hz(tf, truth)
        dop_err = float(obs["observed_hz"] - ftrue)
        sync_err = _sync_error_samples(float(obs["sync_time_s"]), launch, sync_off, truth)
        rec["doppler_error_hz"] = dop_err
        rec["sync_error_samples"] = sync_err
        rec["correct_pilot"] = bool(abs(sync_err) <= 2.0 and abs(dop_err) <= bin_hz / 2.0)
        if rec["joint"]:
            rec["range_error_m"] = float(obs["pseudorange_m"] - paths(float(obs["range_time_s"]), truth)[0])
    return rec


def _run_split32(
    iq_buf, bank, corr_bank, noise_scale, launch, cpf, pub, elapsed, truth, blocked, bin_hz, sync_off,
    sub_k, adapt_flag, first_obs, max_ppm=2.4e-6,
):
    frame_len = int(pub["meta"]["numSamples"])
    t_mid = compute_nominal_center_time(launch, pub, cpf, total_slots=32)
    sub_obs = []
    sync_errs = []
    n_correct_sync = 0

    def _rec(obs_j, launch_s):
        nonlocal n_correct_sync
        if obs_j is None:
            return
        sub_obs.append(obs_j)
        if not blocked:
            se = _sync_error_samples(float(obs_j["sync_time_s"]), launch_s, sync_off, truth)
            sync_errs.append(abs(se))
            if abs(se) <= 2.0:
                n_correct_sync += 1

    _rec(first_obs, launch)
    for s0 in range(sub_k, 32, sub_k):
        grp = tuple(range(s0, s0 + sub_k))
        launch_s = launch + s0 * frame_len / FS
        if not blocked:
            _add_slots_inplace(iq_buf, bank, grp)
        try:
            obs_j = receive_k_fast(
                iq_buf, launch, launch_s, cpf, pub, elapsed,
                corr_bank, noise_scale, () if blocked else grp,
                k_frames=sub_k, adapt=adapt_flag, max_ppm=max_ppm,
            )
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
            obs_j = None
        finally:
            if not blocked:
                _sub_slots_inplace(iq_buf, bank, grp)
        _rec(obs_j, launch_s)

    fused = fuse_split_observations(sub_obs, t_mid, cpf)
    rec = dict(
        pilot=bool(fused["pilot"]),
        joint=bool(fused["joint"]),
        correct_pilot=False,
        n_sub_pilot=int(fused["n_sub_pilot"]),
        n_sub_joint=int(fused["n_sub_joint"]),
        reason=fused.get("reason", ""),
    )
    if not blocked and rec["pilot"]:
        ftrue_mid = _true_doppler_hz(t_mid, truth)
        dop_err = float(fused["observed_hz"] - ftrue_mid)
        rec["doppler_error_hz"] = dop_err
        rec["correct_pilot"] = bool(n_correct_sync >= 1 and abs(dop_err) <= bin_hz / 2.0)
        if rec["joint"]:
            rec["range_error_m"] = float(fused["pseudorange_m"] - paths(t_mid, truth)[0])
    return rec


def _worker_exp3a(task):
    """Exp 3A task: (pass_idx, elapsed, fd_hz) on NTN-TDL-C."""
    p_idx, elapsed, fd_hz = task
    s = STATE
    ctx = s["passes"][p_idx]
    truth = ctx["truth"]
    cpf = ctx["cpf"]
    wave = s["wave"]
    pub = s["public"]
    bin_hz = s["bin_hz"]
    sync_off = int(wave["meta"]["offsets"]["sync"])
    frame_len = int(wave["meta"]["numSamples"])

    launch = ctx["start"] + float(elapsed)
    el, az = look(truth["pod"].state(launch)[0], truth["station"], truth["basis"])
    skyline = 15.0 if (60.0 <= az <= 135.0 or 235.0 <= az <= 305.0) else 7.5
    blocked = bool(el < skyline)
    if blocked:
        return []

    bank = render_slot_bank_ext(
        launch, wave, truth, "C", ctx["seed"], total_slots=32, local_doppler_hz=float(fd_hz)
    )
    count = int(np.ceil(0.012 * FS)) + 32 * frame_len + 4096
    rng = np.random.default_rng(np.random.SeedSequence([ctx["seed"], int(elapsed), 301]))
    base_noise = (
        rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32)
    ) * np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))
    nc = precompute_noise_corr(base_noise, launch, cpf, pub, float(elapsed), total_slots=32)
    cb = precompute_slot_corrs(bank, nc, pub)
    iq_buf = np.empty_like(base_noise)

    rows = []
    for snr_f in EXP3A_SNRS:
        scale = float(10.0 ** (-float(snr_f) / 20.0))
        np.multiply(base_noise, np.float32(scale), out=iq_buf)

        first_obs = {}
        k32_rec = None
        for m_name, k_val, ad_flag in (("k4", 4, False), ("k8", 8, False), ("k16_adapt", 16, True), ("k32_adapt", 32, True)):
            slots = tuple(range(k_val))
            _add_slots_inplace(iq_buf, bank, slots)
            obs, reason = None, ""
            try:
                obs = receive_k_fast(
                    iq_buf, launch, launch, cpf, pub, float(elapsed), cb, scale, slots,
                    k_frames=k_val, adapt=ad_flag,
                )
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                reason = str(exc)
            finally:
                _sub_slots_inplace(iq_buf, bank, slots)
            rec = _eval_obs(obs, reason, launch, truth, False, bin_hz, sync_off)
            rows.append(dict(
                date=ctx["date"], elapsed_s=float(elapsed), fd_hz=int(fd_hz),
                snr_db=int(snr_f), group="fixed_power", mode=m_name, k_frames=k_val, **rec,
            ))
            first_obs[m_name] = obs
            if m_name == "k32_adapt":
                k32_rec = rec

        # Equal-duration 32*T_f split fusion
        for sp_name, sub_k, ad_flag, src_key in (
            ("dur32_8xK4", 4, False, "k4"),
            ("dur32_4xK8", 8, False, "k8"),
            ("dur32_2xK16_adapt", 16, True, "k16_adapt"),
        ):
            r_sp = _run_split32(
                iq_buf, bank, cb, scale, launch, cpf, pub, float(elapsed), truth, False, bin_hz, sync_off,
                sub_k, ad_flag, first_obs[src_key],
            )
            rows.append(dict(
                date=ctx["date"], elapsed_s=float(elapsed), fd_hz=int(fd_hz),
                snr_db=int(snr_f), group="dur32", mode=sp_name, k_frames=sub_k, **r_sp,
            ))
        rows.append(dict(
            date=ctx["date"], elapsed_s=float(elapsed), fd_hz=int(fd_hz),
            snr_db=int(snr_f), group="dur32", mode="dur32_1xK32_adapt", k_frames=32, **k32_rec,
        ))
    return rows


def _worker_exp3b(task):
    """Exp 3B task: (pass_idx, elapsed, baseline_km) on NTN-TDL-C."""
    p_idx, elapsed, baseline_km = task
    s = STATE
    ctx = s["passes"][p_idx]
    truth = build_scaled_truth(ctx, baseline_km)
    cpf = ctx["cpf"]
    wave = s["wave"]
    pub = s["public"]
    bin_hz = s["bin_hz"]
    sync_off = int(wave["meta"]["offsets"]["sync"])
    frame_len = int(wave["meta"]["numSamples"])

    launch = ctx["start"] + float(elapsed)
    el, az = look(truth["pod"].state(launch)[0], truth["station"], truth["basis"])
    skyline = 15.0 if (60.0 <= az <= 135.0 or 235.0 <= az <= 305.0) else 7.5
    if el < skyline:
        return []

    f_true_0 = _true_doppler_hz(launch, truth)
    f_ref_0 = float(-FC / C * geometry(*cpf.state(launch), REF)[1])
    abs_f_res = abs(f_true_0 - f_ref_0)

    bank = render_slot_bank_ext(launch, wave, truth, "C", ctx["seed"], total_slots=32, local_doppler_hz=25.0)
    count = int(np.ceil(0.012 * FS)) + 32 * frame_len + 4096
    rng = np.random.default_rng(np.random.SeedSequence([ctx["seed"], int(elapsed), int(round(baseline_km * 10)), 302]))
    base_noise = (
        rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32)
    ) * np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))
    nc = precompute_noise_corr(base_noise, launch, cpf, pub, float(elapsed), total_slots=32)
    cb = precompute_slot_corrs(bank, nc, pub)
    iq_buf = np.empty_like(base_noise)

    max_ppm_adapt = 3.6e-6
    modes = (
        ("k4", 4, False),
        ("k8", 8, False),
        ("k16_std", 16, False),
        ("k16_adapt", 16, True),
        ("k32_std", 32, False),
        ("k32_adapt", 32, True),
    )
    rows = []
    for snr_f in EXP3B_SNRS:
        scale = float(10.0 ** (-float(snr_f) / 20.0))
        np.multiply(base_noise, np.float32(scale), out=iq_buf)
        for m_name, k_val, ad_flag in modes:
            slots = tuple(range(k_val))
            _add_slots_inplace(iq_buf, bank, slots)
            obs, reason = None, ""
            try:
                obs = receive_k_fast(
                    iq_buf, launch, launch, cpf, pub, float(elapsed), cb, scale, slots,
                    k_frames=k_val, adapt=ad_flag, max_ppm=max_ppm_adapt,
                )
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                reason = str(exc)
            finally:
                _sub_slots_inplace(iq_buf, bank, slots)
            rec = _eval_obs(obs, reason, launch, truth, False, bin_hz, sync_off)
            rows.append(dict(
                date=ctx["date"], peak_deg=ctx["peak"], elapsed_s=float(elapsed),
                baseline_km=float(baseline_km), snr_db=int(snr_f),
                mode=m_name, k_frames=k_val, adapt=ad_flag,
                abs_f_res_hz=abs_f_res,
                n_drift_hyps=len(make_drift_hyps(k_val, frame_len, adapt=ad_flag, max_ppm=max_ppm_adapt)),
                **rec,
            ))
    return rows


def _worker_exp3c(task):
    """Exp 3C task: (pass_idx, elapsed) equal-total-energy sweep across K=1..32 on NTN-TDL-C."""
    p_idx, elapsed = task
    s = STATE
    ctx = s["passes"][p_idx]
    truth = ctx["truth"]
    cpf = ctx["cpf"]
    wave = s["wave"]
    pub = s["public"]
    bin_hz = s["bin_hz"]
    sync_off = int(wave["meta"]["offsets"]["sync"])
    frame_len = int(wave["meta"]["numSamples"])

    launch = ctx["start"] + float(elapsed)
    el, az = look(truth["pod"].state(launch)[0], truth["station"], truth["basis"])
    skyline = 15.0 if (60.0 <= az <= 135.0 or 235.0 <= az <= 305.0) else 7.5
    if el < skyline:
        return []

    bank = render_slot_bank_ext(launch, wave, truth, "C", ctx["seed"], total_slots=32, local_doppler_hz=25.0)
    count = int(np.ceil(0.012 * FS)) + 32 * frame_len + 4096
    rng = np.random.default_rng(np.random.SeedSequence([ctx["seed"], int(elapsed), 303]))
    base_noise = (
        rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32)
    ) * np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))
    nc = precompute_noise_corr(base_noise, launch, cpf, pub, float(elapsed), total_slots=32)
    cb = precompute_slot_corrs(bank, nc, pub)
    iq_buf = np.empty_like(base_noise)

    rows = []
    for snr_tot in EXP3C_SNR_TOT:
        for m_name, k_val, ad_flag in EXP3C_MODES:
            snr_frame = float(snr_tot - 10.0 * np.log10(k_val))
            scale = float(10.0 ** (-snr_frame / 20.0))
            np.multiply(base_noise, np.float32(scale), out=iq_buf)
            slots = tuple(range(k_val))
            _add_slots_inplace(iq_buf, bank, slots)
            obs, reason = None, ""
            try:
                obs = receive_k_fast(
                    iq_buf, launch, launch, cpf, pub, float(elapsed), cb, scale, slots,
                    k_frames=k_val, adapt=ad_flag,
                )
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                reason = str(exc)
            finally:
                _sub_slots_inplace(iq_buf, bank, slots)
            rec = _eval_obs(obs, reason, launch, truth, False, bin_hz, sync_off)
            rows.append(dict(
                date=ctx["date"], elapsed_s=float(elapsed),
                snr_tot_db=int(snr_tot), snr_frame_db=snr_frame,
                mode=m_name, k_frames=k_val, **rec,
            ))
    return rows


def _agg_metrics(grp):
    n_tot = len(grp)
    correct = [r for r in grp if r["correct_pilot"]]
    joint = [r for r in correct if r["joint"]]
    dop = np.array([r["doppler_error_hz"] for r in correct], dtype=float)
    rng = np.array([r["range_error_m"] for r in joint], dtype=float)
    return dict(
        n_epochs=n_tot,
        detection_probability=len(correct) / max(n_tot, 1),
        joint_availability=len(joint) / max(n_tot, 1),
        doppler_rmse_hz=float(np.sqrt(np.mean(dop ** 2))) if len(dop) else None,
        doppler_median_hz=float(np.median(np.abs(dop))) if len(dop) else None,
        range_rmse_m=float(np.sqrt(np.mean(rng ** 2))) if len(rng) else None,
    )


def _interp_threshold_db(pts, target_pd):
    pts = sorted(pts, key=lambda x: x[0])
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if y0 <= target_pd <= y1 and y1 > y0:
            return float(x0 + (target_pd - y0) / (y1 - y0) * (x1 - x0))
    return None


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "run.log").write_text("", encoding="utf-8")

    w = frame(120)
    wave = dict(w, config=dict(w["config"], fc=FC))
    pub = protocol(wave)
    c = wave["config"]
    bin_hz = float(FS / (c["m"] * (c["n"] + c["cp"])))

    passes = [_build_pass_context(s, f, g) for s, f, g in rcs.inputs()]
    STATE.clear()
    STATE.update(passes=passes, wave=wave, public=pub, bin_hz=bin_hz)
    _log(f"Loaded {len(passes)} GRACE-FO-1 passes, launching Exp 3 with WORKERS={WORKERS}")

    # --- Exp 3A: Channel Dynamics (local_doppler_hz sweep) ---
    f3a = cache_dir / "exp3a.json.gz"
    if f3a.exists():
        with gzip.open(f3a, "rt", encoding="utf-8") as gf:
            rows_3a = json.load(gf)
        _log(f"[Exp 3A CACHED] {len(rows_3a)} rows")
    else:
        ta = time.perf_counter()
        tasks_3a = []
        for p_idx, ctx in enumerate(passes):
            grid = np.arange(0, 850, EXP3A_STEP_S)
            elev = look(ctx["pod"].state(ctx["start"] + grid)[0], ctx["st"], ctx["basis"])[0]
            for el_t in grid[elev >= 7.5]:
                for fd in FD_GRID:
                    tasks_3a.append((p_idx, int(el_t), int(fd)))
        _log(f"[Exp 3A START] {len(tasks_3a)} tasks across {WORKERS} workers")
        with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
            rows_3a = [r for batch in pool.map(_worker_exp3a, tasks_3a, chunksize=2) for r in batch]
        with gzip.open(f3a, "wt", encoding="utf-8") as gf:
            json.dump(rows_3a, gf)
        _log(f"[Exp 3A DONE] {len(rows_3a)} rows in {time.perf_counter() - ta:.1f}s")

    # --- Exp 3B: Baseline Offset & Elevation Stress ---
    f3b = cache_dir / "exp3b.json.gz"
    if f3b.exists():
        with gzip.open(f3b, "rt", encoding="utf-8") as gf:
            rows_3b = json.load(gf)
        _log(f"[Exp 3B CACHED] {len(rows_3b)} rows")
    else:
        tb = time.perf_counter()
        tasks_3b = []
        for p_idx, ctx in enumerate(passes):
            if ctx["date"] not in EXP3B_PASSES:
                continue
            grid = np.arange(0, 850, EXP3B_STEP_S)
            elev = look(ctx["pod"].state(ctx["start"] + grid)[0], ctx["st"], ctx["basis"])[0]
            for el_t in grid[elev >= 7.5]:
                for b_km in BASELINE_KM_GRID:
                    tasks_3b.append((p_idx, int(el_t), float(b_km)))
        _log(f"[Exp 3B START] {len(tasks_3b)} tasks across {WORKERS} workers")
        with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
            rows_3b = [r for batch in pool.map(_worker_exp3b, tasks_3b, chunksize=1) for r in batch]
        with gzip.open(f3b, "wt", encoding="utf-8") as gf:
            json.dump(rows_3b, gf)
        _log(f"[Exp 3B DONE] {len(rows_3b)} rows in {time.perf_counter() - tb:.1f}s")

    # --- Exp 3C: Equal Total Energy Non-Coherent Combining Loss ---
    f3c = cache_dir / "exp3c.json.gz"
    if f3c.exists():
        with gzip.open(f3c, "rt", encoding="utf-8") as gf:
            rows_3c = json.load(gf)
        _log(f"[Exp 3C CACHED] {len(rows_3c)} rows")
    else:
        tc = time.perf_counter()
        tasks_3c = []
        for p_idx, ctx in enumerate(passes):
            grid = np.arange(0, 850, EXP3C_STEP_S)
            elev = look(ctx["pod"].state(ctx["start"] + grid)[0], ctx["st"], ctx["basis"])[0]
            for el_t in grid[elev >= 7.5]:
                tasks_3c.append((p_idx, int(el_t)))
        _log(f"[Exp 3C START] {len(tasks_3c)} tasks across {WORKERS} workers")
        with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
            rows_3c = [r for batch in pool.map(_worker_exp3c, tasks_3c, chunksize=1) for r in batch]
        with gzip.open(f3c, "wt", encoding="utf-8") as gf:
            json.dump(rows_3c, gf)
        _log(f"[Exp 3C DONE] {len(rows_3c)} rows in {time.perf_counter() - tc:.1f}s")

    # --- Summarize all 3 sub-experiments ---
    sum_3a = []
    for grp_name, mode_list in (
        ("fixed_power", ("k4", "k8", "k16_adapt", "k32_adapt")),
        ("dur32", ("dur32_8xK4", "dur32_4xK8", "dur32_2xK16_adapt", "dur32_1xK32_adapt")),
    ):
        for snr_v in EXP3A_SNRS:
            for fd in FD_GRID:
                for m_name in mode_list:
                    sub = [
                        r for r in rows_3a
                        if r["group"] == grp_name and r["snr_db"] == snr_v and r["fd_hz"] == fd and r["mode"] == m_name
                    ]
                    sum_3a.append(dict(group=grp_name, snr_db=snr_v, fd_hz=fd, mode=m_name, **_agg_metrics(sub)))

    sum_3b_all = []
    sum_3b_by_pass = []
    exp3b_modes = ("k4", "k8", "k16_std", "k16_adapt", "k32_std", "k32_adapt")
    for snr_v in EXP3B_SNRS:
        for b_km in BASELINE_KM_GRID:
            for m_name in exp3b_modes:
                sub = [
                    r for r in rows_3b
                    if r["snr_db"] == snr_v and abs(r["baseline_km"] - b_km) < 0.1 and r["mode"] == m_name
                ]
                max_fr = max((r["abs_f_res_hz"] for r in sub), default=0.0)
                n_hyps = sub[0]["n_drift_hyps"] if sub else 0
                sum_3b_all.append(dict(
                    snr_db=snr_v, baseline_km=b_km, mode=m_name,
                    max_abs_f_res_hz=float(max_fr), n_drift_hyps=int(n_hyps), **_agg_metrics(sub),
                ))
                for p_date in EXP3B_PASSES:
                    sub_p = [r for r in sub if r["date"] == p_date]
                    max_fr_p = max((r["abs_f_res_hz"] for r in sub_p), default=0.0)
                    sum_3b_by_pass.append(dict(
                        date=p_date, snr_db=snr_v, baseline_km=b_km, mode=m_name,
                        max_abs_f_res_hz=float(max_fr_p), **_agg_metrics(sub_p),
                    ))

    sum_3c = []
    for m_name, k_val, _ in EXP3C_MODES:
        for snr_tot in EXP3C_SNR_TOT:
            sub = [r for r in rows_3c if r["mode"] == m_name and r["snr_tot_db"] == snr_tot]
            sum_3c.append(dict(mode=m_name, k_frames=k_val, snr_tot_db=snr_tot, **_agg_metrics(sub)))

    combining_loss = {}
    for target in (0.80, 0.90):
        t_key = f"pd_{int(target * 100)}"
        th = {}
        for m_name, _, _ in EXP3C_MODES:
            pts = [(r["snr_tot_db"], r["detection_probability"]) for r in sum_3c if r["mode"] == m_name]
            th[m_name] = _interp_threshold_db(pts, target)
        t_k1 = th["k1_eqE"]
        combining_loss[t_key] = dict(
            thresholds_db=th,
            loss_vs_k1_db={
                m_name: (None if t_k1 is None or th[m_name] is None else float(th[m_name] - t_k1))
                for m_name, _, _ in EXP3C_MODES
            },
        )

    summary = dict(
        meta=dict(
            waveform="frame(120)",
            workers=WORKERS,
            fd_grid=list(FD_GRID),
            exp3a_snrs=list(EXP3A_SNRS),
            exp3a_step_s=EXP3A_STEP_S,
            baseline_km_grid=list(BASELINE_KM_GRID),
            exp3b_passes=list(EXP3B_PASSES),
            exp3b_snrs=list(EXP3B_SNRS),
            exp3b_step_s=EXP3B_STEP_S,
            exp3c_snr_tot=list(EXP3C_SNR_TOT),
            exp3c_step_s=EXP3C_STEP_S,
            total_runtime_s=float(time.perf_counter() - t0),
        ),
        exp3a=sum_3a,
        exp3b_all=sum_3b_all,
        exp3b_by_pass=sum_3b_by_pass,
        exp3c=sum_3c,
        exp3c_combining_loss=combining_loss,
    )
    dump(OUT_DIR / "summary.json", summary)
    _log(f"=== ALL EXPERIMENT 3 BOUNDARY TESTS COMPLETED in {time.perf_counter() - t0:.1f}s ===")


if __name__ == "__main__":
    main()

