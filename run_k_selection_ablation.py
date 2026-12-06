"""Core K-selection ablation runner (K in {1, 4, 8, 16, 32}): Exp 1 + Exp 2 + Exp 4 (FGO + Pareto).

Uses waveform frame(120) (100% aligned with run_fine_sweep.py), STEP_S=10s across all 8 real
GRACE-FO-1 Wuhan passes (NTN-TDL-C & NTN-TDL-D) + AWGN static control (STEP_S=20s across all 8 passes).

Core Experiments:
  - Exp 1 (Fixed SNR_frame): k1, k4, k8, k16_std, k16_adapt, k32_std, k32_adapt on C, D, AWGN
  - Exp 2 (Equal Duration = 32*T_f = 43.46 ms & Equal Energy & Equal Peak Power):
      dur32_32xK1, dur32_8xK4, dur32_4xK8, dur32_2xK16_adapt, dur32_1xK32_adapt on C, D
  - Exp 4 (End-to-End FGO Positioning & System-Cost Pareto Frontier):
      solve_fgo on all 7 Exp 1 modes across all 8 passes (C & D) + single-threaded receiver CPU/RAM benchmark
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
from common import C, FC, FS, ROOT, dump
from cpf_stress_iq import paths
from cpf_stress_models import SolverConfig, look
from k_selection_ablation import (
    benchmark_receiver_cost,
    precompute_noise_corr,
    precompute_slot_corrs,
    receive_k_fast,
    render_slot_bank_ext,
)
from run_fine_sweep import _build_pass_context, _solve_group_task
from waveform import frame, protocol

OUT_DIR = ROOT / "results_ntn/k_selection_ablation"
STEP_S = 10
AWGN_STEP_S = 20
SNR_FRAME_GRID = (-6, -3, 0, 3, 6, 12, 15)
EXP2_SNR_GRID = (-6, -3, 0, 6, 15)
EXP2_SNR_SET = set(EXP2_SNR_GRID)
AWGN_SNR_GRID = (-6, 0, 6, 15)
WORKERS = 12
STATE = {}


def _log(msg):
    print(msg, flush=True)
    with open(OUT_DIR / "run.log", "a", encoding="utf-8") as lf:
        lf.write(msg + "\n")

EXP1_MODES = (
    ("k1", 1, False),
    ("k4", 4, False),
    ("k8", 8, False),
    ("k16_std", 16, False),
    ("k16_adapt", 16, True),
    ("k32_std", 32, False),
    ("k32_adapt", 32, True),
)
EXP1_MODE_NAMES = tuple(m[0] for m in EXP1_MODES)
EXP1_MODE_K = {m[0]: m[1] for m in EXP1_MODES}
EXP2_MODE_NAMES = (
    "dur32_32xK1",
    "dur32_8xK4",
    "dur32_4xK8",
    "dur32_2xK16_adapt",
    "dur32_1xK32_adapt",
)

FGO_FIELDS = (
    "time_s", "sync_time_s", "observed_hz", "variance_hz2", "pilot_snr_db",
    "burst_k", "n_drift_hyps", "sync_drift_ppm",
    "range_time_s", "pseudorange_m", "variance_m2",
    "range_quality", "range_secondary_ratio", "range_doppler_cov_m_hz",
)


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


def _build_eval_rec(obs, reason, launch, truth, blocked, bin_hz, sync_off, include_fgo_fields=False):
    rec = dict(pilot=False, joint=False, correct_pilot=False, reason=reason)
    if obs is None:
        return rec
    rec["pilot"] = bool(obs.get("pilot", False))
    rec["joint"] = bool(obs.get("joint", False))
    if include_fgo_fields and rec["pilot"]:
        for fk in FGO_FIELDS:
            if fk in obs and obs[fk] is not None:
                v = obs[fk]
                rec[fk] = int(v) if fk in ("burst_k", "n_drift_hyps") else float(v)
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


def _run_split_dur32(
    iq_buf, bank, corr_bank, noise_scale, launch, cpf, pub, elapsed, truth, blocked, bin_hz, sync_off,
    sub_k, adapt_flag, first_obs,
):
    """Evaluate 32*T_f split-burst fusion reusing slot-0 observation from Exp 1."""
    frame_len = int(pub["meta"]["numSamples"])
    t_mid = compute_nominal_center_time(launch, pub, cpf, total_slots=32)
    sub_obs = []
    sync_errs = []
    n_correct_sync = 0

    def _record_sub(obs_j, launch_s):
        nonlocal n_correct_sync
        if obs_j is None:
            return
        sub_obs.append(obs_j)
        if not blocked:
            se = _sync_error_samples(float(obs_j["sync_time_s"]), launch_s, sync_off, truth)
            sync_errs.append(abs(se))
            if abs(se) <= 2.0:
                n_correct_sync += 1

    # Slot group 0 already computed in Exp 1
    _record_sub(first_obs, launch)

    # Remaining slot groups
    for s0 in range(sub_k, 32, sub_k):
        grp = tuple(range(s0, s0 + sub_k))
        launch_s = launch + s0 * frame_len / FS
        if not blocked:
            _add_slots_inplace(iq_buf, bank, grp)
        try:
            obs_j = receive_k_fast(
                iq_buf, launch, launch_s, cpf, pub, elapsed,
                corr_bank, noise_scale, () if blocked else grp,
                k_frames=sub_k, adapt=adapt_flag,
            )
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
            obs_j = None
        finally:
            if not blocked:
                _sub_slots_inplace(iq_buf, bank, grp)
        _record_sub(obs_j, launch_s)

    fused = fuse_split_observations(sub_obs, t_mid, cpf)
    rec = dict(
        pilot=bool(fused["pilot"]),
        joint=bool(fused["joint"]),
        correct_pilot=False,
        n_sub_pilot=int(fused["n_sub_pilot"]),
        n_sub_joint=int(fused["n_sub_joint"]),
        n_sub_correct_sync=int(n_correct_sync),
        reason=fused.get("reason", ""),
    )
    if not blocked and rec["pilot"]:
        ftrue_mid = _true_doppler_hz(t_mid, truth)
        dop_err = float(fused["observed_hz"] - ftrue_mid)
        rec["doppler_error_hz"] = dop_err
        rec["sync_error_samples"] = float(min(sync_errs)) if sync_errs else float("inf")
        rec["correct_pilot"] = bool(n_correct_sync >= 1 and abs(dop_err) <= bin_hz / 2.0)
        if rec["joint"]:
            rec["range_error_m"] = float(fused["pseudorange_m"] - paths(t_mid, truth)[0])
    return rec


def _capture_cd_epoch(task):
    """Capture Exp 1 (all epochs) & Exp 2 (even epochs -> 20s step) across TDL-C & TDL-D."""
    idx_ep, elapsed = task
    run_exp2 = (int(idx_ep) % 2 == 0)
    s = STATE
    truth = s["truth"]
    cpf = s["cpf"]
    wave = s["wave"]
    pub = s["public"]
    bin_hz = s["bin_hz"]
    sync_off = int(wave["meta"]["offsets"]["sync"])
    frame_len = int(wave["meta"]["numSamples"])

    launch = s["start"] + float(elapsed)
    el, az = look(truth["pod"].state(launch)[0], truth["station"], truth["basis"])
    skyline = 15.0 if (60.0 <= az <= 135.0 or 235.0 <= az <= 305.0) else 7.5
    blocked = bool(el < skyline)

    count = int(np.ceil(0.012 * FS)) + 32 * frame_len + 4096
    seed_el = int(elapsed) if float(elapsed).is_integer() else int(round(float(elapsed) * 1000))
    rng = np.random.default_rng(np.random.SeedSequence([s["seed"], seed_el, 471]))
    base_noise = (
        rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32)
    ) * np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))

    noise_corr = precompute_noise_corr(base_noise, launch, cpf, pub, float(elapsed), total_slots=32)
    iq_buf = np.empty_like(base_noise)

    exp1_rows = []
    exp2_rows = []

    for profile in ("C", "D"):
        bank = None if blocked else render_slot_bank_ext(launch, wave, truth, profile, s["seed"], total_slots=32)
        corr_bank = precompute_slot_corrs(bank, noise_corr, pub)
        meta_base = dict(
            date=s["date"],
            tdl=profile,
            elapsed_s=float(elapsed),
            elevation_deg=float(el),
            azimuth_deg=float(az),
            blocked=blocked,
            snr_gain_db=None if blocked else float(bank["snr_gain"]),
        )

        for snr_f in SNR_FRAME_GRID:
            scale = float(10.0 ** (-float(snr_f) / 20.0))
            np.multiply(base_noise, np.float32(scale), out=iq_buf)

            first_obs_map = {}
            k32_adapt_rec = None
            for mode_name, k_val, adapt_flag in EXP1_MODES:
                slots = tuple(range(k_val))
                if not blocked:
                    _add_slots_inplace(iq_buf, bank, slots)
                obs = None
                reason = ""
                try:
                    obs = receive_k_fast(
                        iq_buf, launch, launch, cpf, pub, float(elapsed),
                        corr_bank, scale, () if blocked else slots,
                        k_frames=k_val, adapt=adapt_flag,
                    )
                except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    reason = str(exc)
                finally:
                    if not blocked:
                        _sub_slots_inplace(iq_buf, bank, slots)

                rec = _build_eval_rec(
                    obs, reason, launch, truth, blocked, bin_hz, sync_off, include_fgo_fields=True
                )
                exp1_rows.append(dict(
                    meta_base,
                    mode=mode_name,
                    k_frames=k_val,
                    adapt=adapt_flag,
                    snr_db=int(snr_f),
                    **rec,
                ))
                if mode_name in ("k1", "k4", "k8", "k16_adapt"):
                    first_obs_map[mode_name] = obs
                elif mode_name == "k32_adapt":
                    k32_adapt_rec = _build_eval_rec(
                        obs, reason, launch, truth, blocked, bin_hz, sync_off, include_fgo_fields=False
                    )
                    k32_adapt_rec["n_sub_pilot"] = 1 if k32_adapt_rec["pilot"] else 0
                    k32_adapt_rec["n_sub_joint"] = 1 if k32_adapt_rec["joint"] else 0
                    k32_adapt_rec["n_sub_correct_sync"] = 1 if k32_adapt_rec["correct_pilot"] else 0

            # Exp 2: Equal duration 32*T_f = 43.46 ms (5 key SNRs, 20s step, reusing slot-0 obs from Exp 1)
            if run_exp2 and int(snr_f) in EXP2_SNR_SET:
                for m_name, sub_k, adapt_flag, src_key in (
                    ("dur32_32xK1", 1, False, "k1"),
                    ("dur32_8xK4", 4, False, "k4"),
                    ("dur32_4xK8", 8, False, "k8"),
                    ("dur32_2xK16_adapt", 16, True, "k16_adapt"),
                ):
                    r_split = _run_split_dur32(
                        iq_buf, bank, corr_bank, scale, launch, cpf, pub, float(elapsed),
                        truth, blocked, bin_hz, sync_off, sub_k, adapt_flag, first_obs_map[src_key],
                    )
                    exp2_rows.append(dict(meta_base, mode=m_name, sub_k=sub_k, snr_db=int(snr_f), **r_split))

                exp2_rows.append(dict(meta_base, mode="dur32_1xK32_adapt", sub_k=32, snr_db=int(snr_f), **k32_adapt_rec))

    return exp1_rows, exp2_rows


def _capture_awgn_epoch(elapsed):
    """Capture Exp 1 static AWGN control across all 7 modes at one epoch."""
    s = STATE
    truth = s["truth"]
    cpf = s["cpf"]
    wave = s["wave"]
    pub = s["public"]
    bin_hz = s["bin_hz"]
    sync_off = int(wave["meta"]["offsets"]["sync"])
    frame_len = int(wave["meta"]["numSamples"])

    launch = s["start"] + float(elapsed)
    el, az = look(truth["pod"].state(launch)[0], truth["station"], truth["basis"])
    skyline = 15.0 if (60.0 <= az <= 135.0 or 235.0 <= az <= 305.0) else 7.5
    blocked = bool(el < skyline)

    count = int(np.ceil(0.012 * FS)) + 32 * frame_len + 4096
    seed_el = int(elapsed) if float(elapsed).is_integer() else int(round(float(elapsed) * 1000))
    rng = np.random.default_rng(np.random.SeedSequence([s["seed"], seed_el, 471]))
    base_noise = (
        rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32)
    ) * np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))

    bank = None if blocked else render_slot_bank_ext(launch, wave, truth, "AWGN", s["seed"], total_slots=32, local_doppler_hz=0.0)
    noise_corr = precompute_noise_corr(base_noise, launch, cpf, pub, float(elapsed), total_slots=32)
    corr_bank = precompute_slot_corrs(bank, noise_corr, pub)
    iq_buf = np.empty_like(base_noise)

    meta_base = dict(
        date=s["date"],
        tdl="AWGN",
        elapsed_s=float(elapsed),
        elevation_deg=float(el),
        azimuth_deg=float(az),
        blocked=blocked,
        snr_gain_db=None if blocked else float(bank["snr_gain"]),
    )

    rows = []
    for snr_f in AWGN_SNR_GRID:
        scale = float(10.0 ** (-float(snr_f) / 20.0))
        np.multiply(base_noise, np.float32(scale), out=iq_buf)
        for mode_name, k_val, adapt_flag in EXP1_MODES:
            slots = tuple(range(k_val))
            if not blocked:
                _add_slots_inplace(iq_buf, bank, slots)
            obs = None
            reason = ""
            try:
                obs = receive_k_fast(
                    iq_buf, launch, launch, cpf, pub, float(elapsed),
                    corr_bank, scale, () if blocked else slots,
                    k_frames=k_val, adapt=adapt_flag,
                )
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                reason = str(exc)
            finally:
                if not blocked:
                    _sub_slots_inplace(iq_buf, bank, slots)

            rec = _build_eval_rec(
                obs, reason, launch, truth, blocked, bin_hz, sync_off, include_fgo_fields=False
            )
            rows.append(dict(
                meta_base,
                mode=mode_name,
                k_frames=k_val,
                adapt=adapt_flag,
                snr_db=int(snr_f),
                **rec,
            ))
    return rows


def _summarize_phys(rows, modes, profiles, snr_grid=SNR_FRAME_GRID):
    out = []
    for tdl in profiles:
        for mode in modes:
            for snr_v in snr_grid:
                grp = [r for r in rows if r["tdl"] == tdl and r["mode"] == mode and int(r["snr_db"]) == int(snr_v)]
                unblocked = [r for r in grp if not r["blocked"]]
                blocked = [r for r in grp if r["blocked"]]
                blocked_decl = sum(1 for r in blocked if r["pilot"])
                raw_det = [r for r in unblocked if r["pilot"]]
                correct = [r for r in unblocked if r["correct_pilot"]]
                joint = [r for r in correct if r["joint"]]
                dop_s = np.array([r["doppler_error_hz"] for r in correct], dtype=float)
                dop_a = np.abs(dop_s)
                rng_s = np.array([r["range_error_m"] for r in joint], dtype=float)
                rng_a = np.abs(rng_s)
                n_out30 = int(np.sum(dop_a > 30.0)) if len(dop_a) else 0
                out.append(dict(
                    tdl=tdl,
                    mode=mode,
                    snr_db=int(snr_v),
                    total_frames=len(grp),
                    unblocked=len(unblocked),
                    blocked_windows=len(blocked),
                    blocked_declarations=blocked_decl,
                    raw_detection_probability=len(raw_det) / max(len(unblocked), 1),
                    detection_probability=len(correct) / max(len(unblocked), 1),
                    joint_frames=len(joint),
                    joint_availability=len(joint) / max(len(unblocked), 1),
                    doppler_rmse_hz=float(np.sqrt(np.mean(dop_s ** 2))) if len(dop_s) else None,
                    doppler_median_hz=float(np.median(dop_a)) if len(dop_a) else None,
                    doppler_p90_hz=float(np.percentile(dop_a, 90)) if len(dop_a) else None,
                    doppler_outlier30_rate=float(n_out30 / len(dop_a)) if len(dop_a) else None,
                    range_rmse_m=float(np.sqrt(np.mean(rng_s ** 2))) if len(rng_s) else None,
                    range_median_m=float(np.median(rng_a)) if len(rng_a) else None,
                    range_p90_m=float(np.percentile(rng_a, 90)) if len(rng_a) else None,
                ))
    return out


def _summarize_fgo(pos_rows, modes, profiles=("C", "D")):
    out = []
    for tdl in profiles:
        for mode in modes:
            for snr_v in SNR_FRAME_GRID:
                pp = [r for r in pos_rows if r["tdl"] == tdl and r["mode"] == mode and int(r["snr_db"]) == int(snr_v)]
                ok = [r for r in pp if r["status"] == "ok"]
                h = np.array([r["horizontal_m"] for r in ok], dtype=float)
                v = np.array([r["vertical_m"] for r in ok], dtype=float)
                p3 = np.array([r["position_3d_m"] for r in ok], dtype=float)
                b = np.array([r["clock_bias_error_m"] for r in ok], dtype=float)
                out.append(dict(
                    tdl=tdl,
                    mode=mode,
                    k_frames=EXP1_MODE_K[mode],
                    snr_db=int(snr_v),
                    scheduled_fixes=len(pp),
                    valid_fixes=len(ok),
                    fix_availability=len(ok) / max(len(pp), 1),
                    horizontal_median_m=float(np.median(h)) if len(h) else None,
                    horizontal_p90_m=float(np.percentile(h, 90)) if len(h) else None,
                    horizontal_rmse_m=float(np.sqrt(np.mean(h ** 2))) if len(h) else None,
                    vertical_rmse_m=float(np.sqrt(np.mean(v ** 2))) if len(v) else None,
                    position_3d_median_m=float(np.median(p3)) if len(p3) else None,
                    position_3d_rmse_m=float(np.sqrt(np.mean(p3 ** 2))) if len(p3) else None,
                    bias_rmse_m=float(np.sqrt(np.mean(b ** 2))) if len(b) else None,
                ))
    return out


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "run.log").write_text("", encoding="utf-8")
    cache_dir = OUT_DIR / "pass_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    w = frame(120)
    wave = dict(w, config=dict(w["config"], fc=FC))
    pub = protocol(wave)
    c = wave["config"]
    bin_hz = float(FS / (c["m"] * (c["n"] + c["cp"])))
    frame_dur_s = float(len(wave["txIQ"]) / FS)

    all_exp1 = []
    all_exp2 = []
    all_awgn = []
    pass_contexts = []

    # 1. Capture physical-layer Exp 1 & Exp 2 across all 8 passes (C & D at STEP_S=10s)
    for start_iso, files, gnv in rcs.inputs():
        tp = time.perf_counter()
        ctx = _build_pass_context(start_iso, files, gnv)
        grid = np.arange(0, 850, STEP_S)
        elev = look(ctx["pod"].state(ctx["start"] + grid)[0], ctx["st"], ctx["basis"])[0]
        times = [int(t) for t in grid[elev >= 7.5]]
        pass_contexts.append((ctx, times))

        cfile = cache_dir / f"{ctx['date']}_step{STEP_S}s.json.gz"
        if cfile.exists():
            with gzip.open(cfile, "rt", encoding="utf-8") as gf:
                cached = json.load(gf)
            e1_rows = cached["exp1"]
            e2_rows = cached["exp2"]
            _log(f"[C/D CACHED] {ctx['date']} ({ctx['peak']:.1f}deg, {len(times)} epochs)")
        else:
            STATE.clear()
            STATE.update(
                start=ctx["start"], date=ctx["date"], wave=wave, public=pub,
                seed=ctx["seed"], truth=ctx["truth"], cpf=ctx["cpf"], bin_hz=bin_hz,
            )
            with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
                results = list(pool.map(_capture_cd_epoch, list(enumerate(times)), chunksize=1))
            e1_rows = [r for a, _ in results for r in a]
            e2_rows = [r for _, b in results for r in b]
            with gzip.open(cfile, "wt", encoding="utf-8") as gf:
                json.dump({"exp1": e1_rows, "exp2": e2_rows}, gf)
            _log(
                f"[C/D DONE] {ctx['date']} ({ctx['peak']:.1f}deg, {len(times)} epochs) "
                f"in {time.perf_counter() - tp:.1f}s"
            )
        all_exp1.extend(e1_rows)
        all_exp2.extend(e2_rows)

        # AWGN static control at AWGN_STEP_S=20s
        ta = time.perf_counter()
        awgn_grid = np.arange(0, 850, AWGN_STEP_S)
        awgn_el = look(ctx["pod"].state(ctx["start"] + awgn_grid)[0], ctx["st"], ctx["basis"])[0]
        awgn_times = [int(t) for t in awgn_grid[awgn_el >= 7.5]]
        afile = cache_dir / f"{ctx['date']}_awgn_step{AWGN_STEP_S}s.json.gz"
        if afile.exists():
            with gzip.open(afile, "rt", encoding="utf-8") as gf:
                aw_rows = json.load(gf)
            _log(f"[AWGN CACHED] {ctx['date']} ({len(awgn_times)} epochs)")
        else:
            STATE.clear()
            STATE.update(
                start=ctx["start"], date=ctx["date"], wave=wave, public=pub,
                seed=ctx["seed"], truth=ctx["truth"], cpf=ctx["cpf"], bin_hz=bin_hz,
            )
            with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
                aw_rows = [r for batch in pool.map(_capture_awgn_epoch, awgn_times, chunksize=1) for r in batch]
            with gzip.open(afile, "wt", encoding="utf-8") as gf:
                json.dump(aw_rows, gf)
            _log(f"[AWGN DONE] {ctx['date']} ({len(awgn_times)} epochs) in {time.perf_counter() - ta:.1f}s")
        all_awgn.extend(aw_rows)

    # 2. Core Exp 4: End-to-End FGO Positioning across all 8 passes x 2 profiles x 7 modes x 8 SNRs
    tfgo = time.perf_counter()
    fgo_cfg = SolverConfig(
        dem_sigma_m=25.0,
        solver_mode="fgo",
        robust_kernel="cauchy",
        use_cross_cov=True,
        max_horiz_sigma_m=5000.0,
    )
    all_fgo_pos = []
    per_pass_fgo = []

    for ctx, times in pass_contexts:
        date = ctx["date"]
        cpf_grid = ctx["cpf"].t
        cpf_p, cpf_v = ctx["cpf"].state(cpf_grid)
        u_t = ctx["user"].spline.x
        u_b = ctx["user"].spline(u_t)
        u_y = ctx["user"].spline(u_t, 1)
        s_t = ctx["sat"].spline.x
        s_b = ctx["sat"].spline(s_t)
        s_y = ctx["sat"].spline(s_t, 1)

        pass_frames = [r for r in all_exp1 if r["date"] == date]
        s_tasks = []
        s_meta = []
        for prof in ("C", "D"):
            for mode_name in EXP1_MODE_NAMES:
                bk = EXP1_MODE_K[mode_name]
                for snr_v in SNR_FRAME_GRID:
                    grp = [
                        r for r in pass_frames
                        if r["tdl"] == prof and r["mode"] == mode_name and int(r["snr_db"]) == int(snr_v)
                    ]
                    s_tasks.append((
                        prof, int(snr_v), grp, times, ctx["start"],
                        cpf_grid, cpf_p, cpf_v, ctx["st"], ctx["basis"],
                        u_t, u_b, u_y, s_t, s_b, s_y,
                        bk, frame_dur_s, fgo_cfg,
                    ))
                    s_meta.append((prof, mode_name, int(snr_v)))

        with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
            batches = list(pool.map(_solve_group_task, s_tasks, chunksize=1))

        for (prof, mode_name, snr_v), pos_rows in zip(s_meta, batches):
            for r in pos_rows:
                r["date"] = date
                r["peak_deg"] = ctx["peak"]
                r["mode"] = mode_name
            all_fgo_pos.extend(pos_rows)
            if snr_v in (-3, 0, 15):
                ok = [r["horizontal_m"] for r in pos_rows if r["status"] == "ok"]
                if ok:
                    per_pass_fgo.append(dict(
                        date=date, peak_deg=ctx["peak"], tdl=prof, mode=mode_name, snr_db=snr_v,
                        median_m=float(np.median(ok)), p90_m=float(np.percentile(ok, 90)),
                        final_m=float(ok[-1]), n_ok=len(ok), n_sched=len(pos_rows),
                    ))
        _log(f"[FGO DONE] {date} ({len(s_tasks)} trajectories)")
    _log(f"=== All FGO solves completed in {time.perf_counter() - tfgo:.1f}s ===")

    # 3. Single-threaded real receiver CPU/RAM cost benchmark on 2024-09-24 t=300s (+15 dB, TDL-C)
    tb = time.perf_counter()
    ctx_0924 = next(ctx for ctx, _ in pass_contexts if ctx["date"] == "2024-09-24")
    cost_bench = benchmark_receiver_cost(wave, pub, ctx_0924, elapsed=300.0, profile="C", snr_db=15, n_runs=5)
    _log(f"=== Receiver cost benchmark done in {time.perf_counter() - tb:.1f}s ===")

    # 4. Summarize & Persist
    exp1_cd_sum = _summarize_phys(all_exp1, EXP1_MODE_NAMES, ("C", "D"), SNR_FRAME_GRID)
    exp1_awgn_sum = _summarize_phys(all_awgn, EXP1_MODE_NAMES, ("AWGN",), AWGN_SNR_GRID)
    exp2_sum = _summarize_phys(all_exp2, EXP2_MODE_NAMES, ("C", "D"), EXP2_SNR_GRID)
    exp4_fgo_sum = _summarize_fgo(all_fgo_pos, EXP1_MODE_NAMES, ("C", "D"))

    with gzip.open(OUT_DIR / "exp1_frames.json.gz", "wt", encoding="utf-8") as gf:
        json.dump(all_exp1, gf)
    with gzip.open(OUT_DIR / "exp1_awgn_frames.json.gz", "wt", encoding="utf-8") as gf:
        json.dump(all_awgn, gf)
    with gzip.open(OUT_DIR / "exp2_dur32_frames.json.gz", "wt", encoding="utf-8") as gf:
        json.dump(all_exp2, gf)
    with gzip.open(OUT_DIR / "exp4_fgo_positions.json.gz", "wt", encoding="utf-8") as gf:
        json.dump(all_fgo_pos, gf)

    summary = dict(
        meta=dict(
            waveform="frame(120)",
            step_s=STEP_S,
            awgn_step_s=AWGN_STEP_S,
            snr_frame_grid=list(SNR_FRAME_GRID),
            exp2_snr_grid=list(EXP2_SNR_GRID),
            awgn_snr_grid=list(AWGN_SNR_GRID),
            frame_dur_ms=frame_dur_s * 1.0e3,
            burst32_dur_ms=32.0 * frame_dur_s * 1.0e3,
            bin_hz=bin_hz,
            n_passes=len(pass_contexts),
            passes=[dict(date=ctx["date"], peak_deg=ctx["peak"], n_epochs=len(times)) for ctx, times in pass_contexts],
            total_runtime_s=float(time.perf_counter() - t0),
        ),
        exp1_modes=list(EXP1_MODE_NAMES),
        exp2_modes=list(EXP2_MODE_NAMES),
        exp1_cd=exp1_cd_sum,
        exp1_awgn=exp1_awgn_sum,
        exp2_dur32=exp2_sum,
        exp4_fgo=exp4_fgo_sum,
        per_pass_fgo=per_pass_fgo,
        receiver_cost=cost_bench,
    )
    dump(OUT_DIR / "summary.json", summary)
    _log(f"=== ALL CORE K-SELECTION EXPERIMENTS COMPLETED in {time.perf_counter() - t0:.1f}s ===")


if __name__ == "__main__":
    main()

