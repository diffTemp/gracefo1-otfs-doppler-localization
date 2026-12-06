"""Physical-layer equal-energy & equal-duration burst ablation runner across 8 GRACE-FO-1 passes.

Optimized with zero-copy in-place slot addition/removal and pass-level checkpoint caching.
Experiment 1 (Equal Total Energy):
  SNR_tot in (0, 3, 6, 9, 12, 15, 18, 21) dB,
  with SNR_frame = SNR_tot - 10*log10(K) for:
    - k1_eqE        : K=1 continuous (1*T_f)
    - k4_eqE        : K=4 continuous (4*T_f)
    - k4_sparse_eqE : K=4 sparse stride=2 slots (0,2,4,6), aperture 7*T_f
    - k8_eqE        : K=8 continuous (8*T_f)

Experiment 2 (Equal Duration = 8*T_f & Equal Energy & Equal Peak Power):
  SNR_frame in (-6, -3, 0, 3, 6, 9, 12, 15) dB for:
    - dur8_8xK1_indep    : 8 independent K=1 frames + CPF-aligned IVW fusion
    - dur8_K8sync_noncoh : K=8 non-coherent sync + 8 independent per-frame DD pilots + IVW fusion
    - dur8_2xK4_split    : 2 independent K=4 bursts + CPF-aligned IVW fusion
    - dur8_1xK8_full     : 1 coherent K=8 burst (proposed)
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import run_cpf_stress as rcs
from burst_ablation import (
    render_slot_bank,
    precompute_sync_corr_bank,
    receive_fast,
    fuse_split_observations,
    compute_nominal_center_time,
)
from common import C, FC, FS, ROOT, dump
from cpf_stress_iq import paths
from cpf_stress_models import look
from run_fine_sweep import _build_pass_context
from waveform import frame, protocol

OUT_DIR = ROOT / "results_ntn/burst_ablation"
STEP_S = 10
SNR_TOT_GRID = (0, 3, 6, 9, 12, 15, 18, 21)
SNR_FRAME_GRID = (-6, -3, 0, 3, 6, 9, 12, 15)
WORKERS = 16
STATE = {}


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


def _eval_single_receiver(fn, iq, launch, cpf, pub, elapsed, truth, blocked, bin_hz, sync_off):
    rec = dict(pilot=False, joint=False, correct_pilot=False, reason="")
    try:
        obs = fn(iq)
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        rec["reason"] = str(exc)
        return rec
    rec["pilot"] = bool(obs.get("pilot", False))
    rec["joint"] = bool(obs.get("joint", False))
    if "n_sub_pilot" in obs:
        rec["n_sub_pilot"] = int(obs["n_sub_pilot"])
        rec["n_sub_joint"] = int(obs["n_sub_joint"])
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


def _eval_split_fusion_inplace(
    iq_buf, bank, corr_bank, noise_scale, launch, cpf, pub, elapsed, truth, blocked, bin_hz, sync_off, slot_groups, sub_k
):
    frame_len = int(pub["meta"]["numSamples"])
    t_mid = compute_nominal_center_time(launch, pub, cpf, total_slots=8)
    sub_obs = []
    sync_errs = []
    n_correct_sync = 0
    for grp in slot_groups:
        s0 = grp[0]
        launch_s = launch + s0 * frame_len / FS
        if not blocked:
            _add_slots_inplace(iq_buf, bank, grp)
        try:
            obs = receive_fast(
                iq_buf, launch, launch_s, cpf, pub, elapsed,
                corr_bank, noise_scale, () if blocked else grp,
                k_frames=sub_k, stride=1, noncoh_pilot=False,
            )
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
            obs = None
        finally:
            if not blocked:
                _sub_slots_inplace(iq_buf, bank, grp)
        if obs is None:
            continue
        sub_obs.append(obs)
        if not blocked:
            se = _sync_error_samples(float(obs["sync_time_s"]), launch_s, sync_off, truth)
            sync_errs.append(abs(se))
            if abs(se) <= 2.0:
                n_correct_sync += 1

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


def _capture_epoch(task):
    elapsed, profile = task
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

    bank = None if blocked else render_slot_bank(launch, wave, truth, profile, s["seed"], total_slots=8)
    count = int(np.ceil(0.011 * FS)) + 8 * frame_len + 1024
    seed_el = int(elapsed) if float(elapsed).is_integer() else int(round(float(elapsed) * 1000))
    rng = np.random.default_rng(np.random.SeedSequence([s["seed"], seed_el, 471]))
    base_noise = (
        rng.standard_normal(count, dtype=np.float32)
        + 1j * rng.standard_normal(count, dtype=np.float32)
    )
    base_noise *= np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))
    corr_bank = precompute_sync_corr_bank(base_noise, bank, launch, cpf, pub, float(elapsed), total_slots=8)
    iq_buf = np.empty_like(base_noise)

    eq_e_rows = []
    eq_d_rows = []

    meta_base = dict(
        date=s["date"],
        tdl=profile,
        elapsed_s=float(elapsed),
        elevation_deg=float(el),
        azimuth_deg=float(az),
        blocked=blocked,
        snr_gain_db=None if blocked else float(bank["snr_gain"]),
    )

    # --- Experiment 1: Equal Total Energy ---
    eq_e_modes = (
        ("k1_eqE", 1, 1, (0,)),
        ("k4_eqE", 4, 1, (0, 1, 2, 3)),
        ("k4_sparse_eqE", 4, 2, (0, 2, 4, 6)),
        ("k8_eqE", 8, 1, tuple(range(8))),
    )
    for snr_tot in SNR_TOT_GRID:
        for mode_name, k_val, stride_val, slots in eq_e_modes:
            snr_frame = float(snr_tot - 10.0 * np.log10(k_val))
            scale = float(10.0 ** (-snr_frame / 20.0))
            np.multiply(base_noise, np.float32(scale), out=iq_buf)
            if not blocked:
                _add_slots_inplace(iq_buf, bank, slots)
            res = _eval_single_receiver(
                lambda x, sc=scale, sl=(() if blocked else slots), kv=k_val, sv=stride_val: receive_fast(
                    x, launch, launch, cpf, pub, float(elapsed),
                    corr_bank, sc, sl, k_frames=kv, stride=sv, noncoh_pilot=False,
                ),
                iq_buf, launch, cpf, pub, float(elapsed), truth, blocked, bin_hz, sync_off,
            )
            eq_e_rows.append(dict(
                meta_base,
                mode=mode_name,
                k_frames=k_val,
                stride=stride_val,
                snr_tot_db=int(snr_tot),
                snr_frame_db=snr_frame,
                **res,
            ))

    # --- Experiment 2: Equal Duration (8*T_f) & Equal Energy & Equal Peak Power ---
    slot_groups_k1 = tuple((j,) for j in range(8))
    slot_groups_k4 = ((0, 1, 2, 3), (4, 5, 6, 7))
    slots_all8 = tuple(range(8))

    for snr_f in SNR_FRAME_GRID:
        scale = float(10.0 ** (-float(snr_f) / 20.0))
        np.multiply(base_noise, np.float32(scale), out=iq_buf)

        r1 = _eval_split_fusion_inplace(
            iq_buf, bank, corr_bank, scale, launch, cpf, pub, float(elapsed),
            truth, blocked, bin_hz, sync_off, slot_groups_k1, 1,
        )
        eq_d_rows.append(dict(meta_base, mode="dur8_8xK1_indep", snr_frame_db=int(snr_f), **r1))

        r3 = _eval_split_fusion_inplace(
            iq_buf, bank, corr_bank, scale, launch, cpf, pub, float(elapsed),
            truth, blocked, bin_hz, sync_off, slot_groups_k4, 4,
        )
        eq_d_rows.append(dict(meta_base, mode="dur8_2xK4_split", snr_frame_db=int(snr_f), **r3))

        if not blocked:
            _add_slots_inplace(iq_buf, bank, slots_all8)
        sl8 = () if blocked else slots_all8
        r2 = _eval_single_receiver(
            lambda x, sc=scale, sl=sl8: receive_fast(
                x, launch, launch, cpf, pub, float(elapsed),
                corr_bank, sc, sl, k_frames=8, stride=1, noncoh_pilot=True,
            ),
            iq_buf, launch, cpf, pub, float(elapsed), truth, blocked, bin_hz, sync_off,
        )
        eq_d_rows.append(dict(meta_base, mode="dur8_K8sync_noncoh", snr_frame_db=int(snr_f), **r2))

        r4 = _eval_single_receiver(
            lambda x, sc=scale, sl=sl8: receive_fast(
                x, launch, launch, cpf, pub, float(elapsed),
                corr_bank, sc, sl, k_frames=8, stride=1, noncoh_pilot=False,
            ),
            iq_buf, launch, cpf, pub, float(elapsed), truth, blocked, bin_hz, sync_off,
        )
        eq_d_rows.append(dict(meta_base, mode="dur8_1xK8_full", snr_frame_db=int(snr_f), **r4))

    return eq_e_rows, eq_d_rows


def _summarize_experiment(rows, modes, snr_key, snr_grid, profiles=("C", "D")):
    out = []
    for tdl in profiles:
        for mode in modes:
            for snr_v in snr_grid:
                grp = [r for r in rows if r["tdl"] == tdl and r["mode"] == mode and int(r[snr_key]) == int(snr_v)]
                unblocked = [r for r in grp if not r["blocked"]]
                blocked = [r for r in grp if r["blocked"]]
                blocked_decl = sum(1 for r in blocked if r["pilot"])
                raw_det = [r for r in unblocked if r["pilot"]]
                correct = [r for r in unblocked if r["correct_pilot"]]
                joint = [r for r in correct if r["joint"]]
                dop = np.array([abs(r["doppler_error_hz"]) for r in correct], dtype=float)
                dop_signed = np.array([r["doppler_error_hz"] for r in correct], dtype=float)
                rng = np.array([abs(r["range_error_m"]) for r in joint], dtype=float)
                rng_signed = np.array([r["range_error_m"] for r in joint], dtype=float)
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
                    doppler_rmse_hz=float(np.sqrt(np.mean(dop_signed ** 2))) if len(dop_signed) else None,
                    doppler_median_hz=float(np.median(dop)) if len(dop) else None,
                    doppler_p90_hz=float(np.percentile(dop, 90)) if len(dop) else None,
                    range_rmse_m=float(np.sqrt(np.mean(rng_signed ** 2))) if len(rng_signed) else None,
                    range_median_m=float(np.median(rng)) if len(rng) else None,
                    range_p90_m=float(np.percentile(rng, 90)) if len(rng) else None,
                ))
    return out


def _interp_threshold_db(summary_rows, tdl, mode, target_pd):
    pts = sorted(
        [(r["snr_db"], r["detection_probability"]) for r in summary_rows if r["tdl"] == tdl and r["mode"] == mode],
        key=lambda x: x[0],
    )
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if y0 <= target_pd <= y1 and y1 > y0:
            return float(x0 + (target_pd - y0) / (y1 - y0) * (x1 - x0))
    return None


def _compute_derived(eq_e_sum, eq_d_sum):
    derived = {"equal_energy": {}, "equal_duration": {}}
    for tdl in ("C", "D"):
        ee = {}
        for target in (0.80, 0.90):
            key = f"pd_{int(target * 100)}_threshold_db"
            t1 = _interp_threshold_db(eq_e_sum, tdl, "k1_eqE", target)
            t4 = _interp_threshold_db(eq_e_sum, tdl, "k4_eqE", target)
            t4s = _interp_threshold_db(eq_e_sum, tdl, "k4_sparse_eqE", target)
            t8 = _interp_threshold_db(eq_e_sum, tdl, "k8_eqE", target)
            ee[key] = dict(
                k1_eqE=t1, k4_eqE=t4, k4_sparse_eqE=t4s, k8_eqE=t8,
                combining_loss_k4_db=(None if t1 is None or t4 is None else float(t4 - t1)),
                combining_loss_k8_db=(None if t1 is None or t8 is None else float(t8 - t1)),
            )
        for snr_pick in (15, 18, 21):
            m = {r["mode"]: r for r in eq_e_sum if r["tdl"] == tdl and r["snr_db"] == snr_pick}
            d1 = m["k1_eqE"]["doppler_rmse_hz"]
            d4 = m["k4_eqE"]["doppler_rmse_hz"]
            d4s = m["k4_sparse_eqE"]["doppler_rmse_hz"]
            d8 = m["k8_eqE"]["doppler_rmse_hz"]
            ee[f"snr_tot_{snr_pick}_ratios"] = dict(
                dop_k1_over_k4=(d1 / d4 if d1 and d4 else None),
                dop_k1_over_k4_sparse=(d1 / d4s if d1 and d4s else None),
                dop_k1_over_k8=(d1 / d8 if d1 and d8 else None),
                rng_cm={k: (v["range_rmse_m"] * 100.0 if v["range_rmse_m"] else None) for k, v in m.items()},
            )
        derived["equal_energy"][tdl] = ee

        ed = {}
        for snr_pick in (-6, -3, 0, 6, 12, 15):
            m = {r["mode"]: r for r in eq_d_sum if r["tdl"] == tdl and r["snr_db"] == snr_pick}
            d_k1 = m["dur8_8xK1_indep"]["doppler_rmse_hz"]
            d_nc = m["dur8_K8sync_noncoh"]["doppler_rmse_hz"]
            d_k4 = m["dur8_2xK4_split"]["doppler_rmse_hz"]
            d_k8 = m["dur8_1xK8_full"]["doppler_rmse_hz"]
            ed[f"snr_frame_{snr_pick}"] = dict(
                pd={k: v["detection_probability"] for k, v in m.items()},
                joint_avail={k: v["joint_availability"] for k, v in m.items()},
                dop_rmse_hz={k: v["doppler_rmse_hz"] for k, v in m.items()},
                dop_8xK1_over_1xK8=(d_k1 / d_k8 if d_k1 and d_k8 else None),
                dop_K8sync_noncoh_over_1xK8=(d_nc / d_k8 if d_nc and d_k8 else None),
                dop_2xK4_over_1xK8=(d_k4 / d_k8 if d_k4 and d_k8 else None),
            )
        derived["equal_duration"][tdl] = ed
    return derived


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT_DIR / "pass_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    w = frame(60)
    wave = dict(w, config=dict(w["config"], fc=FC))
    pub = protocol(wave)
    c = wave["config"]
    bin_hz = float(FS / (c["m"] * (c["n"] + c["cp"])))
    frame_dur_ms = float(len(wave["txIQ"]) / FS * 1000.0)

    all_eq_e = []
    all_eq_d = []
    pass_list = []

    for start_iso, files, gnv in rcs.inputs():
        tp = time.perf_counter()
        ctx = _build_pass_context(start_iso, files, gnv)
        grid = np.arange(0, 850, STEP_S)
        elev = look(ctx["pod"].state(ctx["start"] + grid)[0], ctx["st"], ctx["basis"])[0]
        times = [int(t) for t in grid[elev >= 7.5]]

        cfile = cache_dir / f"{ctx['date']}_step{STEP_S}s.json.gz"
        if cfile.exists():
            with gzip.open(cfile, "rt", encoding="utf-8") as gf:
                cached = json.load(gf)
            p_eq_e, p_eq_d = cached["eq_e"], cached["eq_d"]
            print(f"[Ablation] {ctx['date']} loaded from cache ({len(times)} epochs)", flush=True)
        else:
            STATE.clear()
            STATE.update(
                start=ctx["start"], date=ctx["date"], wave=wave, public=pub,
                seed=ctx["seed"], truth=ctx["truth"], cpf=ctx["cpf"], bin_hz=bin_hz,
            )
            tasks = [(t, q) for t in times for q in ("C", "D")]
            p_eq_e, p_eq_d = [], []
            with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
                for eq_e_batch, eq_d_batch in pool.map(_capture_epoch, tasks, chunksize=1):
                    p_eq_e.extend(eq_e_batch)
                    p_eq_d.extend(eq_d_batch)
            with gzip.open(cfile, "wt", encoding="utf-8") as gf:
                json.dump(dict(eq_e=p_eq_e, eq_d=p_eq_d), gf)
            print(f"[Ablation] {ctx['date']} (peak={ctx['peak']:.1f} deg, n={len(times)}) done in {time.perf_counter()-tp:.1f}s", flush=True)

        all_eq_e.extend(p_eq_e)
        all_eq_d.extend(p_eq_d)
        pass_list.append(dict(date=ctx["date"], peak_deg=float(ctx["peak"]), n_epochs=len(times)))

    with gzip.open(OUT_DIR / "equal_energy_frames.json.gz", "wt", encoding="utf-8") as gf:
        json.dump(all_eq_e, gf)
    with gzip.open(OUT_DIR / "equal_duration_frames.json.gz", "wt", encoding="utf-8") as gf:
        json.dump(all_eq_d, gf)

    eq_e_modes = ("k1_eqE", "k4_eqE", "k4_sparse_eqE", "k8_eqE")
    eq_d_modes = ("dur8_8xK1_indep", "dur8_K8sync_noncoh", "dur8_2xK4_split", "dur8_1xK8_full")

    eq_e_sum = _summarize_experiment(all_eq_e, eq_e_modes, "snr_tot_db", SNR_TOT_GRID)
    eq_d_sum = _summarize_experiment(all_eq_d, eq_d_modes, "snr_frame_db", SNR_FRAME_GRID)
    derived = _compute_derived(eq_e_sum, eq_d_sum)

    summary = dict(
        meta=dict(
            fc_hz=float(FC),
            fs_hz=float(FS),
            n_delay=int(c["n"]),
            m_doppler=int(c["m"]),
            cp=int(c["cp"]),
            frame_samples=int(len(wave["txIQ"])),
            frame_dur_ms=frame_dur_ms,
            burst8_dur_ms=8.0 * frame_dur_ms,
            bin_hz=bin_hz,
            step_s=STEP_S,
            elev_mask_deg=7.5,
            passes=pass_list,
            snr_tot_grid=list(SNR_TOT_GRID),
            snr_frame_grid=list(SNR_FRAME_GRID),
            elapsed_wall_s=float(time.perf_counter() - t0),
        ),
        equal_energy=eq_e_sum,
        equal_duration=eq_d_sum,
        derived_metrics=derived,
    )
    dump(OUT_DIR / "summary.json", summary)
    print(f"=== Burst ablation finished in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

