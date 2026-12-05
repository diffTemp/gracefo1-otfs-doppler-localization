"""Run the CPF-only Wuhan IQ and positioning experiment inside gracefo1_otfs_doppler_localization_v1."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from astropy.time import Time
from scipy.interpolate import make_interp_spline

from common import C,FC,FS,ROOT,point,geometry,digest,dump
from cpf_stress_iq import render,receive,render_burst,receive_burst,paths
from cpf_stress_models import Clock,axes,look,solve_five,precompute_observations,REF,BASIS,atmosphere,ATM_CORRECTION,REF_LLH,SolverConfig
from cpf_stress_fgo import solve_fgo, SlidingWindowFGO
from demo_ephemeris_errors import read_cpf,read_gnv
from orbits import Orbit
from prepare_station_scene import DEFAULT_TRUTH
from waveform import frame,protocol


OUT = ROOT/"results_ntn/cpf_stress_opt"
DENSE_OUT = ROOT/"results_ntn/cpf_stress_1hz_opt"
SNR = (-5,0,5,10,15)
FRESH_CPF_DEFAULT_AGES = ("A",)
FRESH_CPF_MAX_AGE_H = 6.0
STATE = {}


def parse_ages(spec, dense=False):
    if dense:
        return ("A",)
    ages = tuple(dict.fromkeys(a.strip().upper() for a in spec.split(",") if a.strip()))
    if not ages or any(a not in ("A", "B", "C", "D") for a in ages):
        raise ValueError(f"Unsupported CPF age selection: {spec!r}")
    return ages


def select_fresh_cpfs(files, start_iso, day, start, selected_ages, max_age_h=None):
    """Load selected CPF orbits (default Age-A fresh CPF, 2-3 h age) with freshness gate."""
    cpfs = {}
    ages = {}
    selected_files = {}
    for k in selected_ages:
        if k not in files:
            raise KeyError(f"Requested CPF age tier {k!r} not found for {start_iso}")
        path = files[k]
        _, _, nodes, xyz, issue = read_cpf(path, Time(day), np.array([start + 100]))
        assert nodes[4] < start and nodes[-5] > start + 850
        age_h = float((Time(datetime.fromisoformat(start_iso)) - issue).sec / 3600)
        if max_age_h is not None and age_h > max_age_h:
            raise ValueError(f"CPF tier {k} ({path.name}) age {age_h:.2f} h exceeds freshness limit {max_age_h:.2f} h")
        spline = make_interp_spline(nodes, xyz, k=7)
        grid = np.arange(np.floor(start) - 2, np.ceil(start) + 860, .5)
        cpfs[k] = Orbit(grid, spline(grid), spline(grid, 1))
        ages[k] = age_h
        selected_files[k] = path
    return cpfs, ages, selected_files


def write(path,rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def inputs():
    base = ROOT/"results_ntn"
    src = json.loads((ROOT/"data/age_nodes/sources.json").read_text())
    yield src["pass_start_utc"], {k:ROOT/"data/age_nodes"/v["cpf"]["file"] for k,v in src["nodes"].items()},ROOT/"data/raw/GNV1B_2024-01-01_C_04.txt"
    folders = sorted((base/"multipass").glob("2024-*/sources.json"))+sorted((base/"multipass_extended").glob("*/sources.json"))
    for file in folders:
        src = json.loads(file.read_text())
        cpfs = {k:ROOT/"data/multipass/cpf"/v["cpf"]["file"] for k,v in src["selection"]["pairs"].items()}
        assert all(digest(p)==src["cpf_sha256"][p.name] for p in cpfs.values())
        yield src["pass_start_utc"],cpfs,ROOT/"data/multipass"/src["gnv_file"]


def capture(task):
    elapsed,profile = task
    s=STATE
    truth=s["truth"]
    k_frames=int(s.get("burst_k",1))
    launch=s["start"]+elapsed
    st=truth["station"]
    el,az=look(truth["pod"].state(launch)[0],st,truth["basis"])
    skyline=15. if 60<=az<=135 or 235<=az<=305 else 7.5
    blocked=bool(el<skyline)
    phase_rate=None
    if not blocked:
        if k_frames>1:
            first,sig,gain,phase_rate=render_burst(launch,s["wave"],truth,profile,s["seed"],k_frames=k_frames)
        else:
            first,sig,gain,phase_rate=render(launch,s["wave"],truth,profile,s["seed"])
    count=int(np.ceil(.011*FS))+k_frames*len(s["wave"]["txIQ"])+1024
    rng=np.random.default_rng(np.random.SeedSequence([s["seed"],elapsed,471]))
    noise=(rng.standard_normal(count,dtype=np.float32)+1j*rng.standard_normal(count,dtype=np.float32))
    noise*=s["wave"]["config"]["payloadRms"]/np.sqrt(2)
    rows=[]
    for snr in SNR:
        iq=noise*10**(-snr/20)
        if not blocked:
            assert 0<first<first+len(sig)<count
            iq[first:first+len(sig)]+=sig
        for age,cpf in s["cpfs"].items():
            row=dict(date=s["date"],age=age,tdl=profile,snr_db=snr,elapsed_s=elapsed,burst_k=k_frames,
                     elevation_deg=el,azimuth_deg=az,blocked=blocked,received_payload_snr_db=None if blocked else snr+gain,
                     phase_rate_hz_s=phase_rate,pilot=False,joint=False,correct_pilot=False,reason="")
            try:
                if k_frames>1:
                    obs=receive_burst(iq,launch,launch,cpf,s["public"],elapsed,k_frames=k_frames)
                else:
                    obs=receive(iq,launch,launch,cpf,s["public"],elapsed)
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
                row["reason"]=str(exc)
            else:
                row.update(obs)
                if not blocked:
                    tf=obs["time_s"]
                    ftrue=-FC/C*(paths(tf+.1,truth)[1]-paths(tf-.1,truth)[1])/.2
                    row["doppler_error_hz"]=obs["observed_hz"]-ftrue
                    sync=obs["sync_time_s"]
                    sync_err=((sync-launch)-s["wave"]["meta"]["offsets"]["sync"]/FS-paths(sync,truth)[0]/C)*FS
                    row["sync_error_samples"]=sync_err
                    row["correct_pilot"]=bool(abs(sync_err)<=2 and abs(row["doppler_error_hz"])<=s["bin_hz"]/2)
                    if obs["joint"]:
                        row["range_error_m"]=obs["pseudorange_m"]-paths(obs["range_time_s"],truth)[0]
            rows.append(row)
    return rows


def experiment(start_iso,files,gnv,args):
    day=datetime.fromisoformat(start_iso)
    date=start_iso[:10]
    day=day.replace(hour=0,minute=0,second=0,microsecond=0)
    start=(datetime.fromisoformat(start_iso)-day).total_seconds()
    selected_ages = parse_ages(args.ages, dense=args.dense)
    max_age_h = args.max_age_h
    if max_age_h is None and selected_ages == FRESH_CPF_DEFAULT_AGES:
        max_age_h = FRESH_CPF_MAX_AGE_H
    base_out = Path(args.out_dir) if args.out_dir else (DENSE_OUT if args.dense else OUT)
    dest=base_out/date
    dest.mkdir(parents=True,exist_ok=True)
    sec,p,v=read_gnv(gnv,Time(day),start-5,start+1000)
    pod=Orbit(sec,p,v)
    cpfs,ages,selected_files=select_fresh_cpfs(files,start_iso,day,start,selected_ages,max_age_h=max_age_h)
    st=point(*DEFAULT_TRUTH)
    basis=axes(*DEFAULT_TRUTH[:2])
    seed=int(date.replace("-",""))
    user=Clock(start,start+950,120,.55e-6,2e-10,np.random.default_rng(seed+11))
    sat=Clock(start,start+950,-30,.03e-6,2e-11,np.random.default_rng(seed+93))
    truth=dict(pod=pod,station=st,basis=basis,ll=DEFAULT_TRUTH,start=start,user=user,sat=sat,
               phase_ref=geometry(*pod.state(start),st)[0])
    w=frame(120)
    wave=dict(w,config=dict(w["config"],fc=FC))
    c=wave["config"]
    STATE.update(start=start,date=date,wave=wave,public=protocol(wave),seed=seed,truth=truth,cpfs=cpfs,
                 burst_k=int(args.burst_k),bin_hz=FS/(c["m"]*(c["n"]+c["cp"])))
    grid=np.arange(0,850,args.step)
    elev=look(pod.state(start+grid)[0],st,basis)[0]
    times=[int(t) for t in grid[elev>=7.5]]
    peak=float(max(look(pod.state(start+np.arange(850))[0],st,basis)[0]))
    print("Starting",date,peak,len(times),flush=True)
    tasks=[(t,q) for t in times for q in ("C","D")]
    if args.smoke:
        tasks=[(times[len(times)//2],"D")]
    if args.replay:
        with (dest/"frames.csv").open() as f:
            frames=list(csv.DictReader(f))
        for r in frames:
            for key in ("joint","pilot"):
                r[key]=r[key]=="True"
            for key in ("time_s","range_time_s","pseudorange_m","variance_m2","observed_hz","variance_hz2",
                        "range_quality","range_secondary_ratio","range_doppler_cov_m_hz"):
                if r.get(key):
                    r[key]=float(r[key])
            r["snr_db"]=int(r["snr_db"])
        frames=[r for r in frames if r["age"] in cpfs]
        assert len(frames)==len(times)*len(cpfs)*2*len(SNR)
    else:
        with ProcessPoolExecutor(args.workers,mp_context=get_context("fork")) as pool:
            frames=[r for batch in pool.map(capture,tasks,chunksize=1) for r in batch]
    if args.smoke:
        for r in frames[::4]:
            print(r,flush=True)
        return
    if not args.replay:
        write(dest/"frames.csv",frames)
    solver_cfg = SolverConfig(
        dem_height_m=args.dem_height_m,
        dem_sigma_m=args.dem_sigma_m if args.dem_sigma_m and args.dem_sigma_m > 0 else None,
        solver_mode=args.solver,
        robust_kernel=args.robust_kernel,
        use_cross_cov=not args.no_cross_cov,
        fgo_window_size=args.window_size,
        max_horiz_sigma_m=args.max_horiz_sigma_m if args.max_horiz_sigma_m and args.max_horiz_sigma_m > 0 else None,
    )
    t_solve_start = time.perf_counter()
    positions=[]
    for age,cpf in cpfs.items():
        for profile in ("C","D"):
            for snr in SNR:
                group=[r for r in frames if (r["age"],r["tdl"],r["snr_db"])==(age,profile,snr)]
                precomp=precompute_observations(group,cpf)
                # Evaluate all scheduled epochs from the eighth frame onward, including outages.
                previous=None
                sw_fgo = SlidingWindowFGO(cpf, precomputed=precomp, config=solver_cfg, window_size=solver_cfg.fgo_window_size) if solver_cfg.solver_mode == "fgo_sliding" else None
                for t in times[7:]:
                    epoch=start+t+.012 + max(0, int(args.burst_k) - 1) * (len(wave["txIQ"]) / FS)
                    obs=[r for r in group if r["pilot"] and max(r.get("range_time_s") or 0,r["time_s"])<=epoch]
                    if solver_cfg.solver_mode == "fgo":
                        fit,previous=solve_fgo(obs,cpf,epoch,previous,precomputed=precomp,config=solver_cfg)
                    elif solver_cfg.solver_mode == "fgo_sliding":
                        fit=sw_fgo.update(obs,epoch)
                    else:
                        fit,previous=solve_five(obs,cpf,epoch,previous,precomputed=precomp,config=solver_cfg)
                    row=dict(date=date,peak_deg=peak,age=age,age_h=float(ages[age]),tdl=profile,snr_db=snr,
                             elapsed_s=t,**fit)
                    if fit["status"]=="ok":
                        enu=basis@(np.array([fit[k] for k in ("x_m","y_m","z_m")])-st)
                        row.update(horizontal_m=np.hypot(*enu[:2]),vertical_m=enu[2],position_3d_m=np.linalg.norm(enu),
                                   clock_bias_error_m=fit["relative_bias_m"]-C*(user.spline(epoch)-sat.spline(epoch)),
                                   clock_drift_error_mps=fit["relative_drift_mps"]-C*(user.spline(epoch,1)-sat.spline(epoch,1)))
                    positions.append(row)
    solve_wall_s = time.perf_counter() - t_solve_start
    write(dest/"positions.csv",positions)
    clear=sorted({int(r["elapsed_s"]) for r in frames if str(r["blocked"])=="False"})
    t=start+np.array(clear)
    i,n=atmosphere(t,pod.state(t)[0],st,basis,*DEFAULT_TRUTH[:2])
    residual={}
    for k,cpf in cpfs.items():
        ip,nn=atmosphere(t,cpf.state(t)[0],REF,BASIS,*REF_LLH[:2])
        fraction=1-ATM_CORRECTION*(ip+nn)/(i+n)
        residual[k]=[float(min(fraction)),float(max(fraction))]
    dump(dest/"manifest.json",dict(date=date,start_utc=start_iso,peak_deg=peak,age_hours=ages,
         selected_ages=list(selected_ages),
         ephemeris_policy="fresh_cpf_age_A_only" if selected_ages==("A",) else "multi_age_cpf",
         cpf_freshness_max_age_h=max_age_h,
         cpf={k:dict(name=p.name,sha256=digest(p)) for k,p in selected_files.items()},gnv_sha256=digest(gnv),
         frame_step_s=args.step,burst_k=int(args.burst_k),burst_duration_ms=round(int(args.burst_k)*len(wave["txIQ"])/FS*1e3,3),
         visible_or_occluded_frames=len(times),seed=seed,carrier_hz=FC,sample_rate_hz=FS,
         frame_duration_s=len(wave["txIQ"])/FS,pilot_bin_hz=STATE["bin_hz"],
         altitude_mask_deg=7.5,skyline_deg=15,skyline_azimuth_sectors_deg=[[60,135],[235,305]],
         atmospheric_correction_fraction=ATM_CORRECTION,atmospheric_group_residual_fraction_range=residual,
         tdl_delay_spread_s=1.e-7,diffuse_doppler_hz=25.,channel_shadow_sigma_db=4.,
         user_clock=dict(bias_m=120,frequency_fraction=.55e-6,random_walk_adev_1s=2e-10),
         satellite_clock=dict(bias_m=-30,frequency_fraction=.03e-6,random_walk_adev_1s=2e-11),
         dem_prior=dict(enabled=bool(solver_cfg.dem_sigma_m),dem_height_m=solver_cfg.dem_height_m,dem_sigma_m=solver_cfg.dem_sigma_m),
         solver_mode=solver_cfg.solver_mode,
         fgo_window_size=solver_cfg.fgo_window_size if solver_cfg.solver_mode=="fgo_sliding" else None,
         robust_kernel=solver_cfg.robust_kernel if solver_cfg.solver_mode!="gls" else "huber_irls",
         use_cross_cov=solver_cfg.use_cross_cov,
         max_horiz_sigma_m=solver_cfg.max_horiz_sigma_m,
         solve_wall_time_s=round(float(solve_wall_s),4),
         ranging="Core-window (9x5) DD pilot fractional delay (q>=0.70) + full-guard secondary multipath rejection (<0.55)",
         solver=(f"{solver_cfg.solver_mode.upper()} gated ENU (±100 km horiz, ±25 km vert, cond<=5e4"
                 + (f", WGS84 DEM h={solver_cfg.dem_height_m:.1f}±{solver_cfg.dem_sigma_m:.1f}m" if solver_cfg.dem_sigma_m else "")
                 + (f", W={solver_cfg.fgo_window_size}" if solver_cfg.solver_mode=="fgo_sliding" else "")
                 + (f", sigma_H<={solver_cfg.max_horiz_sigma_m:.0f}m" if solver_cfg.max_horiz_sigma_m else "")
                 + ")"),
         code_sha256={f:digest(ROOT/f) for f in ["run_cpf_stress.py","cpf_stress_models.py","cpf_stress_fgo.py","cpf_stress_iq.py","dd_pilot_ranging.py"]},
         position_reference="nominal receive epoch, simultaneous ECEF geometry",
         files={f:digest(dest/f) for f in ["frames.csv","positions.csv"]}))
    print("Finished",date,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=16)
    ap.add_argument("--step",type=int,default=10)
    ap.add_argument("--date")
    ap.add_argument("--ages",default="A",help="Comma-separated CPF age tiers (default: A, fresh 2-3 h CPF)")
    ap.add_argument("--max-age-h",type=float,default=None,help="Freshness cap in hours (default 6.0 h when ages=A)")
    ap.add_argument("--out-dir",default=None,help="Output directory override (defaults to results_ntn/cpf_stress_opt)")
    ap.add_argument("--dem-sigma-m",type=float,default=25.0,help="Public WGS84 DEM Gaussian prior std in meters (default 25.0 m; 0 disables)")
    ap.add_argument("--dem-height-m",type=float,default=REF_LLH[2],help="Public regional DEM ellipsoidal height in meters (default REF_LLH[2])")
    ap.add_argument("--solver",choices=("gls","fgo","fgo_sliding"),default="fgo",help="Localization backend: dense GLS, O(N) sparse FGO, or O(W) sliding-window FGO")
    ap.add_argument("--window-size",type=int,default=30,help="Sliding window node count W for fgo_sliding")
    ap.add_argument("--robust-kernel",choices=("cauchy","huber","none"),default="cauchy",help="M-estimator robust kernel for FGO observation factors")
    ap.add_argument("--no-cross-cov",action="store_true",help="Disable 2x2 range-Doppler cross-covariance in FGO")
    ap.add_argument("--max-horiz-sigma-m",type=float,default=None,help="Optional posterior horizontal uncertainty gate sigma_H (m) from Schur complement")
    ap.add_argument("--burst-k",type=int,default=1,help="Consecutive OTFS frames per quasi-static burst (1=single-frame, 4 or 8=coherent burst mode)")
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--replay",action="store_true",help="Refit saved IQ measurements at their original cadence")
    ap.add_argument("--dense",action="store_true",help="Age-A-only 1 Hz sensitivity run in a separate directory")
    args=ap.parse_args()
    for start,files,gnv in inputs():
        if not args.date or args.date==start[:10]:
            experiment(start,files,gnv,args)
