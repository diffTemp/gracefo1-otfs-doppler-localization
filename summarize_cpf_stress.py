"""Pool every retained frame and every scheduled fix; leave empty populations undefined."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent/"results_ntn/cpf_stress_opt"
DENSE_OUT=Path(__file__).resolve().parent/"results_ntn/cpf_stress_1hz_opt"


def load_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(out_dir,name,rows):
    with (out_dir/name).open("w",newline="",encoding="utf-8-sig") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def rms(rows,field):
    values=[float(r[field]) for r in rows if r.get(field)]
    return float(np.sqrt(np.mean(np.square(values)))) if values else None


def ratio(a,b):
    return a/b if b else None


def summary(frames,solutions):
    visible=[r for r in frames if r["blocked"]=="False"]
    correct=[r for r in visible if r["correct_pilot"]=="True"]
    joint=[r for r in visible if r["joint"]=="True"]
    fixes=[r for r in solutions if r["status"]=="ok"]
    powers=[float(r["received_payload_snr_db"]) for r in visible]
    h=[float(r["horizontal_m"]) for r in fixes]
    return dict(frames=len(frames),unblocked=len(visible),blocked=len(frames)-len(visible),
                blocked_declarations=sum(r["blocked"]=="True" and r["pilot"]=="True" for r in frames),
                pilot_declarations=sum(r["pilot"]=="True" for r in visible),correct_pilots=len(correct),
                detection_probability=ratio(len(correct),len(visible)),joint_frames=len(joint),
                joint_availability=ratio(len(joint),len(visible)),
                doppler_rmse_hz=rms(correct,"doppler_error_hz"),range_rmse_m=rms(joint,"range_error_m"),
                delay_rmse_ns=(rms(joint,"range_error_m")*1e9/299792458 if joint else None),
                actual_snr_min_db=min(powers) if powers else None,actual_snr_max_db=max(powers) if powers else None,
                scheduled_fixes=len(solutions),valid_fixes=len(fixes),fix_availability=ratio(len(fixes),len(solutions)),
                passes_with_fix=len({r["date"] for r in fixes}),horizontal_median_m=np.median(h) if h else None,
                horizontal_rmse_m=rms(fixes,"horizontal_m"),vertical_rmse_m=rms(fixes,"vertical_m"),
                position_3d_rmse_m=rms(fixes,"position_3d_m"),bias_rmse_m=rms(fixes,"clock_bias_error_m"),
                drift_rmse_mps=rms(fixes,"clock_drift_error_mps"))


def plot(out_dir,rows):
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
    fig,axes=plt.subplots(2,3,figsize=(12.6,6.9),layout="constrained",sharex=True)
    metrics=[("detection_probability","Correct pilot detection","Probability"),("delay_rmse_ns","Pilot delay RMSE","ns"),
             ("doppler_rmse_hz","Pilot Doppler RMSE","Hz"),("joint_availability","Usable range and Doppler","Fraction of visible frames"),
             ("fix_availability","Five-state fix availability","Fraction of scheduled epochs"),("horizontal_rmse_m","Horizontal positioning RMSE","m")]
    for ax,(key,title,unit) in zip(axes.flat,metrics):
        for profile,color in [("C","#12647d"),("D","#b3432c")]:
            selected=[r for r in rows if r["tdl"]==profile and r["age"]=="A"]
            ax.plot([r["snr_db"] for r in selected],[r[key] if r[key] is not None else np.nan for r in selected],
                    "o-",color=color,label="NTN-TDL-"+profile,lw=2)
        ax.set(title=title,ylabel=unit,xticks=[-5,0,5,10,15])
        if key in {"detection_probability","joint_availability","fix_availability"}:
            ax.set_ylim(-.035,1.055)
        if key=="horizontal_rmse_m":
            ax.set_yscale("log")
        ax.grid(alpha=.22)
    axes[0,0].legend(frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Reference SNR at 1,000 km (dB)")
    fig.suptitle("GRACE-FO-1 over Wuhan   |   CPF age A, eight passes",fontsize=16)
    fig.savefig(out_dir/"cpf_snr.png",dpi=165)
    plt.close(fig)


def main(out_dir=OUT, dense_dir=DENSE_OUT):
    out_dir=Path(out_dir)
    dense_dir=Path(dense_dir)
    frames_by=defaultdict(list)
    fixes_by=defaultdict(list)
    passes=[]
    seen_ages=set()
    for manifest in sorted(out_dir.glob("20*/manifest.json")):
        data=json.loads(manifest.read_text())
        peak=data["peak_deg"]
        arc="high" if peak>=55 else ("low" if peak<30 else "middle")
        for file,h in data["files"].items():
            assert hashlib.sha256((manifest.parent/file).read_bytes()).hexdigest()==h
        frames=load_csv(manifest.parent/"frames.csv")
        fixes=load_csv(manifest.parent/"positions.csv")
        ages=sorted(data["age_hours"])
        seen_ages.update(ages)
        configs_per_frame=len(ages)*10
        assert len(frames)==data["visible_or_occluded_frames"]*configs_per_frame
        assert len(fixes)==(data["visible_or_occluded_frames"]-7)*configs_per_frame
        passes.append(dict(date=data["date"],peak_deg=peak,arc=arc,frames_per_configuration=len(frames)//configs_per_frame,
                           **{f"cpf_{n}_age_h":v for n,v in data["age_hours"].items()}))
        for rows,groups in [(frames,frames_by),(fixes,fixes_by)]:
            for r in rows:
                k=(r["age"],r["tdl"],int(r["snr_db"]))
                for category in ("all",arc,data["date"]):
                    groups[(category,*k)].append(r)
    assert len(passes)==8
    age_list=sorted(seen_ages)
    all_rows=[]
    for k in sorted(frames_by):
        all_rows.append(dict(sample=k[0],age=k[1],tdl=k[2],snr_db=k[3],**summary(frames_by[k],fixes_by[k])))
    pooled=[r for r in all_rows if r["sample"]=="all"]
    write(out_dir,"summary.csv",pooled)
    write(out_dir,"geometry_summary.csv",[r for r in all_rows if r["sample"] in {"high","middle","low"}])
    write(out_dir,"pass_summary.csv",[r for r in all_rows if r["sample"][:2]=="20"])
    write(out_dir,"passes.csv",passes)
    matched=[]
    for age in age_list:
        for snr in (-5,0,5,10,15):
            groups={q:{(r["date"],r["elapsed_s"]):r for r in fixes_by["all",age,q,snr] if r["status"]=="ok"}
                    for q in "CD"}
            epochs=set(groups["C"]).intersection(groups["D"])
            matched.append(dict(age=age,snr_db=snr,common_valid_epochs=len(epochs),
                                **{f"tdl_{q}_horizontal_rmse_m":rms([groups[q][k] for k in epochs],"horizontal_m") for q in "CD"}))
    write(out_dir,"matched_fix_summary.csv",matched)
    snr_bins=[]
    elevation_bins=[]
    def frame_metrics(rows):
        stats=summary(rows,[])
        return {k:stats[k] for k in ("frames","unblocked","blocked","correct_pilots","detection_probability",
                "joint_frames","joint_availability","doppler_rmse_hz","delay_rmse_ns")}
    for age in age_list:
        for q in "CD":
            rows=[r for s in (-5,0,5,10,15) for r in frames_by["all",age,q,s]]
            for target in (-5,0,5,10,15):
                lo,hi=max(-5,target-2.5),min(15,target+2.5)
                members=[r for r in rows if r["received_payload_snr_db"] and
                         lo<=float(r["received_payload_snr_db"]) and (float(r["received_payload_snr_db"])<hi or
                         (hi==15 and float(r["received_payload_snr_db"])==hi))]
                snr_bins.append(dict(age=age,tdl=q,target_db=target,low_db=lo,high_db=hi,**frame_metrics(members)))
                for elo,ehi in [(7.5,15),(15,45),(45,91)]:
                    members=[r for r in frames_by["all",age,q,target] if elo<=float(r["elevation_deg"])<ehi]
                    elevation_bins.append(dict(age=age,tdl=q,snr_db=target,min_elevation=elo,max_elevation=ehi,
                                               **frame_metrics(members)))
    write(out_dir,"received_snr_summary.csv",snr_bins)
    write(out_dir,"elevation_summary.csv",elevation_bins)
    dense=[]
    if dense_dir.exists():
        for path in sorted(dense_dir.glob("*/manifest.json")):
            data=json.loads(path.read_text())
            for file,h in data["files"].items():
                assert hashlib.sha256((path.parent/file).read_bytes()).hexdigest()==h
            f,p=(load_csv(path.parent/name) for name in ("frames.csv","positions.csv"))
            assert data["frame_step_s"]==1 and len(f)==data["visible_or_occluded_frames"]*10
            for q in "CD":
                for snr in (-5,0,5,10,15):
                    a=[r for r in f if r["tdl"]==q and r["snr_db"]==str(snr)]
                    b=[r for r in p if r["tdl"]==q and r["snr_db"]==str(snr)]
                    dense.append(dict(date=data["date"],peak_deg=data["peak_deg"],age="A",tdl=q,snr_db=snr,**summary(a,b)))
    if dense:
        write(out_dir,"dense_1hz_summary.csv",dense)
    plot(out_dir,pooled)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir",default=str(OUT),help="CPF stress result directory")
    ap.add_argument("--dense-dir",default=str(DENSE_OUT),help="Dense 1 Hz result directory")
    args=ap.parse_args()
    main(args.dir,args.dense_dir)
