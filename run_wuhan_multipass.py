"""Waveform-level A-D comparisons with a common receiver capture for each frame."""
import argparse
import csv
import hashlib
import json
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from multiprocessing import get_context
from pathlib import Path

import run_ntn_simulation as receiver
import numpy as np
from astropy.time import Time
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq, minimize_scalar

from common import ROOT, REF_LLH, digest, dump, point, geometry
from demo_ephemeris_errors import read_cpf, read_gnv
from ntn_channel import ChannelConfig, elevation_degrees, generate_ntn
from orbits import Orbit, propagate
from prepare_station_scene import DEFAULT_TRUTH
from run_joint_simulation import PERIOD
from select_multipass import BASE, BANDS, DAY0, utc, hours
from solve_ntn_positions import evaluate_positions, joint_observations, positioning_schedule, solve_track
from waveform import frame

OUT = ROOT/"results_ntn/multipass"
STATE = {}


def gnv_file(day):
    date=day.date().isoformat()
    archive=f"gracefo_1B_{date}_RL04.ascii.noLRI.tgz"
    url=f"https://isdc-data.gfz.de/grace-fo/Level-1B/JPL/INSTRUMENT/RL04/{day.year}/{archive}"
    path=BASE/f"GNV1B_{date}_C_04.txt"
    if not path.exists():
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url,timeout=90) as response, tarfile.open(fileobj=response,mode="r|gz") as tar:
            for entry in tar:
                if Path(entry.name).name==path.name and entry.isfile():
                    contents=tar.extractfile(entry).read()
                    if len(contents)!=entry.size:
                        raise ValueError("Truncated GNV1B member")
                    tmp=path.with_suffix(".tmp")
                    tmp.write_bytes(contents)
                    tmp.replace(path)
                    break
    if not path.exists():
        raise FileNotFoundError(path)
    return path,url


def capture(index):
    s=STATE
    launch=s["start"]+index*PERIOD
    iq,arrival,_=generate_ntn(index,launch,s["wave"],s["pod"],s["station"],list(s["models"].values()),
                              s["truth_ref"],s["config"],s["start"])
    iq.flags.writeable=False
    checksum=hashlib.sha256(iq.tobytes()).hexdigest()
    result=[]
    for name,orbit in s["models"].items():
        try:
            obs=s["measure"](iq,arrival,orbit,s["wave"],s["references"][name],launch)
        except (ValueError,AssertionError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
            obs=dict(status="receiver_failed",message=str(exc),input_iq_sha256=checksum)
        if obs["input_iq_sha256"]!=checksum:
            raise ValueError("Unpaired IQ")
        result.append(dict(index=index,launch_s=launch,group=name,**obs))
    return result


def experiment(sample, workers):
    approx=utc(sample["start"])
    day=approx.replace(hour=0,minute=0,second=0,microsecond=0)
    tag=day.date().isoformat()
    dest=OUT/tag
    dest.mkdir(parents=True,exist_ok=True)
    print("Preparing",tag,flush=True)
    file,url=gnv_file(day)
    rough=(approx-day).total_seconds()
    sec,p,v=read_gnv(file,Time(day),rough-90,rough+1100)
    pod=Orbit(sec,p,v)
    station=point(*DEFAULT_TRUTH)
    def elevation(t):
        return elevation_degrees(pod.state(t)[0],station)
    start=brentq(elevation,rough-65,rough+65)
    end=brentq(elevation,rough+300,rough+1050)
    peak=-minimize_scalar(lambda t:-elevation(t),bounds=(start,end),method="bounded").fun
    fine=np.arange(np.floor(start)-2,np.ceil(end)+3,.5)
    indices=np.arange(0,(end-start-.02)/PERIOD,dtype=float)
    indices=indices[elevation(start+PERIOD*indices)>=10].astype(int).tolist()
    window=(sec>=start+PERIOD*indices[0]) & (sec<=start+PERIOD*indices[-1])
    epochs=sec[window]
    day_offset=(day-DAY0).total_seconds()
    actual_start=day+timedelta(seconds=start)
    models,references,stats={},{},[]
    ref=point(*REF_LLH)
    for group,pair in sample["pairs"].items():
        for kind,source in pair.items():
            name=f"{group}_{kind}"
            if kind=="tle":
                lines=[source["TLE_LINE1"],source["TLE_LINE2"]]
                eop=ROOT/"data/raw/eopc04.1962-now"
                native=propagate(lines,epochs+day_offset,eop)[0]
                pp,vv=propagate(lines,fine+day_offset,eop)
                age=hours(actual_start,utc(source["EPOCH"]))
                issued=utc(source["CREATION_DATE"])
            else:
                cpf=BASE/"cpf"/source["file"]
                native,_,nodes,raw_nodes,issue=read_cpf(cpf,Time(day),epochs)
                if not nodes[4]<fine[0]<fine[-1]<nodes[-5]:
                    raise ValueError("CPF lacks full pass coverage")
                spline=make_interp_spline(nodes,raw_nodes,k=7)
                pp,vv=spline(fine),spline(fine,1)
                age=hours(actual_start,utc(source["issue"]))
                issued=utc(source["archive"])
                if abs(issue.utc.mjd-Time(utc(source["issue"])).mjd)>1e-8:
                    raise ValueError("Wrong CPF selected")
            lo,hi,_=BANDS[group]
            if not (lo<=age<=hi and issued<actual_start):
                raise ValueError(f"Unavailable or out-of-bin product at true horizon: {tag} {name}")
            orbit=Orbit(fine,pp,vv)
            models[name]=orbit
            references[name]=float(geometry(*orbit.state(start),ref)[0])
            se=np.sum((native-p[window])**2,axis=1)
            stats.append(dict(date=tag,pass_start_utc=actual_start.isoformat(),peak_elevation_deg=peak,
                              node=group,product=kind.upper(),age_h=age,orbit_epochs=len(se),
                              orbit_3d_rmse_m=float(np.sqrt(np.mean(se))),frames=len(indices)))
    config=ChannelConfig.from_dict(json.loads((ROOT/"results_ntn/full/run_manifest.json").read_text())["channel_config"])
    template=frame(120)
    wave=dict(template,config=dict(template["config"],fc=config.carrier_hz))
    STATE.update(start=start,pod=pod,station=station,models=models,references=references,
                 wave=wave,config=config,measure=receiver.range_receiver("dd_pilot"),
                 truth_ref=float(geometry(*pod.state(start),station)[0]))
    print("Decoding",tag,len(indices),"frames",flush=True)
    decoded=[]
    with ProcessPoolExecutor(workers,mp_context=get_context("fork")) as pool:
        for batch in pool.map(capture,indices,chunksize=4):
            decoded.extend(batch)
    schedule,_=positioning_schedule({"selected_indices":indices},decoded,start,PERIOD)
    results=[]
    for row in stats:
        name=row["node"]+"_"+row["product"].lower()
        a=joint_observations(decoded,name,PERIOD)
        pr=models[name].state(a["range_times"])[0]
        pf,vf=models[name].state(a["times"])
        fits=solve_track(name,"joint",a,pr,pf,vf,schedule,start)
        evaluate_positions(fits,DEFAULT_TRUTH)
        row.update(paired_frames=len(a["good"]),scheduled_epochs=len(schedule),
                   valid_epochs=sum(f["status"]=="ok" for f in fits))
        results.extend(fits)
    valid_sets=[{r["elapsed_s"] for r in results if r["group"]==name and r["status"]=="ok"} for name in models]
    common=set.intersection(*valid_sets)
    if not common:
        raise ValueError("No common solution epochs")
    for row in stats:
        name=row["node"]+"_"+row["product"].lower()
        err=[1000*r["horizontal_error_km"] for r in results if r["group"]==name and r["elapsed_s"] in common]
        row.update(common_epochs=len(err),horizontal_rmse_m=float(np.sqrt(np.mean(np.square(err)))))
    receiver.write_csv(dest/"positions.csv",results)
    receiver.write_csv(dest/"summary.csv",stats)
    dump(dest/"sources.json",dict(gnv_file=file.name,gnv_sha256=digest(file),gnv_url=url,pass_start_utc=actual_start.isoformat(),
                                  selection=sample,cpf_sha256={p["cpf"]["file"]:digest(BASE/"cpf"/p["cpf"]["file"])
                                  for p in sample["pairs"].values()},verified_iq_frames=len(indices),channel=config.to_dict(),
                                  runner_sha256=digest(Path(__file__)),positions_sha256=digest(dest/"positions.csv")))
    print("Finished",tag,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--date")
    args=parser.parse_args()
    for item in json.loads((BASE/"selected.json").read_text()):
        date=item["start"][:10]
        if args.date and args.date!=date:
            continue
        cache=OUT/date/"sources.json"
        if cache.exists():
            saved=json.loads(cache.read_text())
            if (saved["runner_sha256"]==digest(Path(__file__)) and saved["selection"]==item
                    and saved["positions_sha256"]==digest(cache.parent/"positions.csv") and (cache.parent/"summary.csv").exists()):
                continue
        experiment(item,args.workers)
