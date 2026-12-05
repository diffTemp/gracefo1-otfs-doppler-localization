"""Adapt observations to WLS; evaluation happens after estimation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,csv,json
from pathlib import Path
import numpy as np
from common import ROOT,point,dump
from orbits import load_orbits
from positioning import solve

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'results_pilot');args=parser.parse_args();out=args.out
    meta=json.loads((ROOT/'data/pass.json').read_text());start=meta['start_s']
    manifest=json.loads((out/'run_manifest.json').read_text());assert manifest['status']=='complete' and not manifest['smoke']
    all_obs=list(csv.DictReader((out/'observations.csv').open()))
    orbits=load_orbits(ROOT/'data/orbits.npz');rows=[]
    for key in ('tle7','tle14'):
        obs=sorted((r for r in all_obs if r['group']==key and r['status']=='ok'),key=lambda r:float(r['time_s']))
        ts=np.array([float(r['time_s']) for r in obs]);y=np.array([float(r['observed_hz']) for r in obs]);var=np.array([float(r['variance_hz2']) for r in obs])
        p,v=orbits[key].state(ts);previous=None
        for second in range(30,int(np.floor(meta['duration_s']))+1):
            n=int(np.searchsorted(ts,start+second,side='right'))
            row=dict(group=key,elapsed_s=second,observation_count=n)
            if n<30:row['status']='insufficient_observations';rows.append(row);continue
            x,diag=solve(y[:n],var[:n],p[:n],v[:n],previous,regrid=second%30==0)
            row.update(diag)
            if x is not None:
                previous=x;row.update(longitude_deg=float(x[0]),latitude_deg=float(x[1]),frequency_bias_hz=float(x[2]))
            rows.append(row)
            if second%60==0:print('POSITION',key,second,diag,flush=True)
    # True position is consulted only after all location estimates have been produced.
    truth=point(*meta['truth_llh']);lon,lat=np.deg2rad(meta['truth_llh'][:2])
    east=np.array([-np.sin(lon),np.cos(lon),0]);north=np.array([-np.sin(lat)*np.cos(lon),-np.sin(lat)*np.sin(lon),np.cos(lat)])
    for row in rows:
        if row['status']=='ok':
            d=point(row['longitude_deg'],row['latitude_deg'])-truth
            row.update(east_error_m=float(d@east),north_error_m=float(d@north),horizontal_error_km=float(np.hypot(d@east,d@north)/1000))
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/'positions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
    summary={}
    for key in ('tle7','tle14'):
        group=[r for r in rows if r['group']==key];good=[r for r in group if r['status']=='ok']
        summary[key]=dict(solution_count=len(good),failed_count=len(group)-len(good),boundary_count=sum(r.get('boundary_hit',False) for r in group),ill_conditioned_count=sum(r.get('ill_conditioned',False) for r in group),last_valid=good[-1] if good else None,terminal_valid=group[-1]['status']=='ok')
    dump(out/'position_summary.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
