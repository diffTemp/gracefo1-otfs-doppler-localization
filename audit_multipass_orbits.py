"""Rebuild native ECEF orbit residuals and package the actual selected ephemerides."""
import csv
import gzip
import io
import json
import zipfile
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.time import Time
from astropy import units as u
from astropy.utils import iers
from scipy.optimize import brentq

from common import ROOT, digest, point
from demo_ephemeris_errors import propagate_tle, read_cpf, read_gnv
from ntn_channel import elevation_degrees
from orbits import Orbit
from prepare_station_scene import DEFAULT_TRUTH
from run_joint_simulation import PERIOD
from select_multipass import BASE, utc


OUT = ROOT/"results_ntn/multipass"


def audit():
    selected = json.loads((BASE/"selected.json").read_text())
    extended = json.loads((BASE/"strict_near_complete.json").read_text())
    folders = [ROOT/"results_ntn/age_nodes"]
    folders += [OUT/p["start"][:10] for p in selected]
    folders += [ROOT/"results_ntn/multipass_extended"/p["start"][:10] for p in extended]
    eop = ROOT/"data/raw/eopc04.1962-now"
    iers.conf.auto_download = False
    archive = OUT/"selected_ephemerides.zip"
    destination = OUT/"orbit_residuals.csv.gz"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z, gzip.open(destination,"wt",newline="") as out, TemporaryDirectory() as temp, iers.earth_orientation_table.set(iers.IERS_B.open(str(eop))):
        writer = csv.writer(out)
        writer.writerow(("date","utc_seconds_of_day","node","product","dx_ecef_m","dy_ecef_m","dz_ecef_m"))
        for folder in folders:
            with (folder/"summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            legacy = folder.name=="age_nodes"
            if legacy:
                source = json.loads((ROOT/"data/age_nodes/sources.json").read_text())
                start = utc(source["pass_start_utc"])
                gnv = ROOT/"data/raw/GNV1B_2024-01-01_C_04.txt"
                run = json.loads((ROOT/"results_ntn/full/run_manifest.json").read_text())
                indices = run["selected_indices"]
                pairs = source["nodes"]
                cdir = ROOT/"data/age_nodes"
            else:
                source = json.loads((folder/"sources.json").read_text())
                start = utc(source["pass_start_utc"])
                gnv = BASE/source["gnv_file"]
                assert digest(gnv)==source["gnv_sha256"]
                pairs = source["selection"]["pairs"]
                cdir = BASE/"cpf"
            day = start.replace(hour=0,minute=0,second=0,microsecond=0)
            label = day.date().isoformat()
            sec0 = (start-day).total_seconds()
            mid = Time(day)
            sec,xyz,vel = read_gnv(gnv,mid,sec0-80,sec0+1100)
            if not legacy:
                pod = Orbit(sec,xyz,vel)
                station = point(*DEFAULT_TRUTH)
                def el(t):
                    return elevation_degrees(pod.state(t)[0],station)
                end = brentq(el,sec0+250,sec0+1030)
                ix = np.arange(0,(end-sec0-.02)/PERIOD)
                indices = ix[el(sec0+ix*PERIOD)>=10].astype(int)
            keep = (sec>=sec0+indices[0]*PERIOD)&(sec<=sec0+indices[-1]*PERIOD)
            epochs = sec[keep]
            truth = xyz[keep]
            expected = {(r["node"],r["product"]):r for r in rows}
            gnv_csv = io.StringIO()
            np.savetxt(gnv_csv,np.column_stack([epochs,truth]),delimiter=",",fmt=["%d","%.9f","%.9f","%.9f"],
                       header="utc_seconds_of_day,x_ecef_m,y_ecef_m,z_ecef_m",comments="")
            z.writestr(label+"/gnv_positions.csv",gnv_csv.getvalue())
            z.writestr(label+"/sources.json",json.dumps(source,indent=2))
            for node,pair in pairs.items():
                for kind,info in pair.items():
                    if kind=="tle":
                        if legacy:
                            data = (cdir/info["file"]).read_bytes()
                        else:
                            data = (info["TLE_LINE1"]+"\n"+info["TLE_LINE2"]+"\n").encode("ascii")
                        path = Path(temp)/f"{node}_43476.tle"
                        path.write_bytes(data)
                        epoch_t = mid+epochs*u.s
                        (pos,_),_ = propagate_tle(path,path.read_text().splitlines(),epoch_t)
                    else:
                        path = cdir/info["file"]
                        assert digest(path)==(info["sha256"] if legacy else source["cpf_sha256"][path.name])
                        pos = read_cpf(path,mid,epochs)[0]
                    z.write(path,label+"/"+path.name)
                    residual = pos-truth
                    expect = expected[node,kind.upper()]
                    assert len(residual)==int(expect.get("orbit_epochs",expect.get("native_orbit_epochs")))
                    rms = np.sqrt(np.mean(np.sum(residual**2,axis=1)))
                    assert abs(rms-float(expect["orbit_3d_rmse_m"]))<1.e-3,(label,node,kind,rms,expect)
                    for t,delta in zip(epochs,residual):
                        writer.writerow((label,int(t),node,kind.upper(),*[f"{x:.8f}" for x in delta]))
            print("Verified",label,len(epochs),flush=True)


if __name__=="__main__":
    audit()
