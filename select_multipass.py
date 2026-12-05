"""Screen operationally available GP/CPF pairs before examining orbit or position errors."""
import argparse
import ftplib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sgp4.api import Satrec
from sgp4.io import verify_checksum

BASE = Path(__file__).resolve().parent / "data/multipass"
DAY0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
BANDS = {"A": (.5, 4, 2), "B": (7.5, 13, 10), "C": (22, 34, 28), "D": (48, 72, 60)}


def utc(value):
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


def hours(pass_time, epoch):
    return (pass_time - epoch).total_seconds() / 3600


def screen_tle(year=2024, bands=BANDS, history_file="gp_history.json"):
    first = DAY0.replace(year=year)
    following = first.replace(year=year+1)
    history = [r for r in json.loads((BASE/history_file).read_text())
               if first-timedelta(days=5) <= utc(r["EPOCH"]) < following+timedelta(days=1)]
    epoch = [utc(r["EPOCH"]) for r in history]
    created = [utc(r["CREATION_DATE"]) for r in history]
    lat, lon = np.deg2rad([30.5928, 114.3055])
    up = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    e2 = 6.69437999014e-3
    r = 6378.137 / np.sqrt(1-e2*np.sin(lat)**2)
    station = (r+.05)*up
    station[2] -= r * e2 * up[2]
    result = []
    for day in range(3, (following-first).days-2):
        midnight = first + timedelta(days=day)
        sec = np.arange(0, 86400, 15.)
        midnight_jd = 2460310.5 + (midnight-DAY0).days
        index = min(range(len(history)), key=lambda i: abs((epoch[i]-midnight).total_seconds()))
        sat = Satrec.twoline2rv(history[index]["TLE_LINE1"], history[index]["TLE_LINE2"])
        errors, p, _ = sat.sgp4_array(np.full(len(sec), midnight_jd), sec/86400)
        if np.any(errors):
            raise ValueError("Error in screening ephemeris")
        jd2000 = midnight_jd-2451545 + sec/86400
        gmst = np.deg2rad((280.46061837 + 360.98564736629*jd2000 + .000387933*(jd2000/36525)**2) % 360)
        c, s = np.cos(gmst), np.sin(gmst)
        xyz = np.column_stack((c*p[:, 0]+s*p[:, 1], -s*p[:, 0]+c*p[:, 1], p[:, 2]))
        delta = xyz-station
        el = np.rad2deg(np.arcsin(np.sum(delta*up, axis=1)/np.linalg.norm(delta, axis=1)))
        changes = np.diff((el>0).astype(int))
        for i in np.where(changes==1)[0]:
            closing = np.where(changes[i+1:]==-1)[0]
            if not len(closing):
                continue
            j = i+1+closing[0]
            peak = float(el[i:j+1].max())
            if peak < 20:
                continue
            t = midnight + timedelta(seconds=sec[i]-15.*el[i]/(el[i+1]-el[i]))
            choices = {}
            for group, (lo, hi, target) in bands.items():
                hits = [k for k in range(len(history)) if created[k]<t and lo<=hours(t,epoch[k])<=hi]
                if hits:
                    k = min(hits, key=lambda k: abs(hours(t,epoch[k])-target))
                    choices[group]=history[k]
            if len(choices)==len(bands):
                result.append(dict(start=t.isoformat(), peak=peak, tle=choices))
    return result


def fetch_date(item):
    date, files = item
    folder = BASE/"cpf"
    folder.mkdir(exist_ok=True)
    for attempt in range(3):
        try:
            with ftplib.FTP("edc.dgfi.tum.de",timeout=30) as ftp:
                ftp.login()
                ftp.cwd(f"/pub/slr/cpf_predicts_v2/20{date[:2]}/gracefo1")
                for name in files[date]:
                    path=folder/name
                    if path.exists() and path.with_suffix(".utc").exists():
                        continue
                    buf=bytearray()
                    ftp.retrbinary("RETR "+name,buf.extend)
                    modified=ftp.sendcmd("MDTM "+name).split()[1]
                    path.with_suffix(".utc").write_text(modified)
                    path.write_bytes(buf)
            return
        except (OSError,EOFError,ftplib.error_temp):
            if attempt==2:
                raise


def cpf_files(names, dt, lookback_days=3):
    folder = BASE/"cpf"
    result = []
    for offset in range(lookback_days):
        d=dt-timedelta(days=offset)
        for name in names.get(d.strftime("%y%m%d"),[]):
            path = folder/name
            lines = path.read_text().splitlines()
            h1,h2=lines[0].split(),lines[1].split()
            if h2[3]!="43476" or h2[19]!="0":
                raise ValueError(name)
            issue=datetime(*map(int,h1[4:8]),tzinfo=timezone.utc)
            archive=datetime.strptime(path.with_suffix(".utc").read_text(),"%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            begin=datetime(*map(int,h2[4:10]),tzinfo=timezone.utc)
            end=datetime(*map(int,h2[10:16]),tzinfo=timezone.utc)
            if max(issue,archive)<dt and begin+timedelta(minutes=12)<dt<end-timedelta(minutes=25):
                result.append(dict(file=name, issue=issue.isoformat(), archive=archive.isoformat()))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list-only",action="store_true")
    args=ap.parse_args()
    candidates=screen_tle()
    print("TLE-qualified passes",len(candidates),[p["start"][:16] for p in candidates],flush=True)
    if args.list_only:
        return
    files={}
    for row in json.loads((BASE/"edc_listing.json").read_text()):
        name=row.split()[-1]
        if name.startswith("gracefo1_cpf_") and name.endswith(".gfz"):
            files.setdefault(name.split("_")[2],[]).append(name)
    selected=[]
    fetched=set()
    for p in candidates:
        t=utc(p["start"])
        if selected and (t-utc(selected[-1]["start"])).total_seconds()<86400:
            continue
        for i in range(3):
            d=(t-timedelta(days=i)).strftime("%y%m%d")
            if d in files and d not in fetched:
                fetch_date((d,files))
                fetched.add(d)
        cpfs=cpf_files(files,t)
        pairs={}
        for g,(lo,hi,target) in BANDS.items():
            pool=[c for c in cpfs if lo<=hours(t,utc(c["issue"]))<=hi]
            if pool:
                tle=p["tle"][g]
                cpf=min(pool,key=lambda c:abs(hours(t,utc(c["issue"]))-hours(t,utc(tle["EPOCH"]))))
                verify_checksum(tle["TLE_LINE1"],tle["TLE_LINE2"])
                pairs[g]=dict(tle=tle,cpf=cpf)
        if len(pairs)==4:
            selected.append(dict(start=p["start"],peak=p["peak"],pairs=pairs))
            (BASE/"selected.json").write_text(json.dumps(selected,indent=2))
            print("Complete",len(selected),p["start"],flush=True)
            if len(selected)==8:
                break


if __name__=="__main__":
    main()
