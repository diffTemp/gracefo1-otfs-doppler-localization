"""Download authoritative POD and pinned public TLE mirror; select full pass."""
import hashlib
import urllib.request
import zipfile
import io
from datetime import datetime, timedelta, timezone
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from sgp4.io import verify_checksum
from common import ROOT, REF_LLH, point, dump
from orbits import EPOCH, stamp, load_sp3, Orbit, propagate

TRUTH_LLH = (114.3055, 30.5928, 50.0)
TLE_URL = 'https://raw.githubusercontent.com/Jeong-Seung-Won/SOrbitBench-Satellite-Orbit-Benchmark-Datasets/bc8b5c7295a5575b8317f25c6871429063ce0450/TLE/Swarm-C.tle'
TLE_HASH = '128db805b3460287d3f26aec32d75ba902edcf7cbd9ccc04d00ee5b622e72161'

def main():
    raw=ROOT/'data/raw';raw.mkdir(parents=True,exist_ok=True)
    records=[]
    def download(url,name,expected=None):
        with urllib.request.urlopen(url,timeout=90) as response:
            data=response.read()
        sha=hashlib.sha256(data).hexdigest()
        if expected: assert sha==expected
        (raw/name).write_bytes(data)
        records.append(dict(file=name,url=url,sha256=sha,bytes=len(data),retrieved_utc=datetime.now(timezone.utc).isoformat()))
        print('Downloaded',name,len(data),flush=True)
        return data
    def pod_day(day):
        # Daily product boundaries are named in GPS time; inspect contents after download.
        start=day-timedelta(seconds=18)
        end=day+timedelta(days=1,seconds=-18)
        name=f'SW_OPER_SP3CCOM_2__{start:%Y%m%dT%H%M%S}_{end:%Y%m%dT%H%M%S}_0203.ZIP'
        url='https://swarm-diss.eo.esa.int/?do=download&file=swarm/Level2daily/Latest_baselines/POD/RD/Sat_C/'+name
        content=download(url,name)
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            for item in z.namelist():
                if item.lower().endswith(('.sp3','.hdr')):
                    (raw/item.split('/')[-1]).write_bytes(z.read(item))
        return load_sp3(next(raw.glob(name[:-4]+'.sp3')))
    t,p,v=pod_day(EPOCH)
    orbit=Orbit(t,p,v);receiver=point(*TRUTH_LLH)
    lon,lat=np.deg2rad(TRUTH_LLH[:2]);up=np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    def elevation(x):
        delta=orbit.state(x)[0]-receiver
        return np.rad2deg(np.arcsin((delta@up)/np.linalg.norm(delta,axis=-1)))
    sample_t=np.arange(max(0,t[0]+1),min(86400,t[-1]-1),1.)
    elevations=elevation(sample_t);peak0=sample_t[np.argmax(elevations)]
    peak=float(minimize_scalar(lambda x:-elevation(x),bounds=(peak0-2,peak0+2),method='bounded').x)
    # Fetch neighboring products only if the selected pass needs their support.
    while elevation(t[0]+1)>0 and peak-t[0]<2000:
        a,b,c=pod_day(EPOCH-timedelta(days=1));t=np.r_[a,t];p=np.vstack((b,p));v=np.vstack((c,v));orbit=Orbit(t,p,v)
    while elevation(t[-1]-1)>0 and t[-1]-peak<2000:
        a,b,c=pod_day(EPOCH+timedelta(days=1));t=np.r_[t,a];p=np.vstack((p,b));v=np.vstack((v,c));orbit=Orbit(t,p,v)
    left=np.arange(peak,max(t[0]+1,peak-2500),-1.)
    right=np.arange(peak,min(t[-1]-1,peak+2500),1.)
    li=np.flatnonzero(elevation(left)<=0)[0];ri=np.flatnonzero(elevation(right)<=0)[0]
    start=brentq(elevation,left[li],left[li-1],xtol=1e-8)
    end=brentq(elevation,right[ri-1],right[ri],xtol=1e-8)
    assert start>t[0]+2 and end<t[-1]-2
    content=download(TLE_URL,'Swarm-C_full_history.tle',TLE_HASH)
    lines=content.decode('ascii').splitlines();pairs=[]
    for a,b in zip(lines[::2],lines[1::2]):
        assert a.startswith('1 39453') and b.startswith('2 39453')
        y=int(a[18:20]);y+=2000 if y<57 else 1900
        epoch=datetime(y,1,1,tzinfo=timezone.utc)+timedelta(days=float(a[20:32])-1)
        pairs.append((epoch,a,b))
    download('https://hpiers.obspm.fr/iers/eop/eopc04/eopc04.1962-now','eopc04.1962-now')
    selected={};arrays={'pod_t':t,'pod_p':p,'pod_v':v}
    fine=np.arange(np.floor(start)-2,np.ceil(end)+3,.5)
    for days in (7,14):
        cutoff=EPOCH+timedelta(seconds=start,days=-days)
        epoch,a,b=max((x for x in pairs if x[0]<=cutoff),key=lambda x:x[0])
        verify_checksum(a,b);assert cutoff-epoch<timedelta(days=2)
        assert a[9:17].strip()=='13067C'
        name=f'SWARMC_{days}day.tle';(raw/name).write_text('SWARM C\n'+a+'\n'+b+'\n',encoding='ascii')
        pos,vel=propagate((a,b),fine,raw/'eopc04.1962-now')
        key=f'tle{days}';arrays.update({key+'_t':fine,key+'_p':pos,key+'_v':vel})
        selected[key]=dict(epoch_utc=epoch.isoformat(),age_days=((EPOCH+timedelta(seconds=start))-epoch).total_seconds()/86400,cutoff_utc=cutoff.isoformat(),file='data/raw/'+name)
    np.savez_compressed(ROOT/'data/orbits.npz',**arrays)
    dump(ROOT/'data/download_manifest.json',records)
    dump(ROOT/'data/pass.json',dict(start_s=start,end_s=end,duration_s=end-start,peak_s=peak,peak_elevation_deg=float(elevation(peak)),start_utc=stamp(start),end_utc=stamp(end),selected_tles=selected,truth_llh=TRUTH_LLH,reference_llh=list(REF_LLH),mask_deg=0,selection='Highest-elevation pass on 2024-01-01 UTC, geometric horizon to horizon',frame_note='POD IGS20 vs ITRS, no additional realization Helmert transform',time_note='GPS minus UTC = 18 seconds',tle_source='Pinned SOrbitBench public mirror attributed to Space-Track; not authenticated directly'))
    print('PASS',start,end,end-start,float(elevation(peak)),flush=True)

if __name__=='__main__':main()
