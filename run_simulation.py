import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from common import ROOT,SEED,SNR_DB,FC,FS,REF_LLH,point,geometry,dump,digest
from orbits import load_orbits
from waveform import frame
from simulation import generate
from receiver import measure

STATE=None

def initialize(out):
    global STATE
    meta=json.loads((ROOT/'data/pass.json').read_text())
    orbits=load_orbits(ROOT/'data/orbits.npz')
    f=frame(120)
    assert f['config']['fs']==FS and f['config']['fc']==FC
    assert (f['config']['n'],f['config']['m'])==(1024,128)
    start=meta['start_s']
    truth=point(*meta['truth_llh']);ref=point(*REF_LLH)
    reference={k:float(geometry(*o.state(start),truth if k=='pod' else ref)[0]) for k,o in orbits.items()}
    STATE=meta,orbits,f,truth,reference,Path(out)

def work(index):
    meta,orbits,f,truth,reference,out=STATE
    start=meta['start_s'];launch=start+index*.2
    iq,t0=generate(index,launch,f,orbits['pod'],truth,[orbits['tle7'],orbits['tle14']],reference['pod'])
    sha=hashlib.sha256(iq.tobytes()).hexdigest()
    record=dict(index=index,launch_s=launch,input_iq_sha256=sha,sample_count=len(iq),t0_s=t0,seed=SEED+index,observations={})
    for key in ('tle7','tle14'):
        try:
            obs=measure(iq,t0,orbits[key],f,reference[key])
            assert obs['input_iq_sha256']==sha
        except (ValueError,AssertionError,RuntimeError,FloatingPointError) as exc:
            obs=dict(status='receiver_failed',message=str(exc),input_iq_sha256=sha)
        record['observations'][key]=obs
    count=len(np.arange(0,meta['duration_s']-.02,.2))
    if index in (0,count//2,count-1) or any(o['status']!='ok' for o in record['observations'].values()):
        np.savez_compressed(out/'iq'/f'frame_{index:05d}.npz',iq=iq,t0_s=t0,launch_s=launch,input_iq_sha256=sha)
    temp=out/'frames'/f'{index:05d}.tmp'
    dump(temp,record);temp.replace(out/'frames'/f'{index:05d}.json')
    return index,{k:v['status'] for k,v in record['observations'].items()}

def signature():
    source_names=('common.py','orbits.py','prepare_orbits.py','waveform.py','interpolation.py','simulation.py','receiver.py','positioning.py','run_simulation.py','solve_positions.py')
    files=[ROOT/name for name in source_names]+list((ROOT/'data').glob('*.mat'))+[ROOT/'data/orbits.npz',ROOT/'data/pass.json']
    return dict(files={str(p.relative_to(ROOT)):digest(p) for p in sorted(files)},seed=SEED,snr_db=SNR_DB,frame_period_s=.2,fc=FC,fs=FS)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--out',type=Path,default=ROOT/'results_pilot');parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();out=args.out.resolve()
    for sub in ('frames','iq'): (out/sub).mkdir(parents=True,exist_ok=True)
    sig=signature();manifest=out/'run_manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())['signature']==sig,'Source/config changed; use a new result directory'
    meta=json.loads((ROOT/'data/pass.json').read_text())
    # All complete transmitted frames and their receive windows stay inside interpolation support.
    indices=list(range(len(np.arange(0,meta['duration_s']-.02,.2))))
    if args.smoke:indices=[indices[0],indices[len(indices)//2],indices[-1]]
    pending=[i for i in indices if not (out/'frames'/f'{i:05d}.json').exists()]
    dump(manifest,dict(status='running',signature=sig,expected_frames=len(indices),smoke=args.smoke))
    start=time.monotonic();print('FRAMES',len(indices),'PENDING',len(pending),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(str(out),)) as pool:
        futures={pool.submit(work,i):i for i in pending}
        for done,future in enumerate(as_completed(futures),1):
            index,status=future.result()
            if done%25==0 or done==len(pending) or any(x!='ok' for x in status.values()):
                print('PROGRESS',done,'/',len(pending),'frame',index,status,'seconds',round(time.monotonic()-start,1),flush=True)
    rows=[]
    for i in indices:
        record=json.loads((out/'frames'/f'{i:05d}.json').read_text())
        for key,obs in record['observations'].items():
            rows.append(dict(index=i,group=key,launch_s=record['launch_s'],**obs))
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/'observations.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(rows)
    statuses={k:{s:sum(r['group']==k and r['status']==s for r in rows) for s in ('ok','receiver_failed')} for k in ('tle7','tle14')}
    dump(manifest,dict(status='complete',signature=sig,expected_frames=len(indices),smoke=args.smoke,receiver_counts=statuses,wall_seconds=time.monotonic()-start))
    print('COMPLETE',statuses,flush=True)

if __name__=='__main__':main()
