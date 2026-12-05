import ast,csv,json
from pathlib import Path
import numpy as np
from common import ROOT,dump,digest,point
from run_simulation import signature

def main():
    out=ROOT/'results_pilot';meta=json.loads((ROOT/'data/pass.json').read_text())
    manifest=json.loads((out/'run_manifest.json').read_text());checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    check('Complete formal run',manifest['status']=='complete' and not manifest['smoke'])
    check('Frozen numerical sources and inputs match',manifest['signature']==signature())
    frames=sorted((out/'frames').glob('*.json'))
    expected=len(np.arange(0,meta['duration_s']-.02,.2))
    check('Complete frame count',len(frames)==expected==manifest['expected_frames'])
    successes={k:0 for k in ('tle7','tle14')};frame_records={}
    for i,path in enumerate(frames):
        data=json.loads(path.read_text());frame_records[i]=data;check(f'Frame {i} identity',data['index']==i)
        for key in successes:
            obs=data['observations'][key]
            check(f'{key} frame {i} shared IQ',obs['input_iq_sha256']==data['input_iq_sha256'])
            if obs['status']=='ok':
                successes[key]+=1
                check(f'{key} frame {i} finite measurement',all(np.isfinite(obs[x]) for x in ('time_s','residual_hz','observed_hz','variance_hz2')) and obs['variance_hz2']>0)
                check(f'{key} frame {i} frequency restoration',abs(obs['observed_hz']-obs['predicted_hz']-obs['time_scale']*obs['residual_hz'])<1e-8)
            else:check(f'{key} failed frame saved',(out/'iq'/f'frame_{i:05d}.npz').exists())
    for i in (0,expected//2,expected-1):
        z=np.load(out/'iq'/f'frame_{i:05d}.npz')
        import hashlib
        check(f'Saved IQ {i} hash',hashlib.sha256(z['iq'].tobytes()).hexdigest()==str(z['input_iq_sha256']))
    observations=list(csv.DictReader((out/'observations.csv').open()))
    check('CSV observation count',len(observations)==2*expected)
    check('Unique CSV frame/group keys',len({(r['index'],r['group']) for r in observations})==2*expected)
    for row in observations:
        original=frame_records[int(row['index'])]['observations'][row['group']]
        check('CSV status and hash '+row['group']+row['index'],row['status']==original['status'] and row['input_iq_sha256']==original['input_iq_sha256'])
        if row['status']=='ok':
            check('CSV numerical observations '+row['group']+row['index'],all(float(row[k])==original[k] for k in ('time_s','observed_hz','variance_hz2','residual_hz')))
    rows=list(csv.DictReader((out/'positions.csv').open()))
    truth=point(*meta['truth_llh']);lon,lat=np.deg2rad(meta['truth_llh'][:2])
    east=np.array([-np.sin(lon),np.cos(lon),0]);north=np.array([-np.sin(lat)*np.cos(lon),-np.sin(lat)*np.sin(lon),np.cos(lat)])
    for key in successes:
        group=[r for r in rows if r['group']==key]
        check(key+' solution schedule',[int(r['elapsed_s']) for r in group]==list(range(30,int(np.floor(meta['duration_s']))+1)))
        check(key+' observation success count',successes[key]==manifest['receiver_counts'][key]['ok'])
        valid_times=sorted(float(r['time_s']) for r in observations if r['group']==key and r['status']=='ok')
        for r in group:
            check(key+' cumulative observations '+r['elapsed_s'],int(r['observation_count'])==int(np.searchsorted(valid_times,meta['start_s']+float(r['elapsed_s']),side='right')))
            if r['status']=='ok':
                check(key+' finite solution '+r['elapsed_s'],all(np.isfinite(float(r[k])) for k in ('longitude_deg','latitude_deg','frequency_bias_hz','horizontal_error_km')))
                d=point(float(r['longitude_deg']),float(r['latitude_deg']))-truth
                check(key+' independent ENU error '+r['elapsed_s'],abs(float(r['horizontal_error_km'])-np.hypot(d@east,d@north)/1000)<1e-9)
    figure=json.loads((out/'figure_metadata.json').read_text())
    check('Figure uses final CSV',figure['source_csv_sha256']==digest(out/'positions.csv'))
    dump(out/'audit.json',dict(status='passed',check_count=len(checks),frames=expected,receiver_successes=successes,checks=checks))
    print('AUDIT PASSED',len(checks))

if __name__=='__main__':main()
