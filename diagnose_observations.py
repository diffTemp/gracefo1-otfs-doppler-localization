"""Post-run truth-based checks. Never imported by receiver or positioning."""
import csv,json
import numpy as np
from common import ROOT,FC,C,point,geometry,dump
from orbits import load_orbits

def main():
    meta=json.loads((ROOT/'data/pass.json').read_text());out=ROOT/'results_pilot'
    pod=load_orbits(ROOT/'data/orbits.npz')['pod'];truth=point(*meta['truth_llh'])
    observations=list(csv.DictReader((out/'observations.csv').open()));summary={}
    for key in ('tle7','tle14'):
        good=[r for r in observations if r['group']==key and r['status']=='ok']
        t=np.array([float(r['time_s']) for r in good]);measured=np.array([float(r['observed_hz']) for r in good])
        expected=-FC/C*geometry(*pod.state(t),truth)[1];errors=measured-expected
        summary[key]=dict(n=len(good),frequency_bias_hz=float(errors.mean()),frequency_rmse_hz=float(np.sqrt(np.mean(errors**2))),frequency_absolute_error_p95_hz=float(np.percentile(abs(errors),95)),frequency_absolute_error_max_hz=float(abs(errors).max()),errors_above_1hz=int(np.count_nonzero(abs(errors)>1)),minimum_sync_score=float(min(float(r['sync_score']) for r in good)))
    dump(out/'frequency_validation.json',summary)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
