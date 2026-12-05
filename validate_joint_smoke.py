"""Post-reception diagnostic of retained first/middle/last waveform measurements."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from common import ROOT, C, FC, FS, point, geometry, dump
from run_joint_simulation import DATA, load_age_orbits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results_joint_smoke')
    out=parser.parse_args().out
    meta=json.loads((DATA/'pass.json').read_text())
    orbits=load_age_orbits()
    truth=point(*meta['truth_llh'])
    with (out/'observations.csv').open() as f:
        rows=list(csv.DictReader(f))
    diagnostics=[]
    for row in rows:
        assert row['status']=='ok' and row['timing_status']=='ok'
        distance,_=geometry(*orbits['pod'].state(float(row['range_time_s'])),truth)
        _,rate=geometry(*orbits['pod'].state(float(row['time_s'])),truth)
        error=float(row['pseudorange_m'])-float(distance)
        diagnostics.append(dict(index=int(row['index']),group=row['group'],
            range_error_m=error,range_sigma_m=float(np.sqrt(float(row['variance_m2']))),
            frequency_error_hz=float(row['observed_hz'])+FC/C*float(rate),
            sync_fit_quality=float(row['range_sync_quality'])))
        # Coarse implementation gate: first/middle/last ranging must be within one sample.
        # This diagnostic neither filters formal observations nor adjusts any weights.
        assert abs(error)<C/FS, (row['index'],row['group'],error)
    report=dict(status='passed',range_acceptance_m=C/FS,diagnostics=diagnostics,
                purpose='Post-reception test only; no truth values enter receiver or solver')
    dump(out/'smoke_validation.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
