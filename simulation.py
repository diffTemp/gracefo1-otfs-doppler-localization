"""Truth generator: receive-epoch geometric channel, exact envelope time warp.

Satellite light-time iteration/relativity is not modeled; identical geometric
conventions are used by channel and estimator. No noise is added at transmitter.
"""
import numpy as np
from common import C,FC,FS,SEED,SNR_DB,REF_LLH,point,geometry,LON_BOUNDS,LAT_BOUNDS
from interpolation import sample

def receive_window(launch,frame_length,tle_orbits):
    # Triangle inequality over the entire search region, plus a fixed old-orbit
    # uncertainty allowance of 500 km. The POD/truth position is not consulted.
    ref=point(*REF_LLH)
    radius=max(np.linalg.norm(point(lon,lat)-ref) for lon in LON_BOUNDS for lat in LAT_BOUNDS)
    ranges=[float(geometry(*orbit.state(launch),ref)[0]) for orbit in tle_orbits]
    margin=radius+500000
    lo=max(0,(min(ranges)-margin)/C)-.0001
    hi=(max(ranges)+margin)/C+frame_length/FS+.0001
    return launch+lo,int(np.ceil((hi-lo)*FS))+1

def generate(index,launch,frame,pod,truth_position,tle_orbits,phase_reference_m,snr_db=SNR_DB):
    tx=frame['txIQ'];t0,count=receive_window(launch,len(tx),tle_orbits)
    t=t0+np.arange(count)/FS
    r,_=geometry(*pod.state(t),truth_position)
    positions=((t-launch)-r/C)*FS
    active=(positions>=-96)&(positions<=len(tx)-1+96)
    # This is a generator-side assertion only; its indices are not passed to receiver.
    if not np.any(active) or active[0] or active[-1]:raise ValueError('Prior receive window does not contain channel output')
    rng=np.random.default_rng(SEED+index)
    sigma=frame['config']['payloadRms']*10**(-snr_db/20)/np.sqrt(2)
    iq=(sigma*(rng.standard_normal(count)+1j*rng.standard_normal(count))).astype(np.complex64)
    carrier_hz=frame['config'].get('fc', FC)
    iq[active]+=(sample(tx,positions[active])*np.exp(-2j*np.pi*carrier_hz/C*(r[active]-phase_reference_m))).astype(np.complex64)
    return iq,t0
