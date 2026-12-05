import ast
import json
import numpy as np
import pytest
from common import ROOT,C,FC,FS,point,geometry
from orbits import load_orbits
from positioning import predict,solve
from receiver import measure, pilot_frequency
from waveform import frame
from interpolation import sample,sample_numpy
from simulation import generate

def test_interpolation_matches_original():
    rng=np.random.default_rng(3);x=rng.normal(size=1000)+1j*rng.normal(size=1000)
    positions=np.linspace(-20,1020,300)+.125
    assert np.max(np.abs(sample(x,positions)-sample_numpy(x,positions)))<1e-12

def test_solver_jacobian():
    x=np.array([116.294567,39.849772,120.]);rng=np.random.default_rng(4)
    p=rng.normal(size=(15,3))*1e6+point(116,40)*1.1;v=rng.normal(size=(15,3))*4000
    _,j=predict(x,p,v)
    for k,h in enumerate([1e-5,1e-5,.01]):
        d=np.zeros(3);d[k]=h
        numeric=(predict(x+d,p,v)[0]-predict(x-d,p,v)[0])/(2*h)
        np.testing.assert_allclose(j[:,k],numeric,rtol=2e-6,atol=1e-4)

class ConstantOrbit:
    def state(self,t):
        t=np.asarray(t);p=np.broadcast_to(np.array([7e6,1e6,4e6]),t.shape+(3,))
        return p,np.zeros_like(p)

@pytest.mark.parametrize('hz',[-3500.,0.,3500.])
def test_actual_otfs_known_frequency(hz):
    f=frame(120);tx=f['txIQ'];pos=np.arange(len(tx)+4096)-2048.3
    clean=sample(tx,pos);t=np.arange(len(clean))/FS
    iq=(clean*np.exp(2j*np.pi*hz*t)).astype(np.complex64)
    orbit=ConstantOrbit();ref=float(geometry(*orbit.state(0.),point(116,40))[0])
    result=measure(iq,0.,orbit,f,ref)
    assert abs(result['observed_hz']-hz)<0.02 * FS / (1095*128)
    # A 0.3-sample fractional shift reduces integer-lag sync correlation (~0.857).
    assert result['sync_score']>.8 and result['variance_hz2']>0

def test_orbits_phase_and_timing():
    meta=json.loads((ROOT/'data/pass.json').read_text());orbits=load_orbits(ROOT/'data/orbits.npz')
    t=np.linspace(meta['start_s']+1,meta['end_s']-1,50);station=point(*meta['truth_llh'])
    for orbit in orbits.values():
        r,rate=geometry(*orbit.state(t),station);h=.01
        rp=geometry(*orbit.state(t+h),station)[0];rm=geometry(*orbit.state(t-h),station)[0]
        fd=-FC/C*(rp-rm)/(2*h)
        np.testing.assert_allclose(fd,-FC/C*rate,atol=.01,rtol=1e-6)
    assert meta['start_s']<meta['peak_s']<meta['end_s']
    assert meta['selected_tles']['tle7']['age_days']>=7
    assert meta['selected_tles']['tle14']['age_days']>=14
    with pytest.raises(ValueError):orbits['pod'].state(orbits['pod'].t[0]-1)

def test_noiseless_position_recovery():
    meta=json.loads((ROOT/'data/pass.json').read_text());o=load_orbits(ROOT/'data/orbits.npz')['tle7']
    t=np.linspace(meta['start_s']+1,meta['end_s']-1,200);p,v=o.state(t)
    truth=point(116.294567,39.849772);d=p-truth
    y=-FC/C*np.sum(d*v,axis=1)/np.linalg.norm(d,axis=1)+123.4
    x,diag=solve(y,np.ones(len(t)),p,v,regrid=True)
    assert diag['status']=='ok'
    assert np.linalg.norm(point(*x[:2])-truth)<1
    assert abs(x[2]-123.4)<.01

def test_estimator_has_no_truth_inputs():
    for filename in ('receiver.py','positioning.py'):
        source=(ROOT/filename).read_text()
        tree=ast.parse(source)
        names={n.id.lower() for n in ast.walk(tree) if isinstance(n,ast.Name)}
        assert not names.intersection({'truth','pod','truth_position','truth_llh'})
        for n in ast.walk(tree):
            if isinstance(n,ast.ImportFrom):assert n.module not in ('simulation','prepare_orbits')

def test_retime_frequency_restoration():
    ftrue,fref,rate=-27500.,-26000.,3900.
    scale=1-rate/C
    residual=(ftrue-fref)/scale
    assert abs(residual*scale+fref-ftrue)<1e-10

def test_noiseless_dynamic_iq_chain():
    meta=json.loads((ROOT/'data/pass.json').read_text());orbits=load_orbits(ROOT/'data/orbits.npz')
    launch=meta['peak_s'];f=frame(120);truth=point(*meta['truth_llh']);ref=point(116,40)
    phase0=float(geometry(*orbits['pod'].state(meta['start_s']),truth)[0])
    iq,t0=generate(0,launch,f,orbits['pod'],truth,[orbits['tle7'],orbits['tle14']],phase0,snr_db=np.inf)
    for key in ('tle7','tle14'):
        phase_ref=float(geometry(*orbits[key].state(meta['start_s']),ref)[0])
        result=measure(iq,t0,orbits[key],f,phase_ref)
        expected=-FC/C*float(geometry(*orbits['pod'].state(result['time_s']),truth)[1])
        assert abs(result['observed_hz']-expected)<0.02 * FS / (1095*128)

def test_pilot_frequency_variance_calibration():
    f=frame(120);tx=f['txIQ'];positions=np.arange(len(tx)+4096)-2048.3
    t=np.arange(len(positions))/FS;clean=sample(tx,positions)*np.exp(2j*np.pi*1500*t)
    orbit=ConstantOrbit();reference=float(geometry(*orbit.state(0),point(116,40))[0])
    errors=[];variances=[]
    for seed in range(16):
        rng=np.random.default_rng(123+seed);sigma=f['config']['payloadRms']*10**(-30/20)/np.sqrt(2)
        iq=(clean+sigma*(rng.normal(size=len(clean))+1j*rng.normal(size=len(clean)))).astype(np.complex64)
        obs=measure(iq,0,orbit,f,reference)
        errors.append(obs['observed_hz']-1500);variances.append(obs['variance_hz2'])
    assert abs(np.mean(errors)) < 0.02 * FS / (1095*128)
    # A model-based AWGN weight is approximate after interpolation, not an exact CRLB.
    ratio=np.mean(np.array(errors)**2/variances)
    assert .1<ratio<10

@pytest.mark.parametrize('shift', [-3430., 423.5, 3700.])
def test_payload_only_shift(shift):
    # Training fields remain at zero CFO while the payload is shifted.
    f=frame(120); tx=f['txIQ'].copy(); begin=int(f['meta']['offsets']['payload'])
    length=int(f['meta']['payloadSamples'])
    tx[begin:begin+length] *= np.exp(2j*np.pi*shift*np.arange(length)/FS)
    iq=np.pad(tx, (2048,2048));orbit=ConstantOrbit()
    reference=float(geometry(*orbit.state(0.),point(116,40))[0])
    result=measure(iq,0.,orbit,f,reference)
    assert result['estimator']=='DD_payload_pilot'
    assert abs(result['observed_hz']-shift)<0.01

def test_missing_pilot():
    with pytest.raises(ValueError,match='DD pilot'):
        pilot_frequency(np.zeros(1095*128,complex),frame(120)['config'])
