"""Independent analytic-channel and public-sync ranging checks."""
import ast
import inspect

import numpy as np
import pytest

from common import C, FC, FS, REF_LLH, point
from interpolation import sample
from receiver import measure
from receiver_joint import measure_joint, sync_timing, TIMING_SIGMA_FLOOR_SAMPLES
from waveform import frame


class RadialPrior:
    def __init__(self, epoch, distance, speed):
        self.epoch, self.distance, self.speed = epoch, distance, speed
        self.receiver = point(*REF_LLH)
        self.direction = self.receiver/np.linalg.norm(self.receiver)

    def state(self, times):
        times = np.asarray(times)
        distance = self.distance+self.speed*(times-self.epoch)
        p = self.receiver+distance[..., None]*self.direction
        v = np.broadcast_to(self.speed*self.direction, p.shape)
        return p, v


@pytest.mark.parametrize('fraction', [-.41, -.17, .23, .43])
def test_sync_fractional_arrival_and_nuisance_frequency(fraction):
    sequence = frame(120)['sync']
    start = 180
    indices = np.arange(len(sequence)+360)
    signal = sample(sequence, indices-start-fraction)
    signal *= (.7+.4j)*np.exp(2j*np.pi*3200*indices/FS)
    result = sync_timing(signal, sequence, start, FS, 2700.)
    assert abs(result['fractional_samples']-fraction) < 2e-5
    assert abs(result['sync_fit_residual_frequency_hz']-500.) < .1
    assert result['variance_samples2'] >= TIMING_SIGMA_FLOOR_SAMPLES**2


@pytest.mark.parametrize('rate,range_offset', [(-4000., -2300.), (4000., 2700.)])
def test_analytic_timevarying_delay_frequency_and_timewarp(rate, range_offset):
    waveform = frame(120)
    launch = 83702.53621822389
    distance = 910000.+.31*C/FS
    t0 = launch+distance/C-2048/FS
    times = t0+np.arange(len(waveform['txIQ'])+4096)/FS
    ranges = distance+rate*(times-launch)
    clean = sample(waveform['txIQ'], ((times-launch)-ranges/C)*FS)
    iq = (clean*np.exp(-2j*np.pi*FC/C*(ranges-distance))).astype(np.complex64)
    prior = RadialPrior(launch, distance+range_offset, rate*.98)
    result = measure_joint(iq, t0, prior, waveform, distance+range_offset, launch)
    assert result['status'] == result['timing_status'] == 'ok'
    expected_range = distance+rate*(result['range_time_s']-launch)
    assert abs(result['pseudorange_m']-expected_range) < .15
    # Existing DD guard estimator has fractional-delay leakage; keep a small
    # fraction of a Doppler bin as its tolerance, separately from ranging.
    bin_hz = FS/(int(waveform['config']['m'])*(int(waveform['config']['n'])+int(waveform['config']['cp'])))
    assert abs(result['observed_hz']+FC/C*rate) < .005*bin_hz
    assert abs(result['range_time_s']-result['time_s']) > .0001
    assert result['variance_m2'] > 0
    assert abs(result['pseudorange_m']-result['range_predicted_m']-result['range_residual_m']) < 1e-8
    original = measure(iq, t0, prior, waveform, distance+range_offset)
    for name in original:
        assert result[name] == original[name], name


def test_sync_failure_is_explicit():
    with pytest.raises(ValueError, match='No sync energy'):
        sync_timing(np.zeros(3000, complex), frame(120)['sync'], 100, FS, 0.)


def test_timing_failure_preserves_frequency(monkeypatch):
    import receiver_joint
    waveform = frame(120)
    iq = np.pad(waveform['txIQ'], (2048, 2048))
    prior = RadialPrior(0., 900000., 0.)
    def fail(*args):
        raise ValueError('deliberate timing failure')
    monkeypatch.setattr(receiver_joint, 'sync_timing', fail)
    result = measure_joint(iq, 0., prior, waveform, 900000., -.003)
    assert result['status'] == 'ok' and result['timing_status'] == 'timing_failed'
    assert result['timing_message'] == 'deliberate timing failure'
    assert np.isfinite(result['observed_hz']) and 'pseudorange_m' not in result


def test_joint_receiver_interface_excludes_oracle_state():
    import receiver_joint
    source = inspect.getsource(receiver_joint)
    tree = ast.parse(source)
    names = {node.id.lower() for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names.intersection({'pod', 'truth', 'truth_llh', 'truth_position'})
    assert 'txIQ' not in source and 'txDD' not in source
    assert list(inspect.signature(measure_joint).parameters) == [
        'iq', 't0', 'orbit', 'frame', 'phase_reference_m', 'launch_s']
