"""End-to-end DD pseudorange tests with independently generated geometric IQ."""
import ast
import inspect

import numpy as np
import pytest

from common import C, FC, FS
from interpolation import sample
from receiver import measure
from receiver_dd_joint import measure_joint, RANGE_ESTIMATOR
from test_receiver_joint import RadialPrior
from waveform import frame


@pytest.mark.parametrize('rate,range_offset,carrier_hz', [
    (-4000., -2300., FC), (4000., 2700., FC), (0., 25000., FC), (4000., 2700., 4e9)])
def test_dd_absolute_range_inverse_timewarp_and_preserved_frequency(rate, range_offset, carrier_hz):
    template = frame(120)
    waveform = dict(template, config=dict(template['config'], fc=carrier_hz))
    launch = 83702.53621822389
    distance = 910000.+.31*C/FS
    t0 = launch+distance/C-2048/FS
    times = t0+np.arange(len(waveform['txIQ'])+4096)/FS
    ranges = distance+rate*(times-launch)
    clean = sample(waveform['txIQ'], ((times-launch)-ranges/C)*FS)
    iq = (clean*np.exp(-2j*np.pi*carrier_hz/C*(ranges-distance))).astype(np.complex64)
    prior = RadialPrior(launch, distance+range_offset, rate*.98)
    result = measure_joint(iq, t0, prior, waveform, distance+range_offset, launch)
    assert result['status'] == result['timing_status'] == 'ok', result
    expected_range = distance+rate*(result['range_time_s']-launch)
    assert abs(result['pseudorange_m']-expected_range) < .5
    assert result['predicted_hz'] == pytest.approx(-carrier_hz/C * rate*.98)
    assert abs(result['observed_hz'] + carrier_hz/C * rate) < 5.
    assert result['range_estimator'] == RANGE_ESTIMATOR
    assert abs(result['range_time_s']-result['time_s']) < 3/FS
    assert result['variance_m2'] > 0
    assert abs(result['pseudorange_m']-result['range_predicted_m']-result['range_residual_m']) < 1e-8
    assert 'sync_reference_sample' not in result
    original = measure(iq, t0, prior, waveform, distance+range_offset)
    for name in original:
        assert result[name] == original[name], name


def test_dd_failure_preserves_frequency_and_has_no_sync_fallback(monkeypatch):
    import receiver_dd_joint
    waveform = frame(120)
    iq = np.pad(waveform['txIQ'], (2048, 2048))
    prior = RadialPrior(0., 900000., 0.)
    def fail(*args, **kwargs):
        raise ValueError('deliberate DD timing failure')
    monkeypatch.setattr(receiver_dd_joint, 'pilot_delay', fail)
    result = measure_joint(iq, 0., prior, waveform, 900000., -.003)
    assert result['status'] == 'ok' and result['timing_status'] == 'timing_failed'
    assert result['timing_message'] == 'deliberate DD timing failure'
    assert result['range_estimator'] == RANGE_ESTIMATOR
    assert np.isfinite(result['observed_hz']) and 'pseudorange_m' not in result


def test_dd_receiver_does_not_consume_transmitter_data_or_fine_sync_fit():
    import receiver_dd_joint
    source = inspect.getsource(receiver_dd_joint)
    names = {node.id.lower() for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Name)}
    assert not names.intersection({'pod', 'truth', 'truth_llh', 'truth_position', 'sync_timing'})
    assert not any(name in source for name in ('txIQ', 'txDD', 'infoBits', 'dataIdx'))
    assert list(inspect.signature(measure_joint).parameters) == [
        'iq', 't0', 'orbit', 'frame', 'phase_reference_m', 'launch_s']
