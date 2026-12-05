"""Runner persistence and selection regressions using small deterministic IQ."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from common import C, FC, FS, point
from ntn_channel import ChannelConfig
import ntn_channel
import run_ntn_simulation as runner


def test_select_frames_after_elevation_mask():
    eligible = [10, 11, 12, 13, 14, 15]
    assert runner.select_frame_indices(eligible, smoke=True) == [10, 13, 15]
    assert runner.select_frame_indices(eligible, stride=2) == [10, 12, 14]
    assert runner.select_frame_indices(eligible, '15,10') == [10, 15]
    for text in ('9', '10,10', '10,', 'abc'):
        with pytest.raises(ValueError):
            runner.select_frame_indices(eligible, text)
    with pytest.raises(ValueError, match='No frames'):
        runner.select_frame_indices([])


def test_profile_config_and_explicit_overrides(tmp_path):
    path = tmp_path/'channel.json'
    path.write_text(json.dumps(dict(profile='nlos', reference_snr_db=17)))
    config, = runner.resolve_configs(None, path, 25.)
    assert config.profile == 'nlos' and config.reference_snr_db == 25.
    with pytest.raises(ValueError, match='conflicts'):
        runner.resolve_configs('baseline', path)
    with pytest.raises(ValueError, match='without profile'):
        runner.resolve_configs('all', path)
    path.write_text(json.dumps(dict(environment='urban')))
    assert [value.profile for value in runner.resolve_configs('all', path)] == list(runner.SCENARIOS)
    path.write_text(json.dumps(dict(profile='nlos', scenario='open_los')))
    with pytest.raises(ValueError, match='aliases conflict'):
        runner.resolve_configs(None, path)
    path.write_text(json.dumps(dict(noise_model='link_budget', eirp_dbw=50)))
    with pytest.raises(ValueError, match='link_budget'):
        runner.resolve_configs(None, path, 20.)
    path.write_text('{"unrecognized_setting": 1}')
    with pytest.raises(ValueError, match='Unknown'):
        runner.resolve_configs(None, path)
    path.write_text('{"profile": []}')
    with pytest.raises(ValueError, match='Invalid channel configuration'):
        runner.resolve_configs(None, path)


@pytest.mark.parametrize('arguments', [
    ['--workers', '0'], ['--stride', '0'], ['--min-elevation-deg', 'nan'],
    ['--min-elevation-deg', '-1'], ['--smoke', '--frame-indices', '0'],
])
def test_invalid_cli_arguments(arguments):
    with pytest.raises(SystemExit) as result:
        runner.main(arguments)
    assert result.value.code == 2


class FixedOrbit:
    def __init__(self, name):
        self.name = name

    def state(self, times):
        shape = np.asarray(times).shape+(3,)
        return np.broadcast_to([7e6, 0., 0.], shape), np.zeros(shape)


@pytest.fixture
def small_pipeline(tmp_path, monkeypatch):
    groups = ('tle1', 'tle3', 'tle7', 'tle14')
    data = tmp_path/'data'
    data.mkdir()
    meta = dict(start_s=100., duration_s=1.02, truth_llh=[0., 0., 50.])
    (data/'pass.json').write_text(json.dumps(meta))
    orbits = {name: FixedOrbit(name) for name in ('pod', *groups)}
    state = dict(generated=[], observed=[], range_sources=[], failures=set(), channel_failures=set())

    def atomic_json(path, values):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix+'.tmp')
        temporary.write_text(json.dumps(values, allow_nan=False))
        temporary.replace(path)

    def generate(index, launch, frame, pod, truth, tle_orbits, phase_reference, config, reference_time):
        state['generated'].append(index)
        assert reference_time == meta['start_s']
        assert len(tle_orbits) == len(groups)
        if index in state['channel_failures']:
            raise ValueError('synthetic channel failure')
        iq = (np.arange(16)+1j*index).astype(np.complex64)
        return iq, launch+.001, dict(profile=config.profile, reference_snr_db=config.reference_snr_db,
                                    tap_delays_s=[0., 1e-7])

    def measure(iq, t0, orbit, frame, phase_reference, launch, source='sync'):
        assert not iq.flags.writeable
        checksum = hashlib.sha256(iq.tobytes()).hexdigest()
        state['observed'].append((launch, orbit.name, checksum))
        state['range_sources'].append(source)
        if orbit.name in state['failures']:
            raise ValueError('synthetic receiver failure')
        distance = 7e6-point(*meta['truth_llh'])[0]
        return dict(status='ok', timing_status='ok', input_iq_sha256=checksum,
                    range_estimator=runner.RANGE_ESTIMATORS[source],
                    time_s=t0+.003, range_time_s=t0+.001, observed_hz=0.,
                    pseudorange_m=distance, variance_hz2=1., variance_m2=1.)

    shared = SimpleNamespace(GROUPS=groups, DATA=data, PERIOD=.2,
                             frame_indices=lambda _: list(range(5)),
                             load_age_orbits=lambda: orbits,
                             frame=lambda _: {'config': {'fc': FC, 'fs': FS}},
                             measure_joint=measure, atomic_json=atomic_json)
    monkeypatch.setattr(runner, 'shared_pipeline', lambda: shared)
    monkeypatch.setattr(runner, 'range_receiver', lambda source:
                        lambda *args: measure(*args, source=source))
    monkeypatch.setattr(ntn_channel, 'generate_ntn', generate)
    monkeypatch.setattr(runner, 'signature', lambda config, mask, range_source='dd_pilot': dict(
        channel_config=config.to_dict(), min_elevation_deg=mask, range_source=range_source, source='test'))
    return SimpleNamespace(state=state, shared=shared, meta=meta, orbits=orbits)


def arguments(*extra):
    return runner.build_parser().parse_args(['--workers', '1', *extra])


def test_smoke_resume_full_and_downgrade_protection(tmp_path, small_pipeline):
    out = tmp_path/'results'
    config = ChannelConfig(profile='baseline')
    first = runner.run_scenario(config, out, arguments('--smoke'))
    assert first['selected_indices'] == [0, 2, 4]
    assert small_pipeline.state['generated'] == [0, 2, 4]
    observations_before = (out/'observations.csv').read_bytes()
    repeated = runner.run_scenario(config, out, arguments('--smoke'))
    assert repeated['cached_frames'] == 3
    assert (out/'observations.csv').read_bytes() == observations_before
    assert small_pipeline.state['generated'] == [0, 2, 4]
    full = runner.run_scenario(config, out, arguments())
    assert full['is_full_run'] and full['expected_frames'] == 5
    assert small_pipeline.state['generated'] == [0, 2, 4, 1, 3]
    with pytest.raises(ValueError, match='full run'):
        runner.run_scenario(config, out, arguments('--smoke'))
    assert json.loads((out/'run_manifest.json').read_text())['is_full_run']
    for launch in set(item[0] for item in small_pipeline.state['observed']):
        assert len({item[2] for item in small_pipeline.state['observed'] if item[0] == launch}) == 1


def test_changed_config_and_unmanifested_output_are_rejected(tmp_path, small_pipeline):
    out = tmp_path/'results'
    runner.run_scenario(ChannelConfig(profile='baseline'), out, arguments('--smoke'))
    with pytest.raises(ValueError, match='signature differs'):
        runner.run_scenario(ChannelConfig(profile='baseline', reference_snr_db=20), out, arguments('--smoke'))
    orphan = tmp_path/'orphan'
    orphan.mkdir()
    (orphan/'observations.csv').write_text('prior data')
    with pytest.raises(ValueError, match='without an NTN manifest'):
        runner.run_scenario(ChannelConfig(), orphan, arguments('--smoke'))


def test_corrupt_iq_and_metadata_are_regenerated(tmp_path, small_pipeline):
    out = tmp_path/'results'
    config = ChannelConfig(profile='baseline')
    runner.run_scenario(config, out, arguments('--smoke'))
    (out/'iq'/'frame_00002.npz').write_bytes(b'corrupt archive')
    record_path = out/'frames'/'00004.json'
    record = json.loads(record_path.read_text())
    record['observations']['tle1']['pseudorange_m'] += 100
    record_path.write_text(json.dumps(record))
    resumed = runner.run_scenario(config, out, arguments('--smoke'))
    assert resumed['cached_frames'] == 1
    assert small_pipeline.state['generated'][-2:] == [2, 4]


def test_save_all_upgrades_existing_representative_cache(tmp_path, small_pipeline):
    out = tmp_path/'results'
    config = ChannelConfig(profile='baseline')
    runner.run_scenario(config, out, arguments())
    assert len(list((out/'iq').glob('*.npz'))) == 3
    updated = runner.run_scenario(config, out, arguments('--save-iq', 'all'))
    assert updated['cached_frames'] == 3
    assert len(list((out/'iq').glob('*.npz'))) == 5


def test_receiver_failures_are_retained_and_summary_uses_null(tmp_path, small_pipeline):
    small_pipeline.state['failures'].update(small_pipeline.shared.GROUPS)
    out = tmp_path/'results'
    result = runner.run_scenario(ChannelConfig(profile='nlos'), out, arguments())
    assert result['status'] == 'complete'
    assert set(small_pipeline.state['range_sources']) == {'dd_pilot'}
    assert len(list((out/'iq').glob('*.npz'))) == 5
    summary = json.loads((out/'measurement_summary.json').read_text())
    for values in summary['groups'].values():
        assert values['receiver_failed'] == 5 and values['paired_valid'] == 0
        assert values['range_error_m']['rmse'] is None
        assert values['frequency_error_hz']['rmse'] is None


def test_channel_failure_records_and_retry(tmp_path, small_pipeline):
    small_pipeline.state['channel_failures'].add(2)
    out = tmp_path/'results'
    config = ChannelConfig(profile='baseline')
    runner.run_scenario(config, out, arguments('--smoke'))
    record = json.loads((out/'frames'/'00002.json').read_text())
    assert record['generation_status'] == 'channel_failed' and not record['iq_saved']
    assert all(row['status'] == 'channel_failed' for row in record['observations'].values())
    small_pipeline.state['channel_failures'].clear()
    result = runner.run_scenario(config, out, arguments('--smoke'))
    assert result['cached_frames'] == 2
    assert result['measurement_counts']['tle1']['paired_valid'] == 3


def test_elevation_mask_uses_geodetic_vertical(small_pipeline):
    selected, total = runner.eligible_frames(small_pipeline.meta, small_pipeline.orbits['pod'],
                                             10., small_pipeline.shared)
    assert selected == list(range(5)) and total == 5
    meta = dict(small_pipeline.meta, truth_llh=[180., 0., 50.])
    selected, _ = runner.eligible_frames(meta, small_pipeline.orbits['pod'], 0., small_pipeline.shared)
    assert selected == []


@pytest.mark.parametrize('carrier_hz', [FC, 4e9])
def test_measurement_summary_uses_distinct_observation_times(carrier_hz):
    class MovingOrbit:
        def state(self, times):
            times = np.asarray(times)
            positions = np.zeros(times.shape+(3,))
            velocities = np.zeros_like(positions)
            positions[..., 0] = 1e6+times**2
            velocities[..., 0] = 2*times
            return positions, velocities

    row = dict(group='tle1', status='ok', timing_status='ok',
               time_s=10., range_time_s=12., observed_hz=-carrier_hz/C*20,
               pseudorange_m=1e6+144)
    result = runner.measurement_summary([row], MovingOrbit(), np.zeros(3), ['tle1'],
                                        carrier_hz=carrier_hz)
    assert result['groups']['tle1']['range_error_m']['rmse'] == 0
    assert result['groups']['tle1']['frequency_error_hz']['rmse'] == 0


def test_lock_excludes_concurrent_writer_and_releases(tmp_path):
    out = tmp_path/'results'
    with runner.output_lock(out):
        with pytest.raises(RuntimeError, match='Another run'):
            with runner.output_lock(out):
                pass
    with runner.output_lock(out):
        assert (out/'.run.lock').exists()


def test_range_receiver_routes_explicitly_without_fallback(monkeypatch):
    sync, dd = object(), object()
    monkeypatch.setattr(runner, 'shared_pipeline', lambda: SimpleNamespace(measure_joint=sync))
    def load(name):
        assert name == 'receiver_dd_joint'
        return SimpleNamespace(measure_joint=dd)
    monkeypatch.setattr(runner.importlib, 'import_module', load)
    assert runner.range_receiver('dd_pilot') is dd
    assert runner.range_receiver('sync') is sync
    with pytest.raises(ValueError, match='Unknown range source'):
        runner.range_receiver('other')
    def unavailable(name):
        raise ImportError('DD receiver unavailable')
    monkeypatch.setattr(runner.importlib, 'import_module', unavailable)
    with pytest.raises(ImportError, match='DD receiver unavailable'):
        runner.range_receiver('dd_pilot')


def test_range_source_changes_reject_cache_and_preserve_generated_iq(tmp_path, small_pipeline):
    assert arguments().range_source == 'dd_pilot'
    config = ChannelConfig(profile='baseline')
    dd = runner.run_scenario(config, tmp_path/'dd', arguments('--smoke'))
    with pytest.raises(ValueError, match='signature differs'):
        runner.run_scenario(config, tmp_path/'dd', arguments('--smoke', '--range-source', 'sync'))
    sync = runner.run_scenario(config, tmp_path/'sync', arguments('--smoke', '--range-source', 'sync'))
    assert dd['range_source'] == 'dd_pilot' and sync['range_source'] == 'sync'
    assert dd['signature_sha256'] != sync['signature_sha256']
    assert set(small_pipeline.state['range_sources']) == {'dd_pilot', 'sync'}
    for index in dd['selected_indices']:
        records = [json.loads((tmp_path/source/'frames'/f'{index:05d}.json').read_text())
                   for source in ('dd', 'sync')]
        assert records[0]['input_iq_sha256'] == records[1]['input_iq_sha256']
        assert records[0]['channel_diagnostics'] == records[1]['channel_diagnostics']


def test_mislabeled_range_source_cannot_be_reused_even_with_valid_record_hash(tmp_path, small_pipeline):
    out = tmp_path/'results'
    config = ChannelConfig(profile='baseline')
    runner.run_scenario(config, out, arguments('--smoke'))
    path = out/'frames'/'00002.json'
    record = json.loads(path.read_text())
    record.pop('record_sha256')
    record['observations']['tle1']['range_estimator'] = runner.RANGE_ESTIMATORS['sync']
    record['record_sha256'] = runner.json_hash(record)
    path.write_text(json.dumps(record))
    resumed = runner.run_scenario(config, out, arguments('--smoke'))
    assert resumed['cached_frames'] == 2
    assert small_pipeline.state['generated'] == [0, 2, 4, 2]


def test_receiver_cannot_silently_return_sync_range_for_dd(tmp_path, small_pipeline, monkeypatch):
    monkeypatch.setattr(runner, 'range_receiver', lambda source: small_pipeline.shared.measure_joint)
    out = tmp_path/'results'
    with pytest.raises(RuntimeError, match='unexpected pseudorange source'):
        runner.run_scenario(ChannelConfig(profile='baseline'), out, arguments('--smoke'))
    assert json.loads((out/'run_manifest.json').read_text())['status'] == 'failed'


def test_scientific_signature_tracks_range_source_and_dd_implementation(tmp_path, monkeypatch):
    names = ('common.py', 'orbits.py', 'waveform.py', 'interpolation.py', 'simulation.py',
             'receiver.py', 'receiver_joint.py', 'receiver_dd_joint.py', 'dd_pilot_ranging.py',
             'run_joint_simulation.py', 'ntn_channel.py', 'run_ntn_simulation.py',
             'data/protocol_60s.mat', 'data/protocol_120s.mat', 'orbits/pass.json', 'orbits/orbits.npz')
    for name in names:
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'shared_pipeline', lambda: SimpleNamespace(
        DATA=tmp_path/'orbits', GROUPS=('tle1', 'tle3', 'tle7', 'tle14'), PERIOD=.2))
    config = ChannelConfig()
    dd = runner.signature(config, 10.)
    sync = runner.signature(config, 10., 'sync')
    assert dd['range_source'] == 'dd_pilot' and dd != sync
    assert dd['files'] == sync['files']
    for name in ('receiver_dd_joint.py', 'dd_pilot_ranging.py'):
        assert name in dd['files']
        (tmp_path/name).write_text(name+' changed')
        changed = runner.signature(config, 10.)
        assert changed['files'][name] != dd['files'][name]
