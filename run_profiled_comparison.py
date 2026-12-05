"""Reproduce the paired initialization experiment in the original receiver environment.

Runs are sequential, use identical observations and workers, and never overwrite
an existing result. Logs retain failures; truth is only used by the established
post-estimation evaluation. Use a fresh --tag for another experiment. Comparison
plots support English fallback; --extra-plots needs an installed Chinese font.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='20261120')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--extra-plots', action='store_true',
                        help='Also render the legacy Chinese trajectory figures (requires a CJK font)')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.tag) or args.workers < 1:
        parser.error('Use a simple filename tag and positive worker count')
    source = Path('results_ntn/wuhan_dd_pilot_20261121')
    baseline = Path(f'results_ntn/dd_profiled_4d_baseline_{args.tag}')
    profiled = Path(f'results_ntn/dd_profiled_integrated_{args.tag}')
    output = Path(f'results_ntn/dd_profiled_comparison_{args.tag}')
    for path in (baseline, profiled, output):
        if (ROOT/path).exists():
            parser.error(f'Result already exists; choose a fresh --tag: {path}')
    logs = ROOT/'logs_ntn'/f'profiled_integration_{args.tag}'
    logs.mkdir(parents=True, exist_ok=False)
    progress = dict(status='running', started_at_utc=datetime.now(timezone.utc).isoformat(),
                    tag=args.tag, workers=args.workers, extra_plots=args.extra_plots, stages=[])
    progress_path = logs/'progress.json'

    def save():
        tmp = progress_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(progress, indent=2), encoding='utf-8')
        tmp.replace(progress_path)

    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    def run(name, arguments):
        stage = dict(name=name, status='running', command=[sys.executable, *map(str, arguments)])
        progress['stages'].append(stage)
        save()
        started = time.perf_counter()
        with (logs/f'{name}.log').open('w', encoding='utf-8') as log:
            result = subprocess.run(stage['command'], cwd=ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, check=False)
        stage.update(status='complete' if result.returncode == 0 else 'failed',
                     returncode=result.returncode, elapsed_seconds=time.perf_counter()-started)
        save()
        print(name, stage['status'], f"{stage['elapsed_seconds']:.2f}s", flush=True)
        if result.returncode:
            raise RuntimeError(f'{name} failed; inspect {logs/name}.log')

    save()
    try:
        run('tests', ['-m', 'pytest', '-q', 'test_positioning_profiled.py',
            'test_positioning_joint.py', 'test_orbit_initialization.py',
            'test_orbit_tracking.py', 'test_ntn_epoch_evolution.py'])
        for label, solver, destination in (('baseline', '4d', baseline),
                                           ('profiled', 'profiled', profiled)):
            run(label+'_solve', ['solve_ntn_epoch_evolution.py', '--input', source,
                '--out', destination, '--workers', args.workers, '--initializer', 'orbit',
                '--joint-initialization-solver', solver])
            run(label+'_verify', ['verify_ntn_epoch_evolution.py', '--input', source,
                                  '--out', destination])
        run('comparison', ['compare_profiled_convergence.py', '--baseline', baseline,
                           '--profiled', profiled, '--output', output])
        if args.extra_plots:
            for script in ('render_ntn_epoch_evolution.py', 'render_orbit_initialization.py',
                           'render_four_candidate_tracks.py'):
                options = ['--input', source] if script == 'render_ntn_epoch_evolution.py' else []
                run(Path(script).stem, [script, *options, '--out', profiled])
        progress.update(status='complete', completed_at_utc=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        progress.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
