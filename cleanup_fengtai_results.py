"""Remove only enumerated obsolete v2 outputs after the Wuhan run is verified."""
import argparse
import json
from pathlib import Path
import shutil
from datetime import datetime, timezone
from common import ROOT, dump


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply',action='store_true')
    args=p.parse_args()
    root=ROOT.resolve()
    if root.name!='swarmc_otfs_doppler_localization_v2':
        raise ValueError('Unexpected workspace; cleanup is restricted to v2')
    meta=json.loads((root/'data/tle_age_comparison/pass.json').read_text(encoding='utf-8'))
    if meta['truth_llh']!=[114.3055,30.5928,50.]:
        raise ValueError('Wuhan scene not active')
    for relative in ('results_ntn/wuhan_dd_pilot_20261121/verification.json',
                     'results_ntn/wuhan_epoch_20261121/epoch_verification.json',
                     'results_ntn/wuhan_adaptive_20261121/verification.json'):
        record=json.loads((root/relative).read_text(encoding='utf-8'))
        if record['status'] not in ('passed','passed_with_diagnostics'):
            raise ValueError('Required Wuhan verification not passed: '+relative)
    figures=root/'results_ntn/wuhan_figures_20261121'
    if not figures.exists() or not list(figures.glob('*.png')):
        raise ValueError('Wuhan figures not delivered')
    names=('results','results_joint','results_joint_smoke','results_pilot','results_pod',
           'results_sgp4_pod','results_tle_ages','results_tle_ages_smoke','smoke',
           'logs','logs_joint','logs_pilot','logs_pod','logs_sgp4','logs_tle_ages')
    paths=[root/n for n in names if (root/n).exists()]
    for parent in ('results_ntn','logs_ntn'):
        paths.extend(p for p in (root/parent).iterdir() if not p.name.startswith('wuhan_'))
    records=[]
    for path in paths:
        resolved=path.resolve()
        if path.is_symlink() or resolved==root or not resolved.is_relative_to(root):
            raise ValueError('Unsafe cleanup target: '+str(path))
        if resolved.is_dir() and any(p.is_symlink() for p in resolved.rglob('*')):
            raise ValueError('Symlink inside cleanup target: '+str(path))
        size=sum(p.stat().st_size for p in resolved.rglob('*') if p.is_file()) if resolved.is_dir() else resolved.stat().st_size
        records.append(dict(path=str(resolved),relative=resolved.relative_to(root).as_posix(),bytes=size))
    report=dict(status='planned',root=str(root),targets=records,total_bytes=sum(r['bytes'] for r in records),
                preserved=['v1','source code','data/raw','data/protocol files','all wuhan_* outputs','configuration backups'])
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    if args.apply:
        for record in records:
            target=Path(record['path'])
            if target.is_dir(): shutil.rmtree(target)
            else: target.unlink()
        report.update(status='complete',completed_utc=datetime.now(timezone.utc).isoformat())
        label='server' if str(root).startswith('/workspace/') else 'local'
        dump(figures/f'fengtai_cleanup_{label}.json',report)


if __name__=='__main__': main()
