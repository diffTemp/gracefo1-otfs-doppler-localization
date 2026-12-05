"""Plot completed server adaptive experiments; no estimation or truth-based selection."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import digest, dump


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    args = p.parse_args()
    out = args.input
    m = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    if m['status'] != 'complete':
        raise ValueError('Completed experiment required')
    for name in ('summary.json', 'epochs.csv'):
        if digest(out/name) != m['outputs'][name]:
            raise ValueError('Stale experiment output: '+name)
    summaries = json.loads((out/'summary.json').read_text(encoding='utf-8'))
    with (out/'epochs.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    groups = ['tle1', 'tle3', 'tle7', 'tle14']
    variants = ['legacy']+[f'adaptive_{w:g}s' for w in m['windows_s']]
    colors = dict(zip(variants, ['#777777', '#d95f02', '#1b9e77', '#7570b3', '#e7298a']))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, group in zip(axes.flat, groups):
        for variant in variants:
            data = [r for r in rows if r['kind']=='real_dd' and r['group']==group and r['variant']==variant
                    and r['horizontal_error_m'] and int(r['epoch_index'])<=100]
            ax.plot([int(r['epoch_index']) for r in data], [float(r['horizontal_error_m']) for r in data],
                    label=variant, color=colors[variant], lw=1.5, alpha=.85)
        for limit in (100, 500, 1000):
            ax.axhline(limit, color='black', lw=.6, ls=':', alpha=.5)
        ax.set(title=group, yscale='log', ylabel='Actual horizontal error (m)', xlabel='Observation epoch (1 s)')
        ax.grid(alpha=.15)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle('Original DD observations: provisional estimates and legacy published positions')
    fig.tight_layout()
    fig.savefig(out/'real_dd_first100.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, group in zip(axes.flat, groups):
        data = [r for r in rows if r['kind']=='real_dd' and r['group']==group and r['variant']==variants[1]
                and r['formal_horizontal_radius95_m']]
        for field, label, style in [('formal_horizontal_radius95_m','Formal 95% radius','--'),
                                    ('horizontal_error_m','Actual error','-')]:
            ax.plot([int(r['epoch_index']) for r in data], [float(r[field]) for r in data],style,label=label)
        for limit in (100,500,1000):
            ax.axhline(limit,color='black',lw=.6,ls=':',alpha=.4)
        ax.set(title=group,yscale='log',xlabel='Observation epoch (1 s)',ylabel='Metres')
        ax.grid(alpha=.15)
    axes.flat[0].legend(fontsize=9)
    fig.suptitle('3 s start: formal uncertainty excludes unknown orbit bias; not an accuracy guarantee')
    fig.tight_layout()
    fig.savefig(out/'formal_vs_actual.png',dpi=180)
    plt.close(fig)
    aggregates=[]
    for group in groups:
        for variant in variants:
            for target in (1000,500,100):
                data=[s for s in summaries if s['kind']=='synthetic_gaussian' and s['group']==group and s['variant']==variant and s['target_m']==target]
                gated=[s for s in data if s['first_gate_epoch'] is not None]
                aggregates.append(dict(group=group,variant=variant,target_m=target,trials=len(data),
                    first_gate_trials=len(gated),false_first_gate_trials=sum(s['false_first_gate'] for s in gated),
                    no_gate_trials=len(data)-len(gated),
                    median_first_gate_epoch=float(np.median([s['first_gate_epoch'] for s in gated])) if gated else None,
                    actual_accuracy_trials=sum(s['first_actual_accuracy_epoch'] is not None for s in data),
                    confirmed_trials=sum(s['first_confirmed_epoch'] is not None for s in data)))
    dump(out/'noise_aggregate.json',aggregates)
    fig, axes=plt.subplots(1,3,figsize=(14,5),sharey=True)
    for ax,target in zip(axes,(1000,500,100)):
        for vi,variant in enumerate(variants):
            data=[s for s in aggregates if s['variant']==variant and s['target_m']==target]
            x=np.arange(4)+(vi-2)*.16
            count=[s['first_gate_trials'] for s in data]
            false=[s['false_first_gate_trials'] for s in data]
            ax.bar(x,count,width=.15,color=colors[variant],alpha=.7,label=variant)
            ax.bar(x,false,width=.15,fill=False,hatch='///',edgecolor='black',lw=.5)
        ax.set_xticks(np.arange(4),groups)
        ax.set(title=f'Target {target} m',ylabel='Trials with first gate / false first gate (hatched)',ylim=(0,max(1,len(m['noise_seeds']))+.5))
    axes[-1].legend(fontsize=7)
    fig.suptitle('Conditional Gaussian observation simulation (8 seeds default); legacy gate is stability only')
    fig.tight_layout()
    fig.savefig(out/'noise_gate_counts.png',dpi=180)
    plt.close(fig)
    lines=['# Adaptive positioning experiment','',
        f"Server: `{m['hostname']}`; {m['cases']} cases, {m['rows']} epochs; elapsed {m['elapsed_seconds']:.2f} s.",'',
        'Unknown systematic horizontal bias: confirmed precision is unavailable. Model gates are diagnostic only.',
        'Real DD replay and observation-domain Gaussian simulation are separate; Gaussian seeds do not re-run the waveform/multipath channel.','',
        '| Group | Variant | Target m | First provisional | First gate | Gate actual error m | False gate | First actual accuracy | Sustained actual accuracy |',
        '|---|---|---:|---:|---:|---:|---|---:|---:|']
    for s in summaries:
        if s['kind']=='real_dd':
            val=lambda x:'—' if x is None else (f'{x:.1f}' if isinstance(x,float) else str(x))
            lines.append('| '+' | '.join(val(s[k]) for k in ('group','variant','target_m','first_provisional_epoch','first_gate_epoch','first_gate_error_m','false_first_gate','first_actual_accuracy_epoch','sustained_actual_accuracy_epoch'))+' |')
    lines.extend(['','Synthetic gate count denominators and no-gate counts: see noise_aggregate.json.',
                  'Sustained accuracy means every remaining scheduled epoch within this finite run; it is a posthoc statistic, not a causal stopping rule.'])
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'plot_manifest.json',dict(input_manifest_sha256=digest(out/'manifest.json'),
        renderer_sha256=digest(Path(__file__)),outputs={p.name:digest(p) for p in out.iterdir() if p.suffix=='.png' or p.name in ('report.md','noise_aggregate.json')}))


if __name__=='__main__':
    main()
