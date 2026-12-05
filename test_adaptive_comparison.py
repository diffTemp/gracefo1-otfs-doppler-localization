import numpy as np
from run_adaptive_comparison import evaluate_all_positions, summarize


def test_provisional_audited_without_changing_status():
    rows=[dict(status='provisional',longitude_deg=116.29,latitude_deg=39.85),dict(status='failed')]
    evaluate_all_positions(rows,[116.29,39.85,50.])
    assert rows[0]['status']=='provisional' and rows[0]['horizontal_error_m']==0
    assert 'horizontal_error_m' not in rows[1]


def test_no_gate_not_counted_as_correct_gate_and_missing_breaks_suffix():
    rows=[dict(epoch_index=1,longitude_deg=0,horizontal_error_m=10,status='provisional'),
          dict(epoch_index=2,status='failed'),
          dict(epoch_index=3,longitude_deg=0,horizontal_error_m=20,status='provisional')]
    result=dict(rows=rows,group='tle1',kind='real_dd',seed=None,variant='adaptive_3s',duration_s=1)
    report=summarize(result)
    assert all(r['first_gate_epoch'] is None and r['false_first_gate'] is None for r in report)
    assert all(r['sustained_actual_accuracy_epoch']==3 for r in report)
    assert all(r['first_actual_accuracy_epoch']==1 for r in report)


def test_false_first_gate_keeps_denominator_and_truth():
    rows=[dict(epoch_index=1,longitude_deg=0,horizontal_error_m=700,status='provisional',model_pass_500=True),
          dict(epoch_index=2,longitude_deg=0,horizontal_error_m=200,status='provisional',model_pass_500=True)]
    report=summarize(dict(rows=rows,group='tle1',kind='real_dd',seed=None,variant='adaptive_3s',duration_s=1))
    r=next(r for r in report if r['target_m']==500)
    assert r['false_first_gate'] and r['first_gate_error_m']==700
    assert r['first_actual_accuracy_epoch']==2 and r['first_confirmed_epoch'] is None
