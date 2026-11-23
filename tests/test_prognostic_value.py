"""
Prognostic value beyond comorbidity scores, on synthetic patients.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'evaluate'), os.path.join(ROOT, 'cohort')]

import prognostic_value as pv  # noqa: E402
from topic_model import pad  # noqa: E402


def test_diagnosis_sets_use_index_and_earlier_admissions_only():
    coh = pd.DataFrame({'hadm_id': [11, 21, 31], 'admittime': ['2155-06-01 10:00', '2156-01-01 08:00',
                                                              '2157-03-01 09:00']}, index=[1, 2, 3])
    adm = pd.DataFrame({
        'subject_id': [1, 1, 1, 1, 2, 2, 3],
        'hadm_id': [10, 12, 13, 11, 20, 21, 31],
        'admittime': ['2154-01-01', '2153-01-01', '2155-07-01', '2155-06-01', '2155-12-20', '2156-01-01',
                      '2157-03-01'],
        # 10: within 2 years; 12: more than 2 years before; 13: after the index; 20: overlaps the index admission
        'dischtime': ['2154-01-05', '2153-01-05', '2155-07-04', '2155-06-09', '2156-01-02', '2156-01-09',
                      '2157-03-05']})
    dx = pd.DataFrame({'hadm_id': [10, 12, 13, 11, 20, 21, 31], 'icd_version': [9, 9, 10, 10, 10, 10, 10],
                       'icd_code': ['4280', '5715', 'C787', 'I10', 'E119', 'J449', 'N184']})
    index, prior, has_prior = pv.diagnosis_sets(coh, adm, dx)
    assert index == {1: [(10, 'I10')], 2: [(10, 'J449')], 3: [(10, 'N184')]}
    assert prior[1] == [(9, '4280')] and has_prior[1] == 1, 'only the admission discharged within 2 years before'
    assert prior[2] == [] and has_prior[2] == 0, 'an admission discharged after the index started does not count'
    assert prior[3] == [] and has_prior[3] == 0


def test_scores_bridge_icd9_for_hfrs():
    points = {'R26': 2.6, 'G81': 4.4}
    s = pv.scores([(9, '781.2'), (10, 'G81.90'), (10, 'I50.9')], points, {'7812': {'R268'}})
    assert s['hfrs'] == 7.0 and s['charlson'] == 2 + 2 and s['elixhauser'] == 7 + 7
    assert s['charlson_conditions'] == {'chf', 'hp'}
    assert pv.scores([(10, 'F03.90')], points, {})['charlson_conditions'] == set(), 'dementia is not reported'


def test_gem_bridge_drops_no_map_rows(tmp_path):
    (tmp_path / '2018_I9gem.txt').write_text('7812  R268   00000\n7812  R2689  00000\n4280  I509   00000\n'
                                              'V9999 NoDx   11000\n')
    assert pv.gem_bridge(tmp_path) == {'7812': {'R268', 'R2689'}, '4280': {'I509'}}


def test_drop_columns():
    vocab = ['phe:401', 'hfrs:R26', 'goc:dnr', 'dx:delirium', 'lab:1_(3)', 'rx:aspirin', 'rx:donepezil', 'note:C1']
    x = {'train': csr_matrix(np.ones((2, len(vocab))))}
    out, n = pv.drop_columns(x, vocab, prefixes=pv.DX_PREFIXES)
    assert n == 4 and out['train'].toarray()[0].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    tokens, mask = pad(out['train'])
    assert out['train'].nnz == 8 and mask.sum() == 8, 'removed tokens are gone from the sparsity pattern'
    assert set(tokens[mask].tolist()) == {5, 6, 7, 8}, 'only lab, rx and note tokens remain (index + 1)'
    out, n = pv.drop_columns(x, vocab, tokens=['rx:donepezil'])
    assert n == 1 and out['train'].sum() == 2 * (len(vocab) - 1)
    assert x['train'].sum() == 2 * len(vocab), 'the input is not changed'


def boot_row(lo, hi, other='B'):
    return {'methods': {other: {'primary_minus_ci': [lo, hi]}}}


def test_better_applies_the_rule_per_outcome():
    boot = {'death_1y/test': boot_row(0.01, 0.05), 'death_1y/temporal_test': boot_row(-0.01, 0.03),
            'readmit_30d/test': boot_row(0.01, 0.05), 'readmit_30d/temporal_test': boot_row(-0.03, -0.01)}
    assert pv.better(boot, 'A', 'B', 'A', 'death_1y')
    assert not pv.better(boot, 'A', 'B', 'A', 'readmit_30d'), 'worse on one split'
    assert not pv.better(boot, 'B', 'A', 'A', 'death_1y')
    assert pv.better(boot, 'B', 'A', 'A', 'readmit_30d') is False, 'better on one split and worse on the other'


def test_answers():
    def boot(lo, hi, other):
        return {f'{o}/{s}': boot_row(lo, hi, other) for o in pv.MAIN for s in pv.HELD_OUT}
    a = pv.answers({'Q1': boot(0.01, 0.05, 'MC'), 'Q2': boot(-0.01, 0.01, 'MG')})
    assert a['Q1']['MCP_better_on'] == pv.MAIN and a['Q1']['sentence'].startswith('The topics add')
    assert a['Q2']['sentence'].startswith('No consistent difference')
    a = pv.answers({'Q1': boot(-0.01, 0.01, 'MC'), 'Q2': boot(-0.05, -0.01, 'MG')})
    assert a['Q1']['sentence'].startswith('No prognostic information')
    assert a['Q2']['MG_better_on'] == pv.MAIN and a['Q2']['sentence'].startswith('General presentation')
    a = pv.answers({'Q1': boot(-0.01, 0.01, 'MC'), 'Q2': boot(0.01, 0.05, 'MG')})
    assert a['Q2']['MP_better_on'] == pv.MAIN
    assert a['Q2']['sentence'].startswith('Topics learned in people with dementia')


def synthetic(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    burden = rng.gamma(2.0, 1.0, n)
    coh = pd.DataFrame({'age': rng.integers(65, 95, n), 'gender': rng.choice(['F', 'M'], n)})
    risk = 0.8 * burden - 3
    died = rng.random(n) < 1 / (1 + np.exp(-risk))
    coh['days_to_death'] = np.where(died, rng.integers(1, 365, n), np.nan)
    coh['hospital_expire_flag'] = (rng.random(n) < 1 / (1 + np.exp(-(risk - 1)))).astype(int)
    coh['readmit_30d'] = ((rng.random(n) < 1 / (1 + np.exp(-(0.5 * burden - 2)))) &
                          (coh.hospital_expire_flag == 0)).astype(int)
    split = np.repeat(['dev', 'test', 'temporal_test'], [n * 3 // 5, n // 5, n - n * 3 // 5 - n // 5])
    cohs = {s: coh[split == s] for s in ['dev', 'test', 'temporal_test']}
    scores = np.column_stack([burden + rng.normal(0, 0.3, n), burden + rng.normal(0, 0.3, n), rng.normal(0, 1, n)])
    topics = rng.dirichlet(np.ones(4), n)[:, 1:] * 10
    blocks = {'C': {s: scores[split == s] for s in cohs}, 'P': {s: topics[split == s] for s in cohs},
              'G': {s: topics[split == s] for s in cohs}}
    return blocks, cohs


def test_analyse_end_to_end():
    blocks, cohs = synthetic()
    out = pv.analyse(blocks, cohs, n_boot=50, seed=0)
    assert set(out['models']) == set(pv.MODELS) and set(out['bootstrap']) == set(pv.QUESTIONS)
    mc = out['models']['MC']
    assert mc['death_1y']['test']['gain'] > 0.05, 'the planted comorbidity signal is found'
    assert mc['covariates'] == ['C_0', 'C_1', 'C_2'] and len(out['models']['MCP']['covariates']) == 6
    assert set(out['calibration']) == set(pv.MODELS) | {'M0'}
    for model, cal in out['calibration'].items():
        for outcome in ['death_1y', 'in_hospital_death', 'readmit_30d']:
            for split in pv.HELD_OUT:
                c = cal[outcome][split]
                assert set(c) == {'slope', 'intercept', 'expected_observed', 'groups'}
                assert 2 <= len(c['groups']) <= 10
    # Models fitted on dev and applied to patients from the same population are roughly calibrated
    death = out['calibration']['MC']['death_1y']['temporal_test']
    assert death['expected_observed'] == pytest.approx(1, abs=0.25) and death['slope'] == pytest.approx(1, abs=0.4)
    # Noise topics add nothing to the scores; identical topics cannot differ
    assert out['answers']['Q1']['MCP_better_on'] == []
    assert out['answers']['Q2']['MP_better_on'] == [] and out['answers']['Q2']['MG_better_on'] == []
    q2 = out['bootstrap']['Q2']['death_1y/test']['methods']['MG']
    assert q2['primary_minus'] == 0 and q2['primary_minus_ci'] == [0.0, 0.0]


def test_topic_block_drops_the_largest_topic():
    rng = np.random.default_rng(1)
    theta = {s: rng.dirichlet([1, 5, 1], 20) for s in pv.SPLITS}
    block, ref = pv.topic_block(theta)
    assert ref == 1 and block['dev'].shape == (40, 2) and block['test'].shape == (20, 2)
    np.testing.assert_allclose(block['test'], np.delete(theta['test'], 1, axis=1) * 10)


def test_calibration_slope_is_one_for_true_probabilities():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.6, 20000)
    y = (rng.random(20000) < p).astype(int)
    assert pv.calibration_slope(y, p) == pytest.approx(1.0, abs=0.08)
    assert pv.calibration_slope(y, np.clip(p * 1.5, 0, 0.99)) < 1
    assert pv.calibration_in_the_large(y, p) == pytest.approx(0, abs=0.05)
    assert pv.calibration_in_the_large(y, p / 2) > 0.5, 'risks too low: observed above expected'
    c = pv.calibration(y, p / 2)
    assert c['expected_observed'] == pytest.approx(0.5, abs=0.03)


def test_calibration_groups_size_and_suppression():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.01, 0.3, 2000)
    y = (rng.random(2000) < p).astype(int)
    rows = pv.calibration_groups(y, p)
    assert len(rows) == min(10, y.sum() // 20) and sum(r['n'] for r in rows) == 2000
    means = [r['mean_predicted'] for r in rows]
    assert means == sorted(means)
    # 30 events -> 2 groups; the low-risk group has fewer than 10 events and its rate is hidden
    p = np.r_[np.full(100, 0.02), np.full(100, 0.3)]
    y = np.r_[np.zeros(95), np.ones(5), np.zeros(75), np.ones(25)].astype(int)
    rows = pv.calibration_groups(y, p)
    assert [r['observed'] for r in rows] == [None, 0.25] and rows[0]['mean_predicted'] == 0.02


def test_breslow_by_hand_and_against_statsmodels():
    t, e = np.array([1.0, 2, 2, 3]), np.array([True, True, False, True])
    assert pv.breslow(t, e, np.zeros(4), 2.5) == pytest.approx(1 / 4 + 1 / 3)
    rng = np.random.default_rng(4)
    x = rng.normal(size=(400, 2))
    t = rng.exponential(1 / np.exp(x @ [0.5, -0.3])) * 300
    e = t <= 365
    t = np.minimum(t, 365)
    fit = pv.PHReg(t, x, status=e.astype(int)).fit()
    times, cumhaz, _ = fit.baseline_cumulative_hazard[0]
    # statsmodels gives the cumulative hazard just before each event time
    expected = cumhaz[np.searchsorted(times, 200, 'right')]
    lp = x @ fit.params
    assert pv.breslow(t, e, lp, 200) == pytest.approx(expected, rel=1e-9)
    shifted = pv.breslow(t, e, lp - lp.mean(), 200)
    assert shifted * np.exp(-lp.mean()) == pytest.approx(expected, rel=1e-9), 'a shift of lp cancels in the risk'


def test_cox_risk_reproduces_the_harness_and_is_calibrated():
    blocks, cohs = synthetic(n=3000)
    frames = []
    pv.discrimination(blocks['C'], cohs, ['C_0', 'C_1', 'C_2'], frames)
    risk = pv.cox_risk(blocks['C'], cohs)
    for df in frames:
        if df.outcome.iloc[0] == 'death_1y':
            p, lp = risk['full', df.split.iloc[0]]
            np.testing.assert_allclose(lp, df.score_full.values)
            assert ((p > 0) & (p < 1)).all()
            assert p.sum() / df.event.sum() == pytest.approx(1, abs=0.2)
