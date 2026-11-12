"""
Spec 0.13 analyses on invented data.
"""
import duckdb
import numpy as np
import pandas as pd

from specificity import effect_modification, enrichment, framing, persistence, recurrence

TOKENS = ['phe:401', 'phe:250', 'lab:1_(3)', 'rx:aspirin', 'rx:donepezil', 'note:C0497327']


def topics(path, b):
    df = pd.DataFrame(np.asarray(b).T, columns=[f'beta_{i}' for i in range(len(b))])
    df.insert(0, 'token', TOKENS)
    duckdb.register('df', df)
    duckdb.sql(f"COPY df TO '{path}' (FORMAT parquet)")
    duckdb.unregister('df')
    return str(path)


def test_recurrence_ignores_dementia_tokens(tmp_path):
    # Topic 0 differs from its refit only in the dementia-defining tokens; topic 1 has no counterpart
    ref = topics(tmp_path / 'ref.parquet', [[0.3, 0.1, 0.1, 0.1, 0.2, 0.2], [0.0, 0.0, 0.5, 0.5, 0.0, 0.0]])
    refit = topics(tmp_path / 'refit.parquet', [[0.45, 0.15, 0.15, 0.15, 0.05, 0.05], [0.0, 0.9, 0.0, 0.0, 0.05, 0.05]])
    res = recurrence(ref, [refit, refit], [0.9, 0.8])
    assert res['topic_cosine_mean'][0] == 1.0 and res['recurs_in_controls'] == [True, False]
    assert res['control_topics_without_match'] == [1] and res['refits'] == 2


def test_enrichment_flags():
    rng = np.random.default_rng(0)
    ctrl = rng.dirichlet([2, 2, 2], 500)
    case = ctrl[:, [0, 1, 2]] * [2.0, 1.0, 0.4]
    case /= case.sum(1, keepdims=True)
    res = enrichment(case, ctrl, 200, 0)
    assert res['flag'] == ['enriched', 'none', 'depleted']
    assert res['ratio'][0][1] > 1.25 and res['ratio'][2][2] < 0.8


def test_persistence_levels():
    rng = np.random.default_rng(1)
    index = rng.dirichlet([1, 1, 1], 400)
    same = persistence(index, index, 100, 0)
    assert same['kappa'][0] == 1.0 and same['level'] == 'patient' and all(same['topic_persistent'])
    other = persistence(index, rng.dirichlet([1, 1, 1], 400), 100, 0)
    assert other['level'] == 'admission' and not any(other['topic_persistent'])


def test_effect_modification_detects_a_dementia_specific_effect():
    # Topic 1 raises the hazard of death in dementia only; topic 0 is the reference
    rng = np.random.default_rng(2)
    n = 3000
    theta = rng.dirichlet([2, 2], n)
    dementia = np.arange(n) < n // 2
    hazard = 0.002 * np.exp(np.where(dementia, 3.0, 0.0) * theta[:, 1])
    days = rng.exponential(1 / hazard)
    coh = pd.DataFrame({'age': rng.integers(60, 90, n), 'gender': rng.choice(['F', 'M'], n),
                        'split': rng.choice(['test', 'temporal_test'], n), 'hospital_expire_flag': 0,
                        'readmit_30d': rng.random(n) < 0.15, 'days_to_death': np.where(days < 2000, days, np.nan)})
    res = effect_modification(theta, coh, dementia, ref=0)
    death = res['death_1y']
    assert death['significant'] and death['by_topic']['1']['modified']
    assert death['by_topic']['1']['adrd'][0] > death['by_topic']['1']['comparison'][0]
    assert not res['readmit_30d']['by_topic']['1']['modified']


def test_framing():
    rec = {'recurs_in_controls': [True, False, True, True]}
    enr = {'flag': ['none', 'none', 'enriched', 'none']}
    mod = {'death_1y': {'by_topic': {'3': {'modified': True}}}, 'readmit_30d': {'error': 'X'}}
    assert framing(rec, enr, mod, replicated=True) == ['shared presentation phenotype', 'dementia-specific',
                                                       'dementia-enriched', 'dementia-specific']
    assert framing(rec, enr, mod, replicated=False)[1] == 'shared presentation phenotype'
