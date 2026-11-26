"""
Reference model for the eICU replication on a small invented build.
"""
import json
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

import eicu_replication as er
from train_topics import SPLITS, write_parquet

VOCAB = ['lab:1_(1)', 'phe:401', 'rx:a', 'rx:b']


def build(path, n=40, seed=0):
    rng = np.random.default_rng(seed)
    path.mkdir()
    for s in SPLITS:
        x = csr_matrix((rng.random((n, len(VOCAB))) < 0.6).astype(float))
        with open(path / f'{s}_csr.pkl', 'wb') as f:
            pickle.dump((x, np.zeros(n)), f)
        with open(path / f'{s}_ids.pkl', 'wb') as f:
            pickle.dump(np.arange(n) + 100 * SPLITS.index(s), f)
    (path / 'vocab.json').write_text(json.dumps(VOCAB))


def test_restrict_build(tmp_path):
    build(tmp_path / 'b')
    empty = er.restrict_build(str(tmp_path / 'b'), str(tmp_path / 'r'), ['phe:401', 'rx:b'])
    x, y = pickle.load(open(tmp_path / 'r' / 'train_csr.pkl', 'rb'))
    full = pickle.load(open(tmp_path / 'b' / 'train_csr.pkl', 'rb'))[0]
    assert (x != full[:, [1, 3]]).nnz == 0 and len(y) == 40
    assert json.load(open(tmp_path / 'r' / 'vocab.json')) == ['phe:401', 'rx:b']
    assert empty['train'] == int((full[:, [1, 3]].getnnz(axis=1) == 0).sum())
    with pytest.raises(ValueError):
        er.restrict_build(str(tmp_path / 'b'), str(tmp_path / 'r2'), ['rx:b', 'phe:401'])


def test_topics_beta_restricts_and_renormalises(tmp_path):
    df = pd.DataFrame({'token': VOCAB, 'beta_0': [0.4, 0.3, 0.2, 0.1], 'beta_1': [0.1, 0.1, 0.4, 0.4]})
    write_parquet(df, str(tmp_path / 'topics.parquet'))
    b = er.topics_beta(str(tmp_path / 'topics.parquet'), ['phe:401', 'rx:b'])
    assert np.allclose(b, [[0.75, 0.25], [0.2, 0.8]])


def test_compare_topics_matches_permuted_topics():
    ref = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7]])
    out = er.compare_topics(ref, ref[::-1])
    assert out['matched_topic'] == [1, 0] and out['cosine'] == [1.0, 1.0] and out['all_matched']
    assert not er.compare_topics(ref, np.array([[0.25] * 4, [0.25] * 4]), threshold=0.9)['all_matched']


def test_reference_end_to_end(tmp_path):
    build(tmp_path / 'b')
    a3 = tmp_path / 'a3'
    a3.mkdir()
    cfg = {'encoder': 'ff', 'dim': 8, 'heads': 1, 'layers': 1, 'max_epochs': 3, 'warmup': 1, 'batch_size': 16}
    (a3 / 'run.json').write_text(json.dumps({'config': cfg, 't': 2, 'seed': 0}))
    topics = pd.DataFrame({'token': VOCAB, 'beta_0': [0.4, 0.3, 0.2, 0.1], 'beta_1': [0.1, 0.1, 0.4, 0.4]})
    write_parquet(topics, str(a3 / 'topics.parquet'))
    out = er.reference(str(tmp_path / 'b'), str(a3), ['lab:1_(1)', 'rx:a', 'rx:b'], str(tmp_path / 'out'), 'cpu')
    assert out['vocabulary'] == 3 and len(out['against_a3_on_shared']['cosine']) == 2
    run = json.load(open(tmp_path / 'out' / 'run' / 'run.json'))
    assert run['config']['encoder'] == 'ff' and run['t'] == 2 and run['name'] == 'reference'


def test_token_matrix_follows_patient_and_vocab_order():
    tokens = pd.DataFrame({'uniquepid': ['B', 'A', 'A', 'C', 'A'],
                           'token': ['rx:a', 'phe:401', 'rx:z', 'rx:b', 'phe:401']})
    x = er.token_matrix(tokens, ['A', 'B', 'D'], VOCAB)
    assert x.toarray().tolist() == [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]


def test_largest_hospitals_hold_at_least_half():
    coh = pd.DataFrame({'hospitalid': ['h1'] * 5 + ['h2'] * 3 + ['h3'] * 2 + ['h4'] * 2})
    assert er.largest_hospitals(coh) == {'h1', 'h2'}
    assert er.largest_hospitals(pd.DataFrame({'hospitalid': ['h1'] * 6 + ['h2'] * 6})) == {'h1'}


def test_outcome_model_recovers_a_topic_effect():
    rng = np.random.default_rng(0)

    def cohort(n):
        theta = rng.dirichlet([1, 1, 1], n)
        coh = pd.DataFrame({'age': rng.integers(60, 95, n), 'gender': rng.choice(['F', 'M'], n)})
        coh['hospital_expire_flag'] = (rng.random(n) < 1 / (1 + np.exp(-(-3 + 4 * theta[:, 1])))).astype(int)
        return theta, coh
    out = er.outcome_model(*cohort(3000), *cohort(1500), n_boot=50)
    assert out['auroc_with_topics'][0] > out['auroc_age_sex'][0] + 0.05
    assert out['gain'][1] <= out['gain'][0] <= out['gain'][2]
    assert 0.8 < out['calibration_with_topics']['expected_observed'] < 1.25


def test_replication_end_to_end(tmp_path):
    build(tmp_path / 'b', n=60)
    a3 = tmp_path / 'a3'
    a3.mkdir()
    cfg = {'encoder': 'ff', 'dim': 8, 'heads': 1, 'layers': 1, 'max_epochs': 3, 'warmup': 1, 'batch_size': 16}
    (a3 / 'run.json').write_text(json.dumps({'config': cfg, 't': 2, 'seed': 0}))
    topics = pd.DataFrame({'token': VOCAB, 'beta_0': [0.4, 0.3, 0.2, 0.1], 'beta_1': [0.1, 0.1, 0.4, 0.4]})
    write_parquet(topics, str(a3 / 'topics.parquet'))
    er.reference(str(tmp_path / 'b'), str(a3), VOCAB, str(tmp_path / 'ref'), 'cpu')
    rng = np.random.default_rng(1)
    ids = np.concatenate([np.arange(60) + 100 * i for i in range(4)])
    mimic = pd.DataFrame({'hadm_id': ids + 5000, 'age': rng.integers(60, 95, len(ids)),
                          'gender': rng.choice(['F', 'M'], len(ids)),
                          'hospital_expire_flag': (rng.random(len(ids)) < 0.3).astype(int)}, index=ids)
    pids = [f'p{i}' for i in range(80)]
    eicu = pd.DataFrame({'uniquepid': pids, 'hospitalid': rng.choice(['h1', 'h2', 'h3'], 80),
                         'age_years': rng.integers(60, 91, 80), 'gender': rng.choice(['Female', 'Male'], 80),
                         'hospitaldischargestatus': rng.choice(['Alive', 'Expired'], 80, p=[0.7, 0.3])})
    toks = pd.DataFrame([(p, t) for p in pids[1:] for t in VOCAB if rng.random() < 0.6] + [(pids[1], 'rx:a')],
                        columns=['uniquepid', 'token'])
    out = er.replication(str(tmp_path / 'ref'), mimic, set(ids[:120] + 5000), eicu, toks, str(tmp_path / 'rep'),
                         'cpu', n_boot=20)
    assert out['eicu_without_tokens'] == '<10' and len(out['e1']['cosine']) == 2
    assert out['e3']['icu_patients'] == 120 and 'refit' not in out['e3']
    assert set(out['heterogeneity']) == {'largest_hospitals', 'other_hospitals'}
    assert out['e4']['patients'] == 79 - sum(1 for p in pids[1:] if not (toks.uniquepid == p).any())
    assert json.load(open(tmp_path / 'rep' / 'e1' / 'run.json'))['patients'] == out['e4']['patients']
