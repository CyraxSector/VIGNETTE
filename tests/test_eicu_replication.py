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
