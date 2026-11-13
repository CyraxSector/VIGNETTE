"""
Training loop of the VIGNETTE topic model on synthetic data with planted topics (no real patient data).
"""
import json
import os
import pickle

os.environ['VIGNETTE_DEVICE'] = 'cpu'

import duckdb
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.sparse import csr_matrix
from sklearn.decomposition import LatentDirichletAllocation

from topic_harness import match
from train_topics import DEFAULTS, GRID, fit, infer, main, run_task

T, V = 4, 40
VOCAB = [f'phe:{i}' for i in range(20)] + [f'lab:{i}' for i in range(20)]
SMALL = {**DEFAULTS, 'dim': 32, 'heads': 2, 'batch_size': 128, 'max_epochs': 80, 'warmup': 5, 'patience': 10,
         'lr': 5e-3, 'dropout': 0.0}


def planted(n, seed=0, draws=25):
    # Each topic puts nearly all its mass on its own 10 tokens; a patient is the set of tokens drawn from theta @ beta
    rng = np.random.default_rng(seed)
    beta = np.full((T, V), 0.002)
    for k in range(T):
        beta[k, 10 * k:10 * (k + 1)] = 1.0
    beta /= beta.sum(1, keepdims=True)
    theta = rng.dirichlet(np.full(T, 0.3), n)
    x = np.zeros((n, V), np.float32)
    for i in range(n):
        x[i, rng.choice(V, draws, p=theta[i] @ beta)] = 1
    return csr_matrix(x), beta


@pytest.fixture(scope='module')
def data():
    x_train, beta = planted(1500, seed=0)
    x_val, _ = planted(300, seed=1)
    return x_train, x_val, beta


def planted_prodlda(n, seed=0, draws=25, strength=4.0):
    # Product of experts, as ProdLDA assumes: p(w | theta) = softmax(theta @ B); topic t is softmax(B_t)
    rng = np.random.default_rng(seed)
    logits = np.zeros((T, V))
    for k in range(T):
        logits[k, 10 * k:10 * (k + 1)] = strength
    theta = rng.dirichlet(np.full(T, 0.3), n)
    x = np.zeros((n, V), np.float32)
    for i in range(n):
        p = np.exp(theta[i] @ logits)
        x[i, rng.choice(V, draws, p=p / p.sum())] = 1
    beta = np.exp(logits)
    return csr_matrix(x), beta / beta.sum(1, keepdims=True)


@pytest.fixture(scope='module')
def data_prodlda():
    x_train, beta = planted_prodlda(1500, seed=0)
    x_val, _ = planted_prodlda(300, seed=1)
    return x_train, x_val, beta


# Each decoder is checked on data from its own generative model: a product of experts need not reproduce the
# components of a mixture, even when it fits mixture data as well (paper/step4_design.md, change log 2026-11-06)
RECOVERY = {'mixture': {'decoder': 'mixture', 'adam_beta1': 0.9},
            'prodlda': {'decoder': 'prodlda', 'theta_dropout': 0.0, 'lr': 2e-3}}


@pytest.mark.parametrize('kind', ['gat', 'ff'])
@pytest.mark.parametrize('decoder', ['mixture', 'prodlda'])
def test_planted_topics_are_recovered(data, data_prodlda, decoder, kind):
    x_train, x_val, beta = data if decoder == 'mixture' else data_prodlda
    model, info = fit(x_train, VOCAB, T, {**SMALL, 'encoder': kind, **RECOVERY[decoder]}, seed=0, x_val=x_val)
    _, cos = match(beta, model.beta.numpy())
    assert cos.min() >= 0.9, f'{decoder}/{kind}: matched cosine {np.round(cos, 3)}'
    assert info['best']['kl_weight'] == 1.0, 'the selected epoch is after the KL warm-up'


def test_lda_reference_recovers_the_same_topics(data):
    x_train, _, beta = data
    lda = LatentDirichletAllocation(T, learning_method='online', max_iter=20, random_state=0).fit(x_train)
    _, cos = match(beta, lda.components_ / lda.components_.sum(1, keepdims=True))
    assert cos.min() >= 0.9


def test_early_stopping_keeps_the_best_epoch(data):
    x_train, x_val, _ = data
    cfg = {**SMALL, 'max_epochs': 30, 'patience': 3}
    model, info = fit(x_train, VOCAB, T, cfg, seed=0, x_val=x_val)
    scored = [r for r in info['history'] if r['kl_weight'] == 1.0]
    assert info['best']['val_completion'] == max(r['val_completion'] for r in scored)
    last = info['history'][-1]['epoch']
    assert last == cfg['max_epochs'] or last - info['best']['epoch'] == cfg['patience']
    from train_topics import chunked_completion
    from topic_model import completion_split, pad
    tokens, mask = pad(x_val)
    hidden = completion_split(mask, cfg['completion_frac'], cfg['completion_seed'])
    assert abs(chunked_completion(model, tokens, mask, hidden) - info['best']['val_completion']) < 1e-5, \
        'the returned model is the best checkpoint'


def test_fixed_steps(data):
    x_train, _, _ = data
    _, info = fit(x_train, VOCAB, T, SMALL, seed=0, steps=27)
    assert info['steps'] == 27 and info['best'] is None
    assert info['history'][-1]['epoch'] == 3, '12 batches per epoch: 27 steps end in epoch 3'
    with pytest.raises(ValueError):
        fit(x_train, VOCAB, T, SMALL)
    with pytest.raises(ValueError):
        fit(x_train, VOCAB, T, SMALL, x_val=x_train, steps=5)


def test_seeds_are_reproducible(data):
    x_train, _, _ = data
    a, _ = fit(x_train, VOCAB, T, SMALL, seed=3, steps=20)
    b, _ = fit(x_train, VOCAB, T, SMALL, seed=3, steps=20)
    c, _ = fit(x_train, VOCAB, T, SMALL, seed=4, steps=20)
    assert torch.equal(a.beta, b.beta)
    assert not torch.equal(a.beta, c.beta)


def test_infer_matches_theta_in_one_batch(data):
    x_train, x_val, _ = data
    model, _ = fit(x_train, VOCAB, T, SMALL, seed=0, steps=10)
    from topic_model import pad
    out = infer(model, x_val, 'cpu')
    np.testing.assert_allclose(out, model.theta(*pad(x_val)).numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out.sum(1), 1.0, rtol=1e-5)


def write_split_dir(path):
    rng = np.random.default_rng(5)
    for s, n in [('train', 300), ('validation', 80), ('test', 60), ('temporal_test', 70)]:
        x, _ = planted(n, seed=int(rng.integers(1000)))
        with open(path / f'{s}_csr.pkl', 'wb') as f:
            pickle.dump((x, np.zeros(n)), f)
        with open(path / f'{s}_ids.pkl', 'wb') as f:
            pickle.dump(list(range(len(s) * 10000, len(s) * 10000 + n)), f)
    with open(path / 'vocab.json', 'w') as f:
        json.dump(VOCAB, f)


def test_cli_single_run(tmp_path):
    write_split_dir(tmp_path)
    cfg = tmp_path / 'cfg.json'
    cfg.write_text(json.dumps({'dim': 16, 'heads': 2, 'max_epochs': 3, 'warmup': 2}))
    out = tmp_path / 'run'
    main(['--data_dir', str(tmp_path), '--out_dir', str(out), '--config', str(cfg), '--t', '3', '--device', 'cpu'])
    run = json.load(open(out / 'run.json'))
    assert run['t'] == 3 and run['config']['dim'] == 16 and run['best']['epoch'] >= 2
    theta = duckdb.sql(f"SELECT * FROM '{out}/theta.parquet'").df()
    assert len(theta) == 300 + 80 + 60 + 70 and theta.subject_id.is_unique
    assert list(theta.columns) == ['subject_id', 'split', 'row', 'theta_0', 'theta_1', 'theta_2']
    assert theta.groupby('split').row.apply(lambda r: list(r) == list(range(len(r)))).all(), 'rows keep input order'
    np.testing.assert_allclose(theta.filter(like='theta_').sum(1), 1.0, rtol=1e-5)
    topics = duckdb.sql(f"SELECT * FROM '{out}/topics.parquet'").df()
    assert topics.token.tolist() == VOCAB
    np.testing.assert_allclose(topics.filter(like='beta_').sum(0), 1.0, rtol=1e-5)


def test_apply_run_reproduces_theta(tmp_path):
    write_split_dir(tmp_path)
    cfg = tmp_path / 'cfg.json'
    cfg.write_text(json.dumps({'dim': 16, 'heads': 2, 'max_epochs': 3, 'warmup': 2}))
    out = tmp_path / 'run'
    main(['--data_dir', str(tmp_path), '--out_dir', str(out), '--config', str(cfg), '--t', '3', '--device', 'cpu'])
    main(['--apply_run', str(out), '--data_dir', str(tmp_path), '--theta_out', str(tmp_path / 'applied.parquet'),
          '--device', 'cpu'])
    saved = duckdb.sql(f"SELECT * FROM '{out}/theta.parquet'").df()
    applied = duckdb.sql(f"SELECT * FROM '{tmp_path}/applied.parquet'").df()
    pd.testing.assert_frame_equal(saved, applied, rtol=1e-5)
    json.dump(VOCAB[::-1], open(tmp_path / 'vocab.json', 'w'))
    with pytest.raises(ValueError, match='vocabulary'):
        main(['--apply_run', str(out), '--data_dir', str(tmp_path), '--theta_out', str(tmp_path / 'x.parquet'),
              '--device', 'cpu'])


def test_cli_grid(tmp_path):
    write_split_dir(tmp_path)
    cfg = tmp_path / 'cfg.json'
    cfg.write_text(json.dumps({'dim': 16, 'heads': 2, 'max_epochs': 2, 'warmup': 1}))
    main(['--data_dir', str(tmp_path), '--out_dir', str(tmp_path / 'grid'), '--config', str(cfg), '--grid',
          '--device', 'cpu'])
    g = json.load(open(tmp_path / 'grid' / 'grid.json'))
    assert len(g['runs']) == np.prod([len(v) for v in GRID.values()])
    best = max(g['runs'], key=lambda r: r['val_completion'])
    assert g['selected'] == {k: best[k] for k in GRID}
    assert g['none_admissible'] == (not any(r['admissible'] for r in g['runs']))


def test_cli_rejects_unknown_config(tmp_path):
    write_split_dir(tmp_path)
    cfg = tmp_path / 'cfg.json'
    cfg.write_text(json.dumps({'learning_rate': 0.1}))
    with pytest.raises(ValueError):
        main(['--data_dir', str(tmp_path), '--out_dir', str(tmp_path / 'x'), '--config', str(cfg), '--t', '3'])


def test_manifest_runs_without_subject_ids(tmp_path):
    bundle = tmp_path / 'bundle' / 'notes'
    bundle.mkdir(parents=True)
    write_split_dir(bundle)
    for f in bundle.glob('*_ids.pkl'):
        f.unlink()
    tiny = {'dim': 16, 'heads': 2, 'max_epochs': 3, 'warmup': 2}
    entries = [{'name': 'P/T3/seed0', 'data': 'notes', 'config': tiny, 't': 3, 'seed': 0},
               {'name': 'P/T3/rederive_test', 'data': 'notes', 'config': tiny, 't': 3, 'seed': 0,
                'train_split': 'test', 'steps': 4}]
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(entries))
    runs = tmp_path / 'runs'
    for i in range(2):
        main(['--manifest', str(manifest), '--task_id', str(i), '--bundle_dir', str(tmp_path / 'bundle'),
              '--runs_dir', str(runs), '--device', 'cpu'])
    ref = json.load(open(runs / 'P/T3/seed0/run.json'))
    re = json.load(open(runs / 'P/T3/rederive_test/run.json'))
    assert ref['train_split'] == 'train' and ref['best'] is not None
    assert re['train_split'] == 'test' and re['steps'] == 4 and re['best'] is None
    theta = duckdb.sql(f"SELECT * FROM '{runs}/P/T3/seed0/theta.parquet'").df()
    assert 'subject_id' not in theta.columns and list(theta.columns[:2]) == ['split', 'row']
    mtime = os.path.getmtime(runs / 'P/T3/seed0/run.json')
    run_task(entries[0], str(tmp_path / 'bundle'), str(runs), 'cpu')
    assert os.path.getmtime(runs / 'P/T3/seed0/run.json') == mtime, 'a finished run is skipped'
    with pytest.raises(ValueError):
        run_task({**entries[0], 'name': 'bad', 'config': {'learning_rate': 1}}, str(tmp_path / 'bundle'), str(runs), 'cpu')


def test_fixed_steps_ignore_the_epoch_cap(data):
    x_train, _, _ = data
    _, info = fit(x_train[:100], VOCAB, T, {**SMALL, 'max_epochs': 2}, seed=0, steps=7)
    assert info['steps'] == 7 and info['history'][-1]['epoch'] == 7, 'one batch per epoch: 7 epochs despite the cap'


def test_config_reaches_the_model():
    from train_topics import build
    for td in GRID['theta_dropout']:
        m = build({**SMALL, 'theta_dropout': td}, VOCAB, T)
        assert m.decoder == 'prodlda' and m.theta_dropout.p == td
    assert DEFAULTS['decoder'] == 'prodlda' and DEFAULTS['adam_beta1'] == 0.99
    assert build({**SMALL, 'decoder': 'mixture'}, VOCAB, T).decoder == 'mixture'


def planted_clusters(n, seed=0, draws=15):
    # Hard clusters, as the mixture-of-Gaussians prior assumes: each patient draws its tokens from one cluster
    rng = np.random.default_rng(seed)
    beta = np.full((T, V), 0.002)
    for k in range(T):
        beta[k, 10 * k:10 * (k + 1)] = 1.0
    beta /= beta.sum(1, keepdims=True)
    k = rng.integers(0, T, n)
    x = np.zeros((n, V), np.float32)
    for i in range(n):
        x[i, rng.choice(V, draws, p=beta[k[i]])] = 1
    return csr_matrix(x), beta, k


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_mixture_prior_recovers_planted_clusters(seed):
    # With VaDE pretraining and Adam beta1 = 0.9; beta1 = 0.99 (ProdLDA) left empty components in two of three seeds
    from sklearn.metrics import adjusted_rand_score
    x_train, beta, _ = planted_clusters(1500, seed=0)
    x_val, _, k_val = planted_clusters(300, seed=1)
    model, _ = fit(x_train, VOCAB, T, {**SMALL, 'prior': 'mixture_of_gaussians', 'adam_beta1': 0.9}, seed=seed,
                   x_val=x_val)
    _, cos = match(beta, model.beta.numpy())
    theta = infer(model, x_val, 'cpu')
    assert cos.min() >= 0.9, f'matched cosine {np.round(cos, 3)}'
    assert adjusted_rand_score(k_val, theta.argmax(1)) >= 0.9
    assert np.allclose(theta.sum(1), 1, atol=1e-5) and np.allclose(model.beta.numpy().sum(1), 1, atol=1e-5)
