"""
Cluster export and run manifests on synthetic builds (no real patient data).
"""
import json
import os
import pickle
import subprocess
import sys

os.environ['VIGNETTE_DEVICE'] = 'cpu'

import numpy as np
import pytest
from scipy.sparse import csr_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'hpc'))

import export_bundle  # noqa: E402
import make_manifest  # noqa: E402
import topic_harness  # noqa: E402
from topic_harness import T_RANGE, RunsProvider, compare, choose_t, replication  # noqa: E402
from train_topics import GRID, run_task  # noqa: E402

VOCAB = [f'phe:{i}' for i in range(6)] + [f'note:C{i:07d}' for i in range(5)] + [f'rx:{i}' for i in range(4)]
SIZES = {'train': 120, 'validation': 40, 'test': 30, 'temporal_test': 35}
TINY = {'dim': 8, 'heads': 1, 'max_epochs': 2, 'warmup': 1, 'batch_size': 64}


def write_build(path, vocab, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(path, exist_ok=True)
    for s, n in SIZES.items():
        x = csr_matrix((rng.random((n, len(vocab))) < 0.4).astype(np.float32))
        with open(f'{path}/{s}_csr.pkl', 'wb') as f:
            pickle.dump((x, rng.integers(0, 2, n)), f)
        with open(f'{path}/{s}_ids.pkl', 'wb') as f:
            pickle.dump(list(range(n)), f)
    with open(f'{path}/vocab.json', 'w') as f:
        json.dump(vocab, f)
    if any(t.startswith('note:') for t in vocab):
        np.save(f'{path}/knowledge.npy', rng.random((len(vocab), len(vocab))) < 0.3)


@pytest.fixture
def bundle(tmp_path):
    write_build(tmp_path / 'src_notes', VOCAB, 0)
    write_build(tmp_path / 'src_structured', [t for t in VOCAB if not t.startswith('note:')], 1)
    out = tmp_path / 'bundle'
    export_bundle.main(['--notes', str(tmp_path / 'src_notes'), '--structured', str(tmp_path / 'src_structured'),
                        '--out_dir', str(out)])
    return tmp_path, out


def test_bundle_has_matrices_and_vocabularies_only(bundle):
    tmp, out = bundle
    files = {os.path.relpath(os.path.join(r, f), out) for r, _, fs in os.walk(out) for f in fs}
    expected = {'SHA256SUMS', 'bundle.json'} | {f'{b}/{s}_csr.pkl' for b in ['notes', 'structured', 'notes_only']
                                                for s in SIZES} | {f'{b}/vocab.json' for b in ['notes', 'structured', 'notes_only']}
    expected |= {'notes/knowledge.npy'}
    assert files == expected, 'no subject ids or other files are exported'
    for s in SIZES:
        with open(tmp / 'src_notes' / f'{s}_csr.pkl', 'rb') as f:
            src = pickle.load(f)[0]
        with open(out / 'notes' / f'{s}_csr.pkl', 'rb') as f:
            x, y = pickle.load(f)
        assert (x != src).nnz == 0
        assert not y.any(), 'labels are not exported'


def test_notes_only_build(bundle):
    tmp, out = bundle
    vocab = json.load(open(out / 'notes_only' / 'vocab.json'))
    assert vocab == [t for t in VOCAB if t.startswith('note:')]
    cols = [VOCAB.index(t) for t in vocab]
    for s in SIZES:
        with open(tmp / 'src_notes' / f'{s}_csr.pkl', 'rb') as f:
            src = pickle.load(f)[0]
        with open(out / 'notes_only' / f'{s}_csr.pkl', 'rb') as f:
            x = pickle.load(f)[0]
        assert x.shape == (SIZES[s], len(cols)) and (x != src[:, cols]).nnz == 0


def test_checksums(bundle):
    _, out = bundle
    lines = open(out / 'SHA256SUMS').read().splitlines()
    assert len(lines) == 3 * (len(SIZES) + 1) + 2, 'three builds of 4 matrices + vocabulary, knowledge edges, bundle.json'
    for line in lines:
        digest, path = line.split('  ')
        assert export_bundle.sha256(out / path) == digest


def test_export_refuses_a_non_empty_directory(bundle):
    tmp, out = bundle
    with pytest.raises(FileExistsError):
        export_bundle.main(['--notes', str(tmp / 'src_notes'), '--structured', str(tmp / 'src_structured'),
                            '--out_dir', str(out)])


def test_grid_manifest(tmp_path):
    manifest = tmp_path / 'grid.json'
    assert make_manifest.main(['grid', '--out', str(manifest)]) == 0
    entries = json.load(open(manifest))
    n = int(np.prod([len(v) for v in GRID.values()]))
    assert len(entries) == len(make_manifest.GRID_ENCODERS) * n == 80
    assert {e['t'] for e in entries} == {8} and {e['seed'] for e in entries} == {0}
    assert {e['data'] for e in entries} == {'notes'}
    for enc in make_manifest.GRID_ENCODERS:
        combos = {tuple(e['config'][k] for k in GRID) for e in entries if e['config']['encoder'] == enc}
        assert len(combos) == n
    assert all(e['name'].startswith(f"grid/prodlda/{e['config']['encoder']}/") for e in entries)
    assert len({e['name'] for e in entries}) == len(entries)
    make_manifest.main(['grid', '--out', str(manifest), '--encoders', 'gat_knowledge'])
    assert json.load(open(manifest)) == [e for e in entries if e['config']['encoder'] == 'gat_knowledge']


def run_grid(tmp_path, out, encoders=make_manifest.GRID_ENCODERS):
    cfg = tmp_path / 'base.json'
    cfg.write_text(json.dumps(TINY))
    manifest = tmp_path / 'grid.json'
    make_manifest.main(['grid', '--out', str(manifest), '--base_config', str(cfg), '--encoders', *encoders])
    runs = tmp_path / 'runs'
    for e in json.load(open(manifest)):
        run_task(e, str(out), str(runs), 'cpu')
    return cfg, runs


def test_main_manifest_uses_the_grid_selection(bundle, monkeypatch):
    tmp, out = bundle
    cfg, runs = run_grid(tmp, out)
    # Tiny synthetic models are not admissible; mark them admissible so that the selection logic is exercised
    real = make_manifest.admissibility
    monkeypatch.setattr(make_manifest, 'admissibility', lambda b, th: {**real(b, th), 'admissible': True})
    manifest = tmp / 'main.json'
    assert make_manifest.main(['main', '--out', str(manifest), '--runs_dir', str(runs), '--base_config', str(cfg)]) == 0
    summary = json.load(open(runs / 'grid' / 'prodlda' / 'grid_summary.json'))
    for enc, g in summary.items():
        best = max(g['runs'], key=lambda r: r['val_completion'])
        assert g['selected'] == {k: best[k] for k in GRID}
    entries = json.load(open(manifest))
    assert len(entries) == len(make_manifest.CONFIGS) * len(T_RANGE) * 6
    for e in entries:
        encoder, data = make_manifest.CONFIGS[e['name'].split('/')[0]]
        assert e['data'] == data and e['config']['encoder'] == encoder
        assert {k: e['config'][k] for k in GRID} == summary[encoder]['selected']
        assert e['config']['dim'] == TINY['dim']
    p = {e['config']['lr'] for e in entries if e['name'].startswith(('P/', 'A3/', 'A4/', 'A5/'))}
    assert len(p) == 1, 'A3, A4 and A5 reuse the primary hyperparameters'
    assert sorted({e['seed'] for e in entries}) == list(range(6))
    a5 = [e for e in entries if e['name'].startswith('A5/')]
    assert all(e['config']['prior'] == 'mixture_of_gaussians' and e['config']['adam_beta1'] == 0.9 for e in a5)
    assert all(e['config'].get('prior', 'logistic_normal') == 'logistic_normal' for e in entries if e not in a5)
    only = tmp / 'a5.json'
    make_manifest.main(['main', '--out', str(only), '--runs_dir', str(runs), '--base_config', str(cfg), '--only', 'A5'])
    assert json.load(open(only)) == a5


def test_main_manifest_stops_without_an_admissible_primary(bundle, monkeypatch):
    tmp, out = bundle
    _, runs = run_grid(tmp, out)
    real = make_manifest.summarise_grid

    def inadmissible(runs_dir, decoder, encoders):
        g = real(runs_dir, decoder, encoders)
        g['gat']['none_admissible'] = True
        return g
    monkeypatch.setattr(make_manifest, 'summarise_grid', inadmissible)
    manifest = tmp / 'main.json'
    assert make_manifest.main(['main', '--out', str(manifest), '--runs_dir', str(runs)]) == 2
    assert not manifest.exists()


def test_main_manifest_without_the_knowledge_grid(bundle, monkeypatch):
    tmp, out = bundle
    cfg, runs = run_grid(tmp, out, ['ff', 'gat', 'gat_residual'])
    real = make_manifest.admissibility
    monkeypatch.setattr(make_manifest, 'admissibility', lambda b, th: {**real(b, th), 'admissible': True})
    args = ['main', '--out', str(tmp / 'main.json'), '--runs_dir', str(runs), '--base_config', str(cfg)]
    assert make_manifest.main(args + ['--only', 'P', 'A1']) == 0
    summary = runs / 'grid' / 'prodlda' / 'grid_summary.json'
    assert set(json.load(open(summary))) == {'gat', 'ff'}
    with pytest.raises(FileNotFoundError):
        make_manifest.main(args + ['--only', 'A2'])
    for e in json.load(open(tmp / 'grid.json')):
        run_task({**e, 'name': e['name'].replace('/gat/', '/gat_knowledge/'),
                  'config': {**e['config'], 'encoder': 'gat_knowledge'}}, str(out), str(runs), 'cpu')
    assert make_manifest.main(args + ['--only', 'A2']) == 0
    assert set(json.load(open(summary))) == {'gat', 'ff', 'gat_knowledge'}, 'earlier selections are kept'
    entries = json.load(open(tmp / 'main.json'))
    assert {e['config']['encoder'] for e in entries} == {'gat_knowledge'}


def test_rederive_manifest(tmp_path):
    runs = tmp_path / 'runs'
    for name, t, steps in [('P', 6, 840), ('A1', 4, 300)]:
        d = runs / name / f'T{t}' / 'seed0'
        d.mkdir(parents=True)
        (d / 'run.json').write_text(json.dumps({'config': {'encoder': 'x'}, 'best': {'steps': steps}}))
    manifest = tmp_path / 're.json'
    make_manifest.main(['rederive', '--out', str(manifest), '--runs_dir', str(runs), '--chosen', 'P=6,A1=4'])
    entries = {e['name']: e for e in json.load(open(manifest))}
    assert set(entries) == {'P/T6/rederive_test', 'P/T6/rederive_temporal_test',
                            'A1/T4/rederive_test', 'A1/T4/rederive_temporal_test'}
    assert entries['P/T6/rederive_test']['steps'] == 840 and entries['A1/T4/rederive_temporal_test']['steps'] == 300
    assert entries['P/T6/rederive_temporal_test']['train_split'] == 'temporal_test'
    assert entries['P/T6/rederive_test']['seed'] == 0 and entries['P/T6/rederive_test']['data'] == 'notes'
    with pytest.raises(ValueError):
        make_manifest.parse_chosen('P=7')
    with pytest.raises(ValueError):
        make_manifest.parse_chosen('B=4')


def test_export_only_selected_builds(tmp_path):
    write_build(tmp_path / 'src_cmp', VOCAB, 2)
    out = tmp_path / 'bundle_cmp'
    export_bundle.main(['--only', f'comparison={tmp_path / "src_cmp"}', '--out_dir', str(out)])
    assert sorted(os.listdir(out)) == ['SHA256SUMS', 'bundle.json', 'comparison']
    assert json.load(open(out / 'comparison' / 'vocab.json')) == VOCAB


def test_comparison_manifest(tmp_path):
    runs = tmp_path / 'runs'
    for t in [4, 8]:
        d = runs / 'P' / f'T{t}' / 'seed0'
        d.mkdir(parents=True)
        (d / 'run.json').write_text(json.dumps({'config': {'encoder': 'gat', 'lr': 0.001 * t}}))
    manifest = tmp_path / 'cmp.json'
    make_manifest.main(['comparison', '--out', str(manifest), '--runs_dir', str(runs)])
    entries = {e['name']: e for e in json.load(open(manifest))}
    assert len(entries) == 3 * 6
    e = entries['comparison/P/T8/seed5']
    assert e['data'] == 'comparison' and e['t'] == 8 and e['config']['lr'] == 0.008
    assert 'steps' not in e and 'train_split' not in e, 'early stopping on comparison validation patients'
    assert entries['comparison_first/P/T4/seed0']['data'] == 'comparison_first'


def test_rederived_run_trains_on_its_split(bundle):
    tmp, out = bundle
    entry = {'name': 'P/T4/rederive_test', 'data': 'notes', 't': 4, 'seed': 0, 'config': TINY,
             'train_split': 'test', 'steps': 3}
    run_task(entry, str(out), str(tmp / 'runs'), 'cpu')
    run = json.load(open(tmp / 'runs' / 'P/T4/rederive_test' / 'run.json'))
    assert run['steps'] == 3 and run['train_split'] == 'test' and len(run['history']) == 3, '30 patients: 1 batch/epoch'


def test_sbatch_script_syntax():
    subprocess.run(['bash', '-n', os.path.join(ROOT, 'hpc', 'run_array.sbatch')], check=True)


def fake_run(path, beta, theta, ids=None):
    # A run directory in the train_topics.py format with chosen beta and theta
    from train_topics import write_parquet
    import pandas as pd
    os.makedirs(path, exist_ok=True)
    t = beta.shape[0]
    parts = []
    for sp, th in theta.items():
        df = pd.DataFrame(th, columns=[f'theta_{i}' for i in range(t)])
        df.insert(0, 'row', np.arange(len(th)))
        df.insert(0, 'split', sp)
        if ids is not None:
            df.insert(0, 'subject_id', ids[sp])
        parts.append(df)
    # Rows are written shuffled: the provider must restore the order from the row column
    write_parquet(pd.concat(parts, ignore_index=True).sample(frac=1, random_state=0), f'{path}/theta.parquet')
    topics = pd.DataFrame(beta.T, columns=[f'beta_{i}' for i in range(t)])
    topics.insert(0, 'token', VOCAB)
    write_parquet(topics, f'{path}/topics.parquet')
    with open(f'{path}/run.json', 'w') as f:
        json.dump({'t': t}, f)


T3 = 3


def distinct_beta(rng, noise):
    beta = np.full((T3, len(VOCAB)), 0.01)
    for k in range(T3):
        beta[k, 5 * k:5 * (k + 1)] = 1.0
    beta = beta + noise * rng.random(beta.shape)
    return beta / beta.sum(1, keepdims=True)


@pytest.fixture
def fake_runs(tmp_path):
    rng = np.random.default_rng(0)
    ids = {sp: np.arange(n) + 1000 * i for i, (sp, n) in enumerate(SIZES.items())}
    theta = {sp: rng.dirichlet(np.ones(T3), n) for sp, n in SIZES.items()}
    runs = {}
    for name, noise, perm in [('seed0', 0.0, [0, 1, 2])] + [(f'seed{s}', 0.05 * s, list(rng.permutation(T3)))
                                                               for s in range(1, 6)] + \
                             [('rederive_test', 0.3, [2, 0, 1]), ('rederive_temporal_test', 0.6, [1, 2, 0])]:
        beta = distinct_beta(rng, noise)[perm]
        th = {sp: v[:, perm] + 0.02 * rng.random(v.shape) for sp, v in theta.items()}
        th = {sp: v / v.sum(1, keepdims=True) for sp, v in th.items()}
        if name.startswith('rederive_'):
            th = {name[len('rederive_'):]: th[name[len('rederive_'):]]}
        fake_run(tmp_path / 'runs' / 'P' / f'T{T3}' / name, beta, th)
        runs[name] = (beta, th)
    return tmp_path, ids, runs


def test_runs_provider_reads_runs_in_row_order(fake_runs):
    tmp, ids, runs = fake_runs
    provider = RunsProvider(str(tmp / 'runs'), 'P', ids, VOCAB)
    ref = provider.load(T3, 'seed0')
    np.testing.assert_allclose(ref.beta, runs['seed0'][0])
    for sp in SIZES:
        np.testing.assert_allclose(ref.theta[sp], runs['seed0'][1][sp])


def test_runs_provider_stability_and_replication(fake_runs, monkeypatch):
    tmp, ids, runs = fake_runs
    provider = RunsProvider(str(tmp / 'runs'), 'P', ids, VOCAB)
    row, ref = provider.stability(T3)
    assert row['admissible']
    # Independent computation: Hungarian match of each seed 1-5 to seed 0 on beta cosine
    from scipy.optimize import linear_sum_assignment
    b0 = runs['seed0'][0]
    cos = []
    for s in range(1, 6):
        b = runs[f'seed{s}'][0]
        sim = (b0 / np.linalg.norm(b0, axis=1, keepdims=True)) @ (b / np.linalg.norm(b, axis=1, keepdims=True)).T
        r, c = linear_sum_assignment(-sim)
        cos.append(sim[r, c][np.argsort(r)])
    np.testing.assert_allclose(row['topic_cosine'], np.round(np.mean(cos, 0), 3))
    assert row['topic_cosine'] != [1.0, 1.0, 1.0], 'seeds differ, so seed 0 is not compared with itself'
    for sp in ['test', 'temporal_test']:
        rep = replication(provider, ref, T3, sp)
        b = runs[f'rederive_{sp}'][0]
        sim = (b0 / np.linalg.norm(b0, axis=1, keepdims=True)) @ (b / np.linalg.norm(b, axis=1, keepdims=True)).T
        r, c = linear_sum_assignment(-sim)
        np.testing.assert_allclose(rep['topic_cosine'], np.round(sim[r, c][np.argsort(r)], 3))
        th_ref, th_re = runs['seed0'][1][sp], runs[f'rederive_{sp}'][1][sp]
        corr = [np.corrcoef(th_ref[:, k], th_re[:, c[np.argsort(r)][k]])[0, 1] for k in range(T3)]
        np.testing.assert_allclose(rep['theta_corr_applied_vs_rederived'], np.round(corr, 3))
    monkeypatch.setattr(topic_harness, 'T_RANGE', [T3])
    t, rows, model = choose_t(provider)
    assert t == T3 and set(rows) == {T3}


def test_choose_t_with_a_fixed_t():
    class Stub:
        seen = []

        def stability(self, t):
            self.seen.append(t)
            return {'admissible': t != 10, 'mean_stability': {4: 0.9, 8: 0.95}.get(t, 0.5)}, f'model{t}'
    stub = Stub()
    assert choose_t(stub)[0] == 8
    stub.seen.clear()
    t, rows, model = choose_t(stub, 4)
    assert (t, model, stub.seen, set(rows)) == (4, 'model4', [4], {4}), 'only the fixed T is scored'
    assert choose_t(stub, 10)[0] is None, 'a fixed T must still be admissible'


def test_runs_provider_checks_the_runs(fake_runs):
    tmp, ids, runs = fake_runs
    provider = RunsProvider(str(tmp / 'runs'), 'P', ids, VOCAB)
    with pytest.raises(FileNotFoundError):
        provider.load(4, 'seed0')
    with pytest.raises(ValueError):
        RunsProvider(str(tmp / 'runs'), 'P', ids, VOCAB[::-1]).load(T3, 'seed0')
    with pytest.raises(ValueError):
        RunsProvider(str(tmp / 'runs'), 'P', {**ids, 'test': ids['test'][:-1]}, VOCAB).load(T3, 'seed0')
    # With subject ids in the run, they are checked against the build as well
    fake_run(tmp / 'runs' / 'Q' / f'T{T3}' / 'seed0', *runs['seed0'], ids=ids)
    RunsProvider(str(tmp / 'runs'), 'Q', ids, VOCAB).load(T3, 'seed0')
    with pytest.raises(ValueError):
        RunsProvider(str(tmp / 'runs'), 'Q', {**ids, 'train': ids['train'][::-1]}, VOCAB).load(T3, 'seed0')


def test_runs_provider_reads_train_topics_output(bundle):
    # End to end with real (tiny) runs from the manifest runner
    tmp, out = bundle
    for s in range(6):
        run_task({'name': f'P/T3/seed{s}', 'data': 'notes', 't': 3, 'seed': s, 'config': TINY}, str(out),
                 str(tmp / 'runs'), 'cpu')
    ids = {sp: np.asarray(pickle.load(open(tmp / 'src_notes' / f'{sp}_ids.pkl', 'rb'))) for sp in SIZES}
    ref = RunsProvider(str(tmp / 'runs'), 'P', ids, VOCAB).load(3, 'seed0')
    assert ref.beta.shape == (3, len(VOCAB)) and all(ref.theta[sp].shape == (SIZES[sp], 3) for sp in SIZES)
