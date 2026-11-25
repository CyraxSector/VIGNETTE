"""
External replication of the structured-data topics in eICU-CRD, refitted in MIMIC-IV on the
vocabulary shared with eICU.
"""
import argparse
import json
import os
import pickle
import shutil
import sys

import duckdb
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'evaluate')]

from topic_harness import match, top_jaccard
from train_topics import DEFAULTS, SPLITS, default_device, fit, load, save_run


def restrict_build(build_dir, out_dir, shared):
    # The build's matrices with only the shared tokens, in the build's token order
    vocab = json.load(open(f'{build_dir}/vocab.json'))
    pos = {t: i for i, t in enumerate(vocab)}
    if [t for t in vocab if t in set(shared)] != list(shared):
        raise ValueError('shared tokens must be build tokens in build order')
    idx = [pos[t] for t in shared]
    os.makedirs(out_dir, exist_ok=True)
    empty = {}
    for s in SPLITS:
        with open(f'{build_dir}/{s}_csr.pkl', 'rb') as f:
            x, y = pickle.load(f)
        x = x.tocsr()[:, idx]
        x.eliminate_zeros()
        with open(f'{out_dir}/{s}_csr.pkl', 'wb') as f:
            pickle.dump((x, y), f)
        if os.path.exists(f'{build_dir}/{s}_ids.pkl'):
            shutil.copy(f'{build_dir}/{s}_ids.pkl', f'{out_dir}/{s}_ids.pkl')
        empty[s] = int((x.getnnz(axis=1) == 0).sum())
    with open(f'{out_dir}/vocab.json', 'w') as f:
        json.dump(list(shared), f)
    return empty


def topics_beta(path, tokens=None):
    # T x V beta from a run's topics.parquet; with tokens, restricted to them and renormalized
    df = duckdb.sql(f"SELECT * FROM read_parquet('{path}')").df().set_index('token')
    b = (df if tokens is None else df.loc[list(tokens)]).values.T.astype(float)
    return b / b.sum(1, keepdims=True)


def compare_topics(beta_ref, beta_other, threshold=0.7):
    cols, cos = match(beta_ref, beta_other)
    jac = [top_jaccard(beta_ref[t], beta_other[c]) for t, c in enumerate(cols)]
    return {'matched_topic': cols.tolist(), 'cosine': np.round(cos, 3).tolist(),
            'top10_jaccard': np.round(jac, 3).tolist(), 'all_cosine_at_least': threshold,
            'all_matched': bool(cos.min() >= threshold)}


def reference(build_dir, a3_run, shared, out_dir, device):
    # Previous configuration and seed, refitted on train patients with the shared vocabulary
    empty = restrict_build(build_dir, f'{out_dir}/data', shared)
    info = json.load(open(f'{a3_run}/run.json'))
    cfg = {**DEFAULTS, **info['config']}
    x, ids, vocab = load(f'{out_dir}/data')
    model, fitted = fit(x['train'], vocab, info['t'], cfg, seed=info['seed'], x_val=x['validation'], device=device)
    save_run(f'{out_dir}/run', model, fitted, cfg, info['t'], info['seed'], x, ids, vocab, device,
             extra={'name': 'reference', 'train_split': 'train', 'device': device})
    return {'vocabulary': len(vocab), 'patients_without_tokens': empty,
            'best_epoch': fitted['best']['epoch'], 'val_completion': round(fitted['best']['val_completion'], 4),
            'against_a3_on_shared': compare_topics(topics_beta(f'{a3_run}/topics.parquet', vocab),
                                                   model.beta.cpu().numpy())}


def main(argv=None):
    home = os.path.expanduser('~/data/mimic/derived')
    parser = argparse.ArgumentParser(description='eICU replication: reference model on the shared vocabulary')
    parser.add_argument('--build_dir', default=f'{home}/vignette_abnlab_rx24')
    parser.add_argument('--a3_run', default=f'{home}/vignette_runs/step4/runs/A3/T4/seed0')
    parser.add_argument('--eicu_dir', default=f'{home}/vignette_eicu', help='output of cohort/eicu_cohort.py')
    parser.add_argument('--device', default=default_device())
    args = parser.parse_args(argv)
    shared = json.load(open(f'{args.eicu_dir}/shared_vocab.json'))
    out = reference(args.build_dir, args.a3_run, shared, f'{args.eicu_dir}/reference', args.device)
    with open(f'{args.eicu_dir}/reference.json', 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
