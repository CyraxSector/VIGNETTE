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
import pandas as pd
import torch
from scipy.sparse import csr_matrix, vstack
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
from statsmodels.discrete.discrete_model import Logit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'evaluate'), os.path.join(ROOT, 'cohort')]

from prognostic_value import calibration
from topic_harness import base_cov, match, small, theta_features, top_jaccard
from train_topics import DEFAULTS, SPLITS, build, default_device, fit, infer, load, save_run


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
    return {'matched_topic': cols.tolist(), 'cosine': np.round(cos.astype(float), 3).tolist(),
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


def token_matrix(tokens, pids, vocab):
    # tokens: uniquepid, token -> binary patients x vocab, rows in the order of pids
    row, col = {p: i for i, p in enumerate(pids)}, {t: j for j, t in enumerate(vocab)}
    tokens = tokens[tokens.uniquepid.isin(row) & tokens.token.isin(col)].drop_duplicates()
    return csr_matrix((np.ones(len(tokens)), (tokens.uniquepid.map(row), tokens.token.map(col))),
                      shape=(len(pids), len(vocab)))


def load_model(run_dir, vocab, device):
    info = json.load(open(f'{run_dir}/run.json'))
    model = build(info['config'], vocab, info['t'])
    model.load_state_dict(torch.load(f'{run_dir}/model.pt', map_location='cpu'))
    return model.to(device).eval(), info


def refit(x, ids, vocab, cfg, t, seed, out_dir, device, val_frac=0.1):
    # Configuration of the reference on these patients alone
    rng = np.random.default_rng(seed)
    perm = rng.permutation(x.shape[0])
    n_val = int(round(val_frac * x.shape[0]))
    val, train = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    model, fitted = fit(x[train], vocab, t, cfg, seed=seed, x_val=x[val], device=device)
    save_run(out_dir, model, fitted, cfg, t, seed, {'all': x}, {'all': np.asarray(ids)}, vocab, device,
             extra={'patients': x.shape[0], 'validation_patients': n_val, 'device': device})
    return model, {'patients': small(x.shape[0]), 'best_epoch': fitted['best']['epoch']}


def largest_hospitals(cohort):
    # Hospitals by patient count, largest first, until they hold at least half of the patients
    n = cohort.groupby('hospitalid').size().sort_values(ascending=False, kind='stable')
    return set(n.index[:int(np.searchsorted(n.cumsum().values, len(cohort) / 2) + 1)])


def outcome_model(theta_dev, coh_dev, theta_ext, coh_ext, n_boot=1000, seed=0):
    # In-hospital death as in 0.7: theta without the topic largest in development patients, age and sex;
    # fitted on MIMIC-IV development patients and applied unchanged
    ref = int(theta_dev.mean(0).argmax())
    add1 = lambda m: np.column_stack([np.ones(len(m)), m])  # noqa: E731
    design = lambda th, coh: np.column_stack([theta_features(th, ref), base_cov(coh)])  # noqa: E731
    y_dev, y = coh_dev.hospital_expire_flag.values.astype(int), coh_ext.hospital_expire_flag.values.astype(int)
    f = Logit(y_dev, add1(design(theta_dev, coh_dev))).fit(disp=0)
    b = Logit(y_dev, add1(base_cov(coh_dev))).fit(disp=0)
    p_full, p_base = f.predict(add1(design(theta_ext, coh_ext))), b.predict(add1(base_cov(coh_ext)))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            a, c = roc_auc_score(y[i], p_full[i]), roc_auc_score(y[i], p_base[i])
            boot.append((a, c, a - c))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    a_full, a_base = roc_auc_score(y, p_full), roc_auc_score(y, p_base)
    point = [a_full, a_base, a_full - a_base]
    return {'reference_topic': ref, 'patients': small(len(y)), 'deaths': small(y.sum()),
            **{k: [round(float(v), 4), round(float(lo[j]), 4), round(float(hi[j]), 4)]
               for j, (k, v) in enumerate(zip(['auroc_with_topics', 'auroc_age_sex', 'gain'], point))},
            'calibration_with_topics': calibration(y, p_full), 'calibration_age_sex': calibration(y, p_base)}


def replication(ref_dir, mimic_coh, icu_hadm, eicu_cohort, eicu_tokens, out_dir, device, n_boot=1000):
    x_m, ids_m, vocab = load(f'{ref_dir}/data')
    ref_model, info = load_model(f'{ref_dir}/run', vocab, device)
    cfg, t, seed = info['config'], info['t'], info['seed']
    beta_ref = ref_model.beta.cpu().numpy()
    theta_m = {s: infer(ref_model, x_m[s], device) for s in SPLITS}

    x_all = token_matrix(eicu_tokens, eicu_cohort.uniquepid.tolist(), vocab)
    keep = x_all.getnnz(axis=1) > 0
    coh, x = eicu_cohort[keep].reset_index(drop=True), x_all[keep]
    out = {'eicu_patients': small(len(eicu_cohort)), 'eicu_without_tokens': small(int((~keep).sum()))}

    # E1: refit on eICU, matched to the reference
    e1_model, out['e1'] = refit(x, coh.uniquepid, vocab, cfg, t, seed, f'{out_dir}/e1', device)
    e1 = compare_topics(beta_ref, e1_model.beta.cpu().numpy())
    cos = np.array(e1['cosine'])
    e1['matched_share'] = round(float((cos >= 0.7).mean()), 3)
    e1['accepted'] = bool((cos >= 0.7).mean() >= 0.8)
    out['e1'].update(e1)

    # E2: reference applied to eICU against the eICU refit
    applied, rederived = infer(ref_model, x, device), infer(e1_model, x, device)
    out['e2'] = {'pearson_applied_rederived': [round(float(pearsonr(applied[:, k], rederived[:, c])[0]), 3)
                                               for k, c in enumerate(e1['matched_topic'])],
                 'mean_theta_eicu_applied': applied.mean(0).astype(float).round(3).tolist(),
                 'mean_theta_mimic': np.vstack([theta_m[s] for s in SPLITS]).mean(0).astype(float).round(3).tolist()}

    # E3: MIMIC-IV ICU subgroup
    all_ids = np.concatenate([ids_m[s] for s in SPLITS])
    x_mimic = vstack([x_m[s] for s in SPLITS]).tocsr()
    theta_mimic = np.vstack([theta_m[s] for s in SPLITS])
    icu = mimic_coh.loc[all_ids].hadm_id.isin(icu_hadm).values
    out['e3'] = {'icu_patients': small(int(icu.sum())),
                 'mean_theta_icu': theta_mimic[icu].mean(0).astype(float).round(3).tolist(),
                 'mean_theta_not_icu': theta_mimic[~icu].mean(0).astype(float).round(3).tolist()}
    if icu.sum() >= 1000:
        e3_model, fitted = refit(x_mimic[icu], all_ids[icu], vocab, cfg, t, seed, f'{out_dir}/e3', device)
        out['e3'].update({'refit': fitted, **compare_topics(beta_ref, e3_model.beta.cpu().numpy())})

    # E4: in-hospital death, model from MIMIC-IV development patients applied to eICU
    dev = np.concatenate([ids_m['train'], ids_m['validation']])
    theta_dev = np.vstack([theta_m['train'], theta_m['validation']])
    coh_e = pd.DataFrame({'age': coh.age_years.values, 'gender': coh.gender.map({'Female': 'F', 'Male': 'M'}).values,
                          'hospital_expire_flag': (coh.hospitaldischargestatus == 'Expired').astype(int).values})
    out['e4'] = outcome_model(theta_dev, mimic_coh.loc[dev], applied, coh_e, n_boot=n_boot)

    # Heterogeneity: the largest hospitals holding half the patients, and the rest
    large = coh.hospitalid.isin(largest_hospitals(coh)).values
    out['heterogeneity'] = {}
    for name, rows in [('largest_hospitals', large), ('other_hospitals', ~large)]:
        model, fitted = refit(x[rows], coh.uniquepid[rows], vocab, cfg, t, seed, f'{out_dir}/{name}', device)
        out['heterogeneity'][name] = {'hospitals': int(coh.hospitalid[rows].nunique()), **fitted,
                                      **compare_topics(beta_ref, model.beta.cpu().numpy())}
    return out


def main(argv=None):
    home = os.path.expanduser('~/data/mimic')
    derived = f'{home}/derived'
    parser = argparse.ArgumentParser(description='eICU replication: reference model on the shared vocabulary, E1-E4')
    parser.add_argument('--build_dir', default=f'{derived}/vignette_abnlab_rx24')
    parser.add_argument('--a3_run', default=f'{derived}/vignette_runs/step4/runs/A3/T4/seed0')
    parser.add_argument('--eicu_dir', default=f'{derived}/vignette_eicu', help='output of cohort/eicu_cohort.py')
    parser.add_argument('--mimic_dir', default=f'{home}/mimic-iv-2.2')
    parser.add_argument('--n_boot', type=int, default=1000)
    parser.add_argument('--device', default=default_device())
    args = parser.parse_args(argv)
    d = args.eicu_dir
    shared = json.load(open(f'{d}/shared_vocab.json'))
    if not os.path.exists(f'{d}/reference/run/run.json'):
        out = reference(args.build_dir, args.a3_run, shared, f'{d}/reference', args.device)
        with open(f'{d}/reference.json', 'w') as f:
            json.dump(out, f, indent=1)
    read = lambda p: duckdb.sql(f"SELECT * FROM read_parquet('{p}')").df()  # noqa: E731
    mimic_coh = read(f'{args.build_dir}/cohort.parquet').set_index('subject_id')
    icu_hadm = set(duckdb.sql(f"""SELECT DISTINCT CAST(hadm_id AS BIGINT) h
                                  FROM read_csv('{args.mimic_dir}/icu/icustays.csv.gz', all_varchar=true)""").df().h)
    out = replication(f'{d}/reference', mimic_coh, icu_hadm, read(f'{d}/cohort.parquet'), read(f'{d}/tokens.parquet'),
                      f'{d}/replication', args.device, args.n_boot)
    with open(f'{d}/replication.json', 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
