"""
Dementia specificity and persistence of the topics.
"""
import argparse
import json
import os
import pickle
import sys
import traceback

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import chi2, pearsonr
from sklearn.metrics import cohen_kappa_score
from statsmodels.discrete.discrete_model import Logit
from statsmodels.duration.hazard_regression import PHReg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cohort'))

from build_frozen import DEMENTIA_TOKENS  # noqa: E402
from harness import load_mimic, small  # noqa: E402
from topic_harness import ETIOLOGY, cosine, match, survival  # noqa: E402

HELD_OUT = ['test', 'temporal_test']
RECUR, ENRICHED, DEPLETED = 0.7, 1.25, 0.8
KAPPA_PATIENT, KAPPA_LOWER, KAPPA_ADMISSION, R_PERSISTENT = 0.4, 0.2, 0.2, 0.4
LATER_DAYS = 90
ANTIPSYCHOTICS = ['haloperidol', 'haldol', 'quetiapine', 'seroquel', 'olanzapine', 'zyprexa', 'risperidone',
                  'risperdal', 'aripiprazole', 'abilify', 'ziprasidone', 'geodon', 'chlorpromazine', 'clozapine',
                  'lurasidone', 'paliperidone', 'pimavanserin', 'fluphenazine', 'perphenazine', 'loxapine']
CARE_FACILITY = ['SKILLED NURSING FACILITY', 'REHAB', 'CHRONIC/LONG TERM ACUTE CARE', 'HOSPICE']


def r3(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 3)


def theta_by_subject(path, build_dir=None):
    # Cluster runs keep split and row only; the build's id lists give the patients
    df = duckdb.sql(f"SELECT * FROM '{path}'").df()
    if 'subject_id' not in df.columns:
        ids = {s: pickle.load(open(f'{build_dir}/{s}_ids.pkl', 'rb')) for s in df.split.unique()}
        df.insert(0, 'subject_id', [int(ids[s][r]) for s, r in zip(df.split, df.row)])
    return df.set_index('subject_id').filter(like='theta_')


def beta(path):
    # Topics x tokens without the dementia-defining tokens, renormalised (0.13)
    df = duckdb.sql(f"SELECT * FROM '{path}'").df()
    keep = ~df.token.isin(DEMENTIA_TOKENS).values
    b = df.filter(like='beta_').values[keep].T
    return b / b.sum(1, keepdims=True)


# ---------- A1

def recurrence(ref_topics, refit_topics, adrd_stability):
    ref = beta(ref_topics)
    cos = np.array([match(ref, beta(p))[1] for p in refit_topics])
    mean = cos.mean(0)
    novel = cosine(beta(refit_topics[0]), ref).max(1)
    return {'topic_cosine_mean': [r3(v) for v in mean], 'topic_cosine_by_seed': cos.round(3).tolist(),
            'adrd_seed_stability': adrd_stability, 'recurs_in_controls': [bool(v >= RECUR) for v in mean],
            'control_topics_without_match': [int(i) for i in np.where(novel < RECUR)[0]],
            'refits': len(refit_topics)}


# ---------- A2

def enrichment(case, ctrl, n_boot, seed):
    # case, ctrl: theta of matched pairs, same row order
    ratio = case.mean(0) / ctrl.mean(0)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(case), len(case))
        boots.append(case[i].mean(0) / ctrl[i].mean(0))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    flag = np.where(lo > ENRICHED, 'enriched', np.where(hi < DEPLETED, 'depleted', 'none'))
    return {'pairs': small(len(case)), 'mean_theta_adrd': [r3(v) for v in case.mean(0)],
            'mean_theta_comparison': [r3(v) for v in ctrl.mean(0)],
            'ratio': [[r3(r), r3(a), r3(b)] for r, a, b in zip(ratio, lo, hi)], 'flag': flag.tolist()}


# ---------- A3

def interaction_fit(kind, y, main, inter, status=None):
    if kind == 'cox':
        full = PHReg(y, np.column_stack([main, inter]), status=status).fit()
        reduced = PHReg(y, main, status=status).fit()
        offset = 0
    else:
        add1 = lambda m: np.column_stack([np.ones(len(m)), m])
        full = Logit(y, add1(np.column_stack([main, inter]))).fit(disp=0)
        reduced = Logit(y, add1(main)).fit(disp=0)
        offset = 1
    return full, reduced, offset


def effect_modification(theta, coh, dementia, ref):
    # Pooled held-out pairs; theta per 10 percentage points, all topics but the reference
    topics = [i for i in range(theta.shape[1]) if i != ref]
    th = np.delete(theta, ref, axis=1) * 10
    d = dementia.astype(float)
    covs = np.column_stack([coh.age.values.astype(float), (coh.gender == 'F').values.astype(float),
                            (coh.split == 'temporal_test').values.astype(float), d])
    main, inter = np.column_stack([th, covs]), th * d[:, None]
    out = {'reference_topic': ref, 'topics': topics}
    time, event = survival(coh)
    survivors = coh.hospital_expire_flag.values == 0
    for outcome, kind, rows in [('death_1y', 'cox', np.ones(len(coh), bool)), ('readmit_30d', 'logit', survivors)]:
        try:
            if kind == 'cox':
                full, reduced, k = interaction_fit('cox', time, main, inter, event.astype(int))
            else:
                full, reduced, k = interaction_fit('logit', coh.readmit_30d.values.astype(int)[rows], main[rows], inter[rows])
            lr = 2 * (full.llf - reduced.llf)
            p = float(chi2.sf(lr, len(topics)))
            params, cov = np.asarray(full.params), np.asarray(full.cov_params())
            n_main = main.shape[1]
            res = {'lr_statistic': r3(lr), 'df': len(topics), 'p': round(p, 4), 'significant': bool(p < 0.05),
                   'by_topic': {}}
            for j, t in enumerate(topics):
                b, bi = k + j, k + n_main + j
                ctrl = (params[b], cov[b, b])
                adrd = (params[b] + params[bi], cov[b, b] + cov[bi, bi] + 2 * cov[b, bi])
                ci = lambda est, var: [r3(np.exp(est)), r3(np.exp(est - 1.96 * np.sqrt(var))),
                                       r3(np.exp(est + 1.96 * np.sqrt(var)))]
                inter_ci = ci(params[bi], cov[bi, bi])
                res['by_topic'][str(t)] = {'adrd': ci(*adrd), 'comparison': ci(*ctrl), 'interaction': inter_ci,
                                           'modified': bool(p < 0.05 and (inter_ci[1] > 1 or inter_ci[2] < 1))}
            out[outcome] = res
        except Exception as ex:
            out[outcome] = {'error': type(ex).__name__}
    return out


# ---------- B

def persistence(index, later, n_boot, seed):
    a, b = index.argmax(1), later.argmax(1)
    kappa = cohen_kappa_score(a, b)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        boots.append(cohen_kappa_score(a[i], b[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    level = ('patient' if kappa >= KAPPA_PATIENT and lo > KAPPA_LOWER
             else 'admission' if kappa < KAPPA_ADMISSION else 'partly persistent')
    r = [pearsonr(index[:, t], later[:, t])[0] for t in range(index.shape[1])]
    return {'patients': small(len(a)), 'kappa': [r3(kappa), r3(lo), r3(hi)], 'level': level,
            'same_dominant_topic': r3((a == b).mean()), 'topic_r': [r3(v) for v in r],
            'topic_persistent': [bool(v >= R_PERSISTENT) for v in r]}


# ---------- C

def new_antipsychotic(coh, hosp):
    # An antipsychotic order started after the first 24 hours, with none started before
    con = duckdb.connect()
    con.register('c', coh.reset_index()[['subject_id', 'hadm_id', 'admittime']])
    pattern = '|'.join(ANTIPSYCHOTICS)
    df = con.execute(f"""
        SELECT c.subject_id,
               bool_or(CAST(p.starttime AS TIMESTAMP) >= c.admittime + INTERVAL 24 HOUR) AS after,
               bool_or(CAST(p.starttime AS TIMESTAMP) < c.admittime + INTERVAL 24 HOUR) AS before
        FROM read_csv('{hosp}/prescriptions.csv.gz', header=true, all_varchar=true) p
        JOIN c ON CAST(p.hadm_id AS BIGINT) = c.hadm_id
        WHERE regexp_matches(lower(coalesce(p.drug, '')), '{pattern}')
        GROUP BY 1""").df().set_index('subject_id')
    df = df.reindex(coh.index).fillna(False)
    return (df['after'] & ~df['before']).values


def characteristics(theta, coh, antipsychotic):
    survivors = coh.hospital_expire_flag.values == 0
    los = (pd.to_datetime(coh.dischtime) - pd.to_datetime(coh.admittime)).dt.total_seconds().values / 86400
    variables = {**{f'adrd_{e}': (coh[f'adrd_{e}'].values.astype(float), None) for e in ETIOLOGY},
                 'adrd_principal': (coh.adrd_principal.values.astype(float), None),
                 'new_antipsychotic_after_24h': (antipsychotic.astype(float), None),
                 'discharge_to_care_facility': (coh.discharge_location.isin(CARE_FACILITY).values.astype(float), survivors),
                 'length_of_stay_days': (los, None)}
    out = {}
    for name, (v, rows) in variables.items():
        rows = np.ones(len(v), bool) if rows is None else rows
        out[name] = {'n_with': small(v[rows].sum()) if name != 'length_of_stay_days' else None,
                     'r': [r3(pearsonr(theta[rows, t], v[rows])[0]) if v[rows].std() > 0 else None
                           for t in range(theta.shape[1])]}
    return out


def framing(rec, enr, mod, replicated):
    # Labels fixed in 0.13
    labels = []
    for t in range(len(rec['recurs_in_controls'])):
        modified = any(mod.get(o, {}).get('by_topic', {}).get(str(t), {}).get('modified', False)
                       for o in ['death_1y', 'readmit_30d'])
        if replicated and (not rec['recurs_in_controls'][t] or modified):
            labels.append('dementia-specific')
        elif enr['flag'][t] == 'enriched':
            labels.append('dementia-enriched')
        else:
            labels.append('shared presentation phenotype')
    return labels


def main(argv=None):
    home = os.path.expanduser('~/data/mimic')
    d = f'{home}/derived'
    parser = argparse.ArgumentParser(description='Spec 0.13: dementia specificity and persistence')
    parser.add_argument('--adrd_dir', default=f'{d}/vignette_abnlab_rx24_notes')
    parser.add_argument('--step4_dir', default=f'{d}/vignette_runs/step4', help='runs/, t_selection.json, reports/')
    parser.add_argument('--t', type=int, default=4)
    parser.add_argument('--comparison_dir', default=f'{d}/vignette_comparison')
    parser.add_argument('--comparison_theta', required=True, help='theta of the frozen P model on --comparison_dir')
    parser.add_argument('--comparison_runs', required=True, help='refits of P on comparison patients: seed0 ... seed5')
    parser.add_argument('--later_dir', help='build_frozen.py later output (B); omit for the sensitivity analysis')
    parser.add_argument('--later_theta', help='theta of the frozen P model on --later_dir')
    parser.add_argument('--mimic_dir', default=f'{home}/mimic-iv/2.2')
    parser.add_argument('--n_boot', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    hosp = os.path.join(args.mimic_dir, 'hosp')
    run = f'{args.step4_dir}/runs/P/T{args.t}/seed0'

    adrd = duckdb.sql(f"SELECT * FROM '{args.adrd_dir}/cohort.parquet'").df().set_index('subject_id')
    theta_adrd = theta_by_subject(f'{run}/theta.parquet', args.adrd_dir)
    cmp = duckdb.sql(f"SELECT * FROM '{args.comparison_dir}/cohort.parquet'").df().set_index('subject_id')
    theta_cmp = theta_by_subject(args.comparison_theta)
    pairs = duckdb.sql(f"SELECT * FROM '{args.comparison_dir}/pairs.parquet'").df().dropna(subset=['control_id'])
    pairs = pairs.astype({'case_id': int, 'control_id': int})
    sel = json.load(open(f'{args.step4_dir}/t_selection.json'))['P']['t_selection'][str(args.t)]
    report = {'t': args.t, 'comparison_dir': args.comparison_dir}

    refits = sorted(os.path.join(args.comparison_runs, s, 'topics.parquet') for s in os.listdir(args.comparison_runs)
                    if s.startswith('seed'))
    report['A1_recurrence'] = recurrence(f'{run}/topics.parquet', refits, sel['topic_cosine'])

    held = pairs[pairs.split.isin(HELD_OUT)]
    case_t, ctrl_t = theta_adrd.loc[held.case_id].values, theta_cmp.loc[held.control_id].values
    report['A2_enrichment'] = enrichment(case_t, ctrl_t, args.n_boot, args.seed)

    dev_ids = adrd.index[adrd.split.isin(['train', 'validation'])]
    ref = int(theta_adrd.loc[dev_ids].values.mean(0).argmax())
    cols = ['hadm_id', 'admittime', 'dischtime', 'age', 'gender', 'split', 'hospital_expire_flag', 'readmit_30d']
    pooled = pd.concat([adrd.loc[held.case_id, cols], cmp.loc[held.control_id, cols]])
    pooled = load_mimic(pooled, hosp)
    dementia = np.r_[np.ones(len(held), bool), np.zeros(len(held), bool)]
    report['A3_effect_modification'] = effect_modification(np.vstack([case_t, ctrl_t]), pooled, dementia, ref)

    replicated = all(json.load(open(f'{args.step4_dir}/reports/P.json'))['replication'][s]['accepted'] for s in HELD_OUT)
    report['framing'] = framing(report['A1_recurrence'], report['A2_enrichment'], report['A3_effect_modification'],
                                replicated)

    if args.later_dir:
        later = duckdb.sql(f"SELECT * FROM '{args.later_dir}/cohort.parquet'").df().set_index('subject_id')
        theta_later = theta_by_subject(args.later_theta)
        index_theta = pd.concat([theta_adrd, theta_cmp])
        groups = {
            'adrd_held_out': (later.group_name == 'adrd') & later.split.isin(HELD_OUT),
            'adrd_development': (later.group_name == 'adrd') & ~later.split.isin(HELD_OUT),
            'adrd_held_out_after_90_days': ((later.group_name == 'adrd') & later.split.isin(HELD_OUT)
                                            & (later.days_after_index > LATER_DAYS)),
            'comparison_held_out': (later.group_name == 'comparison') & later.split.isin(HELD_OUT),
            'comparison_all': later.group_name == 'comparison'}
        report['B_persistence'] = {g: persistence(index_theta.loc[later.index[m]].values,
                                                  theta_later.loc[later.index[m]].values, args.n_boot, args.seed)
                                   for g, m in groups.items()}

        held_adrd = adrd[adrd.split.isin(HELD_OUT)]
        report['C_characteristics'] = characteristics(theta_adrd.loc[held_adrd.index].values, held_adrd,
                                                      new_antipsychotic(held_adrd, hosp))
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps({'framing': report['framing'],
                      'persistence': {g: r['level'] for g, r in report.get('B_persistence', {}).items()}}, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)
        print('ERROR', type(e).__name__, ' '.join(f'{os.path.basename(f.filename)}:{f.lineno}' for f in tb[-3:]))
        sys.exit(1)
