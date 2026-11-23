"""
Prognostic value of the topics beyond comorbidity and frailty scores, and of topics trained in dementia against
topics trained in patients without dementia, with a sensitivity analysis on information available at admission.
"""
import argparse
import json
import os
import sys
import traceback

import duckdb
import numpy as np
import pandas as pd
import torch
from statsmodels.discrete.discrete_model import Logit
from statsmodels.duration.hazard_regression import PHReg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'evaluate'), os.path.join(ROOT, 'cohort')]

import comorbidity_codes as cc
from build_frozen import DEMENTIA_TOKENS
from compare_methods import HELD_OUT, MAIN, bootstrap
from topic_harness import (base_cov, discrimination, load_mimic, load_outputs, small, survival,
                           theta_features)
from train_topics import build, infer

SPLITS = ['train', 'validation', 'test', 'temporal_test']
# Tokens derived from diagnosis codes, which cover the whole stay
DX_PREFIXES = ('phe:', 'hfrs:', 'goc:', 'dx:')
LOOKBACK_DAYS = 730
# P: topics trained in dementia; G: topics trained in matched patients without dementia; C: comorbidity scores
MODELS = {'MP': ['P'], 'MG': ['G'], 'MC': ['C'], 'MCP': ['C', 'P']}
# Question -> (first model, second model); the first is the bootstrap reference
QUESTIONS = {'Q1': ('MCP', 'MC'), 'Q2': ('MP', 'MG'), 'Q3': ('MP', 'MC')}


def gem_bridge(gem_dir):
    # ICD-9 -> ICD-10 as for the frailty tokens (build_cohort.load_context_rules): CMS 2018 GEMs, no-map rows dropped
    gem = pd.read_csv(os.path.join(gem_dir, '2018_I9gem.txt'), sep=r'\s+', header=None,
                      names=['icd_code', 'icd10_code', 'flags'], dtype=str)
    gem = gem[gem['flags'].str[1] == '0']
    return gem.groupby('icd_code').icd10_code.agg(set).to_dict()


def scores(dx, points, bridge):
    # dx: list of (version, code) -> Charlson, Elixhauser, HFRS and the conditions found
    icd10 = [c for v, c in dx if int(v) == 10]
    icd10 += [t for v, c in dx if int(v) == 9 for t in bridge.get(cc.normalise(c), ())]
    return {'charlson': cc.charlson(dx), 'elixhauser': cc.elixhauser(dx), 'hfrs': cc.hfrs(icd10, points),
            'charlson_conditions': cc.conditions(dx, cc.CHARLSON) - cc.DEMENTIA['charlson'],
            'elixhauser_conditions': cc.conditions(dx, cc.ELIXHAUSER)}


def diagnosis_sets(coh, adm, dx, lookback=LOOKBACK_DAYS):
    # coh: index admissions (index subject_id; hadm_id, admittime). adm: subject_id, hadm_id, admittime, dischtime.
    # dx: hadm_id, icd_version, icd_code. Per patient: the index codes, and the codes of earlier admissions discharged
    # within `lookback` days before the index admission
    by_hadm = {h: list(zip(g.icd_version, g.icd_code)) for h, g in dx.groupby('hadm_id')}
    adm = adm[adm.subject_id.isin(coh.index)]
    start = pd.to_datetime(coh.admittime)
    index, prior, has_prior = {}, {}, {}
    for sid, g in adm.groupby('subject_id'):
        t0, out = start.loc[sid], pd.to_datetime(g.dischtime)
        earlier = g[(out <= t0) & (out >= t0 - pd.Timedelta(days=lookback)) & (g.hadm_id != coh.hadm_id.loc[sid])]
        prior[sid] = [c for h in earlier.hadm_id for c in by_hadm.get(h, [])]
        has_prior[sid] = int(len(earlier) > 0)
    for sid in coh.index:
        index[sid] = by_hadm.get(coh.hadm_id.loc[sid], [])
        prior.setdefault(sid, [])
        has_prior.setdefault(sid, 0)
    return index, prior, has_prior


def score_frame(sets, points, bridge):
    return pd.DataFrame.from_dict({sid: scores(dx, points, bridge) for sid, dx in sets.items()}, orient='index')


def drop_columns(x, vocab, prefixes=(), tokens=()):
    tokens = set(tokens)
    keep = np.array([not t.startswith(tuple(prefixes)) and t not in tokens for t in vocab], dtype=float)
    out = {}
    for s, m in x.items():
        # The encoder reads tokens from the sparsity pattern, so zeroed entries must be removed.
        d = m.multiply(keep).tocsr()
        d.eliminate_zeros()
        out[s] = d
    return out, int((keep == 0).sum())


def topic_theta(run_dir, x, vocab, device='cpu'):
    with open(f'{run_dir}/run.json') as f:
        info = json.load(f)
    run_vocab = duckdb.sql(f"SELECT token FROM '{run_dir}/topics.parquet'").df().token.tolist()
    if run_vocab != vocab:
        raise ValueError(f'{run_dir}: the build does not use the vocabulary of the run')
    model = build(info['config'], vocab, info['t'])
    model.load_state_dict(torch.load(f'{run_dir}/model.pt', map_location='cpu'))
    model = model.to(device).eval()
    with torch.no_grad():
        return {s: infer(model, m.tocsr(), device) for s, m in x.items()}


def topic_block(theta):
    # theta per split -> features without the reference topic (largest mean theta in development patients)
    t = {'dev': np.vstack([theta['train'], theta['validation']]), 'test': theta['test'],
         'temporal_test': theta['temporal_test']}
    ref = int(t['dev'].mean(0).argmax())
    return {s: theta_features(m, ref) for s, m in t.items()}, ref


def score_block(frame, ids, cols):
    dev = np.concatenate([ids['train'], ids['validation']])
    return {s: frame.loc[sid, cols].values.astype(float)
            for s, sid in [('dev', dev), ('test', ids['test']), ('temporal_test', ids['temporal_test'])]}


def calibration_slope(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    fit = Logit(y, np.column_stack([np.ones(len(p)), np.log(p / (1 - p))])).fit(disp=0)
    return round(float(fit.params[1]), 3)


def calibration_in_the_large(y, p):
    # Intercept of a logistic model with the logit of the predicted risk as offset
    p = np.clip(p, 1e-9, 1 - 1e-9)
    fit = Logit(y, np.ones((len(p), 1)), offset=np.log(p / (1 - p))).fit(disp=0)
    return round(float(fit.params[0]), 3)


def calibration_groups(y, p, per_group=20, max_groups=10, min_cell=10):
    # Quantile groups of predicted risk about `per_group` events each; observed rate hidden for small cells
    k = int(np.clip(y.sum() // per_group, 2, max_groups))
    group = pd.qcut(pd.Series(p).rank(method='first'), k, labels=False).values
    rows = []
    for g in range(k):
        yg, pg = y[group == g], p[group == g]
        events = int(yg.sum())
        rows.append({'n': small(len(yg)), 'mean_predicted': round(float(pg.mean()), 4),
                     'observed': round(float(yg.mean()), 4) if min(events, len(yg) - events) >= min_cell else None})
    return rows


def calibration(y, p):
    y = np.asarray(y).astype(int)
    return {'slope': calibration_slope(y, p), 'intercept': calibration_in_the_large(y, p),
            'expected_observed': round(float(p.sum() / y.sum()), 3), 'groups': calibration_groups(y, p)}


def breslow(t, e, lp, horizon):
    # Breslow baseline cumulative hazard at `horizon` for linear predictors lp
    w = np.exp(lp)
    times, deaths = np.unique(t[e & (t <= horizon)], return_counts=True)
    return float(sum(d / w[t >= u].sum() for u, d in zip(times, deaths)))


def cox_risk(feat, cohs, horizon=365):
    # Risk of the event by `horizon` from the harness's Cox models
    t, e = survival(cohs['dev'])
    out = {}
    for kind, design in [('full', lambda s: np.column_stack([feat[s], base_cov(cohs[s])])),
                         ('base', lambda s: base_cov(cohs[s]))]:
        fit = PHReg(t, design('dev'), status=e.astype(int)).fit()
        shift = float((design('dev') @ fit.params).mean())  # avoids overflow; cancels in the risk
        h0 = breslow(t, e, design('dev') @ fit.params - shift, horizon)
        for s in ['test', 'temporal_test']:
            lp = design(s) @ fit.params
            out[kind, s] = (1 - np.exp(-h0 * np.exp(lp - shift)), lp)
    return out


def calibrate(frames, feat, cohs):
    # Calibration of the model with the representation ('full') and of age and sex alone ('base'), per outcome/split
    cox = cox_risk(feat, cohs)
    out = {'full': {}, 'base': {}}
    for df in frames:
        outcome, split = df.outcome.iloc[0], df.split.iloc[0]
        for kind in out:
            p = df[f'score_{kind}'].values
            if outcome == 'death_1y':
                p, lp = cox[kind, split]
                if not np.allclose(lp, df[f'score_{kind}'].values):
                    raise ValueError('the refitted Cox model does not reproduce the harness scores')
            out[kind].setdefault(outcome, {})[split] = calibration(df.event.values, p)
    return out


def to_preds(frames):
    return {(df.outcome.iloc[0], df.split.iloc[0]):
            {c: df[c].values for c in ['subject_id', 'score_full', 'score_base', 'event', 'time'] if c in df}
            for df in frames}


def better(boot, a, b, primary, outcome):
    # For one outcome: the paired 95% interval of a - b lies above 0 on at least one held-out split and below 0 on none
    cis = []
    for split in HELD_OUT:
        row = boot.get(f'{outcome}/{split}', {}).get('methods', {})
        if a == primary and b in row:
            cis.append(row[b]['primary_minus_ci'])
        elif b == primary and a in row:
            cis.append([-row[a]['primary_minus_ci'][1], -row[a]['primary_minus_ci'][0]])
    return bool(cis) and any(lo > 0 for lo, _ in cis) and not any(hi < 0 for _, hi in cis)


def answers(boot):
    q1 = [o for o in MAIN if better(boot['Q1'], 'MCP', 'MC', 'MCP', o)]
    p_better = [o for o in MAIN if better(boot['Q2'], 'MP', 'MG', 'MP', o)]
    g_better = [o for o in MAIN if better(boot['Q2'], 'MG', 'MP', 'MP', o)]
    if q1:
        s1 = ('The topics add prognostic information beyond standard comorbidity and frailty scores '
              f'(for {", ".join(q1)}).')
    else:
        s1 = 'No prognostic information beyond standard comorbidity and frailty scores was found.'
    if p_better and not g_better:
        s2 = ('Topics learned in people with dementia are more prognostic for them than topics learned in older '
              'inpatients without dementia.')
    elif g_better and not p_better:
        s2 = 'General presentation topics are more prognostic than dementia-trained ones.'
    else:
        s2 = 'No consistent difference in prognostic value was found between dementia-trained and general topics.'
    return {'Q1': {'MCP_better_on': q1, 'sentence': s1},
            'Q2': {'MP_better_on': p_better, 'MG_better_on': g_better, 'sentence': s2}}


def analyse(blocks, cohs, n_boot, seed):
    # blocks: {'P' | 'G' | 'C': {split: matrix}}; models fitted on development patients as in the harness
    reports, preds, cal = {}, {}, {}
    for model, parts in MODELS.items():
        names = [f'{b}_{i}' for b in parts for i in range(blocks[b]['dev'].shape[1])]
        feat = {s: np.column_stack([blocks[b][s] for b in parts]) for s in ['dev', 'test', 'temporal_test']}
        frames = []
        reports[model] = discrimination(feat, cohs, names, frames)
        preds[model] = to_preds(frames)
        c = calibrate(frames, feat, cohs)
        cal[model] = c['full']
        cal['M0'] = c['base']  # age and sex alone: the same model whichever representation is added
    boot = {q: bootstrap({a: preds[a], b: preds[b]}, a, n_boot, seed) for q, (a, b) in QUESTIONS.items()}
    return {'models': reports, 'calibration': cal, 'bootstrap': boot, 'answers': answers(boot)}


def prevalence(frame, col):
    counts = {}
    for found in frame[col]:
        for c in found:
            counts[c] = counts.get(c, 0) + 1
    return {c: small(n) for c, n in sorted(counts.items())}


def summarise_scores(frame, dev):
    d = frame.loc[dev]
    return {'median_iqr_dev': {c: [float(np.percentile(d[c], q)) for q in (50, 25, 75)]
                               for c in ['charlson', 'elixhauser', 'hfrs']},
            'charlson_conditions': prevalence(frame, 'charlson_conditions'),
            'elixhauser_conditions': prevalence(frame, 'elixhauser_conditions')}


def main(argv=None):
    home = os.path.expanduser('~/data/mimic')
    step4 = f'{home}/derived/vignette_runs/step4'
    parser = argparse.ArgumentParser(description='Prognostic value beyond comorbidity scores and general topics')
    parser.add_argument('--build_dir', default=f'{home}/derived/vignette_abnlab_rx24_notes')
    parser.add_argument('--mimic_dir', default=f'{home}/mimic-iv-2.2')
    parser.add_argument('--p_run', default=f'{step4}/runs/P/T4/seed0', help='topics trained in dementia')
    parser.add_argument('--g_run', default=f'{step4}/runs/comparison/P/T4/seed0',
                        help='topics trained in matched patients without dementia, same vocabulary')
    parser.add_argument('--hfrs_table', default=f'{home}/maps/hfrs_gilbert2018_tableA2.csv')
    parser.add_argument('--gem_dir', default=f'{home}/maps/gems')
    parser.add_argument('--n_boot', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default=f'{step4}/prognostic_value.json')
    args = parser.parse_args(argv)

    hosp = os.path.join(args.mimic_dir, 'hosp')
    coh, x, ids, vocab, _ = load_outputs(args.build_dir)
    coh = load_mimic(coh, hosp)
    dev = np.concatenate([ids['train'], ids['validation']])
    cohs = {'dev': coh.loc[dev], 'test': coh.loc[ids['test']], 'temporal_test': coh.loc[ids['temporal_test']]}
    duckdb.register('cohort_ids', pd.DataFrame({'subject_id': coh.index.astype('int64')}))
    adm = duckdb.sql(f"""SELECT CAST(a.subject_id AS BIGINT) subject_id, CAST(a.hadm_id AS BIGINT) hadm_id,
                         a.admittime, a.dischtime FROM read_csv('{hosp}/admissions.csv.gz', all_varchar=true) a
                         JOIN cohort_ids c ON c.subject_id = CAST(a.subject_id AS BIGINT)""").df()
    dx = duckdb.sql(f"""SELECT CAST(d.hadm_id AS BIGINT) hadm_id, CAST(d.icd_version AS INT) icd_version, d.icd_code
                        FROM read_csv('{hosp}/diagnoses_icd.csv.gz', all_varchar=true) d
                        JOIN cohort_ids c ON c.subject_id = CAST(d.subject_id AS BIGINT)""").df()
    points, bridge = cc.hfrs_points(args.hfrs_table), gem_bridge(args.gem_dir)
    index, prior, has_prior = diagnosis_sets(coh, adm, dx)
    at_index, before = score_frame(index, points, bridge), score_frame(prior, points, bridge)
    before['any_prior'] = pd.Series(has_prior)

    out = {'n_boot': args.n_boot, 'seed': args.seed, 'patients': {k: len(v) for k, v in cohs.items()},
           'scores': {'index': summarise_scores(at_index, dev), 'before_admission': summarise_scores(before, dev)}}
    out['scores']['before_admission']['any_prior'] = small(int(before.any_prior.sum()))

    theta_p = topic_theta(args.p_run, x, vocab)
    saved = duckdb.sql(f"SELECT * FROM '{args.p_run}/theta.parquet' ORDER BY split, row").df()
    for s in SPLITS:
        if not np.allclose(saved[saved.split == s].filter(like='theta_').values, theta_p[s], atol=1e-5):
            raise ValueError(f'P theta for {s} does not reproduce the saved run')
    x_g, n_dem = drop_columns(x, vocab, tokens=DEMENTIA_TOKENS)
    x_adm, n_dx = drop_columns(x, vocab, prefixes=DX_PREFIXES)
    x_adm_g, _ = drop_columns(x_adm, vocab, tokens=DEMENTIA_TOKENS)
    out['tokens_removed'] = {'dementia_defining_for_G': n_dem, 'diagnosis_derived_at_admission': n_dx}

    cols = ['charlson', 'elixhauser', 'hfrs']
    for key, tp, tg, frame, c_cols in [
            ('primary', theta_p, topic_theta(args.g_run, x_g, vocab), at_index, cols),
            ('admission_time', topic_theta(args.p_run, x_adm, vocab), topic_theta(args.g_run, x_adm_g, vocab), before,
             cols + ['any_prior'])]:
        (p_block, p_ref), (g_block, g_ref) = topic_block(tp), topic_block(tg)
        blocks = {'P': p_block, 'G': g_block, 'C': score_block(frame, ids, c_cols)}
        out[key] = {'reference_topic': {'P': p_ref, 'G': g_ref}, **analyse(blocks, cohs, args.n_boot, args.seed)}
    for q in ['Q1', 'Q2']:
        same = out['primary']['answers'][q]['sentence'] == out['admission_time']['answers'][q]['sentence']
        out['primary']['answers'][q]['admission_time'] = (
            'This holds when only information available at admission is used.' if same else
            'This conclusion depends on diagnosis codes recorded during the stay.')
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2, default=str)
    for q in ['Q1', 'Q2']:
        a = out['primary']['answers'][q]
        print(f"{q}: {a['sentence']} {a['admission_time']}")
    print(f'written to {args.out}')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)
        print('ERROR', type(e).__name__, ' '.join(f'{os.path.basename(f.filename)}:{f.lineno}' for f in tb[-3:]))
        sys.exit(1)
