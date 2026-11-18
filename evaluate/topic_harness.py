"""
Score a mixed-membership (topic) method.
"""
import argparse
import json
import os
import sys
import traceback

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from scipy.sparse import vstack
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.discrete.discrete_model import Logit
from statsmodels.duration.hazard_regression import PHReg

from harness import (MARKERS, SPLITS, aalen_johansen, eta_squared, load_mimic, load_outputs, quiet_matmul, small,
                     token_labels)

T_RANGE = [4, 6, 8, 10, 12, 15, 20]
LAMBDA = 0.6
ETIOLOGY = ['alzheimer', 'vascular', 'frontotemporal', 'lewy_body']


class LDAModel:
    def __init__(self, t, seed=0):
        self.t, self.seed = t, seed

    def fit(self, x):
        self.lda = LatentDirichletAllocation(self.t, learning_method='online', max_iter=20, random_state=self.seed).fit(x)
        self.beta = self.lda.components_ / self.lda.components_.sum(1, keepdims=True)
        return self

    def theta(self, x):
        return self.lda.transform(x)


class Fitted:
    # What the harness needs from a fitted topic model: beta (T x V) and theta for some splits
    def __init__(self, beta, theta):
        self.beta, self.theta, self.t = np.asarray(beta), theta, len(beta)


class LDAProvider:
    # Classical models: B bootstrap refits on train (0.4); re-derivation is a refit on the split alone (0.5)
    def __init__(self, x, n_boot, n_jobs):
        self.x, self.n_boot, self.n_jobs = x, n_boot, n_jobs

    def stability(self, t):
        x = self.x
        ref = LDAModel(t).fit(x['train'])
        theta_val = ref.theta(x['validation'])
        row = admissible(ref, theta_val)
        if row['admissible']:
            res = Parallel(n_jobs=self.n_jobs)(delayed(boot_one)(x['train'], x['validation'], t, b + 1, ref, theta_val)
                                               for b in range(self.n_boot))
            row.update(stability_row(res))
        return row, Fitted(ref.beta, {s: ref.theta(x[s]) for s in SPLITS})

    def rederive(self, t, split):
        re = LDAModel(t).fit(self.x[split])
        return Fitted(re.beta, {split: re.theta(self.x[split])})


class RunsProvider:
    """
    Neural models trained elsewhere (train_topics.py, hpc/): <runs_dir>/<config>/T<t>/seed<s> and rederive_<split>.
    Stability compares seeds 1-5 with seed 0 (0.4, spec change log 2026-11-03). Rows map back to subject ids by
    split and row order, which the build's *_ids.pkl define.
    """
    def __init__(self, runs_dir, config, ids, vocab, seeds=5):
        self.dir, self.ids, self.vocab, self.seeds = os.path.join(runs_dir, config), ids, vocab, seeds

    def load(self, t, run):
        path = os.path.join(self.dir, f'T{t}', run)
        if not os.path.exists(f'{path}/run.json'):
            raise FileNotFoundError(f'run missing: T{t}/{run}')
        topics = duckdb.sql(f"SELECT * FROM '{path}/topics.parquet'").df()
        if topics.token.tolist() != list(self.vocab):
            raise ValueError(f'T{t}/{run}: vocabulary differs from the build')
        df = duckdb.sql(f"SELECT * FROM '{path}/theta.parquet'").df()
        cols = [f'theta_{i}' for i in range(t)]
        theta = {}
        for s, part in df.groupby('split'):
            part = part.sort_values('row')
            if part.row.tolist() != list(range(len(self.ids[s]))):
                raise ValueError(f'T{t}/{run}: rows of {s} do not match the build')
            if 'subject_id' in part and (part.subject_id.values != self.ids[s]).any():
                raise ValueError(f'T{t}/{run}: subject ids of {s} do not match the build')
            theta[s] = part[cols].values
        return Fitted(topics[[f'beta_{i}' for i in range(t)]].values.T, theta)

    def stability(self, t):
        ref = self.load(t, 'seed0')
        row = admissible(ref, ref.theta['validation'])
        if row['admissible']:
            others = [self.load(t, f'seed{s}') for s in range(1, self.seeds + 1)]
            row.update(stability_row([compare(ref, o, ref.theta['validation'], o.theta['validation']) for o in others]))
        return row, ref

    def rederive(self, t, split):
        return self.load(t, f'rederive_{split}')


def cosine(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def match(beta_ref, beta_other):
    # Hungarian matching of topics on beta cosine; returns the other topic index for each reference topic
    sim = cosine(beta_ref, beta_other)
    rows, cols = linear_sum_assignment(-sim)
    return cols[np.argsort(rows)], sim[rows, cols][np.argsort(rows)]


def top_jaccard(a, b, n=10):
    a, b = set(np.argsort(-a)[:n]), set(np.argsort(-b)[:n])
    return len(a & b) / len(a | b)


def compare(ref, other, theta_ref, theta_other):
    cols, cos = match(ref.beta, other.beta)
    jac = [top_jaccard(ref.beta[t], other.beta[c]) for t, c in enumerate(cols)]
    corr = [pearsonr(theta_ref[:, t], theta_other[:, c])[0] for t, c in enumerate(cols)]
    return cos, np.array(jac), np.array(corr)


def boot_one(x_train, x_val, t, b, ref, theta_ref):
    quiet_matmul()
    idx = np.random.default_rng(b).integers(0, x_train.shape[0], x_train.shape[0])
    m = LDAModel(t, seed=b).fit(x_train[idx])
    return compare(ref, m, theta_ref, m.theta(x_val))


def admissible(model, theta_val):
    sim = cosine(model.beta, model.beta)
    np.fill_diagonal(sim, 0)
    return {'min_mean_theta': round(float(theta_val.mean(0).min()), 4), 'max_topic_cosine': round(float(sim.max()), 3),
            'admissible': bool(theta_val.mean(0).min() >= 0.01 and sim.max() <= 0.8)}


def stability_row(res):
    cos, jac, corr = (np.array([r[i] for r in res]).mean(0) for i in range(3))
    return {'topic_cosine': [round(float(v), 3) for v in cos], 'topic_top10_jaccard': [round(float(v), 3) for v in jac],
                'topic_theta_corr': [round(float(v), 3) for v in corr], 'mean_stability': round(float(cos.mean()), 3),
                'share_stable': round(float((cos >= 0.8).mean()), 3),
            'accepted': bool((cos >= 0.8).mean() >= 0.8 and cos.min() >= 0.6)}


def choose_t(provider, fixed=None):
    # fixed: score this T instead of choosing one (post hoc checks only); it must be admissible
    rows, models = {}, {}
    for t in ([fixed] if fixed else T_RANGE):
        rows[t], models[t] = provider.stability(t)
        print(f'T={t}: {rows[t].get("mean_stability", "inadmissible")}', flush=True)
    ok = {t: r['mean_stability'] for t, r in rows.items() if r['admissible']}
    if not ok:
        return None, rows, None
    if fixed:
        return fixed, rows, models[fixed]
    best = max(ok.values())
    t = min(t for t, v in ok.items() if v >= best - 0.02)
    return t, rows, models[t]


def replication(provider, ref, t, split):
    re = provider.rederive(t, split)
    cos, jac, corr = compare(ref, re, ref.theta[split], re.theta[split])
    return {'topic_cosine': [round(float(v), 3) for v in cos], 'topic_top10_jaccard': [round(float(v), 3) for v in jac],
            'theta_corr_applied_vs_rederived': [round(float(v), 3) for v in corr],
            'share_replicated': round(float((cos >= 0.7).mean()), 3), 'accepted': bool((cos >= 0.7).mean() >= 0.8)}


def npmi(top, xb):
    p = xb.mean(0)
    vals = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            pij = (xb[:, top[i]] & xb[:, top[j]]).mean()
            vals.append(-1.0 if pij == 0 else np.log(pij / (p[top[i]] * p[top[j]])) / -np.log(pij))
    return float(np.mean(vals))


def marker_hypotheses(lift, index):
    hyp = {}
    for h, markers in MARKERS.items():
        cols = [index[m] for m in markers if m in index]
        if not cols:
            # e.g. notes-only input (A4): the marker sets contain no note concepts
            hyp[h] = {'markers_used': 0, 'recovered': None}
            continue
        l2 = np.log2(lift[:, cols])
        best = int(l2.mean(1).argmax())
        hyp[h] = {'markers_used': len(cols), 'best_topic': best, 'mean_log2_lift': round(float(l2[best].mean()), 3),
                  'share_markers_ge_1.5x': round(float((l2[best] >= np.log2(1.5)).mean()), 3),
                  'recovered': bool((l2[best] >= np.log2(1.5)).mean() >= 0.5)}
    return hyp


def notes_only(x, vocab):
    # Modality ablation A4: the note-concept columns, selected as in hpc/export_bundle.py
    cols = [i for i, v in enumerate(vocab) if v.startswith('note:')]
    return {s: m[:, cols] for s, m in x.items()}, [vocab[i] for i in cols]


def coherence(model, x, vocab, names, coh_train):
    xt = x['train']
    freq = np.asarray(xt.sum(0)).ravel()
    p = freq / freq.sum()
    lift = model.beta / p
    xb = x['validation'].toarray().astype(bool)
    topics = {}
    for t in range(model.t):
        rel = LAMBDA * np.log(model.beta[t]) + (1 - LAMBDA) * np.log(lift[t])
        order = [j for j in np.argsort(-rel) if freq[j] >= 10][:15]
        topics[t] = {'npmi_top10': round(npmi(list(np.argsort(-model.beta[t])[:10]), xb), 3),
                     'tokens': [{'token': vocab[j], 'label': names[vocab[j]], 'beta': round(float(model.beta[t, j]), 4),
                                 'lift': round(float(lift[t, j]), 2)} for j in order]}
    index = {v: i for i, v in enumerate(vocab)}
    hyp = marker_hypotheses(lift, index)
    theta = model.theta['train']
    frailty = [index[m] for m in MARKERS['advanced_frailty'] if m in index]
    covars = {'token_count': np.asarray(xt.sum(1)).ravel(), 'adrd_principal': coh_train.adrd_principal.values.astype(float)}
    if frailty:
        covars['frailty_markers'] = np.asarray(xt[:, frailty].sum(1)).ravel()
    covars.update({c: coh_train[c].values.astype(float) for c in coh_train.columns
                   if c.startswith('adrd_') and c != 'adrd_principal'})
    corr = {k: [round(float(pearsonr(theta[:, t], v)[0]), 3) for t in range(model.t)] for k, v in covars.items()}
    return {'topics': topics, 'hypotheses': hyp, 'theta_correlations_train': corr}


# ---------- outcomes (0.7)

def harrell_c(time, event, risk):
    # Concordance over comparable pairs: the earlier time had an event
    order = np.argsort(time)
    t, e, r = time[order], event[order].astype(bool), risk[order]
    conc = ties = total = 0.0
    for i in np.where(e)[0]:
        later = t > t[i]
        total += later.sum()
        conc += (r[i] > r[later]).sum()
        ties += (r[i] == r[later]).sum()
    return float((conc + 0.5 * ties) / total)


def survival(coh):
    dd = coh.days_to_death.values.astype(float)
    event = (~np.isnan(dd)) & (dd <= 365)
    return np.where(event, np.maximum(dd, 0.5), 365.0), event


def base_cov(coh):
    return np.column_stack([coh.age.values.astype(float), (coh.gender == 'F').values.astype(float)])


def ratio_ci(fit, names, offset=0):
    # exp(coefficient) with 95% CI for the representation covariates (they come first, after any intercept)
    ci = fit.conf_int()
    return {n: [round(float(np.exp(fit.params[offset + i])), 3), round(float(np.exp(ci[offset + i, 0])), 3),
                round(float(np.exp(ci[offset + i, 1])), 3)] for i, n in enumerate(names)}


def discrimination(feat, cohs, names, preds=None):
    # feat / cohs: dicts with 'dev', 'test', 'temporal_test'; models fitted on dev, evaluated on held-out splits.
    # preds: optional list that receives per-patient scores on the held-out splits, for paired bootstrap comparison (0.10)
    out = {'covariates': names}
    t_dev, e_dev = survival(cohs['dev'])
    full = {s: np.column_stack([feat[s], base_cov(cohs[s])]) for s in feat}
    base = {s: base_cov(cohs[s]) for s in feat}
    try:
        f = PHReg(t_dev, full['dev'], status=e_dev.astype(int)).fit()
        b = PHReg(t_dev, base['dev'], status=e_dev.astype(int)).fit()
        out['death_1y'] = {'hazard_ratio_dev': ratio_ci(f, names)}
        for s in ['test', 'temporal_test']:
            t, e = survival(cohs[s])
            r_full, r_base = full[s] @ f.params, base[s] @ b.params
            c_full, c_base = harrell_c(t, e, r_full), harrell_c(t, e, r_base)
            out['death_1y'][s] = {'c_age_sex': round(c_base, 4), 'c_with_representation': round(c_full, 4),
                                  'gain': round(c_full - c_base, 4)}
            if preds is not None:
                preds.append(pd.DataFrame({'subject_id': cohs[s].index.values, 'split': s, 'outcome': 'death_1y',
                                           'score_full': r_full, 'score_base': r_base, 'time': t, 'event': e.astype(int)}))
    except Exception as ex:
        out['death_1y'] = {'error': type(ex).__name__}
    for outcome, col, survivors in [('in_hospital_death', 'hospital_expire_flag', False), ('readmit_30d', 'readmit_30d', True)]:
        keep = {s: (cohs[s].hospital_expire_flag.values == 0) if survivors else np.ones(len(cohs[s]), bool) for s in feat}
        y = {s: cohs[s][col].values.astype(int)[keep[s]] for s in feat}
        try:
            add1 = lambda m: np.column_stack([np.ones(len(m)), m])
            f = Logit(y['dev'], add1(full['dev'][keep['dev']])).fit(disp=0)
            b = Logit(y['dev'], add1(base['dev'][keep['dev']])).fit(disp=0)
            res = {'odds_ratio_dev': ratio_ci(f, names, offset=1)}
            for s in ['test', 'temporal_test']:
                if min(y[s].sum(), len(y[s]) - y[s].sum()) < 10:
                    res[s] = 'fewer than 10 events'
                    continue
                p_full, p_base = f.predict(add1(full[s][keep[s]])), b.predict(add1(base[s][keep[s]]))
                a_full, a_base = roc_auc_score(y[s], p_full), roc_auc_score(y[s], p_base)
                # AUPRC: descriptive only (added 2026-11-09, spec change log); a random score's AUPRC is the event rate
                res[s] = {'auroc_age_sex': round(a_base, 4), 'auroc_with_representation': round(a_full, 4),
                          'gain': round(a_full - a_base, 4), 'event_rate': round(float(y[s].mean()), 4),
                          'auprc_age_sex': round(float(average_precision_score(y[s], p_base)), 4),
                          'auprc_with_representation': round(float(average_precision_score(y[s], p_full)), 4)}
                if preds is not None:
                    preds.append(pd.DataFrame({'subject_id': cohs[s].index.values[keep[s]], 'split': s, 'outcome': outcome,
                                               'score_full': p_full, 'score_base': p_base, 'event': y[s]}))
            out[outcome] = res
        except Exception as ex:
            out[outcome] = {'error': type(ex).__name__}
    return out


def theta_features(theta, ref):
    # All topics but the reference, per 10 percentage points
    return np.delete(theta, ref, axis=1) * 10


def icd_subtype(coh):
    # F02 / 294.1x ("dementia in other diseases") accompany an etiology code, so they count only without one
    flags = coh[[f'adrd_{s}' for s in ETIOLOGY]].values.astype(bool)
    n = flags.sum(1)
    other = coh.adrd_other_specified.values.astype(bool)
    return np.where(n == 1, np.array(ETIOLOGY)[flags.argmax(1)],
                    np.where(n > 1, 'mixed', np.where(other, 'other_specified', 'unspecified')))


def aj_by_dominant(theta, coh):
    alive = coh.hospital_expire_flag.values == 0
    dom = theta.argmax(1)[alive]
    tr = coh.days_to_readmission.values.astype(float)[alive]
    td = coh.days_to_death.values.astype(float)[alive]
    tr, td = np.where(np.isnan(tr), np.inf, tr), np.where(np.isnan(td), np.inf, td)
    t_event = np.fmin(tr, td)
    cause = np.where(t_event > 30, 0, np.where(t_event == tr, 1, 2))
    t_event = np.minimum(t_event, 30.0)
    out = {}
    for c in np.unique(dom):
        m = dom == c
        ev = ((cause == 1) & m).sum()
        out[int(c)] = {'patients': small(m.sum()),
                       'cif_30d': round(float(aalen_johansen(t_event[m], cause[m], 30)), 4) if min(ev, m.sum() - ev) >= 10 else None}
    return out


# ---------- confounding (0.8)

def confounding(theta, x, coh):
    n_tokens = np.asarray(x.sum(1)).ravel()
    age_band = (coh.age.values // 5) * 5
    out = {}
    for t in range(theta.shape[1]):
        era = eta_squared(theta[:, t], coh.icd_version.values)
        rad = eta_squared(theta[:, t], coh.has_radiology.values)
        out[t] = {'era_eta2': round(era, 4), 'era_flag': 'red' if era >= 0.14 else 'report' if era >= 0.06 else 'none',
                  'density_spearman': round(float(spearmanr(theta[:, t], n_tokens)[0]), 3),
                  'age_band_eta2': round(eta_squared(theta[:, t], age_band), 4),
                  'sex_eta2': round(eta_squared(theta[:, t], coh.gender.values), 4),
                  'radiology_eta2': round(rad, 4)}
        out[t]['density_flag'] = bool(abs(out[t]['density_spearman']) >= 0.5)
    return out


def main():
    home = os.path.expanduser('~/data/mimic')
    parser = argparse.ArgumentParser(description='VIGNETTE topic harness (spec Amendment 1)')
    parser.add_argument('--model', type=str, default='lda', choices=['lda', 'runs'])
    parser.add_argument('--runs_dir', type=str, help='--model runs: local copy of the cluster runs')
    parser.add_argument('--config', type=str, help='--model runs: configuration name, e.g. P or A1')
    parser.add_argument('--out_dir', type=str, default=f'{home}/derived/vignette_abnlab')
    parser.add_argument('--notes_only', action='store_true', help='use only the note-concept columns of --out_dir (A4)')
    parser.add_argument('--mimic_dir', type=str, default=f'{home}/mimic-iv/2.2')
    parser.add_argument('--maps', type=str, default=f'{home}/maps')
    parser.add_argument('--result', type=str, required=True, help='report.json path')
    parser.add_argument('--theta_out', type=str, help='optional parquet of clr(theta) for the secondary cluster analysis')
    parser.add_argument('--predictions_out', type=str,
                        help='optional parquet of held-out outcome scores, for the paired bootstrap (compare_methods.py)')
    parser.add_argument('--t', type=int, choices=T_RANGE, help='score this T instead of choosing one (post hoc checks)')
    parser.add_argument('--n_boot', type=int, default=100)
    parser.add_argument('--n_jobs', type=int, default=-1)
    args = parser.parse_args()
    hosp = os.path.join(args.mimic_dir, 'hosp')

    coh, x, ids, vocab, groups = load_outputs(args.out_dir)
    coh = load_mimic(coh, hosp)
    names = token_labels(vocab, groups, args.maps, hosp)
    if args.notes_only:
        x, vocab = notes_only(x, vocab)
    if args.model == 'runs':
        if not args.runs_dir or not args.config:
            parser.error('--model runs needs --runs_dir and --config')
        provider = RunsProvider(args.runs_dir, args.config, ids, vocab)
        report = {'model': f'runs:{args.config}', 'input': args.out_dir, 'notes_only': args.notes_only,
                  'runs_dir': args.runs_dir, 'stability_seeds': provider.seeds}
    else:
        provider = LDAProvider(x, args.n_boot, args.n_jobs)
        report = {'model': args.model, 'input': args.out_dir, 'n_boot': args.n_boot}

    preds = {'representation': [], 'icd_subtype': []}
    t, report['t_selection'], model = choose_t(provider, args.t)
    report['t'] = t
    if args.t:
        report['t_fixed'] = True
    if t is None:
        report['error'] = 'no admissible T'
    else:
        report['stability'] = report['t_selection'][t]
        report['replication'] = {s: replication(provider, model, t, s) for s in ['test', 'temporal_test']}
        report['coherence'] = coherence(model, x, vocab, names, coh.loc[ids['train']])
        theta = {s: model.theta[s] for s in SPLITS}
        dev_ids = np.concatenate([ids['train'], ids['validation']])
        theta['dev'] = np.vstack([theta['train'], theta['validation']])
        ref = int(theta['dev'].mean(0).argmax())
        cohs = {'dev': coh.loc[dev_ids], 'test': coh.loc[ids['test']], 'temporal_test': coh.loc[ids['temporal_test']]}
        report['mean_theta_dev'] = [round(float(v), 4) for v in theta['dev'].mean(0)]
        report['outcomes'] = discrimination({s: theta_features(theta[s], ref) for s in cohs}, cohs,
                                            [f'topic_{i}' for i in range(t) if i != ref], preds['representation'])
        report['outcomes']['reference_topic'] = ref
        report['outcomes']['readmission_aj_by_dominant_topic'] = {s: aj_by_dominant(theta[s], cohs[s])
                                                                  for s in ['test', 'temporal_test']}
        report['confounding_dev'] = confounding(theta['dev'], vstack([x['train'], x['validation']]).tocsr(), cohs['dev'])
        if args.theta_out:
            rows = np.vstack([theta[s] for s in SPLITS])
            clr = np.log(rows + 1e-6) - np.log(rows + 1e-6).mean(1, keepdims=True)
            df = pd.DataFrame(clr, columns=[f'z_{i}' for i in range(t)])
            df.insert(0, 'subject_id', np.concatenate([ids[s] for s in SPLITS]))
            duckdb.register('clr', df)
            duckdb.sql(f"COPY clr TO '{args.theta_out}' (FORMAT parquet)")

    # ICD-subtype comparator (0.9): the same outcome comparison with subtype indicators
    sub = {s: icd_subtype(c) for s, c in (('dev', coh.loc[np.concatenate([ids['train'], ids['validation']])]),
                                           ('test', coh.loc[ids['test']]), ('temporal_test', coh.loc[ids['temporal_test']]))}
    # Groups with fewer than 10 development patients cannot be estimated; merge them into other_specified
    rare = [l for l, n in pd.Series(sub['dev']).value_counts().items() if n < 10]
    sub = {s: np.where(np.isin(v, rare), 'other_specified', v) for s, v in sub.items()}
    levels = pd.Series(sub['dev']).value_counts()
    others = [l for l in levels.index if l != levels.index[0]]
    cohs = {'dev': coh.loc[np.concatenate([ids['train'], ids['validation']])], 'test': coh.loc[ids['test']],
            'temporal_test': coh.loc[ids['temporal_test']]}
    feats = {s: np.column_stack([(sub[s] == l).astype(float) for l in others]) for s in sub}
    report['icd_subtype_comparator'] = {'groups_dev': {l: small(n) for l, n in levels.items()}, 'reference': levels.index[0],
                                        'outcomes': discrimination(feats, cohs, others, preds['icd_subtype'])}
    if args.predictions_out:
        # Patient-level scores for compare_methods.py; stays local like every other derived file
        df = pd.concat([d.assign(model=m) for m, parts in preds.items() for d in parts], ignore_index=True)
        duckdb.register('preds', df)
        duckdb.sql(f"COPY preds TO '{args.predictions_out}' (FORMAT parquet)")
    os.makedirs(os.path.dirname(os.path.abspath(args.result)), exist_ok=True)
    with open(args.result, 'w') as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(f'T={t}; report written to {args.result}')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)
        print('ERROR', type(e).__name__, ' '.join(f'{os.path.basename(f.filename)}:{f.lineno}' for f in tb[-3:]))
        sys.exit(1)
