"""
Score a subphenotyping method against the frozen evaluation spec.
"""
import argparse
import json
import os
import pickle
import sys
import traceback
import warnings
from itertools import combinations

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from scipy.sparse import vstack
from scipy.stats import chi2, chi2_contingency, fisher_exact, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff
from statsmodels.discrete.discrete_model import Logit
from statsmodels.stats.multitest import multipletests

SPLITS = ['train', 'validation', 'test', 'temporal_test']
K_RANGE = range(2, 9)
MIN_SHARE = 0.05
MAX_DIM = 50
MARKERS = {
    'cardiometabolic_vascular': ['phe:401', 'phe:250', 'phe:272', 'phe:411', 'phe:427', 'phe:428', 'phe:433', 'phe:585',
                                 'rx:atorvastatin', 'rx:simvastatin', 'rx:lisinopril', 'rx:metoprolol', 'rx:aspirin',
                                 'rx:clopidogrel', 'rx:apixaban', 'rx:warfarin', 'rx:insulin', 'rx:metformin',
                                 'adrd_vascular'],
    'neuropsychiatric': ['phe:295', 'phe:296', 'phe:300', 'phe:332', 'rx:quetiapine', 'rx:olanzapine', 'rx:risperidone',
                         'rx:haloperidol', 'rx:sertraline', 'rx:citalopram', 'rx:escitalopram', 'rx:trazodone',
                         'rx:lorazepam', 'adrd_lewy_body', 'adrd_frontotemporal'],
    'advanced_frailty': ['hfrs:falls', 'hfrs:R63', 'hfrs:Z74', 'hfrs:Z75', 'hfrs:Z91', 'hfrs:Z93', 'hfrs:Z99', 'goc:dnr',
                         'goc:palliative', 'phe:707', 'phe:260'],
    'acute_delirium': ['dx:delirium', 'phe:599', 'phe:038', 'phe:994', 'phe:276', 'phe:348', 'rx:haloperidol'],
}


def quiet_matmul():
    # numpy 2.x with Apple Accelerate warns spuriously on valid matrix products
    warnings.filterwarnings('ignore', message='.*encountered in matmul', category=RuntimeWarning)


quiet_matmul()


def small(n, k=10):
    n = int(n)
    return n if n == 0 or n >= k else f'<{k}'


def rate(events, n):
    # A rate is shown only if neither the events nor the non-events are fewer than 10
    events, n = int(events), int(n)
    ok = min(events, n - events) >= 10 or events == 0
    return {'n': small(n), 'events': small(events), 'rate': round(events / n, 4) if ok and n else None}


def cramers_v(a, b):
    table = pd.crosstab(a, b)
    if min(table.shape) < 2:
        return 0.0
    return float(np.sqrt(chi2_contingency(table, correction=False)[0] / (table.values.sum() * (min(table.shape) - 1))))


def eta_squared(values, labels):
    values, labels = np.asarray(values, float), np.asarray(labels)
    grand = values.mean()
    between = sum((labels == k).sum() * (values[labels == k].mean() - grand) ** 2 for k in np.unique(labels))
    return float(between / ((values - grand) ** 2).sum())


# ---------- inputs

def load_outputs(out_dir):
    coh = duckdb.sql(f"SELECT * FROM '{out_dir}/cohort.parquet'").df().set_index('subject_id')
    x, ids = {}, {}
    for split in SPLITS:
        with open(f'{out_dir}/{split}_csr.pkl', 'rb') as f:
            x[split] = pickle.load(f)[0].tocsr()
        with open(f'{out_dir}/{split}_ids.pkl', 'rb') as f:
            ids[split] = np.asarray(pickle.load(f))
    with open(f'{out_dir}/vocab.json') as f:
        vocab = json.load(f)
    with open(f'{out_dir}/vocab_groups.json') as f:
        groups = json.load(f)
    rad = set(duckdb.sql(f"SELECT DISTINCT hadm_id FROM '{out_dir}/radiology_sections.parquet'").df().hadm_id)
    coh['has_radiology'] = coh.hadm_id.isin(rad)
    return coh, x, ids, vocab, groups


def load_mimic(coh, hosp):
    src = lambda f: f"read_csv('{hosp}/{f}', header=true, all_varchar=true)"
    con = duckdb.connect()
    con.register('c', coh.reset_index()[['subject_id', 'hadm_id', 'dischtime']])
    df = con.execute(f"""
        SELECT c.subject_id,
               date_diff('day', CAST(c.dischtime AS DATE), CAST(p.dod AS DATE)) AS days_to_death,
               (SELECT min(date_diff('hour', c.dischtime, CAST(a.admittime AS TIMESTAMP))) / 24.0
                FROM {src('admissions.csv.gz')} a
                WHERE CAST(a.subject_id AS BIGINT) = c.subject_id AND CAST(a.admittime AS TIMESTAMP) > c.dischtime
               ) AS days_to_readmission,
               (SELECT max(CAST(d.icd_version AS INT)) FROM {src('diagnoses_icd.csv.gz')} d
                WHERE CAST(d.hadm_id AS BIGINT) = c.hadm_id) AS icd_version
        FROM c LEFT JOIN {src('patients.csv.gz')} p ON CAST(p.subject_id AS BIGINT) = c.subject_id""").df()
    return coh.join(df.set_index('subject_id'))


def load_method(path, ids):
    df = duckdb.sql(f"SELECT * FROM '{path}'").df().set_index('subject_id')
    zcols = [c for c in df.columns if c.startswith('z_')]
    if zcols:
        return 'embedding', {s: df.loc[ids[s], zcols].values.astype(float) for s in SPLITS}
    return 'assignment', {s: df.loc[ids[s], 'cluster'].values.astype(int) for s in SPLITS}


def token_labels(vocab, groups, maps, hosp):
    phe = pd.read_csv(f'{maps}/phecode_definitions1.2.csv', dtype=str).set_index('phecode').phenotype
    hfrs = pd.read_csv(f'{maps}/hfrs_gilbert2018_tableA2.csv', dtype=str).set_index('icd10_category').description
    labs = duckdb.sql(f"SELECT CAST(itemid AS INT) itemid, label, fluid FROM read_csv('{hosp}/d_labitems.csv.gz')").df()
    labs = {r.itemid: f'{r.label} ({r.fluid})' for r in labs.itertuples()}
    fixed = {'goc:dnr': 'Do not resuscitate', 'goc:palliative': 'Palliative care', 'hfrs:falls': 'Falls (W00-W19)',
             'dx:delirium': 'Delirium'}
    # UMLS preferred names written by note_concepts.py
    path = f'{maps}/umls_subset/names.csv'
    umls = pd.read_csv(path, dtype=str).set_index('cui').name.fillna('') if os.path.exists(path) else pd.Series(dtype=str)

    def one(t):
        kind, code = t.split(':', 1)
        if t in fixed:
            return fixed[t]
        if kind == 'phe':
            return phe.get(code, code)
        if kind == 'hfrs':
            return hfrs.get(code, code)
        if kind == 'lab':
            item, z = code.split('_', 1)
            return f'{labs.get(int(item), item)} z-bin {z}'
        if kind == 'note':
            return f'{umls.get(code) or code} (note)'
        return code

    return {t: (one(groups[t][0]) + f' (+{len(groups[t]) - 1})' if t in groups else one(t)) for t in vocab}


# ---------- clustering

class Clusterer:
    # Gaussian mixture (primary) or k-means (sensitivity analysis) on standardised embeddings
    def __init__(self, k, seed=0, algo='gmm'):
        self.k, self.seed, self.algo = k, seed, algo

    def fit(self, z):
        self.mu, self.sd = z.mean(0), z.std(0) + 1e-8
        z = (z - self.mu) / self.sd
        self.pca = PCA(MAX_DIM, random_state=self.seed).fit(z) if z.shape[1] > MAX_DIM else None
        z = self.pca.transform(z) if self.pca else z
        self.model = (KMeans(self.k, n_init=10, random_state=self.seed) if self.algo == 'kmeans' else
                      GaussianMixture(self.k, covariance_type='full', n_init=10, random_state=self.seed)).fit(z)
        return self

    def predict(self, z):
        z = (z - self.mu) / self.sd
        return self.model.predict(self.pca.transform(z) if self.pca else z)


class LatentClass:
    # Latent class analysis: a mixture of independent Bernoullis on the binary token matrix, fitted by EM
    def __init__(self, k, seed=0, n_init=10, max_iter=200, tol=1e-6):
        self.k, self.seed, self.n_init, self.max_iter, self.tol = k, seed, n_init, max_iter, tol

    def _log_joint(self, x):
        return x @ np.log(self.p).T + (1 - x) @ np.log(1 - self.p).T + np.log(self.w)

    def fit(self, x):
        rng = np.random.default_rng(self.seed)
        best = -np.inf
        for _ in range(self.n_init):
            resp = rng.dirichlet(np.ones(self.k), len(x))
            prev = -np.inf
            for _ in range(self.max_iter):
                nk = resp.sum(0) + 1e-10
                self.w, self.p = nk / len(x), np.clip((resp.T @ x) / nk[:, None], 1e-4, 1 - 1e-4)
                lj = self._log_joint(x)
                m = lj.max(1, keepdims=True)
                ll = float((m.ravel() + np.log(np.exp(lj - m).sum(1))).sum())
                resp = np.exp(lj - m)
                resp /= resp.sum(1, keepdims=True)
                if ll - prev < self.tol * abs(ll):
                    break
                prev = ll
            if ll > best:
                best, params = ll, (self.w.copy(), self.p.copy())
        self.w, self.p = params
        self.loglik = best
        return self

    def predict(self, x):
        return self._log_joint(x).argmax(1)


def make_clusterer(algo, k, seed=0):
    return LatentClass(k, seed) if algo == 'lca' else Clusterer(k, seed, algo)


def jaccard_match(ref, other):
    # For each reference cluster, the best Jaccard overlap with any cluster of the other solution
    out = []
    for c in np.unique(ref):
        a = ref == c
        out.append(max((a & (other == d)).sum() / (a | (other == d)).sum() for d in np.unique(other)))
    return np.array(out)


def bootstrap_one(z_train, z_val, k, b, algo='gmm'):
    quiet_matmul()
    rng = np.random.default_rng(b)
    idx = rng.integers(0, len(z_train), len(z_train))
    return make_clusterer(algo, k, seed=b).fit(z_train[idx]).predict(z_val)


def stability(z_train, z_val, k, ref_val, n_boot, n_jobs, algo='gmm'):
    boots = Parallel(n_jobs=n_jobs)(delayed(bootstrap_one)(z_train, z_val, k, b + 1, algo) for b in range(n_boot))
    jac = np.array([jaccard_match(ref_val, b) for b in boots]).mean(0)
    return {'cluster_jaccard': [round(float(j), 3) for j in jac], 'median_jaccard': round(float(np.median(jac)), 3),
            'min_jaccard': round(float(jac.min()), 3),
            'mean_ari': round(float(np.mean([adjusted_rand_score(ref_val, b) for b in boots])), 3),
            'accepted': bool(jac.min() >= 0.6 and np.median(jac) >= 0.75)}


def choose_k(z, n_boot, n_jobs, algo='gmm'):
    rows = {}
    for k in K_RANGE:
        model = make_clusterer(algo, k).fit(z['train'])
        val = model.predict(z['validation'])
        shares = np.bincount(val, minlength=k) / len(val)
        row = {'admissible': bool(shares.min() >= MIN_SHARE), 'min_share': round(float(shares.min()), 3)}
        if row['admissible']:
            row.update(stability(z['train'], z['validation'], k, val, n_boot, n_jobs, algo))
        rows[k] = row
        print(f'K={k}: {row.get("min_jaccard", "inadmissible")}', flush=True)
    ok = {k: r['min_jaccard'] for k, r in rows.items() if r['admissible']}
    if not ok:
        return None, rows
    best = max(ok.values())
    return min(k for k, v in ok.items() if v >= best - 0.02), rows


# ---------- replication

def prediction_strength(applied, rederived):
    out = []
    for c in np.unique(rederived):
        members = applied[rederived == c]
        n = len(members)
        if n < 2:
            continue
        same = sum(m * (m - 1) / 2 for m in np.bincount(members))
        out.append(same / (n * (n - 1) / 2))
    return float(min(out))


def profiles(x, labels, k):
    return np.vstack([np.asarray(x[labels == c].mean(0)).ravel() for c in range(k)])


def replication(z, x, ref, k, split, algo='gmm'):
    applied = ref['model'].predict(z[split])
    rederived = make_clusterer(algo, k).fit(z[split]).predict(z[split])
    p_train, p_split = profiles(x['train'], ref['train'], k), profiles(x[split], rederived, k)
    rho = np.array([[spearmanr(a, b)[0] for b in p_split] for a in p_train])
    rows, cols = linear_sum_assignment(-rho)
    train_share = np.bincount(ref['train'], minlength=k) / len(ref['train'])
    split_counts = np.bincount(applied, minlength=k)
    ps = prediction_strength(applied, rederived)
    return {'prediction_strength': round(ps, 3), 'accepted': bool(ps >= 0.6),
            'profile_spearman': {int(r): round(float(rho[r, c]), 3) for r, c in zip(rows, cols)},
            'share_train': [round(float(s), 3) for s in train_share],
            'patients_applied': [small(n) for n in split_counts]}, applied


# ---------- coherence

def enrichment(x, labels, k, vocab, names, top=15):
    out = {}
    counts = np.vstack([np.asarray(x[labels == c].sum(0)).ravel() for c in range(k)])
    sizes = np.bincount(labels, minlength=k)
    total, n = counts.sum(0), len(labels)
    tests = []
    for c in range(k):
        for j in np.where(counts[c] >= 10)[0]:
            a, b = counts[c, j], total[j] - counts[c, j]
            p = fisher_exact([[a, sizes[c] - a], [b, n - sizes[c] - b]])[1]
            lr = np.log2(((a + 0.5) / (sizes[c] + 1)) / ((b + 0.5) / (n - sizes[c] + 1)))
            tests.append((c, j, lr, p))
    q = multipletests([t[3] for t in tests], method='fdr_bh')[1] if tests else []
    for c in range(k):
        rows = sorted([(t, qq) for t, qq in zip(tests, q) if t[0] == c and qq < 0.05 and t[2] > 0], key=lambda r: -r[0][2])
        out[c] = [{'token': vocab[t[1]], 'label': names[vocab[t[1]]], 'prevalence': round(counts[c, t[1]] / sizes[c], 3),
                   'log2_ratio': round(float(t[2]), 2), 'q': float(f'{qq:.2g}')} for t, qq in rows[:top]]
    return out


def marker_scores(x, labels, k, vocab, coh_split):
    index = {t: i for i, t in enumerate(vocab)}
    out = {}
    for hyp, markers in MARKERS.items():
        cols = []
        for m in markers:
            if m in index:
                cols.append(np.asarray(x[:, index[m]].todense()).ravel())
            elif m in coh_split:
                cols.append(coh_split[m].values.astype(float))
        mat = np.vstack(cols).T
        ratios = []
        for c in range(k):
            inside, outside = mat[labels == c], mat[labels != c]
            ratios.append(np.log2((inside.sum(0) + 0.5) / (len(inside) + 1)) - np.log2((outside.sum(0) + 0.5) / (len(outside) + 1)))
        ratios = np.array(ratios)
        best = int(ratios.mean(1).argmax())
        out[hyp] = {'markers_used': len(cols), 'best_cluster': best, 'mean_log2_ratio': round(float(ratios[best].mean()), 3),
                    'share_markers_ge_1.5x': round(float((ratios[best] >= np.log2(1.5)).mean()), 3),
                    'recovered': bool((ratios[best] >= np.log2(1.5)).mean() >= 0.5)}
    return out


def mild_profile(x, labels, k, vocab, coh_split):
    frailty = [vocab.index(t) for t in MARKERS['advanced_frailty'] if t in vocab]
    n_tokens = np.asarray(x.sum(1)).ravel()
    n_frail = np.asarray(x[:, frailty].sum(1)).ravel()
    principal = coh_split.adrd_principal.values.astype(bool)
    return {c: {'median_tokens': float(np.median(n_tokens[labels == c])),
                'mean_frailty_markers': round(float(n_frail[labels == c].mean()), 3),
                'adrd_principal': rate(principal[labels == c].sum(), (labels == c).sum())} for c in range(k)}


def adrd_flags(labels, coh_split):
    out = {}
    for col in [c for c in coh_split.columns if c.startswith('adrd_') and c != 'adrd_principal']:
        v = coh_split[col].values.astype(bool)
        out[col] = {'cramers_v': round(cramers_v(labels, v), 3),
                    'by_cluster': {int(c): rate(v[labels == c].sum(), (labels == c).sum()) for c in np.unique(labels)}}
    return out


# ---------- outcomes

def design(labels, coh_split, ref):
    k = np.unique(labels)
    dummies = np.column_stack([(labels == c).astype(float) for c in k if c != ref])
    base = np.column_stack([coh_split.age.values.astype(float), (coh_split.gender == 'F').values.astype(float)])
    return np.column_stack([dummies, base]), base, [int(c) for c in k if c != ref]


def logit_block(y, labels, coh_split, ref):
    full, base, names = design(labels, coh_split, ref)
    small_cells = [int(c) for c in np.unique(labels) if min(y[labels == c].sum(), (1 - y[labels == c]).sum()) < 10]
    try:
        f = Logit(y, np.column_stack([np.ones(len(y)), full])).fit(disp=0)
        r = Logit(y, np.column_stack([np.ones(len(y)), base])).fit(disp=0)
    except Exception as e:
        return {'error': type(e).__name__}
    ci = f.conf_int()
    lr = 2 * (f.llf - r.llf)
    return {'reference_cluster': int(ref),
            'odds_ratio': {c: [round(float(np.exp(f.params[i + 1])), 3), round(float(np.exp(ci[i + 1, 0])), 3),
                               round(float(np.exp(ci[i + 1, 1])), 3)] for i, c in enumerate(names) if c not in small_cells},
            'clusters_with_fewer_than_10_events': small_cells,
            'lr_chi2': round(float(lr), 2), 'lr_df': len(names), 'lr_p': float(f'{chi2.sf(lr, len(names)):.3g}')}


def aalen_johansen(t_event, cause, horizon):
    # Cumulative incidence of cause 1 with cause 2 competing; observations without an event by the horizon are censored
    order = np.argsort(t_event)
    t, c = t_event[order], cause[order]
    surv, cif, at_risk = 1.0, 0.0, len(t)
    for time in np.unique(t[(c > 0) & (t <= horizon)]):
        here = t == time
        d1, d = ((c == 1) & here).sum(), ((c > 0) & here).sum()
        at = (t >= time).sum()
        cif += surv * d1 / at
        surv *= 1 - d / at
    return cif


def outcomes(labels, coh_split):
    ref = int(np.bincount(labels).argmax())
    out = {'reference_cluster': ref}
    # 1-year death from discharge; in-hospital deaths at 0.5 days, follow-up censored at 365 days
    dd = coh_split.days_to_death.values.astype(float)
    event = (~np.isnan(dd)) & (dd <= 365)
    time = np.where(event, np.maximum(dd, 0.5), 365.0)
    km = {}
    for c in np.unique(labels):
        m = labels == c
        sf = SurvfuncRight(time[m], event[m].astype(int))
        km[int(c)] = {}
        for d in [90, 180, 365]:
            deaths = (event[m] & (time[m] <= d)).sum()
            shown = deaths == 0 or min(deaths, m.sum() - deaths) >= 10
            km[int(c)][d] = (round(float(sf.surv_prob[sf.surv_times <= d][-1]), 4) if deaths else 1.0) if shown else None
    lr_stat, lr_p = survdiff(time, event.astype(int), labels)
    full, base, names = design(labels, coh_split, ref)
    try:
        f = PHReg(time, full, status=event.astype(int)).fit()
        r = PHReg(time, base, status=event.astype(int)).fit()
        ci = f.conf_int()
        lr = 2 * (f.llf - r.llf)
        cox = {'hazard_ratio': {c: [round(float(np.exp(f.params[i])), 3), round(float(np.exp(ci[i, 0])), 3),
                                    round(float(np.exp(ci[i, 1])), 3)] for i, c in enumerate(names)},
               'lr_chi2': round(float(lr), 2), 'lr_df': len(names), 'lr_p': float(f'{chi2.sf(lr, len(names)):.3g}')}
    except Exception as e:
        cox = {'error': type(e).__name__}
    out['death_1y'] = {'by_cluster': {int(c): rate(event[labels == c].sum(), (labels == c).sum()) for c in np.unique(labels)},
                       'km_survival': km, 'logrank_chi2': round(float(lr_stat), 2), 'logrank_p': float(f'{lr_p:.3g}'),
                       'cox_age_sex_adjusted': cox}

    died = coh_split.hospital_expire_flag.values.astype(int)
    out['in_hospital_death'] = {'by_cluster': {int(c): rate(died[labels == c].sum(), (labels == c).sum())
                                               for c in np.unique(labels)},
                                'logit_age_sex_adjusted': logit_block(died, labels, coh_split, ref)}

    alive = died == 0
    readmit = coh_split.readmit_30d.values.astype(int)
    out['readmit_30d'] = {'by_cluster': {int(c): rate(readmit[alive & (labels == c)].sum(), (alive & (labels == c)).sum())
                                         for c in np.unique(labels)},
                          'logit_age_sex_adjusted': logit_block(readmit[alive], labels[alive], coh_split[alive], ref)}
    tr = coh_split.days_to_readmission.values.astype(float)[alive]
    td = dd[alive]
    t_event = np.fmin(np.where(np.isnan(tr), np.inf, tr), np.where(np.isnan(td), np.inf, td))
    cause = np.where(t_event > 30, 0, np.where(t_event == np.where(np.isnan(tr), np.inf, tr), 1, 2))
    t_event = np.minimum(t_event, 30.0)
    cif = {}
    for c in np.unique(labels):
        m = labels[alive] == c
        n_events = ((cause == 1) & m).sum()
        cif[int(c)] = round(float(aalen_johansen(t_event[m], cause[m], 30)), 4) if min(n_events, m.sum() - n_events) >= 10 else None
    out['readmit_30d']['aalen_johansen_cif_30d'] = cif
    return out


# ---------- confounding

def confounding(labels, x, coh_split, version):
    n_tokens = np.asarray(x.sum(1)).ravel()
    out = {'era_cramers_v': round(cramers_v(labels, version), 3),
           'data_density_eta2': round(eta_squared(n_tokens, labels), 3),
           'age_eta2': round(eta_squared(coh_split.age.values, labels), 3),
           'sex_cramers_v': round(cramers_v(labels, coh_split.gender.values), 3),
           'radiology_note_cramers_v': round(cramers_v(labels, coh_split.has_radiology.values), 3),
           'by_anchor_year_group': {g: [small(n) for n in np.bincount(labels[coh_split.anchor_year_group.values == g],
                                                                         minlength=labels.max() + 1)]
                                    for g in sorted(coh_split.anchor_year_group.unique())}}
    out['era_flag'] = 'red' if out['era_cramers_v'] >= 0.2 else 'report' if out['era_cramers_v'] >= 0.1 else 'none'
    out['data_density_flag'] = bool(out['data_density_eta2'] >= 0.5)
    return out


# ---------- main

def main():
    home = os.path.expanduser('~/data/mimic')
    parser = argparse.ArgumentParser(description='VIGNETTE evaluation harness')
    parser.add_argument('--method', type=str, required=True, help="parquet with subject_id and z_* or cluster, or 'tokens'")
    parser.add_argument('--clusterer', type=str, default='gmm', choices=['gmm', 'kmeans', 'lca'],
                        help='gmm or kmeans on embeddings, or latent class analysis (use with --method tokens)')
    parser.add_argument('--seed_methods', type=str, nargs='*', default=[], help='same method trained with other seeds')
    parser.add_argument('--out_dir', type=str, default=f'{home}/derived/vignette')
    parser.add_argument('--mimic_dir', type=str, default=f'{home}/mimic-iv/2.2')
    parser.add_argument('--maps', type=str, default=f'{home}/maps')
    parser.add_argument('--result', type=str, required=True, help='report.json path')
    parser.add_argument('--n_boot', type=int, default=100)
    parser.add_argument('--n_jobs', type=int, default=-1)
    args = parser.parse_args()
    hosp = os.path.join(args.mimic_dir, 'hosp')

    coh, x, ids, vocab, groups = load_outputs(args.out_dir)
    coh = load_mimic(coh, hosp)
    names = token_labels(vocab, groups, args.maps, hosp)
    if args.method == 'tokens':
        kind, z = 'embedding', {s: x[s].toarray() for s in SPLITS}
    else:
        kind, z = load_method(args.method, ids)
    report = {'method': os.path.basename(args.method), 'clusterer': args.clusterer, 'kind': kind, 'n_boot': args.n_boot}

    if kind == 'embedding':
        k, report['k_selection'] = choose_k(z, args.n_boot, args.n_jobs, args.clusterer)
        if k is None:
            report['error'] = 'no admissible K'
            json.dump(report, open(args.result, 'w'), indent=2)
            return
        model = make_clusterer(args.clusterer, k).fit(z['train'])
        labels = {s: model.predict(z[s]) for s in SPLITS}
        report['stability'] = report['k_selection'][k]
        if args.seed_methods:
            vals = [labels['validation']]
            for path in args.seed_methods:
                _, zs = load_method(path, ids)
                vals.append(make_clusterer(args.clusterer, k).fit(zs['train']).predict(zs['validation']))
            aris = [adjusted_rand_score(a, b) for a, b in combinations(vals, 2)]
            report['seed_stability'] = {'n_seeds': len(vals), 'mean_ari': round(float(np.mean(aris)), 3),
                                        'range': [round(float(min(aris)), 3), round(float(max(aris)), 3)],
                                        'accepted': bool(np.mean(aris) >= 0.6)}
        ref = {'model': model, 'train': labels['train']}
        report['replication'] = {}
        for split in ['test', 'temporal_test']:
            report['replication'][split], _ = replication(z, x, ref, k, split, args.clusterer)
    else:
        labels = z
        k = int(max(labels[s].max() for s in SPLITS)) + 1
        report['replication'] = 'requires embeddings'
    report['k'] = k

    tr = coh.loc[ids['train']]
    report['cluster_sizes'] = {s: [small(n) for n in np.bincount(labels[s], minlength=k)] for s in SPLITS}
    report['coherence'] = {'top_tokens_train': enrichment(x['train'], labels['train'], k, vocab, names),
                           'hypotheses_train': marker_scores(x['train'], labels['train'], k, vocab, tr),
                           'mild_incidental_train': mild_profile(x['train'], labels['train'], k, vocab, tr),
                           'adrd_flags_train': adrd_flags(labels['train'], tr)}
    report['outcomes'] = {s: outcomes(labels[s], coh.loc[ids[s]]) for s in ['test', 'temporal_test']}
    dev = np.concatenate([labels['train'], labels['validation']])
    dev_ids = np.concatenate([ids['train'], ids['validation']])
    report['confounding_dev'] = confounding(dev, vstack([x['train'], x['validation']]).tocsr(), coh.loc[dev_ids],
                                            coh.loc[dev_ids].icd_version.values)
    os.makedirs(os.path.dirname(os.path.abspath(args.result)), exist_ok=True)
    with open(args.result, 'w') as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(f'K={k}; report written to {args.result}')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        # Only the exception class and code location, never messages that could quote data values
        tb = traceback.extract_tb(e.__traceback__)
        print('ERROR', type(e).__name__, ' '.join(f'{os.path.basename(f.filename)}:{f.lineno}' for f in tb[-3:]))
        sys.exit(1)
