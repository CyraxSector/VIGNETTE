"""
Independently re-derive the ADRD cohort and check it against the output of build_cohort.py.
"""
import argparse
import hashlib
import json
import os
import pickle
import sys

import duckdb
import numpy as np
import pandas as pd

from adrd_codes import SUBTYPES, adrd_subtype

SPLITS = ['train', 'validation', 'test', 'temporal_test']


def small(n, k=10):
    n = int(n)
    return n if n == 0 or n >= k else f'<{k}'


class Report:
    def __init__(self):
        self.rows = []

    def check(self, name, ok, detail='', known_quirk=False):
        status = 'PASS' if ok else ('INFO' if known_quirk else 'FAIL')
        self.rows.append((status, name, detail))

    def finish(self):
        print()
        for status, name, detail in self.rows:
            print(f'{status}  {name}  {detail}')
        n_fail = sum(s == 'FAIL' for s, _, _ in self.rows)
        print(f'\n{sum(s == "PASS" for s, _, _ in self.rows)} passed, {n_fail} failed, '
              f'{sum(s == "INFO" for s, _, _ in self.rows)} known source-data quirks')
        sys.exit(1 if n_fail else 0)


def split_rule(subject_id, seed, val_frac, test_frac):
    u = int(hashlib.sha256(f'{seed}:{int(subject_id)}'.encode()).hexdigest()[:16], 16) / 16 ** 16
    return 'validation' if u < val_frac else 'test' if u < val_frac + test_frac else 'train'


def main():
    home = os.path.expanduser('~/data/mimic')
    parser = argparse.ArgumentParser(description='Verify the VIGNETTE cohort outputs')
    parser.add_argument('--mimic_dir', type=str, default=f'{home}/mimic-iv/2.2')
    parser.add_argument('--note_dir', type=str, default=f'{home}/mimic-iv-note/2.2')
    parser.add_argument('--out_dir', type=str, default=f'{home}/derived/vignette')
    parser.add_argument('--min_age', type=int, default=50)
    parser.add_argument('--temporal_test_groups', type=str, default='2017 - 2019')
    parser.add_argument('--val_frac', type=float, default=0.1)
    parser.add_argument('--test_frac', type=float, default=0.1)
    parser.add_argument('--label', type=str, default='hospital_expire_flag')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    hosp, out = os.path.join(args.mimic_dir, 'hosp'), args.out_dir
    temporal = [g.strip() for g in args.temporal_test_groups.split(',')]
    r = Report()

    pat = pd.read_csv(f'{hosp}/patients.csv.gz', parse_dates=['dod'])
    adm = pd.read_csv(f'{hosp}/admissions.csv.gz', parse_dates=['admittime', 'dischtime'])
    print('MIMIC-IV hosp: patients', len(pat), 'admissions', len(adm))

    # Index admission: first admission with an ADRD code (Python matcher, not the SQL prefix rules)
    dx = pd.read_csv(f'{hosp}/diagnoses_icd.csv.gz', dtype={'icd_code': str})
    pairs = dx[['icd_code', 'icd_version']].drop_duplicates()
    pairs['subtype'] = [adrd_subtype(c, v) for c, v in zip(pairs.icd_code, pairs.icd_version)]
    adrd = dx.merge(pairs.dropna(), on=['icd_code', 'icd_version'])
    idx = adm[adm.hadm_id.isin(adrd.hadm_id)].sort_values(['subject_id', 'admittime', 'hadm_id'])
    idx = idx.drop_duplicates('subject_id').merge(pat, on='subject_id')
    n = [len(idx)]
    idx['age'] = idx.anchor_age + idx.admittime.dt.year - idx.anchor_year
    idx = idx[idx.age >= args.min_age]
    n.append(len(idx))
    idx = idx[~(idx.dod < idx.admittime.dt.normalize())]
    n.append(len(idx))
    notes = pd.read_csv(f'{args.note_dir}/note/discharge.csv.gz', usecols=['hadm_id'])
    idx = idx[idx.hadm_id.isin(notes.hadm_id)].copy()
    n.append(len(idx))

    coh = duckdb.sql(f"SELECT * FROM '{out}/cohort.parquet'").df()
    with open(f'{out}/summary.json') as f:
        reported = [c for _, c in json.load(f)['attrition']]
    r.check('attrition matches summary.json', [small(x) for x in n] == reported, f'{[small(x) for x in n]} vs {reported}')
    r.check('one row per patient', coh.subject_id.is_unique and coh.hadm_id.is_unique)
    r.check('same index admissions', set(zip(idx.subject_id, idx.hadm_id)) == set(zip(coh.subject_id, coh.hadm_id)))

    idx = idx.set_index('hadm_id')
    c = coh.set_index('hadm_id').loc[idx.index]
    r.check('age', (c.age.values == idx.age.values).all())
    sub = adrd[adrd.hadm_id.isin(idx.index)]
    for s in SUBTYPES:
        mine = idx.index.isin(sub[sub.subtype == s].hadm_id)
        r.check(f'flag adrd_{s}', (mine == c[f'adrd_{s}'].values).all(), f'n={small(mine.sum())}')
    mine = idx.index.isin(sub[sub.seq_num == 1].hadm_id)
    r.check('flag adrd_principal', (mine == c.adrd_principal.values).all(), f'n={small(mine.sum())}')

    # Outcomes
    r.check('hospital_expire_flag', (idx.hospital_expire_flag.values == c.hospital_expire_flag.values).all())
    d1 = (idx.dod.notna() & (idx.dod <= idx.dischtime.dt.normalize() + pd.Timedelta(days=365))).values
    r.check('death_1y', (d1 == c.death_1y.values).all(), f'n={small(d1.sum())}')
    nxt = idx.reset_index()[['hadm_id', 'subject_id', 'dischtime']].merge(
        adm[['subject_id', 'admittime']].rename(columns={'admittime': 'next_adm'}), on='subject_id')
    nxt = nxt[nxt.next_adm > nxt.dischtime].groupby('hadm_id').next_adm.min()
    within = pd.Series(idx.index, index=idx.index).map(nxt) <= idx.dischtime + pd.Timedelta(days=30)
    r30 = within.values & (idx.hospital_expire_flag.values == 0)
    r.check('readmit_30d', (r30 == c.readmit_30d.values).all(), f'n={small(r30.sum())}')
    prior = adm.merge(idx.reset_index()[['subject_id', 'admittime']].rename(columns={'admittime': 'idx_t'}), on='subject_id')
    prior = prior[prior.admittime < prior.idx_t].groupby('subject_id').size()
    r.check('n_prior_admissions', (idx.subject_id.map(prior).fillna(0).values == c.n_prior_admissions.values).all())

    # Plausibility
    r.check('in-hospital deaths have death_1y', c.death_1y[c.hospital_expire_flag == 1].all())
    r.check('no readmission after in-hospital death', not (c.readmit_30d & (c.hospital_expire_flag == 1)).any())
    r.check('no date of death before index admission', not (idx.dod < idx.admittime.dt.normalize()).any())
    bad = (idx.admittime >= idx.dischtime).sum()
    r.check('admittime < dischtime', bad == 0, f'violations={small(bad)}', known_quirk=True)

    # Splits and exported matrices
    r.check('splits partition patients', coh.groupby('subject_id').split.nunique().max() == 1)
    expected = np.where(coh.anchor_year_group.isin(temporal), 'temporal_test',
                        [split_rule(s, args.seed, args.val_frac, args.test_frac) for s in coh.subject_id])
    r.check('split = hash rule', (expected == coh.split.values).all())
    frac = coh[coh.split != 'temporal_test'].split.value_counts(normalize=True).round(3).to_dict()
    r.check('dev split fractions', abs(frac.get('validation', 0) - args.val_frac) < 0.02 and abs(frac.get('test', 0) - args.test_frac) < 0.02,
            str(frac))
    with open(f'{out}/vocab.json') as f:
        vocab = json.load(f)
    for split in SPLITS:
        if not os.path.exists(f'{out}/{split}_csr.pkl'):
            r.check(f'{split}: no patients, no file', (coh.split == split).sum() == 0)
            continue
        with open(f'{out}/{split}_csr.pkl', 'rb') as f:
            x, y = pickle.load(f)
        with open(f'{out}/{split}_ids.pkl', 'rb') as f:
            ids = pickle.load(f)
        cs = coh[coh.split == split].sort_values('subject_id')
        r.check(f'{split}: rows, ids and labels', x.shape == (len(cs), len(vocab)) and (ids == cs.subject_id.values).all()
                and (y == cs[args.label].astype(int).values).all() and x.max() == 1)
    r.finish()


if __name__ == '__main__':
    main()
