"""
Re-derive every feature token and check it against the output of build_cohort.py.
"""
import argparse
import json
import os
import pickle

import duckdb
import numpy as np
import pandas as pd

from verify_cohort import SPLITS, Report

HFRS_DROPPED = {'F00', 'F01', 'F03', 'G30', 'G31', 'T83'}
FALLS = {f'W{i:02d}' for i in range(20)}
GOALS_OF_CARE = [('Z66', 'goc:dnr'), ('Z515', 'goc:palliative')]
LAB_BINS = [-10, -3, -1, -0.5, 0.5, 1, 3, 10]


def read(path, cols, where=''):
    return duckdb.sql(f"SELECT {cols} FROM read_csv('{path}', header=true, all_varchar=true, "
                      f"max_line_size=10000000) {where}").df()


def diagnosis_tokens(hosp, maps, coh, r):
    hadm2subj = coh.set_index('hadm_id').subject_id
    dx = read(f'{hosp}/diagnoses_icd.csv.gz', 'hadm_id, icd_version, icd_code',
              f"WHERE CAST(hadm_id AS BIGINT) IN ({','.join(map(str, coh.hadm_id))})")
    dx = pd.DataFrame({'subject_id': dx.hadm_id.astype(int).map(hadm2subj), 'v': dx.icd_version.astype(int),
                       'code': dx.icd_code.str.strip().str.upper()})
    pm = pd.read_csv(maps['phecode'], dtype=str, encoding_errors='replace').dropna(subset=['ICD', 'Flag', 'Phecode'])
    pm = pm[pd.to_numeric(pm.Phecode, errors='coerce') < 1000]
    pm = pd.DataFrame({'v': pm.Flag.astype(int), 'code': pm.ICD.str.strip().str.upper().str.replace('.', '', regex=False),
                       'phe': pm.Phecode.str.strip().str.split('.').str[0]}).drop_duplicates()
    phe = dx.merge(pm, on=['v', 'code'])
    tokens = [pd.DataFrame({'subject_id': phe.subject_id, 'token': 'phe:' + phe.phe})]

    hfrs = pd.read_csv(maps['hfrs'], dtype=str).icd10_category
    r.check('HFRS table has 109 unique categories', hfrs.nunique() == 109 == len(hfrs))
    rules = [(c, f'hfrs:{c}') for c in hfrs if c not in HFRS_DROPPED and c not in FALLS]
    rules += [(c, 'hfrs:falls') for c in sorted(FALLS)] + GOALS_OF_CARE
    gem = pd.read_csv(f"{maps['gems']}/2018_I9gem.txt", sep=r'\s+', header=None, names=['code', 't', 'f'], dtype=str)
    gem = gem[gem['f'].str[1] == '0']
    unmapped = dx[~dx.set_index(['v', 'code']).index.isin(pm.set_index(['v', 'code']).index)]
    icd10 = pd.concat([unmapped[unmapped.v == 10].assign(t=lambda d: d.code),
                       unmapped[unmapped.v == 9].merge(gem[['code', 't']], on='code')])
    ctx = [(s, tok) for s, t in zip(icd10.subject_id, icd10.t) for p, tok in rules if t.startswith(p)]
    tokens.append(pd.DataFrame(ctx, columns=['subject_id', 'token']))

    # Delirium from the public ICD dictionary titles rather than a code pattern
    d = read(f'{hosp}/d_icd_diagnoses.csv.gz', 'icd_version, icd_code, long_title')
    title = d.long_title.str.lower()
    icd10 = (d.icd_version == '10') & (d.icd_code.str.startswith('F05') | (
        d.icd_code.str.match(r'^F1\d') & title.str.contains('delirium')))
    icd9 = (d.icd_version == '9') & (title.str.contains('delirium') | (d.icd_code == '2931'))
    deli = set(zip(d.icd_version[icd10 | icd9].astype(int), d.icd_code[icd10 | icd9]))
    hit = dx[[k in deli for k in zip(dx.v, dx.code)]]
    tokens.append(pd.DataFrame({'subject_id': hit.subject_id, 'token': 'dx:delirium'}))
    return tokens


def lab_tokens(hosp, coh, abnormal_only=False):
    # Exclusions derived from the public lab dictionary labels.
    excluded = set(duckdb.sql(f"""SELECT itemid FROM read_csv('{hosp}/d_labitems.csv.gz', header=true)
        WHERE regexp_matches(label, '^(STX|UTX)[0-9]+$') OR label IN ('H', 'I', 'L')""").df().itemid.astype(int))
    lab = read(f'{hosp}/labevents.csv.gz', 'hadm_id, itemid, charttime, valuenum, flag',
               f"WHERE CAST(hadm_id AS BIGINT) IN ({','.join(map(str, coh.hadm_id))}) AND valuenum IS NOT NULL AND valuenum <> ''")
    lab = lab.assign(hadm_id=lab.hadm_id.astype(int), itemid=lab.itemid.astype(int), x=lab.valuenum.astype(float),
                     t=pd.to_datetime(lab.charttime)).merge(coh, on='hadm_id')
    lab = lab[(lab.t < pd.to_datetime(lab.admittime) + pd.Timedelta(days=1)) & ~lab.itemid.isin(excluded)]
    stats = lab[lab.split == 'train'].groupby('itemid').x.agg(['mean', 'std'])
    lab = lab.merge(stats[stats['std'] > 0], left_on='itemid', right_index=True)
    if abnormal_only:
        lab = lab[lab.flag.notna()]
    z = (lab.x - lab['mean']) / lab['std']
    label = np.select([z < b for b in LAB_BINS], [f'({b})' for b in LAB_BINS], '(>10)')
    return [pd.DataFrame({'subject_id': lab.subject_id, 'token': 'lab:' + lab.itemid.astype(str) + '_' + label})], excluded


def drug_tokens(hosp, coh, rx_map, rx_hours=0):
    rx = read(f'{hosp}/prescriptions.csv.gz', 'hadm_id, drug, drug_type, ndc, starttime',
              f"WHERE CAST(hadm_id AS BIGINT) IN ({','.join(map(str, coh.hadm_id))}) AND drug IS NOT NULL")
    rx = rx[rx.drug_type.fillna('') != 'BASE']
    if rx_hours:
        admit = pd.to_datetime(rx.hadm_id.astype(int).map(coh.set_index('hadm_id').admittime))
        rx = rx[pd.to_datetime(rx.starttime) < admit + pd.Timedelta(hours=rx_hours)]
    rx = rx.assign(subject_id=rx.hadm_id.astype(int).map(coh.set_index('hadm_id').subject_id),
                   drug=rx.drug.str.strip(' ').str.lower())
    rx = rx.merge(pd.read_csv(rx_map, dtype=str)[['ndc', 'ingredients']], on='ndc', how='left')
    # Fallback: the most frequent ingredient set of the same drug name (ties broken alphabetically)
    by_name = (rx.dropna(subset=['ingredients']).groupby(['drug', 'ingredients']).size().rename('n').reset_index()
               .sort_values(['drug', 'n', 'ingredients'], ascending=[True, False, True]).drop_duplicates('drug')
               .set_index('drug').ingredients)
    ing = rx.ingredients.fillna(rx.drug.map(by_name)).dropna()
    rows = [(s, 'rx:' + ('insulin' if i.startswith('insulin') else i))
            for s, v in zip(rx.subject_id[ing.index], ing) for i in v.split(';')]
    return [pd.DataFrame(rows, columns=['subject_id', 'token'])]


def check_rx_map(rx_map, rrf_dir, r):
    # Independent of the relation walk: RxNorm's own product name should contain each mapped ingredient
    rd = lambda f, n: duckdb.sql(f"""SELECT * FROM read_csv('{rrf_dir}/{f}', delim='|', header=false, quote='', escape='',
        all_varchar=true, null_padding=true)""").df().iloc[:, :n]
    sat = rd('RXNSAT.RRF', 11)
    sat = sat[(sat.iloc[:, 8] == 'NDC') & (sat.iloc[:, 9] == 'RXNORM')].iloc[:, [0, 10]]
    sat.columns = ['rxcui', 'ndc']
    con = rd('RXNCONSO.RRF', 15)
    con = con[(con.iloc[:, 11] == 'RXNORM') & con.iloc[:, 12].isin(['SCD', 'SBD'])].iloc[:, [0, 14]]
    con.columns = ['rxcui', 'name']
    m = pd.read_csv(rx_map, dtype=str).merge(sat, on='ndc').merge(con, on='rxcui').drop_duplicates('ndc')
    # RxNorm ingredients use the anion name (valproate) where products often use the acid (valproic acid)
    named = lambda i, n: i in n or (i.endswith('ate') and i[:-3] + 'ic acid' in n)
    ok = [all(named(i, n.lower()) for i in ing.split(';')) for ing, n in zip(m.ingredients, m.name)]
    r.check('rx map: ingredients appear in RxNorm product name', np.mean(ok) >= 0.99,
            f'{np.mean(ok):.2%} of {len(m)} NDCs with an SCD/SBD name')


def small_ints(o, path=''):
    if isinstance(o, dict):
        return [h for k, v in o.items() for h in small_ints(v, f'{path}/{k}')]
    if isinstance(o, list):
        return [h for i, v in enumerate(o) for h in small_ints(v, f'{path}[{i}]')]
    return [path] if isinstance(o, int) and not isinstance(o, bool) and 1 <= o <= 9 else []


def main():
    home = os.path.expanduser('~/data/mimic')
    parser = argparse.ArgumentParser(description='Verify the VIGNETTE feature outputs')
    parser.add_argument('--mimic_dir', type=str, default=f'{home}/mimic-iv/2.2')
    parser.add_argument('--out_dir', type=str, default=f'{home}/derived/vignette')
    parser.add_argument('--phecode_map', type=str, default=f'{home}/maps/Phecode_map_v1_2_icd9_icd10cm.csv')
    parser.add_argument('--hfrs_table', type=str, default=f'{home}/maps/hfrs_gilbert2018_tableA2.csv')
    parser.add_argument('--gem_dir', type=str, default=f'{home}/maps/gems')
    parser.add_argument('--rx_map', type=str, default=f'{home}/maps/rxnorm_ndc_ingredients.csv')
    parser.add_argument('--rrf_dir', type=str, default=f'{home}/maps/rxnorm/rrf')
    parser.add_argument('--min_count', type=int, default=10)
    parser.add_argument('--max_prevalence', type=float, default=0.95)
    parser.add_argument('--lab_tokens', type=str, default='all', choices=['all', 'abnormal'])
    parser.add_argument('--rx_hours', type=int, default=0)
    parser.add_argument('--note_concepts', type=str)
    args = parser.parse_args()
    hosp, out = os.path.join(args.mimic_dir, 'hosp'), args.out_dir
    maps = {'phecode': args.phecode_map, 'hfrs': args.hfrs_table, 'gems': args.gem_dir}
    r = Report()

    coh = duckdb.sql(f"SELECT subject_id, hadm_id, admittime, split FROM '{out}/cohort.parquet'").df()
    labs, lab_excluded = lab_tokens(hosp, coh, args.lab_tokens == 'abnormal')
    check_rx_map(args.rx_map, args.rrf_dir, r)
    notes = []
    if args.note_concepts:
        # Note concepts are an input here, like the code maps; only cohort patients may carry them
        nc = duckdb.sql(f"SELECT subject_id, token FROM '{args.note_concepts}'").df()
        r.check('note concepts only for cohort patients', nc.subject_id.isin(coh.subject_id).all())
        r.check('note tokens are note:<CUI>', nc.token.str.match(r'^note:C\d{7}$').all())
        notes = [nc]
    tok = pd.concat(diagnosis_tokens(hosp, maps, coh, r) + labs + drug_tokens(hosp, coh, args.rx_map, args.rx_hours)
                    + notes).drop_duplicates()
    tok = tok.merge(coh[['subject_id', 'split']], on='subject_id')

    with open(f'{out}/vocab.json') as f:
        vocab = json.load(f)
    with open(f'{out}/vocab_groups.json') as f:
        groups = json.load(f)
    train = tok[tok.split == 'train']
    counts = train.groupby('token').size()
    share = counts / train.subject_id.nunique()
    kept = set(counts[(counts >= args.min_count) & (share <= args.max_prevalence)].index)
    with open(f'{out}/summary.json') as f:
        dropped = json.load(f)['features']['dropped_near_universal']
    r.check('near-universal tokens dropped', dropped == sorted(counts[(counts >= args.min_count) &
                                                                      (share > args.max_prevalence)].index), str(dropped))
    # Merge tokens with identical training patients, keyed by the frozen patient set
    by_set = {}
    for t, s in train[train.token.isin(kept)].groupby('token').subject_id:
        by_set.setdefault(frozenset(s), []).append(t)
    merged = {min(g) + f'+{len(g) - 1}': sorted(g) for g in by_set.values() if len(g) > 1}
    rename = {t: name for name, g in merged.items() for t in g}
    expected = sorted({rename.get(t, t) for t in kept})
    r.check('vocab = merged tokens in >= min_count train patients', expected == vocab,
            f'missing={len(set(expected) - set(vocab))} extra={len(set(vocab) - set(expected))}')
    r.check('vocab_groups.json = identical-patient groups', merged == groups, f'groups={len(groups)}')
    tok = tok.assign(token=tok.token.map(lambda t: rename.get(t, t))).drop_duplicates()
    members = [m for t in vocab for m in groups.get(t, [t])]
    r.check('no excluded lab item in vocab',
            not any(t.startswith('lab:') and int(t[4:].split('_')[0]) in lab_excluded for t in members))
    r.check('no leaf phecode in vocab', not any(t.startswith('phe:') and '.' in t for t in members))
    r.check('no phecode >= 1000 in vocab', not any(t.startswith('phe:') and float(t[4:]) >= 1000 for t in members))
    r.check('no dropped HFRS category in vocab', not any(t.startswith('hfrs:') and t[5:] in HFRS_DROPPED for t in members))
    r.check('one insulin token', [t for t in members if t.startswith('rx:insulin')] == ['rx:insulin'])
    r.check('delirium token in vocab', 'dx:delirium' in members)

    index = {t: i for i, t in enumerate(vocab)}
    for split in SPLITS:
        if not os.path.exists(f'{out}/{split}_csr.pkl'):
            continue
        with open(f'{out}/{split}_csr.pkl', 'rb') as f:
            x = pickle.load(f)[0].tocoo()
        if split == 'train':
            cols = x.tocsc()
            sets = {tuple(cols.indices[cols.indptr[j]:cols.indptr[j + 1]]) for j in range(cols.shape[1])}
            r.check('train: no two columns identical', len(sets) == cols.shape[1])
        with open(f'{out}/{split}_ids.pkl', 'rb') as f:
            row = {s: i for i, s in enumerate(pickle.load(f))}
        t = tok[(tok.split == split) & tok.token.isin(index)]
        mine = set(zip(t.subject_id.map(row), t.token.map(index)))
        theirs = set(zip(x.row, x.col))
        by_type = {}
        for _, col in mine ^ theirs:
            by_type[vocab[col].split(':')[0]] = by_type.get(vocab[col].split(':')[0], 0) + 1
        r.check(f'{split}: matrix = independent tokens', mine == theirs, f'cells={len(theirs)} mismatched={by_type or 0}')

    dis = set(duckdb.sql(f"SELECT DISTINCT hadm_id FROM '{out}/discharge_sections.parquet'").df().hadm_id)
    r.check('every cohort admission has discharge sections', dis == set(coh.hadm_id))
    rad = set(duckdb.sql(f"SELECT DISTINCT hadm_id FROM '{out}/radiology_sections.parquet'").df().hadm_id)
    r.check('radiology sections only for cohort admissions', rad <= set(coh.hadm_id))
    sections = {t: set(duckdb.sql(f"SELECT DISTINCT section FROM '{out}/{t}_sections.parquet'").df().section)
                for t in ['discharge', 'radiology']}
    r.check('radiology has examination section', 'examination' in sections['radiology'])
    r.check('no preamble exported', all('preamble' not in s for s in sections.values()))

    # Patient counts 1-9 must be suppressed; vocabulary sizes and audit settings are not patient counts
    for name in ['summary.json', 'era_audit.json']:
        path = f'{out}/{name}'
        if not os.path.exists(path):
            continue
        with open(path) as f:
            hits = [h for h in small_ints(json.load(f)) if not any(
                k in h for k in ['vocab_size', 'vocab_by_type', 'merged_tokens', 'criteria', '/tokens', '/flagged'])]
        r.check(f'{name}: no unsuppressed counts 1-9', not hits, str(hits[:5]))
    r.finish()


if __name__ == '__main__':
    main()
