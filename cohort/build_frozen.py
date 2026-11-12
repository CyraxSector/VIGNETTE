"""
Admissions outside the ADRD build, a matched comparison cohort without dementia.
"""
import argparse
import json
import os
import pickle
import shutil

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from build_cohort import (build_cohort, build_tokens, export_notes, load_context_rules, load_notes, load_phecodes,
                          small, src, subject_uniform)

ANTI_DEMENTIA = ['donepezil', 'galantamine', 'memantine', 'rivastigmine']
# Brand names catch rows whose NDC does not map to an ingredient
ANTI_DEMENTIA_NAMES = r'donepezil|aricept|galantamine|razadyne|reminyl|memantine|namenda|namzaric|rivastigmine|exelon'
MCI = {9: '33183', 10: 'G3184'}
DEMENTIA_CUIS = ['C0002395', 'C0002622', 'C0011263', 'C0011269', 'C0025261', 'C0233794', 'C0338451', 'C0338656',
                 'C0455499', 'C0497327', 'C0542476', 'C0701811', 'C1270972', 'C3494623', 'C3494652', 'C3494871']
DEMENTIA_TOKENS = [f'rx:{d}' for d in ANTI_DEMENTIA] + [f'note:{c}' for c in DEMENTIA_CUIS]
ELECTIVE = ('ELECTIVE', 'SURGICAL SAME DAY ADMISSION')
STRATA = ['gender', 'anchor_year_group', 'icd_version', 'elective', 'prior', 'age_band']
# One string per stratum, built in SQL so that missing values and integer types compare equal across tables
STRATUM = "concat_ws('|', " + ', '.join(f"coalesce(CAST({c} AS VARCHAR), 'NA')" for c in STRATA) + ')'
CHECKED = ['age', 'n_prior_admissions', 'death_1y', 'readmit_30d']


def describe(con, table, name):
    # Cohort columns for any admissions, with the outcome definitions of build_cohort.py
    con.execute(f"""
        CREATE TABLE {name} AS
        SELECT a.*, p.gender, p.anchor_year_group, p.dod,
               p.anchor_age + year(a.admittime) - p.anchor_year AS age,
               (SELECT max(d.icd_version) FROM dx d WHERE d.hadm_id = a.hadm_id) AS icd_version,
               a.admission_type IN {ELECTIVE} AS elective,
               (SELECT count(*) FROM adm a2 WHERE a2.subject_id = a.subject_id
                  AND a2.admittime < a.admittime) AS n_prior_admissions,
               coalesce(p.dod <= CAST(a.dischtime AS DATE) + INTERVAL 365 DAY, false) AS death_1y,
               a.hospital_expire_flag = 0 AND coalesce((SELECT min(a3.admittime) FROM adm a3 WHERE a3.subject_id = a.subject_id
                  AND a3.admittime > a.dischtime) <= a.dischtime + INTERVAL 30 DAY, false) AS readmit_30d
        FROM adm a JOIN pat p USING (subject_id)
        WHERE a.hadm_id IN (SELECT hadm_id FROM {table})""")
    con.execute(f"""ALTER TABLE {name} ADD COLUMN prior BOOLEAN;
                    UPDATE {name} SET prior = n_prior_admissions > 0;
                    ALTER TABLE {name} ADD COLUMN age_band INT;
                    UPDATE {name} SET age_band = least(CAST(floor(age / 5) * 5 AS INT), 90)""")


def setup(con, args):
    hosp = os.path.join(args.mimic_dir, 'hosp')
    build_cohort(con, hosp, args.min_age)
    con.execute("DROP TABLE cohort; DROP TABLE cohort_all")
    con.execute(f"CREATE TABLE ref AS SELECT * FROM '{args.ref_dir}/cohort.parquet'")
    describe(con, 'ref', 'ref_desc')
    # The outcome definitions here must reproduce the frozen build exactly
    bad = con.execute(f"""SELECT count(*) FROM ref r JOIN ref_desc d USING (hadm_id)
                          WHERE {' OR '.join(f'r.{c} IS DISTINCT FROM d.{c}' for c in CHECKED)}""").fetchone()[0]
    if bad:
        raise ValueError(f'{bad} reference admissions differ from the frozen build in {CHECKED}')
    con.execute("CREATE TABLE note_hadm AS SELECT DISTINCT CAST(hadm_id AS BIGINT) hadm_id "
                f"FROM {src(args.note_dir + '/note/discharge.csv.gz')}")
    return hosp


def candidates(con, hosp, args):
    con.execute(f"CREATE TABLE rx_map AS SELECT * FROM read_csv('{args.rx_map}', header=true, all_varchar=true)")
    ingredients = ' OR '.join(f"contains(m.ingredients, '{d}')" for d in ANTI_DEMENTIA)
    con.execute(f"""
        CREATE TABLE anti_dementia AS
        SELECT DISTINCT CAST(p.subject_id AS BIGINT) subject_id
        FROM {src(hosp + '/prescriptions.csv.gz')} p LEFT JOIN rx_map m ON m.ndc = p.ndc
        WHERE regexp_matches(lower(coalesce(p.drug, '')), '{ANTI_DEMENTIA_NAMES}') OR {ingredients}""")
    mci = ' OR '.join(f"(icd_version = {v} AND starts_with(icd_code, '{c}'))" for v, c in MCI.items())
    q = lambda sql: con.execute(sql).fetchone()[0]
    attrition = [('MIMIC-IV patients', q("SELECT count(*) FROM pat"))]
    con.execute("CREATE TABLE pool AS SELECT subject_id FROM pat WHERE subject_id NOT IN (SELECT subject_id FROM adrd_dx)")
    attrition.append(('no ADRD code in any admission', q("SELECT count(*) FROM pool")))
    con.execute(f"DELETE FROM pool WHERE subject_id IN (SELECT subject_id FROM dx WHERE {mci})")
    attrition.append(('no MCI code in any admission', q("SELECT count(*) FROM pool")))
    con.execute("DELETE FROM pool WHERE subject_id IN (SELECT subject_id FROM anti_dementia)")
    attrition.append(('no anti-dementia drug in any admission', q("SELECT count(*) FROM pool")))
    eligible(con, 'cand', args.min_age)
    attrition.append((f'admission with age >= {args.min_age} and a discharge note', q("SELECT count(*) FROM cand_idx")))
    attrition.append(('date of death not before index admission', q("SELECT count(*) FROM cand")))
    eligible(con, 'cand_prior', args.min_age, after_prior=True)
    attrition.append(('of these, with an eligible admission after an earlier admission', q("SELECT count(*) FROM cand_prior")))
    return attrition


def eligible(con, name, min_age, after_prior=False):
    # A patient's first admission with age >= min_age and a discharge note (after an earlier admission if after_prior)
    prior = ("AND EXISTS (SELECT 1 FROM adm b WHERE b.subject_id = a.subject_id AND b.admittime < a.admittime)"
             if after_prior else '')
    con.execute(f"""
        CREATE TABLE {name}_idx AS
        SELECT a.subject_id, a.hadm_id FROM adm a JOIN pat p USING (subject_id)
        WHERE a.subject_id IN (SELECT subject_id FROM pool)
          AND p.anchor_age + year(a.admittime) - p.anchor_year >= {min_age}
          AND a.hadm_id IN (SELECT hadm_id FROM note_hadm) {prior}
        QUALIFY row_number() OVER (PARTITION BY a.subject_id ORDER BY a.admittime, a.hadm_id) = 1""")
    describe(con, f'{name}_idx', name)
    con.execute(f"DELETE FROM {name} WHERE dod < CAST(admittime AS DATE)")


def match(cases, cands, excluded, seed):
    # 1:1 exact matching within strata; cases and candidates are taken in hash order
    def ordered(df):
        return df.assign(u=[subject_uniform(s, f'match{seed}') for s in df.subject_id]).sort_values(['stratum', 'u'])
    pool = {s: list(zip(g.subject_id, g.hadm_id))
            for s, g in ordered(cands[~cands.subject_id.isin(excluded)]).groupby('stratum')}
    pairs = []
    for stratum, g in ordered(cases).groupby('stratum', sort=False):
        ctrl = pool.get(stratum, [])
        pairs += [(c, *(ctrl[i] if i < len(ctrl) else (None, None)), s)
                  for i, (c, s) in enumerate(zip(g.subject_id, g.split))]
    return pd.DataFrame(pairs, columns=['case_id', 'control_id', 'control_hadm_id', 'split'])


def match_rule(cases, first, after_prior, excluded, seed, rule):
    # first: every control's index is their first eligible admission (as specified in 0.13).
    # status: cases without a prior admission take first admissions; cases with one take the first eligible admission
    # that follows an earlier admission, from patients not already used (change log 2026-11-12)
    if rule == 'first':
        return match(cases, first, excluded, seed)
    m0 = match(cases[~cases.prior], first[~first.prior], excluded, seed)
    m1 = match(cases[cases.prior], after_prior, set(excluded) | set(m0.control_id.dropna()), seed)
    return pd.concat([m0, m1], ignore_index=True)


def notes_status(out_dir, admissions):
    # Admissions whose notes note_concepts.py has not processed yet, and patients with a dementia-defining concept
    done_path, concepts_path = f'{out_dir}/note_subjects.parquet', f'{out_dir}/note_concepts.parquet'
    done = set()
    if os.path.exists(done_path):
        done = set(duckdb.sql(f"SELECT subject_id, hadm_id FROM '{done_path}'").df().itertuples(index=False, name=None))
    flagged = set()
    if os.path.exists(concepts_path):
        tokens = duckdb.sql(f"SELECT subject_id, token FROM '{concepts_path}'").df()
        flagged = set(tokens.subject_id[tokens.token.isin(DEMENTIA_TOKENS)])
    return set(admissions[['subject_id', 'hadm_id']].itertuples(index=False, name=None)) - done, flagged


def index_concepts(con, out_dir):
    # Concepts of the admissions in the cohort only; a patient's earlier candidate admission may have been processed
    con.execute(f"""COPY (SELECT n.subject_id, n.token FROM '{out_dir}/note_concepts.parquet' n
                   JOIN cohort c ON c.subject_id = n.subject_id AND c.hadm_id = n.hadm_id)
                   TO '{out_dir}/note_tokens.parquet' (FORMAT parquet)""")
    return f'{out_dir}/note_tokens.parquet'


def write_population(con, note_dir, out_dir):
    load_notes(con, note_dir)
    con.execute(f"COPY cohort TO '{out_dir}/cohort.parquet' (FORMAT parquet)")
    return export_notes(con, out_dir)


def export_frozen(con, ref_dir, out_dir):
    vocab = json.load(open(f'{ref_dir}/vocab.json'))
    groups = json.load(open(f'{ref_dir}/vocab_groups.json'))
    rename = {t: name for name, g in groups.items() for t in g}
    index = {t: i for i, t in enumerate(vocab)}
    tokens = con.execute("SELECT subject_id, token FROM tokens").df()
    n_all = tokens.groupby('subject_id').size()
    tokens = tokens.assign(token=tokens.token.map(lambda t: rename.get(t, t))).drop_duplicates()
    tokens = tokens[tokens.token.isin(index)]
    stats = {}
    for split in ['train', 'validation', 'test', 'temporal_test']:
        pts = con.execute(f"""SELECT subject_id, hospital_expire_flag FROM cohort WHERE split = '{split}'
                              ORDER BY subject_id""").df()
        if len(pts) == 0:
            continue
        row = {s: i for i, s in enumerate(pts.subject_id)}
        t = tokens[tokens.subject_id.isin(row)]
        x = csr_matrix((np.ones(len(t), dtype=np.float32), (t.subject_id.map(row).values, t.token.map(index).values)),
                       shape=(len(pts), len(vocab)))
        with open(f'{out_dir}/{split}_csr.pkl', 'wb') as f:
            pickle.dump((x, pts.hospital_expire_flag.astype(int).values), f)
        with open(f'{out_dir}/{split}_ids.pkl', 'wb') as f:
            pickle.dump(pts.subject_id.values, f)
        n = np.asarray(x.sum(axis=1)).ravel()
        kept = n / n_all.reindex(pts.subject_id).fillna(0).clip(lower=1).values
        stats[split] = {'patients': small(len(pts)), 'codes_per_patient_median': float(np.median(n)),
                        'share_of_tokens_in_vocab_median': round(float(np.median(kept)), 3),
                        'patients_without_codes': small((n == 0).sum())}
    for f in ['vocab.json', 'vocab_groups.json']:
        shutil.copy(f'{ref_dir}/{f}', f'{out_dir}/{f}')
    return stats


def comparison(con, hosp, args):
    attrition = candidates(con, hosp, args)
    pool = lambda t: con.execute(f"SELECT subject_id, hadm_id, prior, {STRATUM} AS stratum FROM {t}").df()
    cases = con.execute(f"SELECT r.subject_id, r.split, d.prior, d.stratum FROM ref r "
                        f"JOIN (SELECT hadm_id, prior, {STRATUM} AS stratum FROM ref_desc) d USING (hadm_id)").df()
    # Candidates with a dementia-defining note concept are replaced by the next in their stratum
    _, flagged = notes_status(args.out_dir, pd.DataFrame(columns=['subject_id', 'hadm_id']))
    pairs = match_rule(cases, pool('cand'), pool('cand_prior'), flagged, args.seed, args.index_rule)
    pairs = pairs.astype({'control_id': 'Int64', 'control_hadm_id': 'Int64'})
    matched = pairs.dropna(subset=['control_id']).rename(columns={'control_id': 'subject_id', 'control_hadm_id': 'hadm_id'})
    pending, _ = notes_status(args.out_dir, matched)
    con.register('pairs_df', pairs)
    con.execute("""CREATE TABLE cohort AS
                   SELECT c.* EXCLUDE (dod), p.split, p.case_id
                   FROM (SELECT * FROM cand UNION SELECT * FROM cand_prior) c JOIN pairs_df p ON c.hadm_id = p.control_hadm_id""")
    con.execute(f"COPY (SELECT * FROM pairs_df) TO '{args.out_dir}/pairs.parquet' (FORMAT parquet)")
    summary = {'index_rule': args.index_rule, 'attrition': [(s, small(n)) for s, n in attrition],
               'excluded_for_dementia_note_concept': small(len(flagged)),
               'pairs': {s: {'matched': small(g.control_id.notna().sum()), 'unmatched_adrd': small(g.control_id.isna().sum())}
                         for s, g in pairs.groupby('split')}}
    return summary, pending


def later(con, hosp, args):
    con.execute(f"CREATE TABLE cmp AS SELECT * FROM '{args.comparison_dir}/cohort.parquet'")
    con.execute("""
        CREATE TABLE later_idx AS
        SELECT a.subject_id, a.hadm_id, i.group_name, i.split, i.hadm_id AS index_hadm_id,
               date_diff('day', i.dischtime, a.admittime) AS days_after_index
        FROM adm a JOIN (SELECT subject_id, hadm_id, dischtime, split, 'adrd' AS group_name FROM ref
                         UNION ALL SELECT subject_id, hadm_id, dischtime, split, 'comparison' FROM cmp) i USING (subject_id)
        WHERE a.admittime > i.dischtime AND a.hadm_id IN (SELECT hadm_id FROM note_hadm)
        QUALIFY row_number() OVER (PARTITION BY a.subject_id ORDER BY a.admittime, a.hadm_id) = 1""")
    describe(con, 'later_idx', 'later_desc')
    con.execute("""CREATE TABLE cohort AS
                   SELECT d.* EXCLUDE (dod), l.group_name, l.split, l.index_hadm_id, l.days_after_index
                   FROM later_desc d JOIN later_idx l USING (hadm_id)""")
    counts = con.execute("""SELECT group_name, split, count(*), median(days_after_index) FROM cohort
                            GROUP BY 1, 2 ORDER BY 1, 2""").fetchall()
    summary = {'later_admissions': {f'{g}/{s}': {'patients': small(n), 'days_after_index_median': float(d)}
                                    for g, s, n, d in counts}}
    pending, _ = notes_status(args.out_dir, con.execute("SELECT subject_id, hadm_id FROM cohort").df())
    return summary, pending


def main():
    home = os.path.expanduser('~/data/mimic')
    parser = argparse.ArgumentParser(description='Comparison cohort and later admissions with a frozen vocabulary')
    parser.add_argument('population', choices=['comparison', 'later'])
    parser.add_argument('--ref_dir', type=str, default=f'{home}/derived/vignette_abnlab_rx24_notes',
                        help='frozen ADRD build')
    parser.add_argument('--comparison_dir', type=str, help='comparison build (population later)')
    parser.add_argument('--out_dir', type=str, required=True)
    parser.add_argument('--mimic_dir', type=str, default=f'{home}/mimic-iv/2.2')
    parser.add_argument('--note_dir', type=str, default=f'{home}/mimic-iv-note/2.2')
    parser.add_argument('--phecode_map', type=str, default=f'{home}/maps/Phecode_map_v1_2_icd9_icd10cm.csv')
    parser.add_argument('--hfrs_table', type=str, default=f'{home}/maps/hfrs_gilbert2018_tableA2.csv')
    parser.add_argument('--gem_dir', type=str, default=f'{home}/maps/gems')
    parser.add_argument('--rx_map', type=str, default=f'{home}/maps/rxnorm_ndc_ingredients.csv')
    parser.add_argument('--lab_tokens', type=str, default='abnormal', choices=['all', 'abnormal'],
                        help='must match the frozen build')
    parser.add_argument('--rx_hours', type=int, default=24, help='must match the frozen build')
    parser.add_argument('--min_age', type=int, default=50)
    parser.add_argument('--index_rule', type=str, default='status', choices=['status', 'first'],
                        help='comparison index admission: status = prior-admission status as the case (primary), '
                             'first = first eligible admission (sensitivity analysis)')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.population == 'later' and not args.comparison_dir:
        parser.error('later needs --comparison_dir')

    os.makedirs(args.out_dir, exist_ok=True)
    con = duckdb.connect()
    hosp = setup(con, args)
    summary, pending = (comparison if args.population == 'comparison' else later)(con, hosp, args)
    summary['notes'] = write_population(con, args.note_dir, args.out_dir)
    summary['settings'] = {'ref_dir': args.ref_dir, 'lab_tokens': args.lab_tokens, 'rx_hours': args.rx_hours,
                           'min_age': args.min_age, 'seed': args.seed}
    if pending:
        summary['status'] = f'notes pending for {len(pending)} patients: run note_concepts.py extract --incremental'
    else:
        load_phecodes(con, args.phecode_map)
        load_context_rules(con, args.hfrs_table, args.gem_dir)
        con.execute("DROP TABLE IF EXISTS rx_map")
        build_tokens(con, hosp, 'phecode', True, True, 'ingredient', args.rx_map, args.lab_tokens, args.rx_hours,
                     index_concepts(con, args.out_dir), ref='ref')
        summary['features'] = export_frozen(con, args.ref_dir, args.out_dir)
        summary['status'] = 'complete'
    with open(f'{args.out_dir}/summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
