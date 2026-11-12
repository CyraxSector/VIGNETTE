"""
Build the VIGNETTE ADRD cohort from MIMIC-IV 2.2 and MIMIC-IV-Note 2.2.
"""
import argparse
import hashlib
import json
import os
import pickle

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from adrd_codes import DELIRIUM, SUBTYPES, sql_rules
from frailty_codes import FALLS, GOALS_OF_CARE, HFRS_EXCLUDE
from note_sections import DISCHARGE_SECTIONS, RADIOLOGY_SECTIONS, header_stats, to_long

LAB_BINS = [-10, -3, -1, -0.5, 0.5, 1, 3, 10]
# Specimen quality indices (H, I, L) and toxicology screens (STX*, UTX*), which only exist in later years
LAB_EXCLUDE = [50934, 50947, 51678, 51732, 51733, 51734, 51735, 51736, 51737,
               52004, 52005, 52006, 52007, 52008, 52009, 52010, 52011, 52012, 52020]
SPLITS = ['train', 'validation', 'test', 'temporal_test']
# Ingredient prefix -> token; insulin types mostly reflect the formulary
RX_GROUPS = {'insulin': 'insulin'}


def small(n, k=10):
    n = int(n)
    return n if n == 0 or n >= k else f'<{k}'


def src(path):
    return f"read_csv('{path}', header=true, all_varchar=true, max_line_size=10000000)"


def load_phecodes(con, path):
    # Phecode map v1.2 with ICD-9 and ICD-10-CM
    df = pd.read_csv(path, dtype=str, encoding_errors='replace').dropna(subset=['ICD', 'Flag', 'Phecode'])
    df = pd.DataFrame({'icd_version': df.Flag.astype(int),
                       'icd_code': df.ICD.str.strip().str.upper().str.replace('.', '', regex=False),
                       'phecode': df.Phecode.str.strip()}).drop_duplicates()
    # Phecodes >= 1000 exist only for ICD-10 codes, so they would mark the coding era
    df = df[pd.to_numeric(df.phecode, errors='coerce') < 1000]
    con.register('phecode_df', df)
    con.execute("CREATE TABLE phecode_map AS SELECT * FROM phecode_df")


def load_context_rules(con, hfrs_table, gem_dir):
    # ICD-10 prefixes for frailty (HFRS) and goals-of-care tokens, and an ICD-9 -> ICD-10 bridge from the GEMs
    hfrs = pd.read_csv(hfrs_table, dtype=str)
    rules = [(c, f'hfrs:{c}') for c in hfrs.icd10_category if c not in HFRS_EXCLUDE and c not in FALLS]
    rules += [(p, 'hfrs:falls') for p in FALLS]
    rules += [(p, f'goc:{name}') for p, name in GOALS_OF_CARE.items()]
    con.execute("CREATE TABLE context_rules (prefix VARCHAR, token VARCHAR)")
    con.executemany("INSERT INTO context_rules VALUES (?, ?)", rules)
    gem = pd.read_csv(os.path.join(gem_dir, '2018_I9gem.txt'), sep=r'\s+', header=None,
                      names=['icd_code', 'icd10_code', 'flags'], dtype=str)
    gem = gem[gem['flags'].str[1] == '0']
    con.register('gem_df', gem[['icd_code', 'icd10_code']].drop_duplicates())
    con.execute("""
        CREATE TABLE icd10_bridge AS
        SELECT 9 AS icd_version, icd_code, icd10_code FROM gem_df
        UNION SELECT DISTINCT 10, icd_code, icd_code FROM dx WHERE icd_version = 10""")


def build_cohort(con, hosp, min_age):
    con.execute("CREATE TABLE adrd_rules (icd_version INT, prefix VARCHAR, subtype VARCHAR)")
    con.executemany("INSERT INTO adrd_rules VALUES (?, ?, ?)", sql_rules())
    con.execute(f"""
        CREATE TABLE dx AS
        SELECT CAST(subject_id AS BIGINT) subject_id, CAST(hadm_id AS BIGINT) hadm_id,
               CAST(seq_num AS INT) seq_num, CAST(icd_version AS INT) icd_version,
               upper(trim(icd_code)) icd_code
        FROM {src(hosp + '/diagnoses_icd.csv.gz')}""")
    con.execute(f"""
        CREATE TABLE adm AS
        SELECT CAST(subject_id AS BIGINT) subject_id, CAST(hadm_id AS BIGINT) hadm_id,
               CAST(admittime AS TIMESTAMP) admittime, CAST(dischtime AS TIMESTAMP) dischtime,
               admission_type, discharge_location, insurance, race,
               CAST(hospital_expire_flag AS INT) hospital_expire_flag
        FROM {src(hosp + '/admissions.csv.gz')}""")
    con.execute(f"""
        CREATE TABLE pat AS
        SELECT CAST(subject_id AS BIGINT) subject_id, gender, CAST(anchor_age AS INT) anchor_age,
               CAST(anchor_year AS INT) anchor_year, anchor_year_group, CAST(dod AS DATE) dod
        FROM {src(hosp + '/patients.csv.gz')}""")
    con.execute("""
        CREATE TABLE adrd_dx AS
        SELECT d.subject_id, d.hadm_id, d.seq_num, r.subtype
        FROM dx d JOIN adrd_rules r
          ON d.icd_version = r.icd_version AND starts_with(d.icd_code, r.prefix)""")
    flags = ',\n'.join(f"bool_or(subtype = '{s}') AS adrd_{s}" for s in SUBTYPES)
    con.execute(f"""
        CREATE TABLE cohort_all AS
        WITH idx AS (
            SELECT a.* FROM adm a
            WHERE a.hadm_id IN (SELECT hadm_id FROM adrd_dx)
            QUALIFY row_number() OVER (PARTITION BY a.subject_id ORDER BY a.admittime, a.hadm_id) = 1
        ), sub AS (
            SELECT hadm_id, {flags}, bool_or(seq_num = 1) AS adrd_principal
            FROM adrd_dx GROUP BY hadm_id
        )
        SELECT i.*, p.gender, p.anchor_year_group,
               p.anchor_age + year(i.admittime) - p.anchor_year AS age,
               s.* EXCLUDE (hadm_id),
               (SELECT count(*) FROM adm a2 WHERE a2.subject_id = i.subject_id
                  AND a2.admittime < i.admittime) AS n_prior_admissions,
               coalesce(p.dod <= CAST(i.dischtime AS DATE) + INTERVAL 365 DAY, false) AS death_1y,
               i.hospital_expire_flag = 0 AND coalesce((SELECT min(a3.admittime) FROM adm a3 WHERE a3.subject_id = i.subject_id
                  AND a3.admittime > i.dischtime) <= i.dischtime + INTERVAL 30 DAY, false) AS readmit_30d
        FROM idx i JOIN pat p USING (subject_id) JOIN sub s USING (hadm_id)""")
    attrition = [('patients with an ADRD admission', con.execute("SELECT count(*) FROM cohort_all").fetchone()[0])]
    con.execute(f"CREATE TABLE cohort AS SELECT * FROM cohort_all WHERE age >= {min_age}")
    attrition.append((f'age >= {min_age} at index', con.execute("SELECT count(*) FROM cohort").fetchone()[0]))
    # A few MIMIC records have a date of death before the index admission
    con.execute("""
        DELETE FROM cohort WHERE subject_id IN (
            SELECT c.subject_id FROM cohort c JOIN pat p USING (subject_id)
            WHERE p.dod < CAST(c.admittime AS DATE))""")
    attrition.append(('date of death not before index admission', con.execute("SELECT count(*) FROM cohort").fetchone()[0]))
    return attrition


def load_notes(con, note_dir):
    con.execute(f"""
        CREATE TABLE discharge AS
        SELECT n.note_id, CAST(n.subject_id AS BIGINT) subject_id, CAST(n.hadm_id AS BIGINT) hadm_id,
               CAST(n.charttime AS TIMESTAMP) charttime, n.text
        FROM {src(note_dir + '/note/discharge.csv.gz')} n
        WHERE CAST(n.hadm_id AS BIGINT) IN (SELECT hadm_id FROM cohort)""")
    # Radiology hadm_id is often missing; fall back to the index admission window
    con.execute(f"""
        CREATE TABLE radiology AS
        SELECT n.note_id, c.subject_id, c.hadm_id, CAST(n.charttime AS TIMESTAMP) charttime, n.text
        FROM {src(note_dir + '/note/radiology.csv.gz')} n
        JOIN cohort c ON CAST(n.subject_id AS BIGINT) = c.subject_id
        WHERE CAST(n.hadm_id AS BIGINT) = c.hadm_id
           OR (n.hadm_id IS NULL AND CAST(n.charttime AS TIMESTAMP) BETWEEN c.admittime AND c.dischtime)""")


def subject_uniform(subject_id, seed):
    # Per-patient value in [0, 1) so a patient's split does not depend on who else is in the cohort
    digest = hashlib.sha256(f'{seed}:{int(subject_id)}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') / 2 ** 64


def assign_splits(con, temporal_groups, val_frac, test_frac, seed):
    df = con.execute("SELECT subject_id, anchor_year_group FROM cohort ORDER BY subject_id").df()
    u = np.array([subject_uniform(s, seed) for s in df.subject_id])
    split = np.select([u < val_frac, u < val_frac + test_frac], ['validation', 'test'], 'train')
    df['split'] = np.where(df.anchor_year_group.isin(temporal_groups), 'temporal_test', split)
    con.register('split_df', df[['subject_id', 'split']])
    con.execute("CREATE TABLE splits AS SELECT * FROM split_df")
    con.execute("CREATE OR REPLACE TABLE cohort AS SELECT c.*, s.split FROM cohort c JOIN splits s USING (subject_id)")


def load_labs(con, hosp, table, name):
    con.execute(f"""
        CREATE TABLE {name} AS
        SELECT c.subject_id, c.split, CAST(l.itemid AS INT) itemid, CAST(l.valuenum AS DOUBLE) valuenum,
               l.flag IS NOT NULL AS abnormal
        FROM {src(hosp + '/labevents.csv.gz')} l
        JOIN {table} c ON CAST(l.hadm_id AS BIGINT) = c.hadm_id
        WHERE l.valuenum IS NOT NULL AND l.valuenum <> ''
          AND CAST(l.itemid AS INT) NOT IN ({', '.join(map(str, LAB_EXCLUDE))})
          AND CAST(l.charttime AS TIMESTAMP) < c.admittime + INTERVAL 1 DAY""")


def load_rx(con, hosp, table, name, rx_hours):
    con.execute(f"""
        CREATE TABLE {name} AS
        SELECT c.subject_id, lower(trim(p.drug)) AS drug, m.ingredients
        FROM {src(hosp + '/prescriptions.csv.gz')} p
        JOIN {table} c ON CAST(p.hadm_id AS BIGINT) = c.hadm_id
        LEFT JOIN rx_map m ON m.ndc = p.ndc
        WHERE p.drug IS NOT NULL AND coalesce(p.drug_type, '') <> 'BASE'
        {f"AND CAST(p.starttime AS TIMESTAMP) < c.admittime + INTERVAL {rx_hours} HOUR" if rx_hours else ''}""")


def build_tokens(con, hosp, dx_vocab, use_labs, use_meds, rx_vocab, rx_map, lab_tokens='all', rx_hours=0,
                 note_concepts=None, ref='cohort'):
    # ref: table of the admissions that fix the lab z-score statistics and the drug-name fallback (a frozen build)
    if dx_vocab == 'phecode':
        # Integer phecodes: the leaf level often splits one concept differently for ICD-9 and ICD-10
        parts = ["""SELECT DISTINCT c.subject_id, 'phe:' || split_part(m.phecode, '.', 1) AS token
                    FROM cohort c JOIN dx d USING (hadm_id)
                    JOIN phecode_map m ON m.icd_version = d.icd_version AND m.icd_code = d.icd_code""",
                 # Codes without a phecode: frailty and goals-of-care tokens via their ICD-10 equivalent
                 """SELECT DISTINCT c.subject_id, r.token
                    FROM cohort c JOIN dx d USING (hadm_id)
                    JOIN icd10_bridge b ON b.icd_version = d.icd_version AND b.icd_code = d.icd_code
                    JOIN context_rules r ON starts_with(b.icd10_code, r.prefix)
                    WHERE NOT EXISTS (SELECT 1 FROM phecode_map m
                                      WHERE m.icd_version = d.icd_version AND m.icd_code = d.icd_code)""",
                 # Delirium shares integer phecode 290 with dementia
                 f"""SELECT DISTINCT c.subject_id, 'dx:delirium' AS token
                    FROM cohort c JOIN dx d USING (hadm_id)
                    WHERE {' OR '.join(f"(d.icd_version = {v} AND regexp_matches(d.icd_code, '{p}'))"
                                       for v, p in DELIRIUM.items())}"""]
    else:
        parts = ["""SELECT DISTINCT c.subject_id, 'dx' || d.icd_version || ':' || d.icd_code AS token
                    FROM cohort c JOIN dx d USING (hadm_id)"""]
    if use_labs:
        load_labs(con, hosp, 'cohort', 'labs')
        if ref != 'cohort':
            load_labs(con, hosp, ref, 'ref_labs')
        # Lab z-score bins as in the NYU preprocessing; mean/std from the training split only
        cases = ' '.join(f"WHEN z < {b} THEN '({b})'" for b in LAB_BINS)
        parts.append(f"""
            SELECT DISTINCT l.subject_id, 'lab:' || l.itemid || '_' || CASE {cases} ELSE '(>10)' END AS token
            FROM (SELECT l.*, (l.valuenum - s.mu) / s.sd AS z FROM labs l JOIN (
                    SELECT itemid, avg(valuenum) mu, stddev_samp(valuenum) sd
                    FROM {'labs' if ref == 'cohort' else 'ref_labs'}
                    WHERE split = 'train' GROUP BY itemid HAVING stddev_samp(valuenum) > 0
                 ) s USING (itemid)) l
            {"WHERE l.abnormal" if lab_tokens == 'abnormal' else ''}""")
    if use_meds and rx_vocab == 'name':
        parts.append(f"""
            SELECT DISTINCT c.subject_id, 'rx:' || lower(trim(p.drug)) AS token
            FROM {src(hosp + '/prescriptions.csv.gz')} p
            JOIN cohort c ON CAST(p.hadm_id AS BIGINT) = c.hadm_id
            WHERE p.drug IS NOT NULL
            {f"AND CAST(p.starttime AS TIMESTAMP) < c.admittime + INTERVAL {rx_hours} HOUR" if rx_hours else ''}""")
    elif use_meds:
        # RxNorm ingredients via NDC; base solutions of IV mixtures are dropped
        con.execute(f"CREATE TABLE rx_map AS SELECT * FROM read_csv('{rx_map}', header=true, all_varchar=true)")
        load_rx(con, hosp, 'cohort', 'rx', rx_hours)
        if ref != 'cohort':
            load_rx(con, hosp, ref, 'ref_rx', rx_hours)
        # Rows without a mapped NDC take the most common ingredients of the same drug name
        con.execute(f"""
            CREATE TABLE rx_by_name AS
            SELECT drug, ingredients FROM (SELECT drug, ingredients, count(*) n FROM {'rx' if ref == 'cohort' else 'ref_rx'}
                                           WHERE ingredients IS NOT NULL GROUP BY 1, 2)
            QUALIFY row_number() OVER (PARTITION BY drug ORDER BY n DESC, ingredients) = 1""")
        con.execute("""
            CREATE OR REPLACE TABLE rx AS
            SELECT rx.subject_id, rx.drug, coalesce(rx.ingredients, b.ingredients) AS ingredients,
                   CASE WHEN rx.ingredients IS NOT NULL THEN 'ndc' WHEN b.ingredients IS NOT NULL THEN 'name' END AS via
            FROM rx LEFT JOIN rx_by_name b USING (drug)""")
        groups = ' '.join(f"WHEN starts_with(i, '{p}') THEN '{g}'" for p, g in RX_GROUPS.items())
        parts.append(f"""
            SELECT DISTINCT subject_id, 'rx:' || CASE {groups} ELSE i END AS token
            FROM (SELECT subject_id, unnest(string_split(ingredients, ';')) AS i FROM rx WHERE ingredients IS NOT NULL)""")
    if note_concepts:
        # UMLS concepts from admission-time note sections (note_concepts.py)
        paths = [note_concepts] if isinstance(note_concepts, str) else list(note_concepts)
        parts.append(f"""SELECT CAST(subject_id AS BIGINT) subject_id, token FROM read_parquet({paths})
                         WHERE CAST(subject_id AS BIGINT) IN (SELECT subject_id FROM cohort)""")
    con.execute("CREATE TABLE tokens AS " + '\nUNION\n'.join(parts))


def select_vocab(tokens, train_ids, min_count, max_prevalence):
    # tokens: distinct (subject_id, token) rows for all patients
    counts = tokens[tokens.subject_id.isin(train_ids)].groupby('token').size()
    counts = counts[counts >= min_count]
    # Tokens nearly every patient has (e.g. the phecode containing dementia) carry no information
    near_universal = sorted(counts[counts > max_prevalence * len(train_ids)].index)
    vocab = sorted(counts[counts <= max_prevalence * len(train_ids)].index)
    tokens = tokens[tokens.token.isin(vocab)]
    # Tokens present in exactly the same training patients cannot be told apart; merge them to one
    patients = tokens[tokens.subject_id.isin(train_ids)].groupby('token').subject_id.agg(lambda s: tuple(sorted(s)))
    groups = {g[0] + f'+{len(g) - 1}': g for g in patients.reset_index().groupby('subject_id').token.agg(sorted)
              if len(g) > 1}
    rename = {t: name for name, g in groups.items() for t in g}
    tokens = tokens.assign(token=tokens.token.map(lambda t: rename.get(t, t))).drop_duplicates()
    return tokens, sorted({rename.get(t, t) for t in vocab}), groups, near_universal


def export_features(con, out_dir, min_count, max_prevalence, label):
    train_ids = con.execute("SELECT subject_id FROM splits WHERE split = 'train'").df().subject_id
    tokens, vocab, groups, near_universal = select_vocab(
        con.execute("SELECT subject_id, token FROM tokens").df(), train_ids, min_count, max_prevalence)
    index = {t: i for i, t in enumerate(vocab)}
    stats = {}
    for split in SPLITS:
        pts = con.execute(f"SELECT subject_id, {label} FROM cohort WHERE split = '{split}' ORDER BY subject_id").df()
        if len(pts) == 0:
            continue
        row = {s: i for i, s in enumerate(pts.subject_id)}
        t = tokens[tokens.subject_id.isin(row)]
        x = csr_matrix((np.ones(len(t), dtype=np.float32),
                        (t.subject_id.map(row).values, t.token.map(index).values)),
                       shape=(len(pts), len(vocab)))
        y = pts[label].astype(int).values
        with open(os.path.join(out_dir, f'{split}_csr.pkl'), 'wb') as f:
            pickle.dump((x, y), f)
        with open(os.path.join(out_dir, f'{split}_ids.pkl'), 'wb') as f:
            pickle.dump(pts.subject_id.values, f)
        n_codes = np.asarray(x.sum(axis=1)).ravel()
        stats[split] = {'patients': small(len(pts)), f'{label}': small(y.sum()),
                        'codes_per_patient_median': float(np.median(n_codes)),
                        'patients_without_codes': small((n_codes == 0).sum())}
    with open(os.path.join(out_dir, 'vocab.json'), 'w') as f:
        json.dump(vocab, f)
    with open(os.path.join(out_dir, 'vocab_groups.json'), 'w') as f:
        json.dump(groups, f, indent=2)
    by_type = {}
    for t in vocab:
        by_type[t.split(':')[0]] = by_type.get(t.split(':')[0], 0) + 1
    return {'vocab_size': len(vocab), 'vocab_by_type': by_type, 'dropped_near_universal': near_universal,
            'merged_tokens': {'groups': len(groups), 'tokens': sum(len(g) for g in groups.values())}, 'splits': stats}


def export_notes(con, out_dir):
    out = {}
    for table, sections in [('discharge', DISCHARGE_SECTIONS), ('radiology', RADIOLOGY_SECTIONS)]:
        notes = con.execute(f"SELECT note_id, subject_id, hadm_id, text FROM {table}").fetchall()
        rows = to_long(notes, sections)
        con.execute(f"""CREATE TABLE {table}_sections (note_id VARCHAR, subject_id BIGINT, hadm_id BIGINT,
                        section VARCHAR, text VARCHAR, n_chars INT)""")
        if rows:
            con.executemany(f"INSERT INTO {table}_sections VALUES (?, ?, ?, ?, ?, ?)", rows)
        con.execute(f"""COPY (SELECT s.*, n.charttime FROM {table}_sections s JOIN {table} n USING (note_id))
                        TO '{out_dir}/{table}_sections.parquet' (FORMAT parquet)""")
        hs = header_stats((n[3] for n in notes), sections)
        out[table] = {'notes': small(hs['n_notes']),
                      'section_coverage': {s: small(c) for s, c in hs['coverage'].items()},
                      'frequent_unknown_headers': hs['frequent_unknown_headers']}
    return out


def summarize(con):
    q = lambda sql: con.execute(sql).fetchone()
    n, female, age_q1, age_med, age_q3 = q("""
        SELECT count(*), sum(CAST(gender = 'F' AS INT)),
               quantile_cont(age, 0.25), median(age), quantile_cont(age, 0.75) FROM cohort""")
    out = {'patients': small(n), 'female': small(female),
           'age_median_iqr': [float(age_med), float(age_q1), float(age_q3)]}
    for col in [f'adrd_{s}' for s in SUBTYPES] + ['adrd_principal', 'hospital_expire_flag', 'death_1y', 'readmit_30d']:
        out[col] = small(q(f"SELECT sum(CAST({col} AS INT)) FROM cohort")[0])
    out['anchor_year_group'] = {g: small(c) for g, c in con.execute(
        "SELECT anchor_year_group, count(*) FROM cohort GROUP BY 1 ORDER BY 1").fetchall()}
    out['split'] = {s: small(c) for s, c in con.execute(
        "SELECT split, count(*) FROM cohort GROUP BY 1 ORDER BY 1").fetchall()}
    out['with_discharge_note'] = small(q(
        "SELECT count(DISTINCT hadm_id) FROM discharge")[0])
    return out


def main():
    home = os.path.expanduser('~/data/mimic')
    parser = argparse.ArgumentParser(description='Build the VIGNETTE ADRD cohort')
    parser.add_argument('--mimic_dir', type=str, default=f'{home}/mimic-iv/2.2', help='MIMIC-IV root (contains hosp/)')
    parser.add_argument('--note_dir', type=str, default=f'{home}/mimic-iv-note/2.2', help='MIMIC-IV-Note root (contains note/)')
    parser.add_argument('--out_dir', type=str, default=f'{home}/derived/vignette', help='output directory')
    parser.add_argument('--min_age', type=int, default=50, help='minimum age at index admission')
    parser.add_argument('--dx_vocab', type=str, default='phecode', choices=['phecode', 'icd'],
                        help='phecode harmonizes ICD-9 and ICD-10; icd keeps raw codes per version')
    parser.add_argument('--phecode_map', type=str, default=f'{home}/maps/Phecode_map_v1_2_icd9_icd10cm.csv')
    parser.add_argument('--hfrs_table', type=str, default=f'{home}/maps/hfrs_gilbert2018_tableA2.csv',
                        help='HFRS ICD-10 categories (Gilbert et al. 2018, Table A2)')
    parser.add_argument('--gem_dir', type=str, default=f'{home}/maps/gems', help='CMS 2018 ICD-10-CM GEMs')
    parser.add_argument('--no_labs', action='store_true', help='skip first-24h lab features')
    parser.add_argument('--lab_tokens', type=str, default='all', choices=['all', 'abnormal'],
                        help='abnormal keeps only results outside the lab reference range (labevents.flag)')
    parser.add_argument('--no_meds', action='store_true', help='skip prescription features')
    parser.add_argument('--note_concepts', type=str, help='note_concepts.parquet from note_concepts.py (note: tokens)')
    parser.add_argument('--rx_hours', type=int, default=0,
                        help='keep prescriptions started before admission + this many hours (0 = whole stay)')
    parser.add_argument('--rx_vocab', type=str, default='ingredient', choices=['ingredient', 'name'],
                        help='ingredient maps NDCs to RxNorm ingredients; name keeps raw drug names')
    parser.add_argument('--rx_map', type=str, default=f'{home}/maps/rxnorm_ndc_ingredients.csv',
                        help='NDC -> ingredient table from rxnorm_ndc_map.py')
    parser.add_argument('--min_count', type=int, default=10, help='minimum training patients per code')
    parser.add_argument('--max_prevalence', type=float, default=0.95, help='maximum share of training patients per code')
    parser.add_argument('--temporal_test_groups', type=str, default='2017 - 2019',
                        help='comma-separated anchor_year_group values held out for temporal replication')
    parser.add_argument('--val_frac', type=float, default=0.1)
    parser.add_argument('--test_frac', type=float, default=0.1)
    parser.add_argument('--allow_missing_note', action='store_true', help='keep index admissions without a discharge note')
    parser.add_argument('--label', type=str, default='hospital_expire_flag',
                        choices=['hospital_expire_flag', 'death_1y', 'readmit_30d'], help='y in the *_csr.pkl files')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    hosp = os.path.join(args.mimic_dir, 'hosp')
    con = duckdb.connect()

    attrition = build_cohort(con, hosp, args.min_age)
    load_notes(con, args.note_dir)
    if not args.allow_missing_note:
        con.execute("DELETE FROM cohort WHERE hadm_id NOT IN (SELECT hadm_id FROM discharge)")
        attrition.append(('index admission has a discharge note', con.execute("SELECT count(*) FROM cohort").fetchone()[0]))
    con.execute("DELETE FROM radiology WHERE hadm_id NOT IN (SELECT hadm_id FROM cohort)")
    assign_splits(con, [g.strip() for g in args.temporal_test_groups.split(',')],
                  args.val_frac, args.test_frac, args.seed)

    if args.dx_vocab == 'phecode':
        load_phecodes(con, args.phecode_map)
        load_context_rules(con, args.hfrs_table, args.gem_dir)
    build_tokens(con, hosp, args.dx_vocab, not args.no_labs, not args.no_meds, args.rx_vocab, args.rx_map, args.lab_tokens, args.rx_hours,
                 args.note_concepts)
    summary = {'attrition': [(step, small(n)) for step, n in attrition], 'cohort': summarize(con)}
    if not args.no_meds and args.rx_vocab == 'ingredient':
        n_rx, by_ndc, by_name = con.execute("""
            SELECT count(*), count(*) FILTER (WHERE via = 'ndc'), count(*) FILTER (WHERE via = 'name') FROM rx""").fetchone()
        summary['rx_row_coverage'] = {'via_ndc': round(by_ndc / n_rx, 4), 'via_drug_name': round(by_name / n_rx, 4),
                                      'unmapped': round(1 - (by_ndc + by_name) / n_rx, 4)}
    if args.dx_vocab == 'phecode':
        summary['dx_row_coverage'] = {f'icd{v}': {'phecode': round(p / n, 4), 'context_only': round(x / n, 4)}
                                      for v, n, p, x in con.execute("""
            SELECT d.icd_version, count(*),
                   count(*) FILTER (WHERE m.has_phe),
                   count(*) FILTER (WHERE NOT coalesce(m.has_phe, false) AND EXISTS (
                       SELECT 1 FROM icd10_bridge b JOIN context_rules r ON starts_with(b.icd10_code, r.prefix)
                       WHERE b.icd_version = d.icd_version AND b.icd_code = d.icd_code))
            FROM cohort c JOIN dx d USING (hadm_id)
            LEFT JOIN (SELECT DISTINCT icd_version, icd_code, true AS has_phe FROM phecode_map) m
                   ON m.icd_version = d.icd_version AND m.icd_code = d.icd_code
            GROUP BY 1 ORDER BY 1""").fetchall()}
    summary['features'] = export_features(con, args.out_dir, args.min_count, args.max_prevalence, args.label)
    summary['notes'] = export_notes(con, args.out_dir)
    con.execute(f"COPY cohort TO '{args.out_dir}/cohort.parquet' (FORMAT parquet)")
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
