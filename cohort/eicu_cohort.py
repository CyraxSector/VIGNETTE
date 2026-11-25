"""
ADRD cohort and structured tokens from eICU-CRD 2.0 with the diagnosis rules of build_cohort.py.
"""
import argparse
import json
import os
import re
from collections import defaultdict

import duckdb
import pandas as pd

from adrd_codes import adrd_subtype
from build_cohort import LAB_BINS, RX_GROUPS, build_tokens, load_context_rules, load_phecodes, small, src
from rxnorm_ndc_map import rrf

# Labs and drugs: from before ICU admission up to this many minutes after it
WINDOW_MINUTES = 1440
ICD9 = re.compile(r'^(\d{3}(\.\d{1,2})?|E\d{3}(\.\d)?|V\d{2}(\.\d{1,2})?)$')
ICD10 = re.compile(r'^[A-Z]\d[0-9A-Z](\.[0-9A-Z]{1,4})?$')
EICU_LABS = {
    'creatinine': (50912, 1), 'sodium': (50983, 1), 'BUN': (51006, 1), 'potassium': (50971, 1),
    'Hct': (51221, 1), 'glucose': (50931, 1), 'chloride': (50902, 1), 'WBC x 1000': (51301, 1),
    'Hgb': (51222, 1), 'platelets x 1000': (51265, 1), 'RBC': (51279, 1), 'calcium': (50893, 1),
    'MCV': (51250, 1), 'MCHC': (51249, 1), 'bicarbonate': (50882, 1), 'RDW': (51277, 1), 'MCH': (51248, 1),
    'anion gap': (50868, 1), '-lymphs': (51244, 1), '-monos': (51254, 1), 'albumin': (50862, 1),
    '-eos': (51200, 1), 'AST (SGOT)': (50878, 1), 'ALT (SGPT)': (50861, 1), '-basos': (51146, 1),
    'total protein': (50976, 1), 'alkaline phos.': (50863, 1), 'magnesium': (50960, 1),
    'total bilirubin': (50885, 1), '-polys': (51256, 1), 'PT - INR': (51237, 1), 'PT': (51274, 1),
    'phosphate': (50970, 1), 'PTT': (51275, 1), 'paO2': (50821, 1), 'paCO2': (50818, 1), 'pH': (50820, 1),
    'urinary specific gravity': (51498, 1), 'lactate': (50813, 1), 'CPK': (50910, 1), 'TSH': (50993, 1),
    'triglycerides': (51000, 1), 'ionized calcium': (50808, 1 / 4.008), 'direct bilirubin': (50883, 1),
    'Total CO2': (50804, 1), 'total cholesterol': (50907, 1), 'CPK-MB': (50911, 1), 'lipase': (50956, 1),
    '-bands': (51144, 1), 'LDL': (50905, 1), 'Vancomycin - trough': (51009, 1),
    'Vancomycin - random': (51009, 1), 'Vancomycin - peak': (51009, 1), 'Fe': (50952, 1),
    'fibrinogen': (51214, 1), 'troponin - T': (51003, 1), 'Ferritin': (50924, 1), 'Vitamin B12': (51010, 1),
    'CPK-MB INDEX': (50908, 1), 'TIBC': (50953, 1), 'free T4': (50995, 1), 'amylase': (50867, 1),
    'LDH': (50954, 1), 'ESR': (51288, 1), 'serum osmolality': (50964, 1), 'CRP': (50889, 10),
    'cortisol': (50909, 1), 'uric acid': (51007, 1), 'Digoxin': (50917, 1), 'reticulocyte count': (51283, 1),
    'transferrin': (50998, 1), 'haptoglobin': (50935, 1), 'protein - CSF': (51802, 1), 'Phenytoin': (50967, 1)}
# Drug names: RxNorm and the drug vocabularies it redistributes.
DRUG_SOURCES = ['RXNORM', 'VANDF', 'MMSL', 'NDDF', 'USP', 'GS', 'DRUGBANK', 'MTHSPL']
# Brand names that are ordinary words in eICU drug names.
EXCLUDED_DRUG_TERMS = {('excel',)}


def parse_icd(field):
    out = []
    for code in str(field or '').upper().split(','):
        code = code.strip()
        version = 9 if ICD9.match(code) else 10 if ICD10.match(code) else None
        if version:
            out.append((version, code.replace('.', '')))
    return out


def age(value):
    value = str(value).strip()
    if value == '> 89':
        return 90
    return int(value) if value.isdigit() else None


def diagnosis_codes(diagnosis):
    rows = [(s, v, c) for s, field in zip(diagnosis.patientunitstayid, diagnosis.icd9code) for v, c in parse_icd(field)]
    return pd.DataFrame(rows, columns=['patientunitstayid', 'icd_version', 'icd_code']).drop_duplicates()


def eligible(patient, codes, min_age=50):
    # One hospital stay per patient with an ADRD code in any of its ICU stays; returns the first ICU stay of each.
    patient = patient.copy()
    patient['age_years'] = patient.age.map(age)
    adrd = codes[[adrd_subtype(c, v) is not None for v, c in zip(codes.icd_version, codes.icd_code)]]
    stays = patient[patient.patientunitstayid.isin(adrd.patientunitstayid)].patienthealthsystemstayid.unique()
    first = (patient[patient.patienthealthsystemstayid.isin(stays)]
             .sort_values(['patienthealthsystemstayid', 'unitvisitnumber'])
             .drop_duplicates('patienthealthsystemstayid'))
    attrition = [('hospital stays with an ADRD code', len(first))]
    first = first.sort_values(['uniquepid', 'hospitaldischargeyear', 'patienthealthsystemstayid'])
    first = first.drop_duplicates('uniquepid')
    attrition.append(('one stay per patient', len(first)))
    first = first[first.age_years >= min_age]
    attrition.append((f'age >= {min_age}', len(first)))
    first = first[first.gender.isin(['Female', 'Male']) & first.hospitaldischargestatus.isin(['Alive', 'Expired'])]
    attrition.append(('known sex and hospital discharge status', len(first)))
    return first.reset_index(drop=True), attrition


def past_history_only(patient, past_history, cohort_pids):
    # Patients with dementia in pastHistory but never an ADRD code in an eligible stay.
    hit = past_history[past_history.pasthistorypath.str.contains('dementia', case=False, na=False)]
    pids = set(patient[patient.patientunitstayid.isin(hit.patientunitstayid)].uniquepid)
    return len(pids - set(cohort_pids))


def diagnosis_tokens(cohort, codes, phecode_map, hfrs_table, gem_dir):
    # The diagnosis parts of build_cohort.build_tokensb on the first ICU stay.
    con = duckdb.connect()
    con.register('cohort_df', pd.DataFrame({'subject_id': cohort.uniquepid.values,
                                            'hadm_id': cohort.patientunitstayid.values}))
    con.execute('CREATE TABLE cohort AS SELECT * FROM cohort_df')
    con.register('dx_df', codes.rename(columns={'patientunitstayid': 'hadm_id'}))
    con.execute('CREATE TABLE dx AS SELECT hadm_id, CAST(icd_version AS INT) icd_version, icd_code FROM dx_df')
    load_phecodes(con, phecode_map)
    load_context_rules(con, hfrs_table, gem_dir)
    build_tokens(con, None, 'phecode', use_labs=False, use_meds=False, rx_vocab=None, rx_map=None)
    return con.execute('SELECT subject_id AS uniquepid, token FROM tokens ORDER BY 1, 2').df()


def in_window(df, offset):
    return df[pd.to_numeric(df[offset], errors='coerce') < WINDOW_MINUTES]


def z_bin(z):
    return next((f'({b})' for b in LAB_BINS if z < b), '(>10)')


def lab_reference(con, hosp, items):
    # Per MIMIC-IV item: most common unit and reference range over all of labevents; train mean and SD in the
    # first-day window of the cohort.
    ids = ', '.join(map(str, sorted(items)))
    con.execute(f"""
        CREATE OR REPLACE TABLE ref AS
        WITH l AS (SELECT CAST(itemid AS INT) itemid, valueuom, TRY_CAST(ref_range_lower AS DOUBLE) lower,
                          TRY_CAST(ref_range_upper AS DOUBLE) upper
                   FROM {src(hosp + '/labevents.csv.gz')}
                   WHERE CAST(itemid AS INT) IN ({ids}) AND valuenum IS NOT NULL AND valuenum <> ''),
        u AS (SELECT itemid, valueuom AS unit, count(*) / sum(count(*)) OVER (PARTITION BY itemid) AS unit_share
              FROM l GROUP BY 1, 2 QUALIFY row_number() OVER (PARTITION BY itemid ORDER BY count(*) DESC, 2) = 1),
        r AS (SELECT itemid, lower, upper, count(*) / sum(count(*)) OVER (PARTITION BY itemid) AS range_share
              FROM l GROUP BY 1, 2, 3
              QUALIFY row_number() OVER (PARTITION BY itemid ORDER BY count(*) DESC, 2, 3) = 1)
        SELECT * FROM u JOIN r USING (itemid)""")
    out = con.execute(f"""
        WITH w AS (SELECT c.split, CAST(l.itemid AS INT) itemid, CAST(l.valuenum AS DOUBLE) v,
                          l.flag IS NOT NULL AS flagged
                   FROM {src(hosp + '/labevents.csv.gz')} l JOIN cohort c ON CAST(l.hadm_id AS BIGINT) = c.hadm_id
                   WHERE CAST(l.itemid AS INT) IN ({ids}) AND l.valuenum IS NOT NULL AND l.valuenum <> ''
                     AND CAST(l.charttime AS TIMESTAMP) < c.admittime + INTERVAL 1 DAY),
        o AS (SELECT w.*, coalesce(w.v < r.lower, false) OR coalesce(w.v > r.upper, false) AS outside
              FROM w JOIN ref r USING (itemid))
        SELECT r.*, avg(v) FILTER (split = 'train') mu, stddev_samp(v) FILTER (split = 'train') sd,
               count(o.itemid) n_rows, avg(CAST(flagged AS INT)) flagged_share, avg(CAST(outside AS INT)) outside_share,
               avg(CAST(flagged = outside AS INT)) agreement
        FROM ref r LEFT JOIN o USING (itemid) GROUP BY ALL ORDER BY itemid""").df()
    return out.set_index('itemid')


def rename_merged(tokens, groups):
    rename = {t: g for g, members in groups.items() for t in members}
    return tokens.assign(token=tokens.token.map(lambda t: rename.get(t, t))).drop_duplicates()


def lab_tokens(labs, stats, groups):
    labs = labs[labs.labname.isin(EICU_LABS)].copy()
    item = labs.labname.map(lambda n: EICU_LABS[n][0])
    value = pd.to_numeric(labs.labresult, errors='coerce') * labs.labname.map(lambda n: EICU_LABS[n][1])
    s = stats.reindex(item.values).set_index(labs.index)
    keep = value.notna() & s.sd.gt(0) & ((value < s.lower) | (value > s.upper))
    z = (value - s.mu) / s.sd
    return rename_merged(pd.DataFrame({'uniquepid': labs.uniquepid[keep],
                                       'token': [f'lab:{i}_{z_bin(v)}' for i, v in zip(item[keep], z[keep])]}),
                         groups)


def words(text):
    return tuple(re.findall(r'[a-z0-9]+', str(text).lower()))


def drug_terms(rrf_dir):
    # Names of RxNorm IN, PIN, MIN and BN concepts from DRUG_SOURCES -> ingredients; an IN name maps to itself only.
    con = duckdb.connect()
    con.execute(f"""CREATE TABLE names AS SELECT RXCUI, SAB, TTY, lower(STR) AS STR FROM {rrf(rrf_dir, 'RXNCONSO')}
                    WHERE SAB IN ({', '.join(f"'{s}'" for s in DRUG_SOURCES)})""")
    con.execute("""CREATE TABLE kind AS SELECT DISTINCT RXCUI, TTY FROM names
                   WHERE SAB = 'RXNORM' AND TTY IN ('IN', 'PIN', 'MIN', 'BN')""")
    con.execute("CREATE TABLE ing AS SELECT DISTINCT RXCUI, STR FROM names WHERE SAB = 'RXNORM' AND TTY = 'IN'")
    rows = con.execute(f"""
        WITH to_in AS (
            SELECT RXCUI AS c, RXCUI AS i FROM kind WHERE TTY = 'IN'
            UNION
            SELECT r.RXCUI1, r.RXCUI2 FROM {rrf(rrf_dir, 'RXNREL')} r
            JOIN kind k ON k.RXCUI = r.RXCUI1 AND k.TTY IN ('BN', 'PIN', 'MIN')
            JOIN kind i ON i.RXCUI = r.RXCUI2 AND i.TTY = 'IN'
            WHERE r.SAB = 'RXNORM' AND r.RELA IN ('has_tradename', 'tradename_of', 'has_form', 'form_of',
                                                  'has_part', 'part_of'))
        SELECT DISTINCT n.STR, ing.STR FROM names n JOIN (SELECT DISTINCT RXCUI FROM kind) k USING (RXCUI)
        JOIN to_in t ON t.c = n.RXCUI JOIN ing ON ing.RXCUI = t.i""").fetchall()
    terms = defaultdict(set)
    for term, ingredient in rows:
        if words(term) and words(term) not in EXCLUDED_DRUG_TERMS:
            terms[words(term)].add(ingredient)
    own = defaultdict(set)
    for (name,) in con.execute('SELECT STR FROM ing').fetchall():
        own[words(name)].add(name)
    return {t: own.get(t, ings) for t, ings in terms.items()}


def match_drug(name, terms):
    # Whole-word matches of overlapping matches the longest wins.
    w = words(name)
    longest = max(map(len, terms), default=0)
    spans = sorted(((i, j) for i in range(len(w)) for j in range(i + 1, min(len(w), i + longest) + 1)
                    if w[i:j] in terms), key=lambda s: (s[0] - s[1], s[0]))
    taken, out = set(), set()
    for i, j in spans:
        if taken.isdisjoint(range(i, j)):
            taken.update(range(i, j))
            out |= terms[w[i:j]]
    return out


def drug_token_map(names, terms, vocab, groups):
    # distinct eICU drug names
    rename = {t: g for g, members in groups.items() for t in members}
    out = {}
    for name in names:
        toks = set()
        for ing in match_drug(name, terms):
            tok = 'rx:' + next((g for p, g in RX_GROUPS.items() if ing.startswith(p)), ing)
            toks.add(rename.get(tok, tok))
        out[name] = sorted(toks & set(vocab))
    return out


def drug_tokens(meds, token_map):
    # meds: uniquepid, drugname of in-window rows that were not cancelled
    pairs = [(p, t) for p, n in zip(meds.uniquepid, meds.drugname) for t in token_map.get(n, [])]
    return pd.DataFrame(pairs, columns=['uniquepid', 'token']).drop_duplicates()


def shared_vocabulary(vocab, groups, token_map):
    # A3 tokens with an eICU mapping.
    items = {i for i, _ in EICU_LABS.values()}
    drugs = {t for toks in token_map.values() for t in toks}

    def mapped(tok):
        prefix = tok.split(':')[0]
        if prefix == 'lab':
            return any(int(re.match(r'lab:(\d+)_', t).group(1)) in items for t in groups.get(tok, [tok]))
        return tok in drugs if prefix == 'rx' else True
    return [t for t in vocab if mapped(t)]


def beta_mass(topics, shared):
    # topics: token, beta_0..beta_{T-1}; share of each topic's beta mass on the shared vocabulary
    b = topics.set_index('token').astype(float)
    return (b[b.index.isin(shared)].sum() / b.sum()).round(3).tolist()


def feasibility(cohort, attrition, n_past_only, tokens):
    # Counts only. tokens: uniquepid, token for the cohort
    def has(prefix):
        return tokens[tokens.token.str.startswith(prefix)].uniquepid.nunique()
    per_hospital = cohort.groupby('hospitalid').size()
    n = len(cohort)
    return {'attrition': [(step, small(k)) for step, k in attrition],
            'dementia_in_past_history_only': small(n_past_only),
            'patients': small(n), 'hospitals': int((per_hospital > 0).sum()),
            'hospitals_with_10_or_more': int((per_hospital >= 10).sum()),
            'share_with_token': {p: round(has(p) / n, 3) if n else None
                                 for p in ['phe:', 'hfrs:', 'goc:', 'dx:', 'lab:', 'rx:']}}


def gate(feas, mass, min_patients=1500, min_hospitals=20, min_mass=0.7, min_share=0.5):
    n = feas['patients'] if isinstance(feas['patients'], int) else 0
    checks = {'patients': n >= min_patients, 'hospitals': feas['hospitals'] >= min_hospitals,
              'beta_mass': min(mass) >= min_mass,
              'lab_share': (feas['share_with_token']['lab:'] or 0) >= min_share,
              'drug_share': (feas['share_with_token']['rx:'] or 0) >= min_share}
    return {'checks': checks, 'feasible': all(checks.values())}


def read(path, columns, where=''):
    src = f"read_csv('{path}', header=true, all_varchar=true, quote='\"', escape='\"')"
    return duckdb.sql(f"SELECT {', '.join(columns)} FROM {src} {where}").df()


def main():
    home = os.path.expanduser('~/data')
    parser = argparse.ArgumentParser(description='eICU-CRD ADRD cohort, tokens on the shared vocabulary, feasibility')
    parser.add_argument('--eicu_dir', default=f'{home}/eicu-collaborative-research-database-2.0')
    parser.add_argument('--build_dir', default=f'{home}/mimic/derived/vignette_abnlab_rx24', help='A3 input build')
    parser.add_argument('--topics', default=f'{home}/mimic/derived/vignette_runs/step4/runs/A3/T4/seed0/topics.parquet')
    parser.add_argument('--lab_reference', default=f'{home}/mimic/derived/vignette_eicu/lab_reference.csv')
    parser.add_argument('--rrf_dir', default=f'{home}/mimic/maps/rxnorm/rrf')
    parser.add_argument('--phecode_map', default=f'{home}/mimic/maps/Phecode_map_v1_2_icd9_icd10cm.csv')
    parser.add_argument('--hfrs_table', default=f'{home}/mimic/maps/hfrs_gilbert2018_tableA2.csv')
    parser.add_argument('--gem_dir', default=f'{home}/mimic/maps/gems')
    parser.add_argument('--out_dir', default=f'{home}/mimic/derived/vignette_eicu')
    parser.add_argument('--min_stays', type=int, default=10, help='drug names fixing V: seen in this many stays')
    args = parser.parse_args()
    d = args.eicu_dir + '/'
    vocab = json.load(open(f'{args.build_dir}/vocab.json'))
    groups = json.load(open(f'{args.build_dir}/vocab_groups.json'))

    patient = read(d + 'patient.csv.gz', ['uniquepid', 'patienthealthsystemstayid', 'patientunitstayid',
                                          'unitvisitnumber', 'hospitaldischargeyear', 'hospitalid', 'age', 'gender',
                                          'hospitaldischargestatus'])
    for c in ['patienthealthsystemstayid', 'patientunitstayid', 'unitvisitnumber', 'hospitaldischargeyear']:
        patient[c] = pd.to_numeric(patient[c])
    codes = diagnosis_codes(read(d + 'diagnosis.csv.gz', ['CAST(patientunitstayid AS BIGINT) patientunitstayid',
                                                          'icd9code'], "WHERE coalesce(icd9code, '') <> ''"))
    cohort, attrition = eligible(patient, codes)
    ph = read(d + 'pastHistory.csv.gz', ['CAST(patientunitstayid AS BIGINT) patientunitstayid', 'pasthistorypath'],
              "WHERE pasthistorypath ILIKE '%dementia%'")
    n_past_only = past_history_only(patient, ph, cohort.uniquepid)

    stays = ', '.join(map(str, cohort.patientunitstayid))
    pid = cohort.set_index('patientunitstayid').uniquepid
    window = f'WHERE patientunitstayid IN ({stays}) AND TRY_CAST({{}} AS INT) < {WINDOW_MINUTES}'
    labs = read(d + 'lab.csv.gz', ['CAST(patientunitstayid AS BIGINT) s', 'labname', 'labresult'],
                window.format('labresultoffset'))
    meds = read(d + 'medication.csv.gz', ['CAST(patientunitstayid AS BIGINT) s', 'drugname'],
                window.format('drugstartoffset') + " AND drugordercancelled <> 'Yes'")
    labs['uniquepid'], meds['uniquepid'] = labs.s.map(pid), meds.s.map(pid)

    # V from the drug names of the whole of eICU (names only), as logged before any token was built
    names = read(d + 'medication.csv.gz', ['drugname'], f"""
        WHERE TRY_CAST(drugstartoffset AS INT) < {WINDOW_MINUTES} AND drugordercancelled <> 'Yes'
          AND coalesce(trim(drugname), '') <> '' GROUP BY drugname
        HAVING count(DISTINCT patientunitstayid) >= {args.min_stays}""").drugname
    terms = drug_terms(args.rrf_dir)
    shared = shared_vocabulary(vocab, groups, drug_token_map(names, terms, vocab, groups))
    mass = beta_mass(duckdb.sql(f"SELECT * FROM read_parquet('{args.topics}')").df(), shared)

    ref = pd.read_csv(args.lab_reference).set_index('itemid')
    tokens = pd.concat([
        diagnosis_tokens(cohort, codes, args.phecode_map, args.hfrs_table, args.gem_dir),
        lab_tokens(labs, ref, groups),
        drug_tokens(meds, drug_token_map(meds.drugname.dropna().unique(), terms, vocab, groups))])
    tokens = rename_merged(tokens, groups)
    tokens = tokens[tokens.token.isin(shared)].drop_duplicates()

    named = meds.drugname.fillna('').str.strip() != ''
    ingredients = {n: bool(match_drug(n, terms)) for n in meds.drugname[named].unique()}
    with_ing = meds[named & meds.drugname.map(ingredients).fillna(False).astype(bool)]
    feas = feasibility(cohort, attrition, n_past_only, tokens)
    feas.update({
        'shared_vocabulary': {p: [sum(t.startswith(p) for t in shared), sum(t.startswith(p) for t in vocab)]
                              for p in ['phe:', 'hfrs:', 'goc:', 'dx:', 'lab:', 'rx:']},
        'beta_mass_on_shared': mass,
        'medication_rows': {'in_window': small(len(meds)), 'share_named': round(named.mean(), 3),
                            'share_with_ingredient': round(len(with_ing) / len(meds), 3),
                            'patients_with_ingredient': round(with_ing.uniquepid.nunique() / len(cohort), 3)},
        'tokens_per_patient_median': float(tokens.groupby('uniquepid').size().median())})
    feas['gate'] = gate(feas, mass)
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(feas, open(f'{args.out_dir}/feasibility.json', 'w'), indent=1)
    json.dump(shared, open(f'{args.out_dir}/shared_vocab.json', 'w'))
    for name, df in [('cohort', cohort), ('tokens', tokens)]:
        duckdb.from_df(df).write_parquet(f'{args.out_dir}/{name}.parquet')
    print(json.dumps(feas, indent=1))


if __name__ == '__main__':
    main()
