"""
eICU-CRD cohort rules on invented ICU stays (no eICU rows).
"""
import duckdb
import pandas as pd

import eicu_cohort as ec
from conftest import GEMS, HFRS, PHECODES

# uniquepid, patienthealthsystemstayid, patientunitstayid, unitvisitnumber, year, hospitalid, age, gender, status
#   A: two hospital stays with ADRD codes; the 2014 stay is kept, and its first ICU stay (11)
#   B: aged > 89; ADRD code only in the second ICU stay of the hospital stay, tokens from the first (21)
#   C: aged 45; D: sex unknown; E: no ADRD code (dementia in pastHistory only)
PATIENT = [('A', 1, 12, 2, 2014, 7, '80', 'Female', 'Alive'), ('A', 1, 11, 1, 2014, 7, '80', 'Female', 'Alive'),
           ('A', 2, 13, 1, 2015, 7, '81', 'Female', 'Expired'),
           ('B', 3, 21, 1, 2015, 8, '> 89', 'Male', 'Expired'), ('B', 3, 22, 2, 2015, 8, '> 89', 'Male', 'Expired'),
           ('C', 4, 31, 1, 2014, 8, '45', 'Male', 'Alive'), ('D', 5, 41, 1, 2014, 9, '70', 'Unknown', 'Alive'),
           ('E', 6, 51, 1, 2014, 9, '75', 'Female', 'Alive')]
DIAGNOSIS = [(11, '331.0, G30.9'), (11, '401.9, I10'), (11, '293.0'), (12, 'V49.86, Z66'), (13, 'F03.90'),
             (22, '294.10, F02.80'), (21, '401.9'), (21, 'E888.9'), (31, 'G30.9'), (41, 'F03.90'), (51, 'I10'),
             (51, ''), (51, None)]


def patient():
    cols = ['uniquepid', 'patienthealthsystemstayid', 'patientunitstayid', 'unitvisitnumber',
            'hospitaldischargeyear', 'hospitalid', 'age', 'gender', 'hospitaldischargestatus']
    return pd.DataFrame(PATIENT, columns=cols)


def codes():
    return ec.diagnosis_codes(pd.DataFrame(DIAGNOSIS, columns=['patientunitstayid', 'icd9code']))


def test_parse_icd_tells_the_versions_apart():
    assert ec.parse_icd('331.0, G30.9') == [(9, '3310'), (10, 'G309')]
    assert ec.parse_icd('V49.86, Z66') == [(9, 'V4986'), (10, 'Z66')]
    assert ec.parse_icd('E888.9, E11.9') == [(9, 'E8889'), (10, 'E119')]
    assert ec.parse_icd('038') == [(9, '038')] and ec.parse_icd('S72.001A') == [(10, 'S72001A')]
    assert ec.parse_icd(None) == [] and ec.parse_icd('not a code') == []


def test_age():
    assert ec.age('> 89') == 90 and ec.age('67') == 67 and ec.age('') is None


def test_eligible():
    cohort, attrition = ec.eligible(patient(), codes())
    assert cohort.uniquepid.tolist() == ['A', 'B']
    assert cohort.patientunitstayid.tolist() == [11, 21], 'first ICU stay of the earliest hospital stay'
    assert cohort.age_years.tolist() == [80, 90]
    assert [k for _, k in attrition] == [5, 4, 3, 2]


def test_past_history_only():
    ph = pd.DataFrame({'patientunitstayid': [51, 11, 31],
                       'pasthistorypath': ['notes/Past History/Organ Systems/Neurologic/Dementia/dementia',
                                           'notes/.../Neurologic/Dementia/dementia', 'notes/.../Cardiovascular/CHF']})
    assert ec.past_history_only(patient(), ph, ['A', 'B']) == 1


def test_diagnosis_tokens_follow_the_mimic_rules(tmp_path):
    pd.DataFrame(PHECODES, columns=['ICD', 'Flag', 'Phecode']).to_csv(tmp_path / 'phecodes.csv', index=False)
    pd.DataFrame(HFRS, columns=['icd10_category', 'description', 'points']).to_csv(tmp_path / 'hfrs.csv', index=False)
    (tmp_path / 'gems').mkdir()
    (tmp_path / 'gems' / '2018_I9gem.txt').write_text('\n'.join(GEMS) + '\n')
    cohort, _ = ec.eligible(patient(), codes())
    tok = ec.diagnosis_tokens(cohort, codes(), str(tmp_path / 'phecodes.csv'), str(tmp_path / 'hfrs.csv'),
                              str(tmp_path / 'gems'))
    got = {p: sorted(g.token) for p, g in tok.groupby('uniquepid')}
    # A: Alzheimer's (290), hypertension (401), ICD-9 delirium; the DNR code is in a later ICU stay (12), not used
    assert got['A'] == ['dx:delirium', 'phe:290', 'phe:401']
    # B: tokens from the first ICU stay only; E888.9 reaches falls through the GEMs
    assert got['B'] == ['hfrs:falls', 'phe:401']


def test_window():
    df = pd.DataFrame({'labresultoffset': ['-300', '0', '1439', '1440', '5000', None]})
    assert ec.in_window(df, 'labresultoffset').labresultoffset.tolist() == ['-300', '0', '1439']


def test_z_bin_matches_the_mimic_labels():
    assert [ec.z_bin(z) for z in [-11, -0.7, 0, 0.5, 2, 12]] == ['(-10)', '(-0.5)', '(0.5)', '(1)', '(3)', '(>10)']


def test_lab_tokens_abnormal_only_converted_and_merged():
    stats = pd.DataFrame({'mu': [1.0, 20, 300, 250], 'sd': [0.5, 30, 60, 50], 'lower': [0.5, 0, 250, 200],
                          'upper': [1.1, 5, 400, 360]}, index=[50912, 50889, 50953, 50998])
    labs = pd.DataFrame([('A', 'creatinine', '2.0'), ('A', 'creatinine', '0.9'), ('B', 'CRP', '5'),
                         ('B', 'bedside glucose', '400'), ('B', 'creatinine', 'pending'),
                         ('C', 'TIBC', '200'), ('C', 'transferrin', '150')],
                        columns=['uniquepid', 'labname', 'labresult'])
    groups = {'lab:50953_(-1)+1': ['lab:50953_(-1)', 'lab:50998_(-1)']}
    got = ec.lab_tokens(labs, stats, groups)
    # CRP 5 mg/dL is 50 mg/L, z = 1; the normal creatinine, unmapped and non-numeric rows give nothing
    assert sorted(map(tuple, got.values)) == [('A', 'lab:50912_(3)'), ('B', 'lab:50889_(3)'),
                                              ('C', 'lab:50953_(-1)+1')]


TERMS = {('acetaminophen',): {'acetaminophen'}, ('hydrocodone',): {'hydrocodone'}, ('insulin',): {'insulin'},
         ('insulin', 'glargine'): {'insulin glargine'}, ('zosyn',): {'piperacillin', 'tazobactam'},
         ('sodium', 'chloride'): {'sodium chloride'}, ('sodium',): {'sodium'}}


def test_match_drug_whole_words_longest_first():
    assert ec.match_drug('INSULIN GLARGINE 100 UNIT/ML SC SOLN', TERMS) == {'insulin glargine'}
    assert ec.match_drug('ACETAMINOPHEN-HYDROCODONE 325-5 MG', TERMS) == {'acetaminophen', 'hydrocodone'}
    assert ec.match_drug('Zosyn 3.375 g IVPB', TERMS) == {'piperacillin', 'tazobactam'}
    assert ec.match_drug('0.9% SODIUM CHLORIDE 1000 ML', TERMS) == {'sodium chloride'}
    assert ec.match_drug('ACETAMINOPHENS', TERMS) == set() and ec.match_drug(None, TERMS) == set()


def test_drug_tokens_follow_the_mimic_groups():
    vocab = ['rx:acetaminophen', 'rx:insulin', 'rx:piperacillin+1', 'rx:sodium chloride']
    groups = {'rx:piperacillin+1': ['rx:piperacillin', 'rx:tazobactam']}
    names = ['INSULIN GLARGINE 100 UNIT/ML', 'Zosyn 3.375 g', 'HYDROCODONE 5 MG', 'ACETAMINOPHEN 325 MG']
    tmap = ec.drug_token_map(names, TERMS, vocab, groups)
    assert tmap == {'INSULIN GLARGINE 100 UNIT/ML': ['rx:insulin'], 'Zosyn 3.375 g': ['rx:piperacillin+1'],
                    'HYDROCODONE 5 MG': [], 'ACETAMINOPHEN 325 MG': ['rx:acetaminophen']}
    meds = pd.DataFrame({'uniquepid': ['A', 'A', 'B'], 'drugname': ['Zosyn 3.375 g', 'Zosyn 3.375 g', 'unknown']})
    assert ec.drug_tokens(meds, tmap).values.tolist() == [['A', 'rx:piperacillin+1']]


def test_drug_terms_from_rxnorm_files(tmp_path):
    conso = [('1', 'RXNORM', 'IN', 'Acetaminophen'), ('2', 'RXNORM', 'IN', 'Piperacillin'),
             ('3', 'RXNORM', 'IN', 'Tazobactam'), ('4', 'RXNORM', 'BN', 'Zosyn'), ('5', 'RXNORM', 'BN', 'Tylenol'),
             ('6', 'RXNORM', 'SCD', 'acetaminophen 325 MG Oral Tablet'), ('7', 'RXNORM', 'IN', 'Glucose'),
             ('7', 'VANDF', 'IN', 'DEXTROSE'), ('8', 'RXNORM', 'PIN', 'fentanyl citrate'),
             ('9', 'RXNORM', 'IN', 'Fentanyl'), ('10', 'RXNORM', 'BN', 'Excel'), ('11', 'RXNORM', 'IN', 'Atropine'),
             ('12', 'RXNORM', 'IN', 'Hyoscyamine'), ('11', 'SNOMEDCT_US', 'SY', 'Belladonna alkaloid')]
    # RXCUI LAT TS LUI STT SUI ISPREF RXAUI SAUI SCUI SDUI SAB TTY CODE STR SRL SUPPRESS CVF
    (tmp_path / 'RXNCONSO.RRF').write_text(''.join(
        '|'.join([c, 'ENG', '', '', '', '', '', f'A{c}{sab}', '', '', '', sab, t, c, s, '', 'N', '']) + '|\n'
        for c, sab, t, s in conso))
    # Atropine is also a precise form of hyoscyamine; its own name still maps to atropine alone
    rel = [('4', 'has_tradename', '2'), ('4', 'has_tradename', '3'), ('5', 'has_tradename', '1'),
           ('6', 'has_ingredient', '1'), ('8', 'has_form', '9'), ('10', 'has_tradename', '7'),
           ('11', 'has_form', '12')]
    # RXCUI1 RXAUI1 STYPE1 REL RXCUI2 RXAUI2 STYPE2 RELA RUI SRUI SAB SL RG DIR SUPPRESS CVF
    (tmp_path / 'RXNREL.RRF').write_text(''.join(
        '|'.join([a, '', 'CUI', 'RO', b, '', 'CUI', r, f'R{a}{b}', '', 'RXNORM', 'RXNORM', '', '', 'N', '']) + '|\n'
        for a, r, b in rel))
    terms = ec.drug_terms(str(tmp_path))
    assert terms == {('acetaminophen',): {'acetaminophen'}, ('piperacillin',): {'piperacillin'},
                     ('tazobactam',): {'tazobactam'}, ('zosyn',): {'piperacillin', 'tazobactam'},
                     ('tylenol',): {'acetaminophen'}, ('glucose',): {'glucose'}, ('dextrose',): {'glucose'},
                     ('fentanyl', 'citrate'): {'fentanyl'}, ('fentanyl',): {'fentanyl'},
                     ('atropine',): {'atropine'}, ('hyoscyamine',): {'hyoscyamine'}}


def test_shared_vocabulary_and_beta_mass():
    vocab = ['phe:401', 'goc:dnr', 'lab:50912_(3)', 'lab:51133_(1)', 'lab:51133_(-1)+1', 'rx:insulin', 'rx:digoxin']
    groups = {'lab:51133_(-1)+1': ['lab:51133_(-1)', 'lab:50912_(-1)']}
    shared = ec.shared_vocabulary(vocab, groups, {'INSULIN': ['rx:insulin'], 'X': []})
    assert shared == ['phe:401', 'goc:dnr', 'lab:50912_(3)', 'lab:51133_(-1)+1', 'rx:insulin']
    topics = pd.DataFrame({'token': vocab, 'beta_0': [0.2, 0.1, 0.1, 0.3, 0.1, 0.1, 0.1],
                           'beta_1': [0.5, 0, 0, 0, 0, 0.5, 0]})
    assert ec.beta_mass(topics, shared) == [0.6, 1.0]


def test_lab_reference(tmp_path):
    # hadm 1 (train), 2 (test); item 50912: modal range 0.5-1.1 in mg/dL; item 50963: upper limit only
    rows = [(1, 50912, '2150-01-01 10:00', '2.0', 'mg/dL', '0.5', '1.1', 'abnormal'),
            (1, 50912, '2150-01-01 12:00', '1.0', 'mg/dL', '0.5', '1.1', None),
            (1, 50912, '2150-01-03 12:00', '9.0', 'mg/dL', '0.5', '1.1', 'abnormal'),  # after the first day
            (2, 50912, '2150-02-01 10:00', '1.2', 'mg/dL', '0.4', '1.3', None),  # other range: flag disagrees
            (2, 50912, '2150-02-01 11:00', '', 'mg/dL', '0.5', '1.1', None),
            (3, 50912, '2150-03-01 10:00', '0.4', 'umol/L', '0.5', '1.1', 'abnormal'),  # not in the cohort
            (1, 50963, '2150-01-01 10:00', '900', 'pg/mL', None, '450', 'abnormal'),
            (1, 50963, '2150-01-01 11:00', '100', 'pg/mL', None, '450', None)]
    lab = pd.DataFrame(rows, columns=['hadm_id', 'itemid', 'charttime', 'valuenum', 'valueuom', 'ref_range_lower',
                                      'ref_range_upper', 'flag'])
    (tmp_path / 'hosp').mkdir()
    lab.to_csv(tmp_path / 'hosp' / 'labevents.csv.gz', index=False, compression='gzip')
    con = duckdb.connect()
    con.execute("""CREATE TABLE cohort AS SELECT * FROM (VALUES (1, TIMESTAMP '2150-01-01 08:00', 'train'),
                   (2, TIMESTAMP '2150-02-01 08:00', 'test')) t(hadm_id, admittime, split)""")
    ref = ec.lab_reference(con, str(tmp_path / 'hosp'), [50912, 50963])
    cr, bnp = ref.loc[50912], ref.loc[50963]
    # shares over the 5 rows with a value, all admissions
    assert cr.unit == 'mg/dL' and cr.unit_share == 4 / 5 and (cr.lower, cr.upper) == (0.5, 1.1)
    assert cr.range_share == 4 / 5 and cr.mu == 1.5 and round(cr.sd, 4) == 0.7071
    assert cr.n_rows == 3 and cr.agreement == 2 / 3 and cr.flagged_share == 1 / 3 and cr.outside_share == 2 / 3
    assert pd.isna(bnp.lower) and bnp.upper == 450 and bnp.agreement == 1 and bnp.outside_share == 0.5


def test_feasibility_counts_only():
    cohort = pd.DataFrame({'uniquepid': list('ABCDEFGHIJKL'), 'hospitalid': [1] * 11 + [2]})
    tokens = pd.DataFrame({'uniquepid': list('ABC') + ['A'], 'token': ['phe:401'] * 3 + ['lab:50912_(3)']})
    out = ec.feasibility(cohort, [('step', 12), ('next', 5)], 3, tokens)
    assert out['attrition'] == [('step', 12), ('next', '<10')] and out['dementia_in_past_history_only'] == '<10'
    assert out['patients'] == 12 and out['hospitals'] == 2 and out['hospitals_with_10_or_more'] == 1
    assert out['share_with_token']['phe:'] == 0.25 and out['share_with_token']['rx:'] == 0


def test_gate():
    feas = {'patients': 1600, 'hospitals': 25, 'share_with_token': {'lab:': 0.9, 'rx:': 0.5}}
    assert ec.gate(feas, [0.8, 0.7])['feasible']
    out = ec.gate({**feas, 'patients': '<10', 'share_with_token': {'lab:': 0.9, 'rx:': None}}, [0.8, 0.69])
    assert out['checks'] == {'patients': False, 'hospitals': True, 'beta_mass': False, 'lab_share': True,
                             'drug_share': False} and not out['feasible']
