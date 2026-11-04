"""
Shared fixtures. Everything here is synthetic: no MIMIC rows, note text or patient-derived values.
"""
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
for sub in ['cohort', 'evaluate']:
    sys.path.insert(0, os.path.join(ROOT, sub))

DEV, TEMPORAL = '2014 - 2016', '2017 - 2019'

# Seven invented patients, each built to exercise specific cohort rules:
#   1  ICD-10 Alzheimer's (G30 + F02 manifestation), delirium, DNR, fall, readmitted within 30 days
#   2  age 45: excluded by age
#   3  date of death before the index admission: excluded
#   4  no discharge note: excluded
#   5  ICD-9 Alzheimer's, ICD-9 delirium, fall via the GEMs, a no-map GEM code, died in hospital
#   6  temporal test (anchor_year_group 2017 - 2019)
#   7  vascular dementia, dies within a year of discharge
PATIENTS = [
    (1, 'F', 80, 2150, DEV, None),
    (2, 'M', 45, 2150, DEV, None),
    (3, 'M', 85, 2150, DEV, '2149-01-01'),
    (4, 'F', 82, 2150, DEV, None),
    (5, 'M', 90, 2150, DEV, '2150-06-10'),
    (6, 'F', 78, 2160, TEMPORAL, None),
    (7, 'F', 88, 2150, DEV, '2151-03-01'),
]
ADMISSIONS = [
    (1, 11, '2150-03-01 08:00:00', '2150-03-05 12:00:00', 0),
    (1, 12, '2150-03-20 08:00:00', '2150-03-22 12:00:00', 0),
    (2, 21, '2150-04-01 08:00:00', '2150-04-03 12:00:00', 0),
    (3, 31, '2150-02-01 08:00:00', '2150-02-03 12:00:00', 0),
    (4, 41, '2150-05-01 08:00:00', '2150-05-03 12:00:00', 0),
    (5, 51, '2150-06-01 08:00:00', '2150-06-10 12:00:00', 1),
    (6, 61, '2160-01-10 08:00:00', '2160-01-12 12:00:00', 0),
    (7, 71, '2150-09-01 08:00:00', '2150-09-05 12:00:00', 0),
]
DIAGNOSES = [
    (1, 11, 1, 'G309', 10), (1, 11, 2, 'F0280', 10), (1, 11, 3, 'I10', 10), (1, 11, 4, 'F05', 10),
    (1, 11, 5, 'Z66', 10), (1, 11, 6, 'W19XXXA', 10), (1, 12, 1, 'G309', 10),
    (2, 21, 1, 'G309', 10),
    (3, 31, 1, 'G309', 10),
    (4, 41, 1, 'F039', 10),
    (5, 51, 1, '4019', 9), (5, 51, 2, '3310', 9), (5, 51, 3, '29410', 9), (5, 51, 4, '2930', 9),
    (5, 51, 5, 'E8889', 9), (5, 51, 6, 'V4986', 9),
    (6, 61, 1, 'G309', 10), (6, 61, 2, 'F0280', 10), (6, 61, 3, 'I10', 10),
    (7, 71, 1, 'F0150', 10),
]
# subject, hadm, itemid, charttime, value, flag
LABS = [
    (1, 11, 50912, '2150-03-01 10:00:00', 1.0, None),
    (1, 11, 50912, '2150-03-03 10:00:00', 9.0, 'abnormal'),   # after 24 h: ignored
    (1, 11, 50934, '2150-03-01 10:00:00', 5.0, None),         # excluded quality index
    (5, 51, 50912, '2150-06-01 12:00:00', 3.0, 'abnormal'),
    (6, 61, 50912, '2160-01-10 12:00:00', 2.0, 'abnormal'),
    (7, 71, 50912, '2150-09-01 12:00:00', 1.5, None),
]
# subject, hadm, drug, drug_type, ndc, starttime
PRESCRIPTIONS = [
    (1, 11, 'Donepezil', 'MAIN', '00000000001', '2150-03-01 09:00:00'),
    (1, 11, 'Insulin Lispro', 'MAIN', '00000000002', '2150-03-01 09:00:00'),
    (1, 11, 'D5W', 'BASE', '00000000009', '2150-03-01 09:00:00'),          # base solution: dropped
    (1, 11, 'Haloperidol', 'MAIN', '00000000003', '2150-03-03 09:00:00'),  # after 24 h
    (5, 51, 'Donepezil', 'MAIN', '0', '2150-06-01 09:00:00'),              # unmapped NDC: name fallback
    (5, 51, 'Insulin Glargine', 'MAIN', '00000000004', '2150-06-01 09:00:00'),
    (6, 61, 'Insulin Lispro', 'MAIN', '00000000002', '2160-01-10 09:00:00'),
]
RX_MAP = [('00000000001', 'donepezil'), ('00000000002', 'insulin lispro'), ('00000000003', 'haloperidol'),
          ('00000000004', 'insulin glargine'), ('00000000009', 'glucose')]
NOTE = 'Chief Complaint:\nsynthetic\nHistory of Present Illness:\nsynthetic\nDischarge Disposition:\nsynthetic\n'
DISCHARGE = [(f'n{h}', s, h, adm, NOTE) for s, h, adm, _, _ in ADMISSIONS if h in (11, 51, 61, 71)]
RADIOLOGY = [('r1', 1, 11, '2150-03-01 12:00:00', 'EXAMINATION: synthetic\nIMPRESSION: synthetic\n'),
             ('r2', 5, None, '2150-06-02 12:00:00', 'EXAMINATION: synthetic\nIMPRESSION: synthetic\n')]
PHECODES = [('G309', 10, '290.11'), ('F0280', 10, '290.1'), ('F039', 10, '290.1'), ('F0150', 10, '290.12'),
            ('F05', 10, '290.2'), ('I10', 10, '401.1'), ('Z66', 10, '1010.7'), ('3310', 9, '290.11'),
            ('29410', 9, '290.1'), ('2930', 9, '290.2'), ('4019', 9, '401.1')]
HFRS = [('F00', 'Dementia in Alzheimer disease', 7.1), ('W19', 'Unspecified fall', 3.2),
        ('Z74', 'Care-provider dependency', 1.1)]
GEMS = ['E8889 W19XXXA 10000', 'V4986 NoDx 11000']
ICD_TITLES = [('F05', 10, 'Delirium due to known physiological condition'),
              ('2930', 9, 'Delirium due to conditions classified elsewhere'),
              ('G309', 10, "Alzheimer's disease, unspecified"), ('I10', 10, 'Essential (primary) hypertension')]
LAB_ITEMS = [(50912, 'Creatinine', 'Blood', 'Chemistry'), (50934, 'H', 'Blood', 'Chemistry')]


def write(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, compression='gzip' if path.endswith('.gz') else None)


def rrf(rows, n):
    return '\n'.join('|'.join((list(r) + [''] * n)[:n]) + '|' for r in rows) + '\n'


@pytest.fixture(scope='session')
def mini_mimic(tmp_path_factory):
    base = tmp_path_factory.mktemp('mini_mimic')
    hosp, note, maps = base / 'mimic' / 'hosp', base / 'note' / 'note', base / 'maps'
    write(pd.DataFrame(PATIENTS, columns=['subject_id', 'gender', 'anchor_age', 'anchor_year', 'anchor_year_group', 'dod']),
          str(hosp / 'patients.csv.gz'))
    adm = pd.DataFrame(ADMISSIONS, columns=['subject_id', 'hadm_id', 'admittime', 'dischtime', 'hospital_expire_flag'])
    adm = adm.assign(admission_type='EW EMER.', discharge_location='HOME', insurance='Other', race='UNKNOWN')
    write(adm, str(hosp / 'admissions.csv.gz'))
    write(pd.DataFrame(DIAGNOSES, columns=['subject_id', 'hadm_id', 'seq_num', 'icd_code', 'icd_version']),
          str(hosp / 'diagnoses_icd.csv.gz'))
    write(pd.DataFrame(LABS, columns=['subject_id', 'hadm_id', 'itemid', 'charttime', 'valuenum', 'flag']),
          str(hosp / 'labevents.csv.gz'))
    write(pd.DataFrame(PRESCRIPTIONS, columns=['subject_id', 'hadm_id', 'drug', 'drug_type', 'ndc', 'starttime']),
          str(hosp / 'prescriptions.csv.gz'))
    write(pd.DataFrame(ICD_TITLES, columns=['icd_code', 'icd_version', 'long_title']), str(hosp / 'd_icd_diagnoses.csv.gz'))
    write(pd.DataFrame(LAB_ITEMS, columns=['itemid', 'label', 'fluid', 'category']), str(hosp / 'd_labitems.csv.gz'))
    write(pd.DataFrame(DISCHARGE, columns=['note_id', 'subject_id', 'hadm_id', 'charttime', 'text']),
          str(note / 'discharge.csv.gz'))
    write(pd.DataFrame(RADIOLOGY, columns=['note_id', 'subject_id', 'hadm_id', 'charttime', 'text']),
          str(note / 'radiology.csv.gz'))
    write(pd.DataFrame(PHECODES, columns=['ICD', 'Flag', 'Phecode']), str(maps / 'phecodes.csv'))
    write(pd.DataFrame(HFRS, columns=['icd10_category', 'description', 'points']), str(maps / 'hfrs.csv'))
    os.makedirs(maps / 'gems')
    (maps / 'gems' / '2018_I9gem.txt').write_text('\n'.join(GEMS) + '\n')
    write(pd.DataFrame([(n, i, 'RXNORM') for n, i in RX_MAP], columns=['ndc', 'ingredients', 'source']),
          str(maps / 'rx_map.csv'))
    os.makedirs(maps / 'rrf')
    (maps / 'rrf' / 'RXNSAT.RRF').write_text(rrf([(f'C{k}', '', '', '', '', '', '', '', 'NDC', 'RXNORM', n)
                                                  for k, (n, _) in enumerate(RX_MAP)], 13))
    (maps / 'rrf' / 'RXNCONSO.RRF').write_text(rrf([(f'C{k}', 'ENG', '', '', '', '', '', '', '', '', '', 'RXNORM', 'SCD', '',
                                                     f'{i} 5 MG Oral Tablet') for k, (_, i) in enumerate(RX_MAP)], 18))
    return {'base': base, 'mimic': str(base / 'mimic'), 'note': str(base / 'note'), 'maps': str(maps)}
