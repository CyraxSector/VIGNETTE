"""
build_cohort.py and both verifiers on the synthetic mini-MIMIC from conftest.py.
"""
import json
import os
import pickle
import subprocess
import sys

import duckdb
import pytest

from conftest import ROOT

COHORT = os.path.join(ROOT, 'cohort')


def run(script, *args):
    return subprocess.run([sys.executable, script, *args], cwd=COHORT, capture_output=True, text=True)


def build(mini, out, *extra):
    m = mini['maps']
    res = run('build_cohort.py', '--mimic_dir', mini['mimic'], '--note_dir', mini['note'], '--out_dir', str(out),
              '--phecode_map', f'{m}/phecodes.csv', '--hfrs_table', f'{m}/hfrs.csv', '--gem_dir', f'{m}/gems',
              '--rx_map', f'{m}/rx_map.csv', '--min_count', '1', '--val_frac', '0', '--test_frac', '0', *extra)
    assert res.returncode == 0, res.stderr[-2000:]
    return out


def patient_tokens(out):
    # Exported columns per patient; a merged column is present when any of its members is
    vocab = json.load(open(out / 'vocab.json'))
    tokens = {}
    for split in ['train', 'validation', 'test', 'temporal_test']:
        if not (out / f'{split}_csr.pkl').exists():
            continue
        x, _ = pickle.load(open(out / f'{split}_csr.pkl', 'rb'))
        ids = pickle.load(open(out / f'{split}_ids.pkl', 'rb'))
        for row, sid in enumerate(ids):
            tokens[int(sid)] = {vocab[c] for c in x[row].indices}
    return tokens


SHARED = ['dx:delirium', 'hfrs:falls', 'phe:401', 'rx:donepezil', 'rx:insulin']


@pytest.fixture(scope='module')
def default_build(mini_mimic, tmp_path_factory):
    return build(mini_mimic, tmp_path_factory.mktemp('default'))


@pytest.fixture(scope='module')
def primary_build(mini_mimic, tmp_path_factory):
    return build(mini_mimic, tmp_path_factory.mktemp('primary'), '--lab_tokens', 'abnormal', '--rx_hours', '24')


def test_cohort_membership_and_outcomes(default_build):
    coh = duckdb.sql(f"SELECT * FROM '{default_build}/cohort.parquet' ORDER BY subject_id").df().set_index('subject_id')
    # 2 too young, 3 died before the index admission, 4 has no discharge note
    assert list(coh.index) == [1, 5, 6, 7]
    assert coh.loc[1, 'hadm_id'] == 11, 'index admission is the first ADRD admission'
    assert coh.age.to_dict() == {1: 80, 5: 90, 6: 78, 7: 88}
    assert coh.readmit_30d.to_dict() == {1: True, 5: False, 6: False, 7: False}
    assert coh.death_1y.to_dict() == {1: False, 5: True, 6: False, 7: True}
    assert coh.split.to_dict() == {1: 'train', 5: 'train', 6: 'temporal_test', 7: 'train'}
    assert coh.loc[1, 'adrd_alzheimer'] and coh.loc[1, 'adrd_other_specified'] and coh.loc[1, 'adrd_principal']
    assert coh.loc[5, 'adrd_alzheimer'] and not coh.loc[5, 'adrd_principal']
    assert coh.loc[7, 'adrd_vascular']


def test_tokens_default(default_build):
    # Patients 1 and 5 share five tokens (merged); only patient 1 has DNR, a low creatinine and late haloperidol.
    # Delirium: F05 and ICD-9 293.0; fall: W19 and ICD-9 E888.9 via the GEMs; donepezil for 5 by drug name;
    # insulin types grouped; the D5W base solution, the quality index 50934 and the day-3 creatinine are dropped
    groups = json.load(open(default_build / 'vocab_groups.json'))
    assert groups == {'dx:delirium+4': SHARED, 'goc:dnr+2': ['goc:dnr', 'lab:50912_(-0.5)', 'rx:haloperidol']}
    assert patient_tokens(default_build) == {
        1: {'dx:delirium+4', 'goc:dnr+2'},
        5: {'dx:delirium+4', 'lab:50912_(3)'},
        6: {'dx:delirium+4', 'lab:50912_(0.5)'},
        7: {'lab:50912_(0.5)'},
    }


def test_tokens_abnormal_labs_and_24h_drugs(primary_build):
    # Unflagged labs and haloperidol (started on day 3) disappear; z-bins still use all train results
    groups = json.load(open(primary_build / 'vocab_groups.json'))
    assert groups == {'dx:delirium+4': SHARED}
    assert patient_tokens(primary_build) == {
        1: {'dx:delirium+4', 'goc:dnr'},
        5: {'dx:delirium+4', 'lab:50912_(3)'},
        6: {'dx:delirium+4'},
        7: set(),
    }


def test_vocabulary_rules(default_build):
    summary = json.load(open(default_build / 'summary.json'))['features']
    # Phecode 290 (dementia and delirium) is in every train patient
    assert summary['dropped_near_universal'] == ['phe:290']
    vocab = json.load(open(default_build / 'vocab.json'))
    # Z66 maps to phecode 1010.7, which is dropped, so it reaches the goals-of-care rule instead
    assert not any(t.startswith('phe:1010') or t.startswith('lab:50934') for t in vocab)


def test_note_sections(default_build):
    dis = duckdb.sql(f"SELECT DISTINCT hadm_id, section FROM '{default_build}/discharge_sections.parquet'").df()
    assert set(dis.hadm_id) == {11, 51, 61, 71} and 'hpi' in set(dis.section) and 'preamble' not in set(dis.section)
    rad = duckdb.sql(f"SELECT DISTINCT hadm_id, section FROM '{default_build}/radiology_sections.parquet'").df()
    # The radiology note without hadm_id is attached through the admission window
    assert set(rad.hadm_id) == {11, 51} and 'examination' in set(rad.section)


def test_verify_cohort_agrees(mini_mimic, default_build):
    res = run('verify_cohort.py', '--mimic_dir', mini_mimic['mimic'], '--note_dir', mini_mimic['note'],
              '--out_dir', str(default_build), '--val_frac', '0', '--test_frac', '0')
    assert res.returncode == 0, res.stdout[-3000:]


@pytest.mark.parametrize('build_name, extra', [('default_build', []),
                                               ('primary_build', ['--lab_tokens', 'abnormal', '--rx_hours', '24'])])
def test_verify_features_agrees(mini_mimic, build_name, extra, request):
    out = request.getfixturevalue(build_name)
    m = mini_mimic['maps']
    res = run('verify_features.py', '--mimic_dir', mini_mimic['mimic'], '--out_dir', str(out),
              '--phecode_map', f'{m}/phecodes.csv', '--hfrs_table', f'{m}/hfrs.csv', '--gem_dir', f'{m}/gems',
              '--rx_map', f'{m}/rx_map.csv', '--rrf_dir', f'{m}/rrf', '--min_count', '1', *extra)
    failed = [l for l in res.stdout.splitlines() if l.startswith('FAIL')]
    # The 109-category check is specific to the real HFRS table
    assert [l for l in failed if 'HFRS table has 109' not in l] == [], res.stdout[-3000:]
    assert any(l.startswith('PASS  train: matrix = independent tokens') for l in res.stdout.splitlines())


def note_file(path, rows):
    import pandas as pd
    duckdb.register('nc', pd.DataFrame(rows, columns=['subject_id', 'token']))
    duckdb.sql(f"COPY nc TO '{path}' (FORMAT parquet)")
    duckdb.unregister('nc')
    return str(path)


def test_note_concepts_are_added(mini_mimic, tmp_path):
    # Patient 2 is not in the cohort, so its concept must be ignored
    notes = note_file(tmp_path / 'nc.parquet', [(1, 'note:C9000001'), (7, 'note:C9000001'), (7, 'note:C9000002'),
                                                 (2, 'note:C9000003')])
    out = build(mini_mimic, tmp_path / 'out', '--note_concepts', notes)
    tokens = patient_tokens(out)
    vocab = json.load(open(out / 'vocab.json'))
    groups = json.load(open(out / 'vocab_groups.json'))
    members = {m for t in vocab for m in groups.get(t, [t])}
    assert 'note:C9000003' not in members
    assert {'note:C9000001', 'note:C9000002'} <= members
    assert any(m.startswith('note:') for t in tokens[7] for m in groups.get(t, [t]))


def test_verify_features_with_note_concepts(mini_mimic, tmp_path):
    notes = note_file(tmp_path / 'nc.parquet', [(1, 'note:C9000001'), (7, 'note:C9000001'), (7, 'note:C9000002')])
    out = build(mini_mimic, tmp_path / 'out', '--note_concepts', notes)
    m = mini_mimic['maps']
    res = run('verify_features.py', '--mimic_dir', mini_mimic['mimic'], '--out_dir', str(out),
              '--phecode_map', f'{m}/phecodes.csv', '--hfrs_table', f'{m}/hfrs.csv', '--gem_dir', f'{m}/gems',
              '--rx_map', f'{m}/rx_map.csv', '--rrf_dir', f'{m}/rrf', '--min_count', '1', '--note_concepts', notes)
    failed = [l for l in res.stdout.splitlines() if l.startswith('FAIL') and 'HFRS table has 109' not in l]
    assert failed == [], res.stdout[-3000:]
    assert 'PASS  note concepts only for cohort patients' in res.stdout
