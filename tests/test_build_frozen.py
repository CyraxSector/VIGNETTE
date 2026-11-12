"""
build_frozen.py on the synthetic mini-MIMIC from conftest.py. Note extraction is simulated by writing
note_subjects.parquet and note_concepts.parquet, as note_concepts.py extract --incremental would.
"""
import json

import duckdb
import pandas as pd
import pytest

from build_frozen import match_rule
from test_build_end_to_end import build, patient_tokens, run

INDEX = {8: 81, 11: 111, 12: 121, 13: 131}
LATER = {6: 62, 12: 122, 13: 132}


def frozen(mini, ref, out, population, *extra):
    m = mini['maps']
    res = run('build_frozen.py', population, '--ref_dir', str(ref), '--out_dir', str(out),
              '--mimic_dir', mini['mimic'], '--note_dir', mini['note'], '--phecode_map', f'{m}/phecodes.csv',
              '--hfrs_table', f'{m}/hfrs.csv', '--gem_dir', f'{m}/gems', '--rx_map', f'{m}/rx_map.csv', *extra)
    assert res.returncode == 0, res.stderr[-2000:]
    return json.load(open(out / 'summary.json'))


def extracted(out, admissions, concepts=()):
    # What note_concepts.py extract --incremental leaves behind after processing these (subject, hadm) admissions
    values = ', '.join(f'({s}, {h})' for s, h in admissions)
    duckdb.sql(f"COPY (SELECT * FROM (VALUES {values}) t(subject_id, hadm_id)) TO '{out}/note_subjects.parquet' (FORMAT parquet)")
    df = pd.DataFrame(list(concepts) or [(0, 0, 'note:none')], columns=['subject_id', 'hadm_id', 'token'])
    duckdb.register('c', df)
    duckdb.sql(f"COPY c TO '{out}/note_concepts.parquet' (FORMAT parquet)")


def pairs(out):
    p = duckdb.sql(f"SELECT * FROM '{out}/pairs.parquet'").df()
    return {int(r.case_id): (None if pd.isna(r.control_id) else int(r.control_id)) for r in p.itertuples()}


@pytest.fixture(scope='module')
def ref(mini_mimic, tmp_path_factory):
    return build(mini_mimic, tmp_path_factory.mktemp('ref'), '--lab_tokens', 'abnormal', '--rx_hours', '24')


@pytest.fixture(scope='module')
def comparison(mini_mimic, ref, tmp_path_factory):
    out = tmp_path_factory.mktemp('comparison')
    first = frozen(mini_mimic, ref, out, 'comparison')
    temporal = pairs(out)[6]
    # The first temporal-test control has a dementia concept in its index note and is replaced by the other
    flag = [(temporal, INDEX[temporal], 'note:C0497327')]
    extracted(out, [(s, INDEX[s]) for s in [8, 11, temporal]], flag)
    second = frozen(mini_mimic, ref, out, 'comparison')
    replacement = pairs(out)[6]
    extracted(out, [(s, INDEX[s]) for s in [8, 11, temporal, replacement]], flag)
    final = frozen(mini_mimic, ref, out, 'comparison')
    return {'out': out, 'runs': [first, second, final], 'temporal': temporal, 'replacement': replacement}


def test_matching_and_exclusions(comparison):
    first, second, final = comparison['runs']
    assert first['status'].startswith('notes pending') and second['status'].startswith('notes pending')
    assert final['status'] == 'complete'
    # 9 (anti-dementia drug by brand name) and 10 (MCI) are never eligible; 14 is elective; 7 has no candidate
    assert pairs(comparison['out']) == {1: 8, 5: 11, 6: comparison['replacement'], 7: None}
    assert {comparison['temporal'], comparison['replacement']} == {12, 13}


def test_controls_inherit_split_and_outcomes(comparison):
    coh = duckdb.sql(f"SELECT * FROM '{comparison['out']}/cohort.parquet'").df().set_index('subject_id')
    assert coh.split.to_dict() == {8: 'train', 11: 'train', comparison['replacement']: 'temporal_test'}
    assert coh.case_id.to_dict() == {8: 1, 11: 5, comparison['replacement']: 6}
    assert not coh.death_1y.any() and coh.age.to_dict()[11] == 90


def test_frozen_vocabulary_and_reference_statistics(ref, comparison):
    out = comparison['out']
    assert json.load(open(out / 'vocab.json')) == json.load(open(ref / 'vocab.json'))
    # Insulin and phecode 401 enter as the merged ADRD token; the creatinine bin uses the ADRD train mean and SD
    # (a single comparison value has no SD); glargine with an unmapped NDC is mapped by the ADRD drug names
    assert patient_tokens(out) == {8: {'dx:delirium+4', 'lab:50912_(3)'}, 11: {'dx:delirium+4'},
                                   comparison['replacement']: {'dx:delirium+4'}}


def test_later_admissions(mini_mimic, ref, comparison, tmp_path):
    first = frozen(mini_mimic, ref, tmp_path, 'later', '--comparison_dir', str(comparison['out']))
    assert first['status'].startswith('notes pending')
    extracted(tmp_path, [(s, LATER[s]) for s in [6, comparison['replacement']]])
    final = frozen(mini_mimic, ref, tmp_path, 'later', '--comparison_dir', str(comparison['out']))
    assert final['status'] == 'complete'
    coh = duckdb.sql(f"SELECT * FROM '{tmp_path}/cohort.parquet'").df().set_index('subject_id')
    # Patient 1's next admission has no discharge note; 6 and the matched control have one later admission each
    assert coh.hadm_id.to_dict() == {6: 62, comparison['replacement']: LATER[comparison['replacement']]}
    assert coh.group_name.to_dict() == {6: 'adrd', comparison['replacement']: 'comparison'}
    assert coh.index_hadm_id.to_dict()[6] == 61 and coh.days_after_index.to_dict()[6] == 110
    assert patient_tokens(tmp_path) == {6: {'dx:delirium+4'}, comparison['replacement']: {'dx:delirium+4'}}


def test_index_rules():
    # Case a has no prior admission; b and c have one. Candidate x's first eligible admission has no prior admission,
    # y's has one, and x, y, z each have an eligible admission after an earlier one (hadm 3, 2, 4)
    cases = pd.DataFrame({'subject_id': [101, 102, 103], 'split': 'train', 'prior': [False, True, True],
                          'stratum': ['s', 'p', 'p']})
    first = pd.DataFrame({'subject_id': [1, 2], 'hadm_id': [1, 2], 'prior': [False, True], 'stratum': ['s', 'p']})
    after_prior = pd.DataFrame({'subject_id': [1, 2, 3], 'hadm_id': [3, 2, 4], 'prior': True, 'stratum': 'p'})
    as_dict = lambda m: {r.case_id: (None if pd.isna(r.control_id) else (int(r.control_id), int(r.control_hadm_id)))
                         for r in m.itertuples()}
    status = as_dict(match_rule(cases, first, after_prior, set(), 0, 'status'))
    # x is used for a, so b and c are matched to y and z (each patient once)
    assert status[101] == (1, 1) and {status[102], status[103]} == {(2, 2), (3, 4)}
    first_rule = as_dict(match_rule(cases, first, after_prior, set(), 0, 'first'))
    assert first_rule[101] == (1, 1) and sorted([first_rule[102], first_rule[103]], key=str) == [(2, 2), None]
    excluded = as_dict(match_rule(cases, first, after_prior, {3}, 0, 'status'))
    assert {excluded[102], excluded[103]} == {(2, 2), None}
