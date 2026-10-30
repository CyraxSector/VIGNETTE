"""
Pure cohort rules: code lists, splits, vocabulary selection, note sections and the RxNorm walk.
"""
import re

import duckdb
import numpy as np
import pandas as pd
import pytest

from adrd_codes import DELIRIUM, adrd_subtype
from build_cohort import select_vocab, small, subject_uniform
from note_sections import DISCHARGE_SECTIONS, RADIOLOGY_SECTIONS, header_stats, split_sections, to_long
from rxnorm_ndc_map import ingredients


@pytest.mark.parametrize('code, version, subtype', [
    ('G309', 10, 'alzheimer'), ('G30.9', 10, 'alzheimer'), ('F0280', 10, 'other_specified'),
    ('F0150', 10, 'vascular'), ('G3101', 10, 'frontotemporal'), ('G3183', 10, 'lewy_body'),
    ('F039', 10, 'unspecified'), ('3310', 9, 'alzheimer'), ('29041', 9, 'vascular'), ('29410', 9, 'other_specified'),
    ('I10', 10, None), ('3310', 10, None), ('G309', 9, None),
])
def test_adrd_subtype(code, version, subtype):
    assert adrd_subtype(code, version) == subtype


@pytest.mark.parametrize('code, version, hit', [
    ('F05', 10, True), ('F10231', 10, True), ('F19921', 10, True), ('F13231', 10, True),
    ('2930', 9, True), ('2931', 9, True), ('29011', 9, True), ('2903', 9, True), ('29041', 9, True),
    ('2910', 9, True), ('29281', 9, True),
    # nonspecific or non-delirium codes
    ('R410', 10, False), ('R4182', 10, False), ('78009', 9, False), ('F10232', 10, False), ('F1021', 10, False),
    ('29410', 9, False), ('2930', 10, False), ('F05', 9, False),
])
def test_delirium_codes(code, version, hit):
    assert bool(re.match(DELIRIUM[version], code)) == hit


def test_small_counts():
    assert [small(0), small(1), small(9), small(10), small(250)] == [0, '<10', '<10', 10, 250]


def test_subject_uniform_is_stable_and_uniform():
    u = np.array([subject_uniform(s, 0) for s in range(10000)])
    assert ((u >= 0) & (u < 1)).all()
    assert abs(u.mean() - 0.5) < 0.02 and abs((u < 0.1).mean() - 0.1) < 0.02
    # A patient's value depends only on its own id and the seed
    assert subject_uniform(42, 0) == subject_uniform(42, 0) != subject_uniform(42, 1)


def test_select_vocab():
    rows = [(1, 'a'), (2, 'a'), (3, 'a'),            # in every train patient: near-universal
            (1, 'b'), (2, 'b'), (1, 'c'), (2, 'c'),  # identical train patients: merged
            (1, 'd'),                                 # below min_count 2
            (2, 'e'), (3, 'e'),
            (9, 'b'), (9, 'z')]                       # held-out patient 9; 'z' never seen in train
    tokens, vocab, groups, near = select_vocab(pd.DataFrame(rows, columns=['subject_id', 'token']),
                                               pd.Series([1, 2, 3]), min_count=2, max_prevalence=0.95)
    assert near == ['a']
    assert groups == {'b+1': ['b', 'c']}
    assert vocab == ['b+1', 'e']
    by_patient = tokens.groupby('subject_id').token.agg(set).to_dict()
    # Patient 9 has only 'b', which is enough for the merged column
    assert by_patient == {1: {'b+1'}, 2: {'b+1', 'e'}, 3: {'e'}, 9: {'b+1'}}


def test_split_sections():
    text = ('preamble line\nChief Complaint: inline text\nHISTORY OF PRESENT ILLNESS:\nline one\n'
            'Unknown Header: stays in hpi\nBrief Hospital Course:\ncourse\n')
    s = split_sections(text, DISCHARGE_SECTIONS)
    assert s['preamble'] == 'preamble line'
    assert s['chief_complaint'] == 'inline text'
    assert s['hpi'] == 'line one\nUnknown Header: stays in hpi'
    assert s['hospital_course'] == 'course'
    rad = split_sections('EXAMINATION: CT\nIMPRESSION:\nnone\n', RADIOLOGY_SECTIONS)
    # A note that starts with a header leaves an empty preamble, which to_long drops
    assert rad == {'preamble': '', 'examination': 'CT', 'impression': 'none'}


def test_to_long_and_header_stats():
    rows = to_long([('n1', 1, 11, 'pre\nChief Complaint: x\n')], DISCHARGE_SECTIONS)
    assert rows == [('n1', 1, 11, 'chief_complaint', 'x', 1)]
    stats = header_stats(['Chief Complaint: x\nOdd Header: y', 'Odd Header: z'], DISCHARGE_SECTIONS, min_notes=2)
    assert stats['n_notes'] == 2 and stats['coverage']['chief_complaint'] == 1
    assert stats['frequent_unknown_headers'] == {'odd header': 2}


def test_rxnorm_walk_follows_only_lower_ranked_concepts():
    con = duckdb.connect()
    conso = [('IN1', 'IN', 'a'), ('IN2', 'IN', 'b'), ('C1', 'SCDC', 'a 5 mg'), ('C2', 'SCDC', 'b 5 mg'),
             ('D_a', 'SCD', 'a tab'), ('D_ab', 'SCD', 'a / b tab'), ('B_ab', 'SBD', 'brand'), ('P', 'BPCK', 'pack')]
    rel = [('C1', 'IN1'), ('C2', 'IN2'), ('D_a', 'C1'), ('D_ab', 'C1'), ('D_ab', 'C2'), ('B_ab', 'D_ab'),
           ('P', 'D_a'), ('P', 'B_ab')]
    con.register('c', pd.DataFrame(conso, columns=['RXCUI', 'TTY', 'STR']))
    con.register('r', pd.DataFrame(rel, columns=['RXCUI1', 'RXCUI2']))
    con.execute('CREATE TABLE conso AS SELECT * FROM c')
    con.execute('CREATE TABLE rel AS SELECT * FROM r')
    walk = ingredients(con)
    # D_a shares component C1 with D_ab, but the walk must not climb back up to reach ingredient b
    assert walk('D_a') == {'IN1'}
    assert walk('B_ab') == {'IN1', 'IN2'}
    assert walk('P') == {'IN1', 'IN2'}
    assert walk('IN2') == {'IN2'}
