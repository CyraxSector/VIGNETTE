"""
Knowledge edges on a synthetic UMLS release (no real terminology files).
"""
import json
import os
import sys

import duckdb
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'cohort'))

import knowledge_edges as ke  # noqa: E402

VOCAB = ['lab:1_(3)', 'note:C0000001', 'note:C0000002', 'note:C0000004', 'note:C0000009', 'phe:250', 'phe:401',
         'phe:411', 'phe:800', 'rx:aspirin+1', 'rx:insulin']
GROUPS = {'rx:aspirin+1': ['rx:aspirin', 'rx:caffeine']}
RX_GROUPS = {'insulin': 'insulin'}


def write_rrf(path, cols, rows):
    with open(path, 'w') as f:
        for r in rows:
            f.write('|'.join(r.get(c, '') for c in cols) + '|\n')


@pytest.fixture
def release(tmp_path):
    atom = lambda cui, sab, tty, code, s, lat='ENG': {'CUI': cui, 'LAT': lat, 'SAB': sab, 'TTY': tty, 'CODE': code,
                                                     'STR': s, 'SUPPRESS': 'N'}
    write_rrf(tmp_path / 'MRCONSO.RRF', ke.CONSO, [
        atom('C0000001', 'SNOMEDCT_US', 'PT', '100', 'Hypertensive disorder'),
        atom('C0000002', 'SNOMEDCT_US', 'PT', '200', 'Head injury'),
        atom('C0000003', 'SNOMEDCT_US', 'PT', '300', 'Scalp injury'),
        atom('C0000009', 'MSH', 'MH', 'D1', 'Something without SNOMED'),
        atom('C0000010', 'SNOMEDCT_US', 'PT', '1000', 'Intermediate concept'),
        atom('C0000005', 'RXNORM', 'IN', '1191', 'Aspirin'),
        atom('C0000006', 'RXNORM', 'IN', '274783', 'Insulin glargine'),
        atom('C0000007', 'ICD10CM', 'PT', 'I10', 'Essential hypertension'),
        atom('C0000008', 'SNOMEDCT_US', 'XM', '6011000124106', 'SNOMEDCT_US_2026_09_01 to ICD10CM_2027 Mappings'),
        atom('C0000011', 'SNOMEDCT_US', 'PT', '400', 'Ignored', lat='SPA')])
    rel = lambda a, r, b, ra, sab: {'CUI1': a, 'REL': r, 'CUI2': b, 'RELA': ra, 'SAB': sab, 'SUPPRESS': 'N'}
    write_rrf(tmp_path / 'MRREL.RRF', ke.REL, [
        # CUI2 is the parent of CUI1
        rel('C0000001', 'PAR', 'C0000010', 'inverse_isa', 'SNOMEDCT_US'),
        rel('C0000010', 'PAR', 'C0000002', 'inverse_isa', 'SNOMEDCT_US'),
        rel('C0000003', 'PAR', 'C0000002', 'inverse_isa', 'SNOMEDCT_US'),
        # CUI2 has finding site CUI1
        rel('C0000020', 'RO', 'C0000001', 'has_finding_site', 'SNOMEDCT_US'),
        rel('C0000020', 'RO', 'C0000003', 'has_finding_site', 'SNOMEDCT_US'),
        # CUI2 may treat CUI1
        rel('C0000007', 'RO', 'C0000005', 'may_treat', 'MED-RT'),
        rel('C0000007', 'RO', 'C0000006', 'may_treat', 'MED-RT'),
        {**rel('C0000002', 'RO', 'C0000005', 'may_treat', 'MED-RT'), 'SUPPRESS': 'O'}])
    write_rrf(tmp_path / 'MRCUI.RRF', ke.MRCUI, [{'CUI1': 'C0000004', 'VER': '2026AB', 'REL': 'SY', 'CUI2': 'C0000003'}])
    mapping = lambda s, i: {'MAPSETCUI': 'C0000008', 'MAPSETSAB': 'SNOMEDCT_US', 'FROMEXPR': s, 'TOEXPR': i}
    write_rrf(tmp_path / 'MRMAP.RRF', ke.MRMAP, [mapping('100', 'I10'), mapping('200', 'S09.93X?'),
                                                 mapping('300', ''), {**mapping('100', 'E11.9'), 'MAPSETCUI': 'C9'}])
    (tmp_path / 'phecode_map.csv').write_text(
        'ICD,Flag,ICDString,Phecode,PhecodeString,PhecodeCategory\n'
        'I10,10,x,401.1,x,x\nS09.93XA,10,x,800.1,x,x\nE11.9,10,x,250.2,x,x\n401.9,9,x,250,x,x\nZ99,10,x,1010,x,x\n')
    (tmp_path / 'phecode_defs.csv').write_text(
        'phecode,phenotype,category\n250,x,endocrine\n401,x,circulatory\n401.1,x,circulatory\n411,x,circulatory\n'
        '800,x,injuries\n')
    return tmp_path


def edges(release, isa):
    umls = ke.Umls(duckdb.connect(), str(release), str(release / 'MRMAP.RRF'))
    adj, info = ke.build_edges(VOCAB, GROUPS, umls, str(release / 'phecode_map.csv'), str(release / 'phecode_defs.csv'),
                               RX_GROUPS, isa)
    pairs = {tuple(sorted((VOCAB[i], VOCAB[j]))) for i, j in zip(*np.nonzero(adj)) if i < j}
    return adj, info, pairs


def test_edges(release):
    adj, info, pairs = edges(release, 'transitive')
    assert (adj == adj.T).all() and not adj.diagonal().any()
    assert pairs == {
        ('phe:401', 'phe:411'),
        ('note:C0000001', 'note:C0000002'),  # is_a through a concept outside the vocabulary
        ('note:C0000002', 'note:C0000004'),  # C0000004 was merged into C0000003
        ('note:C0000001', 'note:C0000004'),  # shared finding site
        ('phe:401', 'rx:aspirin+1'), ('phe:401', 'rx:insulin'),
        ('note:C0000001', 'phe:401'), ('note:C0000002', 'phe:800')}
    counts = {k: v['edges'] for k, v in info['edges by type'].items()}
    assert counts == {'phe-phe': 1, 'note-note isa': 2, 'note-note finding site': 1, 'rx-phe': 2, 'note-rx': 0,
                      'note-phe': 2}
    assert info['note concepts replaced by MRCUI'] == 1 and info['note concepts not in this release'] == []
    assert info['note concepts with a SNOMED CT code'] == 3
    assert info['tokens with at least one edge']['lab'] == '0/1'
    assert info['map set'].startswith('C0000008 ')


def test_direct_isa(release):
    _, info, pairs = edges(release, 'direct')
    assert ('note:C0000001', 'note:C0000002') not in pairs
    assert ('note:C0000002', 'note:C0000004') in pairs
    assert info['edges by type']['note-note isa']['edges'] == 1


def test_icd_to_phecodes():
    exact, prefix = {'I10': {'401'}}, {'I': {'401', '800'}, 'I1': {'401'}, 'S0993X': {'800'}}
    assert ke.icd_to_phecodes('I10', exact, prefix) == {'401'}
    assert ke.icd_to_phecodes('S09.93X?', exact, prefix) == {'800'}
    assert ke.icd_to_phecodes('I1', exact, prefix) == {'401'}
    assert ke.icd_to_phecodes('Q99', exact, prefix) == set()


def test_cli_writes_matrix_and_summary(release, tmp_path):
    build = tmp_path / 'build'
    build.mkdir()
    (build / 'vocab.json').write_text(json.dumps(VOCAB))
    (build / 'vocab_groups.json').write_text(json.dumps(GROUPS))
    write_rrf(release / 'MRSAB.RRF', [f'c{i}' for i in range(25)],
              [{'c2': 'SNOMEDCT_US_2026_09_01', 'c3': 'SNOMEDCT_US', 'c21': 'Y'},
               {'c2': 'SNOMEDCT_US_2026_03_01', 'c3': 'SNOMEDCT_US', 'c21': 'N'}])
    ke.main(['--build_dir', str(build), '--umls_dir', str(release), '--mrmap', str(release / 'MRMAP.RRF'),
             '--phecode_map', str(release / 'phecode_map.csv'), '--phecode_defs', str(release / 'phecode_defs.csv')])
    adj = np.load(build / 'knowledge.npy')
    assert adj.shape == (len(VOCAB), len(VOCAB)) and adj.dtype == bool
    info = json.load(open(build / 'knowledge.json'))
    assert info['edges total'] == int(adj.sum() // 2) == 7, 'direct is_a by default'
    assert info['isa'] == 'direct'
    assert info['sources'] == ['SNOMEDCT_US_2026_09_01']
