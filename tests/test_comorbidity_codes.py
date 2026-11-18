"""
Comorbidity and frailty scores on synthetic diagnosis codes.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'cohort'))

import comorbidity_codes as cc  # noqa: E402

# One code per condition, from the tables of Quan et al. (2005)
CHARLSON_EXAMPLES = {
    10: {'mi': 'I21.4', 'chf': 'I50.9', 'pvd': 'I70.2', 'cevd': 'I63.9', 'dementia': 'F03.90', 'cpd': 'J44.9',
         'rheumd': 'M06.9', 'pud': 'K25.9', 'mld': 'K70.30', 'diab': 'E11.9', 'diabwc': 'E11.22', 'hp': 'G81.90',
         'rend': 'N18.4', 'canc': 'C18.9', 'msld': 'I85.00', 'metacanc': 'C78.7', 'aids': 'B20'},
    9: {'mi': '410.01', 'chf': '428.0', 'pvd': '443.9', 'cevd': '434.91', 'dementia': '290.0', 'cpd': '492.8',
        'rheumd': '714.0', 'pud': '531.0', 'mld': '571.5', 'diab': '250.00', 'diabwc': '250.40', 'hp': '342.0',
        'rend': '585.6', 'canc': '174.9', 'msld': '572.3', 'metacanc': '197.0', 'aids': '042'},
}
ELIXHAUSER_EXAMPLES = {
    10: {'chf': 'I50.9', 'carit': 'I48.91', 'valv': 'I35.0', 'pcd': 'I26.99', 'pvd': 'I73.9', 'hypunc': 'I10',
         'hypc': 'I13.0', 'para': 'G81.90', 'ond': 'G20', 'cpd': 'J44.9', 'diabunc': 'E11.9', 'diabc': 'E11.22',
         'hypothy': 'E03.9', 'rf': 'N18.4', 'ld': 'K74.69', 'pud': 'K25.9', 'aids': 'B20', 'lymph': 'C83.30',
         'metacanc': 'C78.7', 'solidtum': 'C18.9', 'rheumd': 'M05.79', 'coag': 'D68.9', 'obes': 'E66.01',
         'wloss': 'E43', 'fed': 'E87.1', 'blane': 'D50.0', 'dane': 'D50.9', 'alcohol': 'F10.20', 'drug': 'F11.20',
         'psycho': 'F20.9', 'depre': 'F32.9'},
    9: {'chf': '428.0', 'carit': '427.31', 'valv': '424.1', 'pcd': '415.11', 'pvd': '443.9', 'hypunc': '401.9',
        'hypc': '403.91', 'para': '342.0', 'ond': '332.0', 'cpd': '492.8', 'diabunc': '250.00', 'diabc': '250.40',
        'hypothy': '244.9', 'rf': '585.6', 'ld': '571.5', 'pud': '531.9', 'aids': '042', 'lymph': '202.0',
        'metacanc': '197.0', 'solidtum': '174.9', 'rheumd': '714.0', 'coag': '286.9', 'obes': '278.00',
        'wloss': '263.9', 'fed': '276.1', 'blane': '280.0', 'dane': '280.9', 'alcohol': '303.9', 'drug': '304.0',
        'psycho': '295.9', 'depre': '311'},
}


def test_ranges():
    assert cc.rng('J40', 'J47') == [f'J4{i}' for i in range(8)]
    assert cc.rng('N032', 'N037') == [f'N03{i}' for i in range(2, 8)]
    r = cc.rng('1740', '1958')
    assert {'1740', '1749', '175', '194', '1950', '1958'} <= set(r)
    assert not {'1739', '1959', '196', '173'} & set(r)
    assert cc.rng('042', '044') == ['042', '043', '044']
    with pytest.raises(ValueError):
        cc.rng('J4', 'J47')


@pytest.mark.parametrize('mapping, examples', [(cc.CHARLSON, CHARLSON_EXAMPLES), (cc.ELIXHAUSER, ELIXHAUSER_EXAMPLES)])
def test_every_condition_has_its_example(mapping, examples):
    for version, ex in examples.items():
        assert set(ex) == set(mapping[f'icd{version}']), 'one example per condition'
        for cond, code in ex.items():
            assert cond in cc.conditions([(version, code)], mapping), (version, cond, code)


def test_versions_are_kept_apart():
    # 2500 is ICD-9 diabetes; as an ICD-10 code it means nothing here
    assert cc.conditions([(9, '250.00')], cc.CHARLSON) == {'diab'}
    assert cc.conditions([(10, '25000')], cc.CHARLSON) == set()
    assert cc.conditions([(10, 'i10')], cc.ELIXHAUSER) == {'hypunc'}, 'case and dots do not matter'


def test_charlson_weights_hierarchy_and_dementia():
    assert cc.charlson([]) == 0
    assert cc.charlson([(10, 'I50.9')]) == 2
    assert cc.charlson([(10, 'F03.90'), (9, '290.0')]) == 0, 'dementia is left out'
    assert cc.charlson([(10, 'E11.9'), (10, 'E11.22')]) == 1, 'diabetes counted once, as complicated'
    assert cc.charlson([(10, 'K70.30'), (10, 'I85.00')]) == 4, 'liver disease counted once, as severe'
    assert cc.charlson([(10, 'C18.9'), (10, 'C78.7')]) == 6, 'cancer counted once, as metastatic'
    assert cc.charlson([(10, 'I50.9'), (10, 'I50.1'), (9, '428.0')]) == 2, 'a condition counts once'
    assert cc.charlson([(10, 'I50.9'), (10, 'J44.9'), (9, '585.6')]) == 2 + 1 + 1


def test_elixhauser_weights_and_hierarchy():
    assert cc.elixhauser([(10, 'I50.9')]) == 7
    assert cc.elixhauser([(10, 'E66.01')]) == -4, 'negative weights are kept'
    assert cc.elixhauser([(10, 'C18.9'), (10, 'C78.7')]) == 12, 'solid tumour not counted with metastases'
    assert cc.elixhauser([(10, 'I10'), (10, 'I13.0')]) == 7, 'I13.0 also counts as heart failure, not renal failure'
    assert cc.elixhauser([(10, 'I12.0')]) == 5, 'I12.0 also counts as renal failure'
    assert cc.conditions([(10, 'I10'), (10, 'I13.0')], cc.ELIXHAUSER) >= {'hypunc', 'hypc'}
    assert cc.elixhauser([(10, 'F11.20'), (10, 'F32.9')]) == -7 - 3


def test_weights_cover_every_condition():
    for mapping, weights, hierarchy in [(cc.CHARLSON, cc.CHARLSON_WEIGHTS, cc.CHARLSON_HIERARCHY),
                                        (cc.ELIXHAUSER, cc.ELIXHAUSER_WEIGHTS, cc.ELIXHAUSER_HIERARCHY)]:
        for v in mapping.values():
            assert set(v) == set(weights)
        assert all(a in weights and b in weights for a, b in hierarchy)
    assert len(cc.CHARLSON_WEIGHTS) == 17 and len(cc.ELIXHAUSER_WEIGHTS) == 31


def test_hfrs(tmp_path):
    table = tmp_path / 'hfrs.csv'
    table.write_text('icd10_category,description,points\nF00,x,7.1\nG81,x,4.4\nR29,x,3.6\nW19,x,3.2\nG30,x,4.0\n')
    points = cc.hfrs_points(table)
    assert set(points) == {'G81', 'R29', 'W19'}, 'dementia categories are left out'
    assert cc.hfrs(['G81.90', 'G81.94', 'R29.6'], points) == 8.0, 'each category counts once'
    assert cc.hfrs(['F00.0', 'G30.9', 'I10'], points) == 0.0
    assert cc.hfrs([], points) == 0.0


def test_real_hfrs_table_drops_only_dementia():
    path = os.path.expanduser('~/data/mimic/maps/hfrs_gilbert2018_tableA2.csv')
    if not os.path.exists(path):
        pytest.skip('HFRS table not available')
    points = cc.hfrs_points(path)
    assert len(points) == 109 - len(cc.DEMENTIA['hfrs'])
    assert not set(points) & cc.DEMENTIA['hfrs'] and 'T83' in points
