"""
Note-concept extraction on an invented UMLS subset and invented sentences.
"""
import duckdb
import pandas as pd
import pytest

pytest.importorskip('medspacy')

import note_concepts as nc  # noqa: E402

# Fake CUIs; each row: CUI, LAT, SAB, STR, SUPPRESS, TUI
UMLS = [
    ('C9000001', 'ENG', 'SNOMEDCT_US', 'delirium', 'N', 'T048'),
    ('C9000002', 'ENG', 'SNOMEDCT_US', 'confusion', 'N', 'T184'),
    ('C9000003', 'ENG', 'MSH', 'dementia', 'N', 'T048'),
    ('C9000004', 'ENG', 'SNOMEDCT_US', 'hypertension', 'N', 'T047'),
    ('C9000005', 'ENG', 'SNOMEDCT_US', 'fall', 'N', 'T037'),
    ('C9000006', 'ENG', 'SNOMEDCT_US', 'aspirin', 'N', 'T121'),        # drug: semantic type not selected
    ('C9000007', 'ENG', 'SNOMEDCT_US', 'obsolete term', 'O', 'T047'),  # suppressed
    ('C9000008', 'SPA', 'SNOMEDCT_US', 'demencia', 'N', 'T048'),       # not English
    ('C9000009', 'ENG', 'OTHER_SOURCE', 'syncope', 'N', 'T184'),       # source not selected
]


@pytest.fixture(scope='module')
def index(tmp_path_factory):
    base = tmp_path_factory.mktemp('umls')
    umls, subset, idx = base / 'umls', base / 'subset', base / 'index'
    umls.mkdir()
    conso = [[cui, lat, 'P', 'L1', 'PF', 'S1', 'Y', f'A{k}', '', '', '', sab, 'PT', 'X', s, '0', sup, '']
             for k, (cui, lat, sab, s, sup, _) in enumerate(UMLS)]
    nc.write_rrf(pd.DataFrame(conso), umls / 'MRCONSO.RRF')
    nc.write_rrf(pd.DataFrame([[cui, tui, '', '', '', ''] for cui, *_, tui in UMLS]), umls / 'MRSTY.RRF')
    nc.umls_subset(str(umls), str(subset))
    nc.build_index(str(subset), str(idx))
    return {'subset': subset, 'index': str(idx)}


@pytest.fixture(scope='module')
def nlp(index):
    nc.quiet()
    return nc.build_nlp(index['index'])


def cuis(nlp, text):
    return nc.mentions(nlp(text))


def test_subset_keeps_selected_concepts_only(index):
    names = pd.read_csv(index['subset'] / 'names.csv')
    assert set(names.cui) == {'C9000001', 'C9000002', 'C9000003', 'C9000004', 'C9000005'}


@pytest.mark.parametrize('text, expected', [
    ('Patient presented with delirium.', {'C9000001'}),
    ('No evidence of delirium.', set()),                              # negated
    ('Return to the ED if confusion develops.', set()),               # hypothetical
    ('Mother had dementia.', set()),                                  # family
    ('Possible delirium.', set()),                                    # uncertain
    ('History of hypertension.', {'C9000004'}),                       # historical mentions are kept
    ('Found on the floor after a fall, now with confusion.', {'C9000005', 'C9000002'}),
    ('Takes aspirin daily.', set()),                                  # drugs are not extracted
])
def test_context_filters_mentions(nlp, text, expected):
    assert cuis(nlp, text) == expected


def test_no_text_is_printed(nlp, capfd):
    nc.extract(nlp, pd.DataFrame({'subject_id': [1], 'text': ['Patient presented with delirium and confusion.']}))
    out, err = capfd.readouterr()
    assert 'delirium' not in out + err and 'confusion' not in out + err


def test_extract_tokens(nlp):
    rows = pd.DataFrame({'subject_id': [1, 1, 2], 'text': ['Delirium.', 'Delirium again.', 'No delirium.']})
    assert nc.extract(nlp, rows).values.tolist() == [[1, 'note:C9000001']]


def test_sections_use_admission_time_only(tmp_path):
    coh = pd.DataFrame({'subject_id': [1], 'admittime': pd.to_datetime(['2150-03-01 08:00'])})
    dis = pd.DataFrame({'subject_id': [1, 1, 1, 1], 'section': ['hpi', 'pmh', 'hospital_course', 'physical_exam'],
                        'text': ['a', 'b', 'c', 'd']})
    rad = pd.DataFrame({'subject_id': [1, 1, 1], 'section': ['impression', 'impression', 'findings'],
                        'text': ['e', 'f', 'g'],
                        'charttime': pd.to_datetime(['2150-03-01 20:00', '2150-03-03 08:00', '2150-03-01 20:00'])})
    for name, df in [('cohort', coh), ('discharge_sections', dis), ('radiology_sections', rad)]:
        duckdb.register('df', df)
        duckdb.sql(f"COPY df TO '{tmp_path}/{name}.parquet' (FORMAT parquet)")
        duckdb.unregister('df')
    assert sorted(nc.sections(str(tmp_path)).text) == ['a', 'b', 'e']
