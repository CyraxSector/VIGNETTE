"""
Extract UMLS concepts from admission-time note sections.

  python note_concepts.py subset --umls_dir ~/data/mimic/maps/umls --out_dir ~/data/mimic/maps/umls_subset
  python note_concepts.py index --subset_dir ~/data/mimic/maps/umls_subset --index_dir ~/data/mimic/maps/quickumls
  python note_concepts.py extract --index_dir ~/data/mimic/maps/quickumls --out_dir ~/data/mimic/derived/vignette
"""
import argparse
import logging
import os
import re
import sys
from types import SimpleNamespace

import duckdb
import pandas as pd

# Admission-time sections; physical exam (admission or discharge often unstated) and social history
# (almost always de-identified) are left out
DISCHARGE = ['chief_complaint', 'hpi', 'pmh']
RADIOLOGY = ['indication', 'impression']
RADIOLOGY_HOURS = 24
ROS = re.compile(r'(?im)^[ \t]*(ros|review of systems?)\b')
BLANK = re.compile(r'\n[ \t]*\n')
# Disorders, findings, signs and symptoms, injuries, behaviour and daily activities
SEMTYPES = {'T020', 'T033', 'T037', 'T046', 'T047', 'T048', 'T053', 'T054', 'T055', 'T056', 'T184', 'T190', 'T191'}
SOURCES = {'SNOMEDCT_US', 'MTH', 'MSH', 'HPO', 'CHV', 'MEDLINEPLUS', 'ICD10CM'}
NON_CLINICAL_TAGS = {'qualifier value', 'intended site', 'observable entity', 'attribute'}
# Mentions with any of these ConText attributes are not counted; historical mentions are kept
EXCLUDED = ['is_negated', 'is_hypothetical', 'is_family', 'is_uncertain']
# Excluded at mention level so that QuickUMLS cannot fall back to a shorter match (e.g. 'confused')
EXCLUDED_CUIS = {
    'C0278060',  # Mental state: generic observable
    'C0558061',  # Not confused: the negation is inside the concept, so ConText cannot mark it
    'C0455458',  # PMH - past medical history: a section header
}
MRCONSO = ['CUI', 'LAT', 'TS', 'LUI', 'STT', 'SUI', 'ISPREF', 'AUI', 'SAUI', 'SCUI', 'SDUI', 'SAB', 'TTY', 'CODE', 'STR',
           'SRL', 'SUPPRESS', 'CVF']
MRSTY = ['CUI', 'TUI', 'STN', 'STY', 'ATUI', 'CVF']


def quiet():
    # PyRuSH logs the tokens it processes at DEBUG level: silence all logging before any note is read
    from loguru import logger
    logger.remove()
    logging.disable(logging.WARNING)


def rrf(path, columns):
    cols = ', '.join(f"'{c}': 'VARCHAR'" for c in columns + ['_'])
    return (f"read_csv('{path}', delim='|', header=false, quote='', escape='', null_padding=true, "
            f"columns={{{cols}}})")


def write_rrf(df, path):
    with open(path, 'w') as f:
        for row in df.fillna('').itertuples(index=False):
            f.write('|'.join(row) + '|\n')


def umls_subset(umls_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    con = duckdb.connect()
    tuis = ', '.join(f"'{t}'" for t in sorted(SEMTYPES))
    sty = con.execute(f"SELECT {', '.join(MRSTY)} FROM {rrf(f'{umls_dir}/MRSTY.RRF', MRSTY)} WHERE TUI IN ({tuis})").df()
    con.register('sty', sty)
    sabs = ', '.join(f"'{s}'" for s in sorted(SOURCES))
    conso = con.execute(f"""
        SELECT {', '.join(MRCONSO)} FROM {rrf(f'{umls_dir}/MRCONSO.RRF', MRCONSO)}
        WHERE LAT = 'ENG' AND SUPPRESS = 'N' AND SAB IN ({sabs}) AND CUI IN (SELECT CUI FROM sty)
          AND length(STR) >= 3 AND regexp_matches(STR, '[A-Za-z]{{3}}')""").df()
    # SNOMED files modifiers such as 'possible', 'history of' and 'unable' as findings; its fully specified
    # names tag them, so drop concepts whose SNOMED tags are all non-clinical
    fsn = con.execute(f"""
        SELECT CUI, regexp_extract(STR, '\\(([^()]*)\\)$', 1) AS tag FROM {rrf(f'{umls_dir}/MRCONSO.RRF', MRCONSO)}
        WHERE SAB = 'SNOMEDCT_US' AND TTY = 'FN'""").df()
    modifier = fsn.groupby('CUI').tag.agg(lambda t: set(t) <= NON_CLINICAL_TAGS)
    conso = conso[~conso.CUI.isin(modifier[modifier].index)]
    write_rrf(conso, os.path.join(out_dir, 'MRCONSO.RRF'))
    write_rrf(sty[sty.CUI.isin(conso.CUI)], os.path.join(out_dir, 'MRSTY.RRF'))
    # Preferred names for reporting (public UMLS content)
    names = conso.sort_values(['CUI', 'TS', 'ISPREF'], ascending=[True, True, False]).drop_duplicates('CUI')
    names[['CUI', 'STR']].rename(columns={'CUI': 'cui', 'STR': 'name'}).to_csv(os.path.join(out_dir, 'names.csv'), index=False)
    print(f'subset: {conso.CUI.nunique()} concepts, {len(conso)} strings')


def build_index(subset_dir, index_dir):
    # QuickUMLS's installer would download a spaCy model and prompt interactively; call its steps directly
    from quickumls.install import extract_from_mrconso, parse_and_encode_ngrams
    os.makedirs(index_dir, exist_ok=False)
    for name, value in [('lowercase', ''), ('language', 'ENG'), ('database_backend', 'unqlite')]:
        with open(os.path.join(index_dir, f'{name}.flag'), 'w') as f:
            f.write(value)
    opts = SimpleNamespace(lowercase=True, normalize_unicode=False, language='ENG')
    terms = extract_from_mrconso(os.path.join(subset_dir, 'MRCONSO.RRF'), os.path.join(subset_dir, 'MRSTY.RRF'), opts)
    parse_and_encode_ngrams(terms, os.path.join(index_dir, 'umls-simstring.db'),
                            os.path.join(index_dir, 'cui-semtypes.db'), database_backend='unqlite')


def build_nlp(index_dir, threshold=0.9):
    import medspacy
    import nltk
    from spacy.lang.en.stop_words import STOP_WORDS
    # QuickUMLS reads NLTK's stopword data, which is a separate download; use spaCy's bundled list instead
    nltk.corpus.stopwords.words = lambda language='english': sorted(STOP_WORDS)
    nlp = medspacy.load(medspacy_enable=['medspacy_pyrush'])
    nlp.add_pipe('medspacy_quickumls', config={'quickumls_fp': index_dir, 'threshold': threshold,
                                               'accepted_semtypes': sorted(SEMTYPES), 'best_match': True})
    nlp.add_pipe('medspacy_context')
    return nlp


def mentions(doc):
    # CUIs of affirmed mentions about the patient
    return {ent.label_ for ent in doc.ents
            if ent.label_ not in EXCLUDED_CUIS and not any(getattr(ent._, a) for a in EXCLUDED)}


def sections(out_dir):
    # Admission-time sections of the cohort notes: discharge note sections, radiology within the first 24h
    disc = ', '.join(f"'{s}'" for s in DISCHARGE)
    rad = ', '.join(f"'{s}'" for s in RADIOLOGY)
    rows = duckdb.sql(f"""
        SELECT subject_id, hadm_id, section, text FROM '{out_dir}/discharge_sections.parquet' WHERE section IN ({disc})
        UNION ALL
        SELECT r.subject_id, r.hadm_id, r.section, r.text FROM '{out_dir}/radiology_sections.parquet' r
        JOIN '{out_dir}/cohort.parquet' c USING (subject_id)
        WHERE r.section IN ({rad}) AND r.charttime < c.admittime + INTERVAL {RADIOLOGY_HOURS} HOUR""").df()
    hpi = rows.section == 'hpi'
    rows.loc[hpi, 'text'] = rows.text[hpi].map(strip_ros)
    return rows


def strip_ros(text):
    # The review of systems lists denied symptoms; ConText's negation scope ends partway through such lists,
    # and the list's use changed over the years.
    while m := ROS.search(text):
        end = BLANK.search(text, m.start())
        head, tail = text[:m.start()].rstrip('\n'), text[end.end():].lstrip('\n') if end else ''
        text = f'{head}\n\n{tail}' if head and tail else head or tail
    return text


def extract(nlp, rows, keys=('subject_id',), batch_size=64):
    out = set()
    for key, doc in zip(rows[list(keys)].itertuples(index=False, name=None), nlp.pipe(rows.text, batch_size=batch_size)):
        out.update((*map(int, key), f'note:{cui}') for cui in mentions(doc))
    return pd.DataFrame(sorted(out), columns=[*keys, 'token'])


def extract_incremental(nlp, rows, out_dir):
    # Keyed by admission: build_frozen.py may move a patient to another candidate admission between rounds.
    # Every cohort admission counts as processed, including those without any admission-time section
    keys = ['subject_id', 'hadm_id']
    done_path, concepts_path = f'{out_dir}/note_subjects.parquet', f'{out_dir}/note_concepts.parquet'
    done = (duckdb.sql(f"SELECT subject_id, hadm_id FROM '{done_path}'").df() if os.path.exists(done_path)
            else pd.DataFrame(columns=keys))
    old = (duckdb.sql(f"SELECT * FROM '{concepts_path}'").df() if len(done) and os.path.exists(concepts_path)
           else pd.DataFrame(columns=[*keys, 'token']))
    seen = rows[keys].astype('int64').merge(done.astype('int64').assign(seen=True), on=keys, how='left').seen.notna()
    new = extract(nlp, rows[~seen.values], keys)
    cohort = duckdb.sql(f"SELECT subject_id, hadm_id FROM '{out_dir}/cohort.parquet'").df()
    tokens = pd.concat([old, new], ignore_index=True).astype({k: 'int64' for k in keys})
    return tokens, pd.concat([done, cohort]).astype('int64').drop_duplicates().sort_values(keys)


def main():
    home = os.path.expanduser('~/data/mimic')
    parser = argparse.ArgumentParser(description='UMLS concepts from admission-time note sections')
    sub = parser.add_subparsers(dest='step', required=True)
    s = sub.add_parser('subset')
    s.add_argument('--umls_dir', default=f'{home}/maps/umls')
    s.add_argument('--out_dir', default=f'{home}/maps/umls_subset')
    s = sub.add_parser('index')
    s.add_argument('--subset_dir', default=f'{home}/maps/umls_subset')
    s.add_argument('--index_dir', default=f'{home}/maps/quickumls')
    s = sub.add_parser('extract')
    s.add_argument('--index_dir', default=f'{home}/maps/quickumls')
    s.add_argument('--out_dir', default=f'{home}/derived/vignette', help='build_cohort output directory')
    s.add_argument('--threshold', type=float, default=0.9, help='QuickUMLS Jaccard similarity threshold')
    s.add_argument('--incremental', action='store_true',
                   help='process only patients not in note_subjects.parquet and append (build_frozen.py)')
    args = parser.parse_args()

    if args.step == 'subset':
        umls_subset(args.umls_dir, args.out_dir)
    elif args.step == 'index':
        build_index(args.subset_dir, args.index_dir)
    else:
        quiet()
        nlp = build_nlp(args.index_dir, args.threshold)
        rows = sections(args.out_dir)
        if args.incremental:
            tokens, subjects = extract_incremental(nlp, rows, args.out_dir)
        else:
            tokens = extract(nlp, rows)
        duckdb.register('t', tokens)
        duckdb.sql(f"COPY t TO '{args.out_dir}/note_concepts.parquet' (FORMAT parquet)")
        if args.incremental:
            duckdb.register('s', subjects)
            duckdb.sql(f"COPY s TO '{args.out_dir}/note_subjects.parquet' (FORMAT parquet)")
        print(f'sections: {len(rows)}  patients with concepts: {tokens.subject_id.nunique()}  '
              f'distinct concepts: {tokens.token.nunique()}')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        # Only the exception class and code location, never messages that could quote note text
        import traceback
        tb = traceback.extract_tb(e.__traceback__)
        print('ERROR', type(e).__name__, ' '.join(f'{os.path.basename(f.filename)}:{f.lineno}' for f in tb[-3:]))
        sys.exit(1)
