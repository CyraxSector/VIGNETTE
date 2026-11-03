"""
Independently check the note-concept pipeline.
"""
import argparse
import os
import re

import duckdb
import numpy as np
import pandas as pd

from verify_cohort import Report

SEMTYPES = {'T020', 'T033', 'T037', 'T046', 'T047', 'T048', 'T053', 'T054', 'T055', 'T056', 'T184', 'T190', 'T191'}
SOURCES = {'SNOMEDCT_US', 'MTH', 'MSH', 'HPO', 'CHV', 'MEDLINEPLUS', 'ICD10CM'}
NON_CLINICAL = {'qualifier value', 'intended site', 'observable entity', 'attribute'}
EXCLUDED_CUIS = {'C0278060', 'C0558061', 'C0455458'}
DISCHARGE, RADIOLOGY, HOURS = {'chief_complaint', 'hpi', 'pmh'}, {'indication', 'impression'}, 24
ROS_START = re.compile(r'^\s*(ros|review of systems?)\b', re.I)
ATTRIBUTES = ['is_negated', 'is_hypothetical', 'is_uncertain', 'is_family', 'is_historical']


def read_rrf(path, cols):
    return pd.read_csv(path, sep='|', header=None, usecols=list(cols), names=None, dtype=str, quoting=3,
                       keep_default_na=False).rename(columns=cols)


def expected_subset(umls_dir):
    conso = read_rrf(f'{umls_dir}/MRCONSO.RRF', {0: 'cui', 1: 'lat', 11: 'sab', 12: 'tty', 14: 'str', 16: 'suppress'})
    sty = read_rrf(f'{umls_dir}/MRSTY.RRF', {0: 'cui', 1: 'tui'})
    fsn = conso[(conso.sab == 'SNOMEDCT_US') & (conso.tty == 'FN')]
    tags = fsn.str.str.extract(r'\(([^()]*)\)$')[0].groupby(fsn.cui).agg(set)
    modifiers = set(tags.index[[t <= NON_CLINICAL for t in tags]])
    keep = conso[(conso.lat == 'ENG') & (conso.suppress == 'N') & conso.sab.isin(SOURCES)
                 & conso.cui.isin(sty.cui[sty.tui.isin(SEMTYPES)]) & (conso.str.str.len() >= 3)
                 & conso.str.str.contains('[A-Za-z]{3}') & ~conso.cui.isin(modifiers)]
    return set(keep.cui), sty


def strip_ros(text):
    # Line-based restatement: every block from an ROS line to the next whitespace-only line or the end
    while True:
        lines = text.split('\n')
        start = next((i for i, l in enumerate(lines) if ROS_START.match(l)), None)
        if start is None:
            return text
        end = next((i for i in range(start + 1, len(lines)) if lines[i].strip() == ''), None)
        head = '\n'.join(lines[:start]).rstrip('\n')
        tail = '\n'.join(lines[end + 1:]).lstrip('\n') if end is not None else ''
        text = f'{head}\n\n{tail}' if head and tail else head or tail


def expected_sections(out_dir):
    dis = duckdb.sql(f"SELECT subject_id, section, text FROM '{out_dir}/discharge_sections.parquet'").df()
    dis = dis[dis.section.isin(DISCHARGE)].copy()
    dis.loc[dis.section == 'hpi', 'text'] = dis.text[dis.section == 'hpi'].map(strip_ros)
    rad = duckdb.sql(f"SELECT subject_id, section, text, charttime FROM '{out_dir}/radiology_sections.parquet'").df()
    adm = duckdb.sql(f"SELECT subject_id, admittime FROM '{out_dir}/cohort.parquet'").df()
    rad = rad.merge(adm, on='subject_id')
    rad = rad[rad.section.isin(RADIOLOGY) & (rad.charttime < rad.admittime + pd.Timedelta(hours=HOURS))]
    return pd.concat([dis, rad[['subject_id', 'section', 'text']]], ignore_index=True)


def main():
    home = os.path.expanduser('~/data/mimic')
    parser = argparse.ArgumentParser(description='Verify the note-concept pipeline')
    parser.add_argument('--out_dir', default=f'{home}/derived/vignette', help='build with note_concepts.parquet')
    parser.add_argument('--umls_dir', default=f'{home}/maps/umls')
    parser.add_argument('--subset_dir', default=f'{home}/maps/umls_subset')
    parser.add_argument('--index_dir', default=f'{home}/maps/quickumls')
    parser.add_argument('--sample', type=int, default=500, help='patients re-extracted for the reproducibility check')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--review_file', type=str, help='write a blinded review sample here (contains note text)')
    parser.add_argument('--review_n', type=int, default=200)
    args = parser.parse_args()
    import note_concepts as nc
    nc.quiet()
    r = Report()

    # UMLS subset
    expected, sty = expected_subset(args.umls_dir)
    built = set(pd.read_csv(f'{args.subset_dir}/names.csv').cui)
    r.check('subset = independent UMLS filter', built == expected,
            f'concepts={len(built)} missing={len(expected - built)} extra={len(built - expected)}')

    # Output concepts
    out = duckdb.sql(f"SELECT * FROM '{args.out_dir}/note_concepts.parquet'").df()
    coh = duckdb.sql(f"SELECT subject_id FROM '{args.out_dir}/cohort.parquet'").df()
    cuis = set(out.token.str[5:])
    r.check('tokens are note:<CUI>', out.token.str.match(r'^note:C\d{7}$').all())
    r.check('only cohort patients', out.subject_id.isin(coh.subject_id).all())
    r.check('concepts are in the subset', cuis <= built, f'outside={len(cuis - built)}')
    allowed = set(sty.cui[sty.tui.isin(SEMTYPES)])
    r.check('concepts have an allowed semantic type', cuis <= allowed, f'outside={len(cuis - allowed)}')
    r.check('excluded concepts absent', not (cuis & EXCLUDED_CUIS))

    # Sections
    rows = expected_sections(args.out_dir)
    built_rows = nc.sections(args.out_dir)
    same = (len(rows) == len(built_rows) and
            sorted(zip(rows.subject_id, rows.section, rows.text)) == sorted(zip(built_rows.subject_id, built_rows.section,
                                                                                 built_rows.text)))
    r.check('sections = independent selection and ROS removal', same, f'rows={len(rows)} vs {len(built_rows)}')
    hpi = rows.text[rows.section == 'hpi']
    r.check('no review-of-systems line left in HPI', not hpi.map(lambda t: any(ROS_START.match(l) for l in t.split('\n'))).any())

    # Reproducibility and ConText behaviour on a sample of patients
    rng = np.random.default_rng(args.seed)
    sample = set(rng.choice(coh.subject_id, min(args.sample, len(coh)), replace=False))
    sub = rows[rows.subject_id.isin(sample)]
    nlp = nc.build_nlp(args.index_dir)
    counts, kept, review = {a: 0 for a in ATTRIBUTES}, set(), []
    n_ents = 0
    for sid, section, doc in zip(sub.subject_id, sub.section, nlp.pipe(sub.text, batch_size=64)):
        for ent in doc.ents:
            n_ents += 1
            for a in ATTRIBUTES:
                counts[a] += bool(getattr(ent._, a))
            if ent.label_ not in EXCLUDED_CUIS and not any(getattr(ent._, a) for a in nc.EXCLUDED):
                kept.add((int(sid), 'note:' + ent.label_))
            if args.review_file:
                review.append((ent.label_, section, ', '.join(a[3:] for a in ATTRIBUTES if getattr(ent._, a)) or 'affirmed',
                               doc.text[max(0, ent.start_char - 80):ent.end_char + 80].replace('\n', ' '), ent.text))
    saved = set(zip(out.subject_id[out.subject_id.isin(sample)].astype(int), out.token[out.subject_id.isin(sample)]))
    r.check('re-extraction of a sample reproduces the saved concepts', kept == saved,
            f'patients={len(sample)} pairs={len(saved)} differing={len(kept ^ saved)}')
    shares = {a[3:]: round(c / max(n_ents, 1), 3) for a, c in counts.items()}
    r.check('ConText marks some mentions negated', 0.02 < shares['negated'] < 0.6, f'mention shares {shares}', known_quirk=False)

    if args.review_file:
        # Blinded: the reviewer labels 'correct' without seeing which decision the pipeline made first
        df = pd.DataFrame(review, columns=['cui', 'section', 'context', 'snippet', 'matched_text'])
        names = pd.read_csv(f'{args.subset_dir}/names.csv').set_index('cui').name
        df = df.sample(min(args.review_n, len(df)), random_state=args.seed).assign(name=lambda d: d.cui.map(names))
        df.insert(0, 'item', range(1, len(df) + 1))
        os.makedirs(os.path.dirname(os.path.abspath(args.review_file)), exist_ok=True)
        df[['item', 'cui', 'name', 'matched_text', 'snippet', 'section']].assign(concept_correct='', patient_has_it='') \
            .to_csv(args.review_file, index=False)
        df[['item', 'context']].to_csv(os.path.splitext(args.review_file)[0] + '_key.csv', index=False)
        print(f'review sample: {len(df)} mentions written (contains note text; keep local)')
    r.finish()


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        import sys
        import traceback
        tb = traceback.extract_tb(e.__traceback__)
        print('ERROR', type(e).__name__, ' '.join(f'{os.path.basename(f.filename)}:{f.lineno}' for f in tb[-3:]))
        sys.exit(1)
