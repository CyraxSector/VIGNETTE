"""
Aggregate audit of note concepts for coverage, most frequent concepts and agreement with coded diagnoses.
"""
import argparse
import json
import os
import pickle

import duckdb
import numpy as np
import pandas as pd

from build_cohort import SPLITS, small

CHECKS = [
    ('delirium (word)', r'delirium', 'dx:delirium'),
    ('acute mental status', r'delirium|clouded consciousness|abnormal mental state|agitation|disorientation'
                            r'|encephalopathy$|toxic metabolic encephalopathy', 'dx:delirium'),
    ('falls', r'fall|falls|accidental fall', 'hfrs:falls'),
    ("alzheimer's", r"alzheimer's disease", 'adrd_alzheimer'),
]


def coded_patients(out_dir, coh, token):
    if token in coh.columns:
        return set(coh.subject_id[coh[token]])
    vocab = json.load(open(f'{out_dir}/vocab.json'))
    groups = json.load(open(f'{out_dir}/vocab_groups.json'))
    cols = [i for i, t in enumerate(vocab) if token in groups.get(t, [t])]
    out = set()
    for split in SPLITS:
        if cols and os.path.exists(f'{out_dir}/{split}_csr.pkl'):
            x, _ = pickle.load(open(f'{out_dir}/{split}_csr.pkl', 'rb'))
            ids = pickle.load(open(f'{out_dir}/{split}_ids.pkl', 'rb'))
            out |= set(ids[np.asarray(x[:, cols].sum(1)).ravel() > 0])
    return out


def agreement(note, code, n):
    a, b, c = len(note & code), len(note - code), len(code - note)
    d = n - a - b - c
    po, pe = (a + d) / n, ((a + b) * (a + c) + (c + d) * (b + d)) / n ** 2
    return {'note_and_code': small(a), 'note_only': small(b), 'code_only': small(c), 'neither': small(d),
            'kappa': round((po - pe) / (1 - pe), 3), 'coded_with_note_mention': round(a / max(a + c, 1), 3)}


def main():
    home = os.path.expanduser('~/data/mimic')
    parser = argparse.ArgumentParser(description='Aggregate audit of note concepts')
    parser.add_argument('--out_dir', default=f'{home}/derived/vignette', help='build with note_concepts.parquet')
    parser.add_argument('--names', default=f'{home}/maps/umls_subset/names.csv')
    parser.add_argument('--top', type=int, default=40)
    args = parser.parse_args()

    nc = duckdb.sql(f"SELECT * FROM '{args.out_dir}/note_concepts.parquet'").df()
    coh = duckdb.sql(f"SELECT * FROM '{args.out_dir}/cohort.parquet'").df()
    names = pd.read_csv(args.names).set_index('cui').name.fillna('')
    per = nc.groupby('subject_id').size().reindex(coh.subject_id, fill_value=0)
    train = coh.subject_id[coh.split == 'train']
    counts = nc[nc.subject_id.isin(train)].groupby('token').size()
    report = {'patients': small(len(coh)), 'with_any_concept': small((per > 0).sum()),
              'concepts_per_patient_median_iqr': [float(per.median()), float(per.quantile(.25)), float(per.quantile(.75))],
              'distinct_concepts': int(nc.token.nunique()), 'concepts_in_10_train_patients': int((counts >= 10).sum()),
              'top_concepts_train_share': {f'{t[5:]} {names.get(t[5:], "?")}': round(c / len(train), 3)
                                           for t, c in counts[counts >= 10].sort_values(ascending=False)
                                           .head(args.top).items()}}
    report['agreement_with_codes'] = {}
    for label, pattern, token in CHECKS:
        cuis = set('note:' + names.index[names.str.lower().str.fullmatch(pattern)])
        note = set(nc.subject_id[nc.token.isin(cuis)])
        report['agreement_with_codes'][label] = agreement(note, coded_patients(args.out_dir, coh, token), len(coh))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
