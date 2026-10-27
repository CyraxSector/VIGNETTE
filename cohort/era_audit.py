"""
Compare token prevalence between ICD-9 and ICD-10 index admissions.
"""
import argparse
import json
import os
import pickle

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import vstack

from build_cohort import small, src

DEV_SPLITS = ['train', 'validation', 'test']


def load_dev(out_dir):
    xs, ids = [], []
    for split in DEV_SPLITS:
        with open(os.path.join(out_dir, f'{split}_csr.pkl'), 'rb') as f:
            xs.append(pickle.load(f)[0])
        with open(os.path.join(out_dir, f'{split}_ids.pkl'), 'rb') as f:
            ids.append(pickle.load(f))
    return vstack(xs).tocsc(), np.concatenate(ids)


def index_icd_version(out_dir, hosp):
    return duckdb.sql(f"""
        SELECT c.subject_id, max(CAST(d.icd_version AS INT)) AS icd_version
        FROM '{out_dir}/cohort.parquet' c JOIN {src(hosp + '/diagnoses_icd.csv.gz')} d
          ON CAST(d.hadm_id AS BIGINT) = c.hadm_id
        GROUP BY 1""").df().set_index('subject_id').icd_version


def audit(x, version, vocab, min_patients, ratio):
    n9, n10 = int((version == 9).sum()), int((version == 10).sum())
    a = np.asarray(x[version == 9].sum(axis=0)).ravel()
    b = np.asarray(x[version == 10].sum(axis=0)).ravel()
    # Prevalence ratio with a 0.5 continuity correction
    log2r = np.log2(((b + 0.5) / n10) / ((a + 0.5) / n9))
    df = pd.DataFrame({'token': vocab, 'type': [t.split(':')[0] for t in vocab],
                       'icd9': a, 'icd10': b, 'log2_ratio': log2r})
    supported = np.maximum(a, b) >= min_patients
    df['flag'] = np.select(
        [supported & ((a == 0) | (b == 0)), supported & (np.abs(log2r) >= np.log2(ratio))],
        ['one_era_only', f'ratio>={ratio:g}x'], '')
    return df, n9, n10


def main():
    home = os.path.expanduser('~/data/mimic')
    parser = argparse.ArgumentParser(description='ICD-9 vs ICD-10 era audit of the VIGNETTE vocabulary')
    parser.add_argument('--mimic_dir', type=str, default=f'{home}/mimic-iv/2.2')
    parser.add_argument('--out_dir', type=str, default=f'{home}/derived/vignette')
    parser.add_argument('--min_patients', type=int, default=20, help='minimum patients in the larger era to flag a token')
    parser.add_argument('--ratio', type=float, default=2.0, help='prevalence ratio that flags a token')
    args = parser.parse_args()

    with open(os.path.join(args.out_dir, 'vocab.json')) as f:
        vocab = json.load(f)
    x, ids = load_dev(args.out_dir)
    version = index_icd_version(args.out_dir, os.path.join(args.mimic_dir, 'hosp')).loc[ids].values
    df, n9, n10 = audit(x, version, vocab, args.min_patients, args.ratio)

    flagged = df[df.flag != ''].sort_values('log2_ratio', key=np.abs, ascending=False)
    by_type = {t: {'tokens': int(len(g)), 'flagged': int((g.flag != '').sum()),
                   'median_abs_log2_ratio': round(float(g.log2_ratio.abs().median()), 3)}
               for t, g in df.groupby('type')}
    report = {
        'patients': {'icd9': small(n9), 'icd10': small(n10)},
        'criteria': {'min_patients': args.min_patients, 'ratio': args.ratio},
        'by_type': by_type,
        'flagged': [{'token': r.token, 'icd9': small(r.icd9), 'icd9_pct': round(100 * r.icd9 / n9, 2),
                     'icd10': small(r.icd10), 'icd10_pct': round(100 * r.icd10 / n10, 2),
                     'ratio_icd10_vs_icd9': round(float(2 ** r.log2_ratio), 2), 'flag': r.flag}
                    for r in flagged.itertuples()],
    }
    with open(os.path.join(args.out_dir, 'era_audit.json'), 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in ['patients', 'criteria', 'by_type']}, indent=2))
    print(f'{len(flagged)} flagged tokens written to era_audit.json')


if __name__ == '__main__':
    main()
