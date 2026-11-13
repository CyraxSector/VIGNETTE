"""
Centred log-ratio of theta as the embedding for the secondary cluster analysis.
"""
import argparse

import duckdb
import numpy as np

from specificity import theta_by_subject


def clr(theta):
    log = np.log(np.asarray(theta, dtype=float))
    return log - log.mean(1, keepdims=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--theta', type=str, required=True)
    parser.add_argument('--build_dir', type=str, required=True)
    parser.add_argument('--out', type=str, required=True)
    args = parser.parse_args()

    th = theta_by_subject(args.theta, args.build_dir)
    df = th.reset_index()[['subject_id']].copy()
    for i, col in enumerate(clr(th.values).T):
        df[f'z_{i}'] = col
    duckdb.register('df', df)
    duckdb.sql(f"COPY df TO '{args.out}' (FORMAT parquet)")


if __name__ == '__main__':
    main()
