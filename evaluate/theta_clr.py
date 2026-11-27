"""
Centred log-ratio of theta as the embedding for the secondary cluster analysis.

  python evaluate/theta_clr.py --theta runs/P/T4/seed0/theta.parquet --build_dir B --out P_T4_seed0.parquet
  python evaluate/theta_clr.py --run_dir runs/P/T4/seed0 --drop_prefixes goc: hfrs: --build_dir B --out ...
"""
import argparse
import json

import duckdb
import numpy as np
import pandas as pd

from specificity import theta_by_subject


def clr(theta):
    log = np.log(np.asarray(theta, dtype=float))
    return log - log.mean(1, keepdims=True)


def theta_without(run_dir, build_dir, prefixes):
    # The trained model applied unchanged, with the tokens of the given prefixes removed from its input
    from prognostic_value import drop_columns, topic_theta
    from topic_harness import SPLITS, load_outputs, small
    _, x, ids, vocab, _ = load_outputs(build_dir)
    saved = duckdb.sql(f"SELECT * FROM '{run_dir}/theta.parquet' ORDER BY split, row").df()
    full = topic_theta(run_dir, x, vocab)
    for s in SPLITS:
        if not np.allclose(saved[saved.split == s].filter(like='theta_').values, full[s], atol=1e-5):
            raise ValueError(f'theta for {s} does not reproduce the saved run')
    x_drop, removed = drop_columns(x, vocab, prefixes=prefixes)
    theta = topic_theta(run_dir, x_drop, vocab)
    th = pd.concat([pd.DataFrame(theta[s], index=pd.Index(ids[s], name='subject_id')).add_prefix('theta_')
                    for s in SPLITS])
    info = {'tokens_removed': removed,
            'patients_without_tokens': {s: small(int((x_drop[s].getnnz(axis=1) == 0).sum())) for s in SPLITS}}
    return th, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--theta', type=str, help='theta.parquet of a run, used as saved')
    parser.add_argument('--run_dir', type=str, help='trained run, applied again with --drop_prefixes removed')
    parser.add_argument('--drop_prefixes', type=str, nargs='*', default=[])
    parser.add_argument('--build_dir', type=str, required=True)
    parser.add_argument('--out', type=str, required=True)
    args = parser.parse_args()

    if args.run_dir:
        th, info = theta_without(args.run_dir, args.build_dir, tuple(args.drop_prefixes))
        print(json.dumps(info))
    else:
        th = theta_by_subject(args.theta, args.build_dir)
    df = th.reset_index()[['subject_id']].copy()
    for i, col in enumerate(clr(th.values).T):
        df[f'z_{i}'] = col
    duckdb.register('df', df)
    duckdb.sql(f"COPY df TO '{args.out}' (FORMAT parquet)")


if __name__ == '__main__':
    main()
