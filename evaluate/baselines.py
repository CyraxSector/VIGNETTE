"""
Embeddings for the non-neural subphenotyping baselines, in the harness input format.
"""
import argparse
import os
import pickle
import warnings

import duckdb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

SPLITS = ['train', 'validation', 'test', 'temporal_test']
# numpy 2.x with Apple Accelerate warns spuriously on valid matrix products
warnings.filterwarnings('ignore', message='.*encountered in matmul', category=RuntimeWarning)


def main():
    home = os.path.expanduser('~/data/mimic')
    parser = argparse.ArgumentParser(description='Baseline embeddings for the evaluation harness')
    parser.add_argument('--method', type=str, default='pca', choices=['pca'])
    parser.add_argument('--out_dir', type=str, default=f'{home}/derived/vignette')
    parser.add_argument('--dim', type=int, default=50)
    parser.add_argument('--result', type=str, required=True, help='output parquet')
    args = parser.parse_args()

    x, ids = {}, {}
    for split in SPLITS:
        with open(f'{args.out_dir}/{split}_csr.pkl', 'rb') as f:
            x[split] = pickle.load(f)[0].toarray()
        with open(f'{args.out_dir}/{split}_ids.pkl', 'rb') as f:
            ids[split] = pickle.load(f)
    # PCA of the binary token matrix, fitted on train only
    pca = PCA(args.dim, random_state=0).fit(x['train'])
    z = np.vstack([pca.transform(x[s]) for s in SPLITS])
    df = pd.DataFrame(z, columns=[f'z_{i}' for i in range(args.dim)])
    df.insert(0, 'subject_id', np.concatenate([ids[s] for s in SPLITS]))
    os.makedirs(os.path.dirname(os.path.abspath(args.result)), exist_ok=True)
    duckdb.register('emb', df)
    duckdb.sql(f"COPY emb TO '{args.result}' (FORMAT parquet)")
    print(f'{args.method}: {z.shape[1]} dims, explained variance {pca.explained_variance_ratio_.sum():.3f}')


if __name__ == '__main__':
    main()
