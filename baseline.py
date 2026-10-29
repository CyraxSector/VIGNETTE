"""
Logistic regression on the VGNN input matrices, as a reference for the VGNN baseline.
"""
import argparse
import json
import os
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


def load(data_path, split):
    with open(os.path.join(data_path, f'{split}_csr.pkl'), 'rb') as f:
        return pickle.load(f)


def main():
    parser = argparse.ArgumentParser(description='Logistic regression baseline')
    parser.add_argument('--data_path', type=str, required=True, help='directory with the *_csr.pkl files')
    parser.add_argument('--result_path', type=str, required=True)
    parser.add_argument('--grid', type=str, default='0.001,0.003,0.01,0.03,0.1,0.3,1,3', help='values of C')
    args = parser.parse_args()

    x, y = load(args.data_path, 'train')
    val_x, val_y = load(args.data_path, 'validation')
    # Choose C on validation average precision
    fits = {}
    for c in map(float, args.grid.split(',')):
        model = LogisticRegression(C=c, max_iter=5000).fit(x, y)
        fits[c] = (average_precision_score(val_y, model.predict_proba(val_x)[:, 1]), model)
        print(f'C={c}: validation AP {fits[c][0]:.4f}')
    best = max(fits, key=lambda c: fits[c][0])
    model = fits[best][1]

    results = {'model': 'logistic regression (L2)', 'C': best}
    for split in ['validation', 'test', 'temporal_test']:
        if not os.path.exists(os.path.join(args.data_path, f'{split}_csr.pkl')):
            continue
        sx, sy = load(args.data_path, split)
        p = model.predict_proba(sx)[:, 1]
        results[split] = {'n': int(len(sy)), 'positive_rate': float(np.mean(sy)),
                          'ap': float(average_precision_score(sy, p)), 'auroc': float(roc_auc_score(sy, p))}
    os.makedirs(args.result_path, exist_ok=True)
    with open(os.path.join(args.result_path, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
