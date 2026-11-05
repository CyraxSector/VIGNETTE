"""
Write the run manifest for one phase of the cluster runs.
"""
import argparse
import itertools
import json
import os
import sys
import traceback

import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'evaluate')]

from topic_harness import T_RANGE  # noqa: E402
from train_topics import GRID, GRID_T, admissibility  # noqa: E402

GRID_ENCODERS = ['ff', 'gat', 'gat_residual']
# Configuration: encoder and input build; A2 (knowledge edges) and A5 (mixture-of-Gaussians prior) come later
CONFIGS = {'P': ('gat', 'notes'), 'A1': ('ff', 'notes'), 'A3': ('gat', 'structured'),
           'A4': ('gat', 'notes_only'), 'A6': ('gat_residual', 'notes')}
SEEDS = range(6)
REDERIVE_SPLITS = ['test', 'temporal_test']


def grid_name(encoder, lr, dropout, mask_rate):
    return f'grid/{encoder}/lr{lr}_do{dropout}_m{mask_rate}'


def grid_entries(base):
    return [{'name': grid_name(e, lr, do, m), 'data': 'notes', 't': GRID_T, 'seed': 0,
             'config': {**base, 'encoder': e, 'lr': lr, 'dropout': do, 'mask_rate': m}}
            for e in GRID_ENCODERS for lr, do, m in itertools.product(GRID['lr'], GRID['dropout'], GRID['mask_rate'])]


def read_run(path):
    with open(f'{path}/run.json') as f:
        run = json.load(f)
    theta = duckdb.sql(f"SELECT * FROM '{path}/theta.parquet' WHERE split = 'validation' ORDER BY row").df()
    beta = duckdb.sql(f"SELECT * FROM '{path}/topics.parquet'").df().filter(like='beta_').values.T
    return run, theta.filter(like='theta_').values, beta


def summarise_grid(runs_dir):
    out = {}
    for e in GRID_ENCODERS:
        rows = []
        for lr, do, m in itertools.product(GRID['lr'], GRID['dropout'], GRID['mask_rate']):
            path = os.path.join(runs_dir, grid_name(e, lr, do, m))
            if not os.path.exists(f'{path}/run.json'):
                raise FileNotFoundError(f'grid run missing: {grid_name(e, lr, do, m)}')
            run, theta_val, beta = read_run(path)
            rows.append({'lr': lr, 'dropout': do, 'mask_rate': m, 'val_completion': run['best']['val_completion'],
                         'best_epoch': run['best']['epoch'], 'epochs_run': len(run['history']),
                         **admissibility(beta, theta_val)})
        best = max(rows, key=lambda r: r['val_completion'])
        out[e] = {'runs': rows, 'selected': {k: best[k] for k in GRID},
                  'decoder_fallback_needed': not any(r['theta_admissible'] for r in rows)}
    return out


def main_entries(grid, base):
    entries = []
    for name, (encoder, data) in CONFIGS.items():
        cfg = {**base, 'encoder': encoder, **grid[encoder]['selected']}
        entries += [{'name': f'{name}/T{t}/seed{s}', 'data': data, 't': t, 'seed': s, 'config': cfg}
                    for t in T_RANGE for s in SEEDS]
    return entries


def rederive_entries(runs_dir, chosen):
    entries = []
    for name, t in chosen.items():
        with open(os.path.join(runs_dir, name, f'T{t}', 'seed0', 'run.json')) as f:
            ref = json.load(f)
        # Same number of gradient steps as the reference took to its best epoch (spec change log 2026-11-03)
        entries += [{'name': f'{name}/T{t}/rederive_{split}', 'data': CONFIGS[name][1], 't': t, 'seed': 0,
                     'config': ref['config'], 'train_split': split, 'steps': ref['best']['steps']}
                    for split in REDERIVE_SPLITS]
    return entries


def parse_chosen(text):
    chosen = {}
    for part in text.split(','):
        name, t = part.split('=')
        if name not in CONFIGS or int(t) not in T_RANGE:
            raise ValueError(f'bad --chosen entry: {part}')
        chosen[name] = int(t)
    return chosen


def main(argv=None):
    parser = argparse.ArgumentParser(description='Write the cluster run manifest for one phase')
    parser.add_argument('phase', choices=['grid', 'main', 'rederive'])
    parser.add_argument('--out', type=str, required=True, help='manifest JSON path')
    parser.add_argument('--runs_dir', type=str, help='local copy of the cluster runs (main, rederive)')
    parser.add_argument('--chosen', type=str, help='rederive: T chosen by the harness, e.g. P=6,A1=4')
    parser.add_argument('--base_config', type=str, help='JSON overriding train_topics DEFAULTS (tests only)')
    args = parser.parse_args(argv)
    base = {}
    if args.base_config:
        with open(args.base_config) as f:
            base = json.load(f)
    if args.phase == 'grid':
        entries = grid_entries(base)
    elif args.phase == 'main':
        if not args.runs_dir:
            parser.error('main needs --runs_dir')
        grid = summarise_grid(args.runs_dir)
        with open(os.path.join(args.runs_dir, 'grid', 'grid_summary.json'), 'w') as f:
            json.dump(grid, f, indent=2)
        for e, g in grid.items():
            print(f"{e}: selected {g['selected']}; decoder fallback needed: {g['decoder_fallback_needed']}")
        if grid['gat']['decoder_fallback_needed']:
            # Design note 3.2: no primary grid point is admissible -> switch to ProdLDA and log it before going on
            print('STOP: every primary grid point is inadmissible; the ProdLDA fallback applies. No manifest written.')
            return 2
        entries = main_entries(grid, base)
    else:
        if not args.runs_dir or not args.chosen:
            parser.error('rederive needs --runs_dir and --chosen')
        entries = rederive_entries(args.runs_dir, parse_chosen(args.chosen))
    if len({e['name'] for e in entries}) != len(entries):
        raise ValueError('duplicate run names')
    with open(args.out, 'w') as f:
        json.dump(entries, f, indent=1)
    print(f'{len(entries)} runs written to {args.out}; submit with: '
          f'sbatch --array=0-{len(entries) - 1}%16 hpc/run_array.sbatch {os.path.basename(args.out)}')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)
        print('ERROR', type(e).__name__, ' '.join(f'{os.path.basename(f.filename)}:{f.lineno}' for f in tb[-3:]))
        sys.exit(1)
