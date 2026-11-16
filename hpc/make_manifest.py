"""
Write the run manifest for one phase of the cluster runs.
"""
import argparse
import json
import os
import sys
import traceback

import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'evaluate')]

from topic_harness import T_RANGE  # noqa: E402
from train_topics import DEFAULTS, GRID, GRID_T, admissibility, grid_combos  # noqa: E402

GRID_ENCODERS = ['ff', 'gat', 'gat_residual', 'gat_knowledge', 'gat_knowledge_residual']
# Configuration: encoder and input build
CONFIGS = {'P': ('gat', 'notes'), 'A1': ('ff', 'notes'), 'A3': ('gat', 'structured'),
           'A4': ('gat', 'notes_only'), 'A6': ('gat_residual', 'notes'), 'A5': ('gat', 'notes'),
           'A2': ('gat_knowledge', 'notes'),
           # Post hoc, after the A2 results (spec change log 2026-11-16)
           'A2r': ('gat_knowledge_residual', 'notes')}
# A5: VaDE prior, with Adam beta1 = 0.9 as in VaDE (beta1 = 0.99 is from the ProdLDA reference code)
OVERRIDES = {'A5': {'prior': 'mixture_of_gaussians', 'adam_beta1': 0.9}}
SEEDS = range(6)
REDERIVE_SPLITS = ['test', 'temporal_test']
# Spec 0.13 A1: the primary configuration refitted on comparison patients (status rule; first rule as sensitivity)
COMPARISON = [('comparison', 4), ('comparison', 8), ('comparison_first', 4)]


SHORT = {'lr': 'lr', 'dropout': 'do', 'mask_rate': 'm', 'theta_dropout': 'td'}


def grid_name(decoder, encoder, combo):
    return f'grid/{decoder}/{encoder}/' + '_'.join(f'{SHORT[k]}{combo[k]}' for k in GRID)


def grid_entries(base, encoders=GRID_ENCODERS):
    decoder = base.get('decoder', DEFAULTS['decoder'])
    return [{'name': grid_name(decoder, e, c), 'data': 'notes', 't': GRID_T, 'seed': 0,
             'config': {**base, 'encoder': e, **c}} for e in encoders for c in grid_combos()]


def read_run(path):
    with open(f'{path}/run.json') as f:
        run = json.load(f)
    theta = duckdb.sql(f"SELECT * FROM '{path}/theta.parquet' WHERE split = 'validation' ORDER BY row").df()
    beta = duckdb.sql(f"SELECT * FROM '{path}/topics.parquet'").df().filter(like='beta_').values.T
    return run, theta.filter(like='theta_').values, beta


def summarise_grid(runs_dir, decoder=DEFAULTS['decoder'], encoders=GRID_ENCODERS):
    out = {}
    for e in encoders:
        rows = []
        for c in grid_combos():
            path = os.path.join(runs_dir, grid_name(decoder, e, c))
            if not os.path.exists(f'{path}/run.json'):
                raise FileNotFoundError(f'grid run missing: {grid_name(decoder, e, c)}')
            run, theta_val, beta = read_run(path)
            rows.append({**c, 'val_completion': run['best']['val_completion'],
                         'best_epoch': run['best']['epoch'], 'epochs_run': len(run['history']),
                         **admissibility(beta, theta_val)})
        best = max(rows, key=lambda r: r['val_completion'])
        out[e] = {'runs': rows, 'selected': {k: best[k] for k in GRID},
                  'none_admissible': not any(r['admissible'] for r in rows)}
    return out


def main_entries(grid, base, only=None):
    entries = []
    for name, (encoder, data) in CONFIGS.items():
        if only and name not in only:
            continue
        cfg = {**base, 'encoder': encoder, **grid[encoder]['selected'], **OVERRIDES.get(name, {})}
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


def comparison_entries(runs_dir):
    entries = []
    for data, t in COMPARISON:
        with open(os.path.join(runs_dir, 'P', f'T{t}', 'seed0', 'run.json')) as f:
            ref = json.load(f)
        entries += [{'name': f'{data}/P/T{t}/seed{s}', 'data': data, 't': t, 'seed': s, 'config': ref['config']}
                    for s in SEEDS]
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
    parser.add_argument('phase', choices=['grid', 'main', 'rederive', 'comparison'])
    parser.add_argument('--out', type=str, required=True, help='manifest JSON path')
    parser.add_argument('--runs_dir', type=str, help='local copy of the cluster runs (main, rederive)')
    parser.add_argument('--chosen', type=str, help='rederive: T chosen by the harness, e.g. P=6,A1=4')
    parser.add_argument('--only', type=str, nargs='*', choices=list(CONFIGS), help='main: these configurations only')
    parser.add_argument('--encoders', type=str, nargs='*', choices=GRID_ENCODERS, default=GRID_ENCODERS,
                        help='grid: these encoders only')
    parser.add_argument('--base_config', type=str, help='JSON overriding train_topics DEFAULTS (tests only)')
    args = parser.parse_args(argv)
    base = {}
    if args.base_config:
        with open(args.base_config) as f:
            base = json.load(f)
    if args.phase == 'grid':
        entries = grid_entries(base, args.encoders)
    elif args.phase == 'main':
        if not args.runs_dir:
            parser.error('main needs --runs_dir')
        decoder = base.get('decoder', DEFAULTS['decoder'])
        # Grids of encoders that no requested configuration uses need not exist (A2's grid ran after the others)
        needed = {'gat'} | {CONFIGS[c][0] for c in (args.only or CONFIGS)}
        grid = summarise_grid(args.runs_dir, decoder, [e for e in GRID_ENCODERS if e in needed])
        path = os.path.join(args.runs_dir, 'grid', decoder, 'grid_summary.json')
        if os.path.exists(path):
            with open(path) as f:
                grid = {**json.load(f), **grid}
        with open(path, 'w') as f:
            json.dump(grid, f, indent=2)
        for e, g in grid.items():
            print(f"{e}: selected {g['selected']}; no admissible grid point: {g['none_admissible']}")
        if grid['gat']['none_admissible']:
            # Design note 3.2 (as amended 2026-11-06): no admissible primary grid point means the decoder has failed
            print('STOP: no primary grid point is admissible (spec 0.3). No manifest written.')
            return 2
        entries = main_entries(grid, base, args.only)
    elif args.phase == 'comparison':
        if not args.runs_dir:
            parser.error('comparison needs --runs_dir')
        entries = comparison_entries(args.runs_dir)
    else:
        if not args.runs_dir or not args.chosen:
            parser.error('rederive needs --runs_dir and --chosen')
        entries = rederive_entries(args.runs_dir, parse_chosen(args.chosen))
    if len({e['name'] for e in entries}) != len(entries):
        raise ValueError('duplicate run names')
    with open(args.out, 'w') as f:
        json.dump(entries, f, indent=1)
    print(f'{len(entries)} runs written to {args.out}; submit with: '
          f'sbatch --array=0-{len(entries) - 1}%16 hpc/run_array.sbatch ~/vignette/manifests/{os.path.basename(args.out)}')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)
        print('ERROR', type(e).__name__, ' '.join(f'{os.path.basename(f.filename)}:{f.lineno}' for f in tb[-3:]))
        sys.exit(1)
