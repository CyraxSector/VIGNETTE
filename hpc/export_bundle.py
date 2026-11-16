import argparse
import hashlib
import json
import os
import pickle
import shutil
import sys
import traceback

import numpy as np

SPLITS = ['train', 'validation', 'test', 'temporal_test']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_build(path):
    x = {}
    for s in SPLITS:
        with open(f'{path}/{s}_csr.pkl', 'rb') as f:
            x[s] = pickle.load(f)[0].tocsr()
    with open(f'{path}/vocab.json') as f:
        vocab = json.load(f)
    return x, vocab


def write_build(out, x, vocab):
    os.makedirs(out, mode=0o700, exist_ok=True)
    for s in x:
        # The topic model ignores labels; zeros keep the (matrix, label) pickle format without copying outcomes
        with open(f'{out}/{s}_csr.pkl', 'wb') as f:
            pickle.dump((x[s], np.zeros(x[s].shape[0], dtype=np.int8)), f)
    with open(f'{out}/vocab.json', 'w') as f:
        json.dump(vocab, f)


def export(builds, out_dir):
    summary = {}
    for name, path in builds.items():
        x, vocab = read_build(path)
        write_build(f'{out_dir}/{name}', x, vocab)
        if os.path.exists(f'{path}/knowledge.npy'):
            # Vocabulary-level edges for the knowledge-edge GAT (A2); no patient data
            shutil.copyfile(f'{path}/knowledge.npy', f'{out_dir}/{name}/knowledge.npy')
        summary[name] = {'vocab': len(vocab), **{s: list(x[s].shape) for s in x}}
        if name == 'notes':
            # Modality ablation A4: the note-concept columns of the notes build, same patients and rows
            cols = [i for i, t in enumerate(vocab) if t.startswith('note:')]
            write_build(f'{out_dir}/notes_only', {s: x[s][:, cols] for s in x}, [vocab[i] for i in cols])
            summary['notes_only'] = {'vocab': len(cols), **{s: [x[s].shape[0], len(cols)] for s in x}}
    with open(f'{out_dir}/bundle.json', 'w') as f:
        json.dump(summary, f, indent=2)
    with open(f'{out_dir}/SHA256SUMS', 'w') as f:
        for root, _, files in sorted(os.walk(out_dir)):
            for name in sorted(files):
                if name != 'SHA256SUMS':
                    path = os.path.join(root, name)
                    f.write(f'{sha256(path)}  {os.path.relpath(path, out_dir)}\n')
    return summary


def main(argv=None):
    home = os.path.expanduser('~/data/mimic/derived')
    parser = argparse.ArgumentParser(description='Export the training bundle for the GPU cluster')
    parser.add_argument('--notes', type=str, default=f'{home}/vignette_abnlab_rx24_notes')
    parser.add_argument('--structured', type=str, default=f'{home}/vignette_abnlab_rx24')
    parser.add_argument('--out_dir', type=str, default=f'{home}/hpc_bundle')
    parser.add_argument('--only', type=str, nargs='+', metavar='NAME=PATH',
                        help='export only these builds, e.g. comparison=<dir> (spec 0.13)')
    args = parser.parse_args(argv)
    if os.path.exists(args.out_dir) and os.listdir(args.out_dir):
        raise FileExistsError('out_dir is not empty')
    os.makedirs(args.out_dir, mode=0o700, exist_ok=True)
    builds = dict(b.split('=', 1) for b in args.only) if args.only else {'notes': args.notes, 'structured': args.structured}
    summary = export(builds, args.out_dir)
    for name, row in summary.items():
        print(f"{name}: vocab {row['vocab']}, train {row['train'][0]} patients")
    print(f'bundle written to {args.out_dir}; on the cluster check it with: sha256sum -c SHA256SUMS')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)
        print('ERROR', type(e).__name__, ' '.join(f'{os.path.basename(f.filename)}:{f.lineno}' for f in tb[-3:]))
        sys.exit(1)
