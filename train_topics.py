"""
Train the VIGNETTE topic model.
"""
import argparse
import copy
import itertools
import json
import os
import pickle
import sys
import time
import traceback

import duckdb
import numpy as np
import pandas as pd
import torch

from topic_model import (KNOWLEDGE, Encoder, MixturePriorModel, TopicModel, completion_score, completion_split, pad,
                         token_types)

SPLITS = ['train', 'validation', 'test', 'temporal_test']
DEFAULTS = {'encoder': 'gat', 'decoder': 'prodlda', 'dim': 128, 'heads': 4, 'layers': 2, 'dropout': 0.1,
            'mask_rate': 0.1, 'lr': 2e-3, 'batch_size': 256, 'max_epochs': 400, 'patience': 10, 'warmup': 20,
            'clip': 5.0, 'completion_frac': 0.2, 'completion_seed': 0, 'adam_beta1': 0.99, 'theta_dropout': 0.2,
            'prior': 'logistic_normal', 'latent_dim': 16, 'pretrain_epochs': 20}
GRID = {'lr': [1e-3, 2e-3], 'dropout': [0.1, 0.3], 'mask_rate': [0.1, 0.25], 'theta_dropout': [0.0, 0.2]}
GRID_T = 8


def grid_combos():
    return [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
CHUNK = 512


def default_device():
    if os.environ.get('VIGNETTE_DEVICE'):
        return os.environ['VIGNETTE_DEVICE']
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def build(cfg, vocab, t, knowledge=None):
    enc = Encoder(token_types(vocab), cfg['encoder'], cfg['dim'], cfg['heads'], cfg['layers'], cfg['dropout'],
                  mask_rate=cfg['mask_rate'], knowledge=knowledge)
    # Runs written before A5 have no prior key
    if cfg.get('prior', 'logistic_normal') == 'mixture_of_gaussians':
        return MixturePriorModel(enc, len(vocab), t, cfg['dim'], cfg['latent_dim'])
    return TopicModel(enc, len(vocab), t, cfg['dim'], cfg['decoder'], cfg['theta_dropout'])


def trim(tokens, mask, idx):
    # Tokens are left-aligned by pad(), so a batch only needs its own longest patient
    tok, m = tokens[idx], mask[idx]
    length = max(int(m.sum(1).max()), 1)
    return tok[:, :length], m[:, :length]


def chunked_completion(model, tokens, mask, hidden):
    total = n = 0.0
    for i in range(0, len(tokens), CHUNK):
        idx = torch.arange(i, min(i + CHUNK, len(tokens)), device=tokens.device)
        k = float(hidden[idx].sum())
        if k:
            tok, m = trim(tokens, mask, idx)
            total += completion_score(model, tok, m, hidden[idx][:, :tok.shape[1]]) * k
            n += k
    return total / n


def pretrain(model, opt, tokens, mask, cfg, gen, seed, device):
    # VaDE: autoencoder epochs, then the prior from a Gaussian mixture on the posterior means of train patients
    model.train()
    for _ in range(cfg['pretrain_epochs']):
        for idx in torch.randperm(len(tokens), generator=gen).split(cfg['batch_size']):
            loss = model.pretrain_loss(*trim(tokens, mask, idx.to(device))).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
            opt.step()
    model.eval()
    with torch.no_grad():
        mu = torch.cat([model.posterior(*trim(tokens, mask, idx))[0]
                        for idx in torch.arange(len(tokens), device=device).split(CHUNK)])
    model.init_prior(mu.cpu().numpy(), seed)


def fit(x_train, vocab, t, cfg, seed=0, x_val=None, steps=None, device='cpu', knowledge=None):
    # With x_val: early stopping on the validation completion score, the best epoch chosen once the KL weight is 1.
    if (x_val is None) == (steps is None):
        raise ValueError('give either x_val (early stopping) or steps (fixed length)')
    torch.manual_seed(seed)
    model = build(cfg, vocab, t, knowledge).to(device)
    # beta1 = 0.99 as in the ProdLDA reference code; parameters without gradients (batch-norm scales) are left out
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg['lr'],
                           betas=(cfg['adam_beta1'], 0.999))
    tokens, mask = (a.to(device) for a in pad(x_train))
    if x_val is not None:
        val_tokens, val_mask = (a.to(device) for a in pad(x_val))
        hidden = completion_split(val_mask, cfg['completion_frac'], cfg['completion_seed'])
    gen = torch.Generator().manual_seed(seed)
    start = time.time()
    if isinstance(model, MixturePriorModel):
        pretrain(model, opt, tokens, mask, cfg, gen, seed, device)
    history, best, state, step = [], None, None, 0
    # With fixed steps only the step count ends training: a small split has fewer batches per epoch
    for epoch in itertools.count(1) if steps is not None else range(1, cfg['max_epochs'] + 1):
        weight = min(1.0, epoch / cfg['warmup'])
        model.train()
        sums = torch.zeros(2, device=device)
        for idx in torch.randperm(len(tokens), generator=gen).split(cfg['batch_size']):
            if len(idx) < 2:
                # Batch normalisation needs two patients; a single leftover patient waits for the next epoch
                continue
            tok, m = trim(tokens, mask, idx.to(device))
            recon, kl = model(tok, m)
            loss = (recon + weight * kl).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
            opt.step()
            sums += torch.stack([recon.detach().sum(), kl.detach().sum()])
            step += 1
            if steps is not None and step >= steps:
                break
        row = {'epoch': epoch, 'steps': step, 'kl_weight': weight, 'recon_per_patient': float(sums[0]) / len(tokens),
               'kl_per_patient': float(sums[1]) / len(tokens), 'seconds': round(time.time() - start, 1)}
        history.append(row)
        if steps is not None:
            if step >= steps:
                break
            continue
        row['val_completion'] = chunked_completion(model, val_tokens, val_mask, hidden)
        if weight < 1.0:
            continue
        if best is None or row['val_completion'] > best['val_completion']:
            best, state = dict(row), copy.deepcopy(model.state_dict())
        elif epoch - best['epoch'] >= cfg['patience']:
            break
    if steps is None:
        if best is None:
            best, state = dict(history[-1]), model.state_dict()
        model.load_state_dict(state)
    return model.eval(), {'history': history, 'best': best, 'steps': step}


@torch.no_grad()
def infer(model, x, device):
    tokens, mask = (a.to(device) for a in pad(x))
    out = [model.theta(*trim(tokens, mask, idx)) for idx in torch.arange(len(tokens), device=device).split(CHUNK)]
    return torch.cat(out).cpu().numpy()


def admissibility(beta, theta_val):
    unit = beta / np.linalg.norm(beta, axis=1, keepdims=True)
    sim = unit @ unit.T
    np.fill_diagonal(sim, 0)
    # Spec 0.3: every topic has mean theta >= 1% in validation and no two topics have beta cosine > 0.8
    return {'min_mean_theta': round(float(theta_val.mean(0).min()), 4), 'max_topic_cosine': round(float(sim.max()), 3),
            'admissible': bool(theta_val.mean(0).min() >= 0.01 and sim.max() <= 0.8)}


def load(data_dir):
    # Subject ids are optional: the bundle copied to the cluster leaves them out (outputs keep split and row)
    x, ids = {}, {}
    for s in SPLITS:
        if os.path.exists(f'{data_dir}/{s}_csr.pkl'):
            with open(f'{data_dir}/{s}_csr.pkl', 'rb') as f:
                x[s] = pickle.load(f)[0].tocsr()
            if os.path.exists(f'{data_dir}/{s}_ids.pkl'):
                with open(f'{data_dir}/{s}_ids.pkl', 'rb') as f:
                    ids[s] = np.asarray(pickle.load(f))
    with open(f'{data_dir}/vocab.json') as f:
        vocab = json.load(f)
    return x, ids, vocab


def load_knowledge(cfg, data_dir):
    # The knowledge-edge GAT takes its edges from the build (cohort/knowledge_edges.py)
    return np.load(f'{data_dir}/knowledge.npy') if cfg['encoder'] in KNOWLEDGE else None


def write_parquet(df, path):
    duckdb.register('out_df', df)
    duckdb.sql(f"COPY out_df TO '{path}' (FORMAT parquet)")
    duckdb.unregister('out_df')


def theta_frame(model, x, ids, t, device):
    cols = [f'theta_{i}' for i in range(t)]
    parts = []
    for s in x:
        df = pd.DataFrame(infer(model, x[s], device), columns=cols)
        df.insert(0, 'row', np.arange(x[s].shape[0]))
        df.insert(0, 'split', s)
        if s in ids:
            df.insert(0, 'subject_id', ids[s])
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def save_run(out_dir, model, info, cfg, t, seed, x, ids, vocab, device, extra=None):
    # Method output of theta for every patient and beta per topic; run.json is written last and marks a finished run
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), f'{out_dir}/model.pt')
    write_parquet(theta_frame(model, x, ids, t, device), f'{out_dir}/theta.parquet')
    topics = pd.DataFrame(model.beta.cpu().numpy().T, columns=[f'beta_{i}' for i in range(t)])
    topics.insert(0, 'token', vocab)
    write_parquet(topics, f'{out_dir}/topics.parquet')
    with open(f'{out_dir}/run.json', 'w') as f:
        json.dump({'config': cfg, 't': t, 'seed': seed, **(extra or {}), **info}, f, indent=2)


def run_task(entry, bundle_dir, runs_dir, device):
    # One manifest entry: {name, data, config, t, seed, train_split, steps}; steps = None means early stopping
    out_dir = os.path.join(runs_dir, entry['name'])
    if os.path.exists(f'{out_dir}/run.json'):
        print(f"{entry['name']}: already finished, skipped")
        return
    cfg = {**DEFAULTS, **entry.get('config', {})}
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'unknown config keys: {sorted(unknown)}')
    data_dir = os.path.join(bundle_dir, entry['data'])
    x, ids, vocab = load(data_dir)
    knowledge = load_knowledge(cfg, data_dir)
    split, steps = entry.get('train_split', 'train'), entry.get('steps')
    if steps is None:
        model, info = fit(x[split], vocab, entry['t'], cfg, seed=entry['seed'], x_val=x['validation'], device=device,
                          knowledge=knowledge)
    else:
        model, info = fit(x[split], vocab, entry['t'], cfg, seed=entry['seed'], steps=steps, device=device,
                          knowledge=knowledge)
    save_run(out_dir, model, info, cfg, entry['t'], entry['seed'], x, ids, vocab, device,
             extra={'name': entry['name'], 'data': entry['data'], 'train_split': split, 'device': device})
    print(f"{entry['name']}: {info['steps']} steps, {len(info['history'])} epochs, {info['history'][-1]['seconds']} s")


def apply_run(run_dir, data_dir, out_path, device):
    # Theta from a finished run's weights for another build with the same vocabulary (spec 0.13)
    with open(f'{run_dir}/run.json') as f:
        info = json.load(f)
    x, ids, vocab = load(data_dir)
    run_vocab = duckdb.sql(f"SELECT token FROM '{run_dir}/topics.parquet'").df().token.tolist()
    if run_vocab != vocab:
        raise ValueError('the build does not use the vocabulary of the run')
    model = build(info['config'], vocab, info['t'], load_knowledge(info['config'], data_dir))
    model.load_state_dict(torch.load(f'{run_dir}/model.pt', map_location='cpu'))
    model = model.to(device).eval()
    write_parquet(theta_frame(model, x, ids, info['t'], device), out_path)


def grid(x, vocab, base, device, knowledge=None):
    rows = []
    for combo in grid_combos():
        cfg = {**base, **combo}
        model, info = fit(x['train'], vocab, GRID_T, cfg, seed=0, x_val=x['validation'], device=device,
                          knowledge=knowledge)
        row = {**combo, 'val_completion': info['best']['val_completion'],
               'best_epoch': info['best']['epoch'], 'epochs_run': len(info['history']),
               'seconds': info['history'][-1]['seconds'],
               **admissibility(model.beta.cpu().numpy(), infer(model, x['validation'], device))}
        print(json.dumps(row), flush=True)
        rows.append(row)
    best = max(rows, key=lambda r: r['val_completion'])
    return {'t': GRID_T, 'runs': rows, 'selected': {k: best[k] for k in GRID},
            'none_admissible': not any(r['admissible'] for r in rows)}


def main(argv=None):
    home = os.path.expanduser('~/data/mimic/derived')
    parser = argparse.ArgumentParser(description='Train the VIGNETTE topic model')
    parser.add_argument('--data_dir', type=str, default=f'{home}/vignette_abnlab_rx24_notes')
    parser.add_argument('--out_dir', type=str, help='output directory (single run or grid)')
    parser.add_argument('--config', type=str, help='JSON file overriding DEFAULTS')
    parser.add_argument('--knowledge', type=str, help='.npy V x V boolean adjacency (knowledge-edge GATs only)')
    parser.add_argument('--t', type=int, help='number of topics (single run)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--grid', action='store_true', help=f'hyperparameter grid at T={GRID_T}, seed 0')
    parser.add_argument('--device', type=str, default=default_device())
    parser.add_argument('--manifest', type=str, help='JSON list of runs (cluster array jobs)')
    parser.add_argument('--task_id', type=int, default=os.environ.get('SLURM_ARRAY_TASK_ID'),
                        help='manifest entry to run (default: SLURM_ARRAY_TASK_ID)')
    parser.add_argument('--bundle_dir', type=str, help='directory of input builds (with --manifest)')
    parser.add_argument('--runs_dir', type=str, help='directory for run outputs (with --manifest)')
    parser.add_argument('--apply_run', type=str, help='finished run directory: write theta for --data_dir to --theta_out')
    parser.add_argument('--theta_out', type=str, help='theta parquet path (with --apply_run)')
    args = parser.parse_args(argv)
    if args.apply_run:
        if not args.theta_out:
            parser.error('--apply_run needs --theta_out')
        apply_run(args.apply_run, args.data_dir, args.theta_out, args.device)
        return
    if args.manifest:
        if args.task_id is None or not args.bundle_dir or not args.runs_dir:
            parser.error('--manifest needs --task_id (or SLURM_ARRAY_TASK_ID), --bundle_dir and --runs_dir')
        with open(args.manifest) as f:
            entries = json.load(f)
        run_task(entries[int(args.task_id)], args.bundle_dir, args.runs_dir, args.device)
        return
    if not args.out_dir:
        parser.error('--out_dir is required without --manifest')
    cfg = dict(DEFAULTS)
    if args.config:
        with open(args.config) as f:
            extra = json.load(f)
        unknown = set(extra) - set(DEFAULTS)
        if unknown:
            raise ValueError(f'unknown config keys: {sorted(unknown)}')
        cfg.update(extra)
    knowledge = np.load(args.knowledge) if args.knowledge else None
    x, ids, vocab = load(args.data_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.grid:
        result = grid(x, vocab, cfg, args.device, knowledge)
        with open(f'{args.out_dir}/grid.json', 'w') as f:
            json.dump({'base_config': cfg, **result}, f, indent=2)
        print(f"selected {result['selected']}; no admissible grid point: {result['none_admissible']}")
        return
    if args.t is None:
        parser.error('--t is required without --grid')
    model, info = fit(x['train'], vocab, args.t, cfg, seed=args.seed, x_val=x['validation'], device=args.device,
                      knowledge=knowledge)
    save_run(args.out_dir, model, info, cfg, args.t, args.seed, x, ids, vocab, args.device)
    print(f"T={args.t} seed={args.seed}: best epoch {info['best']['epoch']}, validation completion "
          f"{info['best']['val_completion']:.4f}, {info['history'][-1]['seconds']} s")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)
        print('ERROR', type(e).__name__, ' '.join(f'{os.path.basename(f.filename)}:{f.lineno}' for f in tb[-3:]))
        sys.exit(1)
