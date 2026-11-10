"""
Comparison between methods (spec 0.10): paired bootstrap of discrimination on held-out patients, and the preference rule.

  python evaluate/compare_methods.py --primary P --method P=reports/P.json:preds/P.parquet \
      --method A1=reports/A1.json:preds/A1.parquet ... --out comparison.json
"""
import argparse
import json
import os
import sys

import duckdb
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from topic_harness import harrell_c  # noqa: E402

HELD_OUT = ['test', 'temporal_test']
# Main outcomes decide preference; in-hospital death is weak evidence (spec change log 2026-10-29)
MAIN = ['death_1y', 'readmit_30d']
OUTCOMES = MAIN + ['in_hospital_death']
ICD = 'ICD subtype'


def metric(outcome, d, score, idx=None):
    idx = np.arange(len(d['event'])) if idx is None else idx
    e = d['event'][idx]
    if outcome == 'death_1y':
        return harrell_c(d['time'][idx], e, d[score][idx])
    return roc_auc_score(e, d[score][idx]) if 0 < e.sum() < len(e) else np.nan


def auprc(d, score, idx):
    e = d['event'][idx]
    return average_precision_score(e, d[score][idx]) if 0 < e.sum() < len(e) else np.nan


def ci(values):
    v = np.asarray(values)
    v = v[~np.isnan(v)]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def load_preds(path):
    df = duckdb.sql(f"SELECT * FROM '{path}' ORDER BY model, outcome, split, subject_id").df()
    out = {}
    for (model, outcome, split), part in df.groupby(['model', 'outcome', 'split']):
        out[(model, outcome, split)] = {c: part[c].values for c in ['subject_id', 'score_full', 'score_base', 'event', 'time']
                                        if c in part}
    return out


def bootstrap(preds, primary, n_boot=1000, seed=0):
    # preds: {method: {(outcome, split): arrays}}, all methods on the same patients. Resamples are shared across methods
    # (paired); fitted models are fixed, only the evaluation patients are resampled.
    out = {}
    for outcome in OUTCOMES:
        for split in HELD_OUT:
            have = {m: p[(outcome, split)] for m, p in preds.items() if (outcome, split) in p}
            if primary not in have:
                continue
            ref = have[primary]
            for m, d in have.items():
                if not np.array_equal(d['subject_id'], ref['subject_id']):
                    raise ValueError(f'{m}: {outcome}/{split} patients differ from {primary}')
                if not np.allclose(d['score_base'], ref['score_base']):
                    raise ValueError(f'{m}: {outcome}/{split} age-and-sex model differs from {primary}')
            rng = np.random.default_rng(seed)
            n = len(ref['event'])
            draws = [rng.integers(0, n, n) for _ in range(n_boot)]
            base = [metric(outcome, ref, 'score_base', i) for i in draws]
            full = {m: [metric(outcome, d, 'score_full', i) for i in draws] for m, d in have.items()}
            res = {'patients': n, 'base': round(float(metric(outcome, ref, 'score_base')), 4), 'methods': {}}
            for m, d in have.items():
                point = metric(outcome, d, 'score_full')
                row = {'value': round(float(point), 4), 'gain': round(float(point - res['base']), 4),
                       'gain_ci': ci(np.array(full[m]) - np.array(base))}
                if m != primary:
                    diff = np.array(full[primary]) - np.array(full[m])
                    row['primary_minus'] = round(float(metric(outcome, ref, 'score_full') - point), 4)
                    row['primary_minus_ci'] = ci(diff)
                if outcome != 'death_1y':
                    # Descriptive only (spec change log 2026-11-09)
                    every = np.arange(n)
                    row['auprc'] = round(float(auprc(d, 'score_full', every)), 4)
                    row['auprc_gain_ci'] = ci([auprc(d, 'score_full', i) - auprc(ref, 'score_base', i) for i in draws])
                res['methods'][m] = row
            if outcome != 'death_1y':
                res['event_rate'] = round(float(ref['event'].mean()), 4)
                res['base_auprc'] = round(float(auprc(ref, 'score_base', np.arange(n))), 4)
            out[f'{outcome}/{split}'] = res
    return out


def criteria(report):
    rep = report['replication']
    used = [h['recovered'] for h in report['coherence']['hypotheses'].values() if h['recovered'] is not None]
    conf = report['confounding_dev'].values()
    return {'accepted': [report['stability']['accepted']] + [rep[s]['accepted'] for s in HELD_OUT],
            'replication': [rep[s]['share_replicated'] for s in HELD_OUT],
            'hypotheses': sum(used) if used else None,
            'red_flag': any(c['era_flag'] == 'red' or c.get('radiology_eta2', 0) >= 0.14 for c in conf)}


def better_discrimination(boot, a, b, primary):
    # a beats b on a main outcome: the paired 95% CI lies above 0 on at least one held-out split and below 0 on none
    for outcome in MAIN:
        cis = []
        for split in HELD_OUT:
            row = boot.get(f'{outcome}/{split}', {}).get('methods', {})
            if a == primary and b in row:
                cis.append(row[b]['primary_minus_ci'])
            elif b == primary and a in row:
                cis.append([-row[a]['primary_minus_ci'][1], -row[a]['primary_minus_ci'][0]])
        if cis and any(lo > 0 for lo, _ in cis) and not any(hi < 0 for _, hi in cis):
            return True
    return False


def preferred(ca, cb, discrimination):
    # Spec 0.10: A is preferred over B only if A meets every acceptance criterion B meets, improves at least one of
    # replication, discrimination or hypotheses, and has no red confounding flag that B lacks
    meets = all(a or not b for a, b in zip(ca['accepted'], cb['accepted']))
    rep = (any(x > y for x, y in zip(ca['replication'], cb['replication']))
           and not any(x < y for x, y in zip(ca['replication'], cb['replication'])))
    hyp = ca['hypotheses'] is not None and cb['hypotheses'] is not None and ca['hypotheses'] > cb['hypotheses']
    new_red = ca['red_flag'] and not cb['red_flag']
    return {'meets_acceptance': meets, 'better_replication': rep, 'better_discrimination': discrimination,
            'more_hypotheses': hyp, 'new_red_flag': new_red,
            'preferred': bool(meets and (rep or discrimination or hyp) and not new_red)}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Paired bootstrap comparison between methods and the preference rule')
    parser.add_argument('--method', action='append', required=True, help='NAME=report.json:predictions.parquet')
    parser.add_argument('--primary', type=str, required=True)
    parser.add_argument('--n_boot', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=str, required=True)
    args = parser.parse_args(argv)
    reports, preds = {}, {}
    for spec in args.method:
        name, paths = spec.split('=', 1)
        report_path, preds_path = paths.split(':')
        with open(report_path) as f:
            reports[name] = json.load(f)
        p = load_preds(preds_path)
        preds[name] = {(o, s): d for (m, o, s), d in p.items() if m == 'representation'}
        if name == args.primary:
            preds[ICD] = {(o, s): d for (m, o, s), d in p.items() if m == 'icd_subtype'}
    boot = bootstrap(preds, args.primary, args.n_boot, args.seed)
    crit = {m: criteria(r) for m, r in reports.items()}
    pref = {}
    for m in reports:
        if m == args.primary:
            continue
        pref[f'{args.primary} over {m}'] = preferred(crit[args.primary], crit[m],
                                                     better_discrimination(boot, args.primary, m, args.primary))
        pref[f'{m} over {args.primary}'] = preferred(crit[m], crit[args.primary],
                                                     better_discrimination(boot, m, args.primary, args.primary))
    out = {'primary': args.primary, 'n_boot': args.n_boot, 'seed': args.seed, 'bootstrap': boot, 'criteria': crit,
           'preference': pref}
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    for k, v in pref.items():
        print(f"{k}: {'preferred' if v['preferred'] else 'not preferred'}")
    print(f'written to {args.out}')


if __name__ == '__main__':
    main()
