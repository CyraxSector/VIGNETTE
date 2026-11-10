"""
Paired bootstrap and preference rule on synthetic scores with known answers.
"""
import numpy as np
import pytest

from compare_methods import better_discrimination, bootstrap, criteria, preferred

N = 400


def scores(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=N)
    event = (rng.random(N) < 1 / (1 + np.exp(-2 * x))).astype(int)
    time = np.where(event == 1, rng.uniform(1, 300, N), 365.0)
    noise = rng.normal(size=N)
    base = 0.1 * rng.normal(size=N)
    d = lambda s: {'subject_id': np.arange(N), 'score_full': s, 'score_base': base, 'event': event, 'time': time}
    good, bad = d(x + 0.3 * noise), d(noise)
    return {'good': {(o, s): good for o in ['death_1y', 'readmit_30d'] for s in ['test', 'temporal_test']},
            'bad': {(o, s): bad for o in ['death_1y', 'readmit_30d'] for s in ['test', 'temporal_test']},
            'same': {(o, s): good for o in ['death_1y', 'readmit_30d'] for s in ['test', 'temporal_test']}}


def test_paired_bootstrap_separates_good_from_noise():
    boot = bootstrap(scores(), 'good', n_boot=200)
    row = boot['readmit_30d/test']['methods']
    assert row['good']['gain_ci'][0] > 0.2, 'an informative score gains over the baseline'
    assert row['bad']['gain_ci'][0] < 0 < row['bad']['gain_ci'][1], 'noise does not'
    assert row['bad']['primary_minus_ci'][0] > 0.2
    assert row['same']['primary_minus'] == 0 and row['same']['primary_minus_ci'] == [0, 0], 'paired: identical scores'
    assert boot['readmit_30d/test']['event_rate'] == pytest.approx(scores()['good'][('readmit_30d', 'test')]['event'].mean(),
                                                                    abs=1e-4)
    assert 'auprc' in row['good'] and 'auprc' not in boot['death_1y/test']['methods']['good'], 'AUPRC for binary only'
    assert boot['death_1y/test']['methods']['good']['gain_ci'][0] > 0


def test_bootstrap_is_reproducible():
    assert bootstrap(scores(), 'good', n_boot=50, seed=3) == bootstrap(scores(), 'good', n_boot=50, seed=3)


def test_bootstrap_refuses_unpaired_data():
    s = scores()
    other = dict(s['bad'][('readmit_30d', 'test')])
    other['subject_id'] = other['subject_id'][::-1]
    s['bad'] = {**s['bad'], ('readmit_30d', 'test'): other}
    with pytest.raises(ValueError, match='patients differ'):
        bootstrap(s, 'good', n_boot=5)
    s = scores()
    other = dict(s['bad'][('death_1y', 'test')])
    other['score_base'] = other['score_base'] + 1
    s['bad'] = {**s['bad'], ('death_1y', 'test'): other}
    with pytest.raises(ValueError, match='age-and-sex model differs'):
        bootstrap(s, 'good', n_boot=5)


def test_better_discrimination_both_directions():
    boot = bootstrap(scores(), 'good', n_boot=200)
    assert better_discrimination(boot, 'good', 'bad', 'good')
    assert not better_discrimination(boot, 'bad', 'good', 'good')
    assert not better_discrimination(boot, 'good', 'same', 'good')


def report(stab=True, rep=(1.0, 1.0), hyp=(True, False), era='none'):
    return {'stability': {'accepted': stab},
            'replication': {s: {'accepted': r >= 0.8, 'share_replicated': r} for s, r in zip(['test', 'temporal_test'], rep)},
            'coherence': {'hypotheses': {f'h{i}': {'recovered': h} for i, h in enumerate(hyp)}},
            'confounding_dev': {'0': {'era_flag': era, 'radiology_eta2': 0.0}}}


def test_preference_rule():
    a, b = criteria(report()), criteria(report(stab=False, rep=(0.75, 1.0)))
    assert preferred(a, b, False)['preferred'], 'meets more criteria and replicates better'
    assert not preferred(b, a, True)['preferred'], 'fails a criterion the other meets, whatever its discrimination'
    same = criteria(report())
    assert not preferred(a, same, False)['preferred'], 'no improvement in anything'
    assert preferred(a, same, True)['preferred'], 'better discrimination alone is enough'
    assert preferred(criteria(report(hyp=(True, True))), same, False)['more_hypotheses']
    assert not preferred(criteria(report(era='red')), same, True)['preferred'], 'a new red flag rules it out'
    mixed = criteria(report(rep=(1.0, 0.75)))
    assert not preferred(criteria(report(rep=(0.75, 1.0))), mixed, False)['better_replication'], \
        'better on one split but worse on the other is not an improvement'
    na = criteria(report(hyp=(None, None)))
    assert na['hypotheses'] is None and not preferred(a, na, False)['more_hypotheses'], 'n/a is not comparable'
