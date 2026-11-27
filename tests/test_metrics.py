"""
Evaluation harness metrics on synthetic data with known answers.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from statsmodels.duration.survfunc import SurvfuncRight

from harness import (LatentClass, aalen_johansen, cramers_v, eta_squared, jaccard_match, outcomes, prediction_strength,
                     rate, stability)
from topic_harness import (LDAModel, compare, harrell_c, icd_subtype, marker_hypotheses, match, notes_only, npmi,
                           theta_features, top_jaccard)

rng = np.random.default_rng(0)


def blobs(n, sep=12.0, k=3, d=10):
    y = rng.integers(0, k, n)
    return np.eye(k, d)[y] * sep + rng.normal(size=(n, d)), y


def test_rate_suppression():
    assert rate(0, 50) == {'n': 50, 'events': 0, 'rate': 0.0}
    assert rate(5, 50) == {'n': 50, 'events': '<10', 'rate': None}
    assert rate(45, 50)['rate'] is None, 'fewer than 10 non-events reveals a small count'
    assert rate(20, 50)['rate'] == 0.4


def test_jaccard_match():
    y = np.array([0, 0, 1, 1, 2, 2])
    assert (jaccard_match(y, (y + 1) % 3) == 1).all()
    assert jaccard_match(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 1])).tolist() == [2 / 3, 1 / 2]


def test_prediction_strength():
    y = rng.integers(0, 3, 300)
    assert prediction_strength(y, y) == 1.0
    assert prediction_strength(rng.integers(0, 3, 300), y) < 0.5


def test_stability_separates_structure_from_noise():
    ztr, _ = blobs(900)
    zva, _ = blobs(300)
    from harness import Clusterer
    ref = Clusterer(3).fit(ztr).predict(zva)
    assert stability(ztr, zva, 3, ref, n_boot=5, n_jobs=1)['min_jaccard'] > 0.95
    ntr, nva = rng.normal(size=(900, 10)), rng.normal(size=(300, 10))
    ref = Clusterer(3).fit(ntr).predict(nva)
    assert stability(ntr, nva, 3, ref, n_boot=5, n_jobs=1)['min_jaccard'] < 0.6


def test_kmeans_recovers_blobs_and_is_stable():
    ztr, ytr = blobs(900)
    zva, yva = blobs(300)
    from harness import make_clusterer
    model = make_clusterer('kmeans', 3).fit(ztr)
    assert type(model.model).__name__ == 'KMeans' and adjusted_rand_score(yva, model.predict(zva)) > 0.95
    ref = model.predict(zva)
    assert stability(ztr, zva, 3, ref, n_boot=5, n_jobs=1, algo='kmeans')['min_jaccard'] > 0.95


def test_latent_class_recovers_classes():
    p = rng.beta(0.3, 3, (4, 300))
    y = rng.integers(0, 4, 2000)
    x = (rng.random((2000, 300)) < p[y]).astype(float)
    assert adjusted_rand_score(y, LatentClass(4).fit(x).predict(x)) > 0.99


def test_aalen_johansen():
    t = rng.uniform(0, 60, 2000)
    cause = rng.integers(1, 3, 2000)
    cause[t > 30] = 0
    t = np.minimum(t, 30)
    # Without censoring the cumulative incidence is the plain proportion
    assert aalen_johansen(t, cause, 30) == pytest.approx((cause == 1).mean())
    # With one cause it equals 1 - Kaplan-Meier
    event, cens = rng.exponential(20, 3000), rng.exponential(40, 3000)
    obs, c = np.minimum(event, cens), (event <= cens).astype(int)
    sf = SurvfuncRight(np.minimum(obs, 30), ((c == 1) & (obs <= 30)).astype(int))
    assert aalen_johansen(obs, c, 30) == pytest.approx(1 - sf.surv_prob[sf.surv_times <= 30][-1])


def test_harrell_c():
    t = rng.exponential(100, 1000)
    e = rng.random(1000) < 0.7
    assert harrell_c(t, e, -t) == 1.0
    assert harrell_c(t, e, t) == 0.0
    assert harrell_c(t, e, np.zeros(1000)) == 0.5
    assert abs(harrell_c(t, e, rng.random(1000)) - 0.5) < 0.05


def test_association_measures():
    y = rng.integers(0, 3, 1000)
    assert cramers_v(y, y) == pytest.approx(1.0)
    assert cramers_v(y, rng.integers(0, 2, 1000)) < 0.1
    assert eta_squared(y * 10 + rng.normal(size=1000), y) > 0.95
    assert eta_squared(rng.normal(size=1000), y) < 0.02


def test_km_suppression_in_outcomes():
    # Cluster 0: 5 deaths within 90 days (suppressed); cluster 1: 40 deaths (shown)
    n = 200
    labels = np.repeat([0, 1], n // 2)
    days = np.full(n, np.nan)
    days[:5] = 30
    days[100:140] = 30
    coh = pd.DataFrame({'days_to_death': days, 'age': rng.integers(60, 95, n), 'gender': rng.choice(['F', 'M'], n),
                        'hospital_expire_flag': (rng.random(n) < 0.3).astype(int), 'readmit_30d': rng.random(n) < 0.3,
                        'days_to_readmission': np.nan})
    km = outcomes(labels, coh)['death_1y']['km_survival']
    assert km[0][90] is None
    assert km[1][90] == pytest.approx(0.6)


def test_topic_matching():
    beta = rng.dirichlet(np.ones(50), 5)
    perm = rng.permutation(5)
    cols, cos = match(beta, beta[perm])
    assert (perm[cols] == np.arange(5)).all() and np.allclose(cos, 1)
    assert top_jaccard(beta[0], beta[0]) == 1.0


def test_lda_recovers_planted_topics():
    v, t = 200, 4
    beta = np.zeros((t, v))
    for k in range(t):
        beta[k, k * 50:(k + 1) * 50] = 1 / 50

    def docs(n):
        theta = rng.dirichlet([0.3] * t, n)
        x = np.zeros((n, v))
        for i in range(n):
            x[i, np.unique(rng.choice(v, 40, p=theta[i] @ beta))] = 1
        return csr_matrix(x)
    xa, xb = docs(1500), docs(1500)
    a, b = LDAModel(t, 0).fit(xa), LDAModel(t, 1).fit(xb)
    cos, _, corr = compare(a, b, a.theta(xa), b.theta(xa))
    assert cos.min() > 0.95 and corr.min() > 0.95


def test_npmi_orders_coherent_above_random():
    x = np.zeros((1000, 20), bool)
    group = rng.random(1000) < 0.3
    x[group, :5] = True
    x[:, 5:] = rng.random((1000, 15)) < 0.3
    assert npmi([0, 1, 2, 3, 4], x) > 0.9
    assert npmi([5, 6, 7, 8, 9], x) < 0.1


def test_icd_subtype_grouping():
    flags = ['alzheimer', 'vascular', 'frontotemporal', 'lewy_body', 'senile_degeneration', 'other_specified',
             'unspecified']
    rows = [
        {'alzheimer': 1, 'other_specified': 1},   # G30 + F02 manifestation code: Alzheimer's, not mixed
        {'alzheimer': 1, 'vascular': 1},           # two etiologies: mixed
        {'lewy_body': 1, 'other_specified': 1},
        {'other_specified': 1},                    # F02 without a coded etiology
        {'senile_degeneration': 1},
        {'unspecified': 1},
    ]
    coh = pd.DataFrame([{f'adrd_{f}': bool(r.get(f, 0)) for f in flags} for r in rows])
    assert icd_subtype(coh).tolist() == ['alzheimer', 'mixed', 'lewy_body', 'other_specified', 'unspecified',
                                         'unspecified']


def test_theta_features_drop_reference_and_scale():
    theta = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    assert np.allclose(theta_features(theta, 0), [[3, 2], [1, 8]])


def test_discrimination_ratios_auprc_and_predictions():
    from topic_harness import discrimination
    r = np.random.default_rng(1)

    def cohort(n, offset):
        x = r.normal(size=n)
        dead = r.random(n) < 1 / (1 + np.exp(-(x - 1)))
        coh = pd.DataFrame({'age': r.integers(60, 95, n), 'gender': r.choice(['F', 'M'], n),
                            'days_to_death': np.where(dead, r.uniform(1, 300, n), np.nan),
                            'hospital_expire_flag': (r.random(n) < 1 / (1 + np.exp(-(x - 2)))).astype(int),
                            'readmit_30d': (r.random(n) < 1 / (1 + np.exp(-(x - 1.5)))).astype(int)},
                           index=pd.Index(np.arange(n) + offset, name='subject_id'))
        return coh, x[:, None]

    cohs, feat = {}, {}
    for s, n, o in [('dev', 1500, 0), ('test', 400, 10000), ('temporal_test', 500, 20000)]:
        cohs[s], feat[s] = cohort(n, o)
    preds = []
    out = discrimination(feat, cohs, ['x'], preds)
    assert out['death_1y']['hazard_ratio_dev']['x'][0] > 1.5
    assert out['readmit_30d']['odds_ratio_dev']['x'][1] > 1, 'odds ratio with 95% CI for the binary outcomes'
    res = out['readmit_30d']['test']
    survivors = cohs['test'].hospital_expire_flag.values == 0
    assert res['event_rate'] == round(float(cohs['test'].readmit_30d.values[survivors].mean()), 4)
    assert res['auprc_with_representation'] > res['auprc_age_sex'] and res['auprc_with_representation'] > res['event_rate']
    df = pd.concat(preds)
    part = df[(df.outcome == 'readmit_30d') & (df.split == 'test')]
    assert part.subject_id.tolist() == cohs['test'].index[survivors].tolist(), 'readmission is scored in survivors only'
    assert roc_auc_score(part.event, part.score_full) == pytest.approx(res['auroc_with_representation'], abs=1e-4)
    death = df[(df.outcome == 'death_1y') & (df.split == 'temporal_test')]
    assert len(death) == 500 and harrell_c(death.time.values, death.event.values, death.score_full.values) == \
        pytest.approx(out['death_1y']['temporal_test']['c_with_representation'], abs=1e-4)


def test_notes_only_keeps_note_columns_in_order():
    vocab = ['phe:401', 'note:C1', 'rx:insulin', 'note:C2+1']
    x = {'train': csr_matrix(np.arange(8).reshape(2, 4)), 'test': csr_matrix(np.arange(4).reshape(1, 4))}
    sub, sub_vocab = notes_only(x, vocab)
    assert sub_vocab == ['note:C1', 'note:C2+1']
    assert sub['train'].toarray().tolist() == [[1, 3], [5, 7]] and sub['test'].toarray().tolist() == [[1, 3]]


def test_marker_hypotheses():
    vocab = ['phe:401', 'rx:metoprolol', 'note:C1']
    index = {v: i for i, v in enumerate(vocab)}
    lift = np.array([[1.0, 1.0, 1.0], [2.0, 4.0, 0.5]])
    hyp = marker_hypotheses(lift, index)
    assert hyp['cardiometabolic_vascular'] == {'markers_used': 2, 'best_topic': 1, 'mean_log2_lift': 1.5,
                                               'share_markers_ge_1.5x': 1.0, 'recovered': True}
    # No marker in the vocabulary (notes-only input): not applicable rather than NaN
    assert hyp['neuropsychiatric'] == {'markers_used': 0, 'recovered': None}
    assert all(h == {'markers_used': 0, 'recovered': None} for h in marker_hypotheses(lift[:, 2:], {'note:C1': 0}).values())


def test_token_labels(tmp_path):
    from harness import token_labels
    maps, hosp = tmp_path / 'maps', tmp_path / 'hosp'
    (maps / 'umls_subset').mkdir(parents=True)
    hosp.mkdir()
    pd.DataFrame({'phecode': ['401'], 'phenotype': ['Hypertension']}).to_csv(maps / 'phecode_definitions1.2.csv', index=False)
    pd.DataFrame({'icd10_category': ['Z74'], 'description': ['Care-provider dependency'], 'points': [1.1]}).to_csv(
        maps / 'hfrs_gilbert2018_tableA2.csv', index=False)
    pd.DataFrame({'itemid': [50912], 'label': ['Creatinine'], 'fluid': ['Blood']}).to_csv(
        hosp / 'd_labitems.csv.gz', index=False, compression='gzip')
    pd.DataFrame({'cui': ['C9000001', 'C9000002'], 'name': ['Delirium', 'Fall']}).to_csv(
        maps / 'umls_subset' / 'names.csv', index=False)
    vocab = ['phe:401', 'hfrs:Z74', 'lab:50912_(3)', 'rx:insulin', 'dx:delirium', 'note:C9000001', 'note:C9999999',
             'note:C9000002+1']
    groups = {'note:C9000002+1': ['note:C9000002', 'rx:aspirin']}
    assert token_labels(vocab, groups, str(maps), str(hosp)) == {
        'phe:401': 'Hypertension', 'hfrs:Z74': 'Care-provider dependency', 'lab:50912_(3)': 'Creatinine (Blood) z-bin (3)',
        'rx:insulin': 'insulin', 'dx:delirium': 'Delirium', 'note:C9000001': 'Delirium (note)',
        'note:C9999999': 'C9999999 (note)', 'note:C9000002+1': 'Fall (note) (+1)'}
