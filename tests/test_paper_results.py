"""
Result tables and topic figure from hand-built harness reports (no real data).
"""
import json
import os

import pytest

import paper_results
from paper_results import ICD, ROWS, T_RANGE, pretty, z_range


def report(t=6, stab=0.9, rep_cos=((0.9, 0.8), (0.75, 0.6)), shares=(0.3, 0.7), notes_only=False, gain=0.05):
    tokens = [{'token': 'phe:401', 'label': 'Hypertension', 'beta': 0.1, 'lift': 3.0},
              {'token': 'lab:50912_(3)', 'label': 'Creatinine (Blood) z-bin (3)', 'beta': 0.05, 'lift': 2.0},
              {'token': 'note:C1', 'label': 'Fall (note)', 'beta': 0.02, 'lift': 6.0}]
    sel = {str(k): ({'admissible': True, 'mean_stability': 0.5 + k / 100} if k <= 6 else {'admissible': False})
           for k in T_RANGE}
    sel[str(t)].update(mean_stability=stab, topic_cosine=[0.95, 0.85])
    hyp = {'cardiometabolic_vascular': {'recovered': None if notes_only else True},
           'neuropsychiatric': {'recovered': None if notes_only else False}}
    out = lambda m: {s: {f'{m}_age_sex': 0.6, f'{m}_with_representation': 0.6 + gain, 'gain': gain}
                     for s in ['test', 'temporal_test']}
    return {
        't': t, 't_selection': sel,
        'stability': {'mean_stability': stab, 'topic_cosine': [0.95, 0.85], 'accepted': True},
        'replication': {s: {'topic_cosine': list(c), 'accepted': min(c) >= 0.7}
                        for s, c in zip(['test', 'temporal_test'], rep_cos)},
        'coherence': {'topics': {'0': {'npmi_top10': 0.1, 'tokens': tokens}, '1': {'npmi_top10': 0.3, 'tokens': tokens}},
                      'hypotheses': hyp},
        'confounding_dev': {'0': {'era_eta2': 0.08, 'era_flag': 'report', 'radiology_eta2': 0.15,
                                  'density_spearman': 0.1, 'density_flag': False},
                            '1': {'era_eta2': 0.01, 'era_flag': 'none', 'radiology_eta2': 0.01,
                                  'density_spearman': -0.6, 'density_flag': True}},
        'mean_theta_dev': list(shares),
        'outcomes': {'death_1y': {**out('c'), 'hazard_ratio_dev': {'topic_0': [1.2, 1.1, 1.3]}},
                     'readmit_30d': {**out('auroc'), 'odds_ratio_dev': {'topic_0': [0.8, 0.7, 0.9]}},
                     'in_hospital_death': {'error': 'PerfectSeparationError'},
                     'reference_topic': 1,
                     'readmission_aj_by_dominant_topic': {'temporal_test': {'0': {'cif_30d': 0.123},
                                                                            '1': {'cif_30d': None}}}},
        'icd_subtype_comparator': {'outcomes': {'death_1y': out('c'), 'readmit_30d': out('auroc'),
                                                'in_hospital_death': out('auroc')}},
    }


def comparison():
    keys = list(ROWS) + [ICD]
    boot = {}
    for outcome in ['death_1y', 'readmit_30d', 'in_hospital_death']:
        for split in ['test', 'temporal_test']:
            if outcome == 'in_hospital_death' and split == 'temporal_test':
                continue
            methods = {}
            for i, k in enumerate(keys):
                g = 0.05 - 0.01 * i
                methods[k] = {'value': 0.6 + g, 'gain': g, 'gain_ci': [g - 0.02, g + 0.02]}
                if k != 'P':
                    methods[k].update({'primary_minus': 0.05 - g, 'primary_minus_ci': [0.04 - g, 0.06 - g]})
                if outcome != 'death_1y':
                    methods[k].update({'auprc': 0.2 + g, 'auprc_gain_ci': [0.03 + g, 0.07 + g]})
            boot[f'{outcome}/{split}'] = {'base': 0.6, 'methods': methods}
            if outcome != 'death_1y':
                boot[f'{outcome}/{split}'].update({'event_rate': 0.12, 'base_auprc': 0.15})
    pref = {f'P over {k}': {'preferred': k == 'LDA_notes'} for k in ROWS if k != 'P'}
    pref.update({f'{k} over P': {'preferred': k in ('A3', 'A2r')} for k in ROWS if k != 'P'})
    return {'primary': 'P', 'n_boot': 1000, 'bootstrap': boot, 'preference': pref}


@pytest.fixture
def written(tmp_path):
    step4 = tmp_path / 'step4'
    (step4 / 'reports').mkdir(parents=True)
    (step4 / 'runs' / 'grid' / 'prodlda').mkdir(parents=True)
    for key in ROWS:
        r = report(notes_only=key == 'A4', gain=0.01 * (list(ROWS).index(key) + 1))
        (step4 / 'reports' / f'{key}.json').write_text(json.dumps(r))
    (step4 / 'comparison.json').write_text(json.dumps(comparison()))
    runs = [{'lr': 0.001, 'dropout': 0.1, 'mask_rate': 0.1, 'theta_dropout': 0.0, 'val_completion': -6.3,
             'best_epoch': 120, 'admissible': True},
            {'lr': 0.002, 'dropout': 0.1, 'mask_rate': 0.1, 'theta_dropout': 0.2, 'val_completion': -6.25,
             'best_epoch': 80, 'admissible': False}]
    grid = {'gat': {'runs': runs, 'selected': {k: runs[0][k] for k in ['lr', 'dropout', 'mask_rate', 'theta_dropout']}}}
    (step4 / 'runs' / 'grid' / 'prodlda' / 'grid_summary.json').write_text(json.dumps(grid))
    labels = tmp_path / 'labels.json'
    labels.write_text(json.dumps({'topics': {'0': 'Falls & trauma', '1': 'Cardiac'}, 'tokens': {}}))
    out = tmp_path / 'out'
    paper_results.main(['--step4_dir', str(step4), '--labels', str(labels), '--out_dir', str(out)])
    return {f: (out / f).read_text() for f in os.listdir(out) if f.endswith('.tex')}, out


def body(text):
    return [line for line in text.splitlines() if line.endswith('\\\\')]


def test_t_selection_marks_chosen_and_inadmissible(written):
    rows = body(written[0]['tab_tselect.tex'])
    assert rows[1] == 'VIGNETTE & 0.540 & \\textbf{0.900} (0.071) & -- & -- & -- & -- & -- & 0.880 \\\\', \
        'columns follow T_RANGE; chosen T bold with SD over topics; inadmissible T as --; cut-off last'
    assert len(rows) == 1 + len(ROWS)


def test_t_selection_marks_most_stable_when_not_chosen():
    sel = {str(t): {'admissible': False} for t in T_RANGE}
    sel['4'] = {'admissible': True, 'mean_stability': 0.892, 'topic_cosine': [0.888, 0.911, 0.802, 0.965]}
    sel['8'] = {'admissible': True, 'mean_stability': 0.911, 'topic_cosine': [0.9, 0.92]}
    p = body(paper_results.t_selection_table({'P': {'t': 4, 't_selection': sel}}))[1].split(' & ')
    assert p[1] == '\\textbf{0.892} (0.068)'
    assert p[3] == '0.911$^{\\dagger}$ (0.014)'
    assert p[-1] == '0.891 \\\\'


def test_robustness_counts(written):
    rows = body(written[0]['tab_robustness.tex'])
    p = rows[1].split(' & ')
    # What Table 1 lacks: replication cosines in ascending order, then flagged topics with the largest value
    assert p[0] == 'VIGNETTE' and p[1:3] == ['0.80, 0.90', '0.60, 0.75']
    assert p[3:] == ['1; max 0.080', '1 (1 strong); max 0.150', '1; max 0.60 \\\\']


def test_outcomes_rows(written):
    rows = body(written[0]['tab_death.tex'])
    assert rows[1] == 'Age and sex only & 0.600 & 0.600 \\\\'
    assert rows[2] == 'VIGNETTE & 0.650 (+0.050; +0.030 to +0.070) & 0.650 (+0.050; +0.030 to +0.070) \\\\'
    assert rows[-1] == ('ICD-coded dementia subtype & 0.560 ($-$0.040; $-$0.060 to $-$0.020) & '
                        '0.560 ($-$0.040; $-$0.060 to $-$0.020) \\\\')
    assert body(written[0]['tab_inhospital.tex'])[2].endswith('& --  \\\\'.replace('  ', ' ')), \
        'a split without a result shows --'


def test_comparison_and_preference(written):
    rows = body(written[0]['tab_compare.tex'])
    a1 = rows[1].split(' & ')
    assert a1[0] == 'A1: feed-forward encoder' and a1[1] == '+0.010 (+0.000 to +0.020)'
    assert a1[5:] == ['no', 'no \\\\']
    assert rows[1 + list(ROWS)[1:].index('LDA_notes')].split(' & ')[5] == 'yes'
    assert rows[1 + list(ROWS)[1:].index('A3')].endswith('& no & yes \\\\')
    assert rows[-1].startswith('ICD-coded dementia subtype') and rows[-1].endswith('& n/a & n/a \\\\')
    post_hoc = rows[1 + list(ROWS)[1:].index('A2r')]
    assert '(post hoc)' in post_hoc and post_hoc.endswith('& n/a & n/a \\\\'), 'outside the preference rule'


def test_auprc_and_coefficients(written):
    rows = body(written[0]['tab_auprc.tex'])
    assert rows[1] == 'Event rate (random score) & 0.120 & 0.120 & 0.120 & -- \\\\'
    assert rows[2] == 'Age and sex only & 0.150 & 0.150 & 0.150 & -- \\\\'
    cell = '0.250 (+0.100; +0.080 to +0.120)'
    assert rows[3] == f'VIGNETTE & {cell} & {cell} & {cell} & -- \\\\'
    rows = body(written[0]['tab_coefficients.tex'])
    assert rows[1:] == ['Falls \\& trauma & 1.20 (1.10--1.30) & 0.80 (0.70--0.90) & -- \\\\'], \
        'reference topic left out; a failed model shows --'


def test_topics_table_order_reference_and_suppression(written):
    rows = body(written[0]['tab_topics.tex'])
    # Ordered by share: topic 1 (70%) first; it is the reference; its CIF is suppressed
    assert rows[1] == 'Cardiac & 70\\% & 0.85 & 0.80 & 0.60 & 0.30 & reference & -- \\\\'
    assert rows[2] == 'Falls \\& trauma & 30\\% & 0.95 & 0.90 & 0.75 & 0.10 & 1.20 (1.10--1.30) & 12.3\\% \\\\'


def test_grid_table_and_negative_numbers(written):
    rows = body(written[0]['tab_grid.tex'])
    assert rows[1] == 'VIGNETTE (also A3, A4, A5) & 0.001 & 0.1 & 0.1 & 0 & $-$6.300 & 120 & 1/2 \\\\', \
        'completion and best epoch of the selected run, typeset with a minus sign'


def test_figure_written(written):
    assert (written[1] / 'fig_topics.pdf').stat().st_size > 0


def test_labels():
    assert z_range('0.5') == 'z -0.5 to 0.5' and z_range('-10') == 'z < -10' and z_range('>10') == 'z > 10'
    assert pretty('lab:51279_(-1)', 'Red Blood Cells (Blood) z-bin (-1)', {}) == 'Red Blood Cells (z -3 to -1)'
    assert pretty('note:C1', 'Fall (note)', {}) == 'Fall'
    assert pretty('rx:x', 'x' * 50, {}) == 'x' * 35 + '…'
    assert pretty('rx:x', 'x' * 50, {'rx:x': 'short'}) == 'short'


def test_specificity_table_marks_reference_and_modified():
    s = {'A1_recurrence': {'topic_cosine_mean': [0.9, 0.6], 'adrd_seed_stability': [0.95, 0.8],
                           'recurs_in_controls': [True, False]},
         'A2_enrichment': {'pairs': 100, 'ratio': [[0.7, 0.6, 0.75], [1.1, 1.0, 1.2]], 'flag': ['depleted', 'none']},
         'A3_effect_modification': {'reference_topic': 0,
                                    'death_1y': {'lr_statistic': 5.0, 'df': 1, 'p': 0.0004, 'by_topic': {
                                        '1': {'interaction': [0.8, 0.7, 0.9], 'modified': True}}},
                                    'readmit_30d': {'error': 'X'}},
         'framing': ['shared presentation phenotype', 'dementia-specific']}
    text = paper_results.specificity_table(s, ['A', 'B'], [1, 0], 'c', 'l')
    assert body(text)[0].startswith('Topic & Recurrence: cosine') and 'A1' not in text and 'A3' not in text
    rows = [r[:-3].split(' & ') for r in body(text)[1:]]
    assert rows[0] == ['B', '0.60 (0.80)', 'no', '1.10 (1.00--1.20)', '0.80 (0.70--0.90)$^{*}$', '--',
                       'dementia-specific']
    assert rows[1][3:6] == ['0.70 (0.60--0.75) depleted', 'reference', 'reference']


def test_t_selection_row_without_admissible_t():
    r = {'t': None, 't_selection': {str(t): {'admissible': False} for t in T_RANGE}}
    rows = body(paper_results.t_selection_table({'A5': r}))
    assert rows[1].split(' & ')[1:] == ['--'] * len(T_RANGE) + ['-- \\\\']


def prognostic_value():
    def model(c, a):
        return {'death_1y': {s: {'c_age_sex': 0.57, 'c_with_representation': c} for s in ['test', 'temporal_test']},
                'readmit_30d': {s: {'auroc_age_sex': 0.6, 'auroc_with_representation': a}
                                for s in ['test', 'temporal_test']}}

    def boot(other, d):
        return {f'{o}/{s}': {'methods': {other: {'primary_minus': d, 'primary_minus_ci': [d - 0.01, d + 0.01]}}}
                for o in ['death_1y', 'readmit_30d'] for s in ['test', 'temporal_test']}
    panel = {'models': {'MP': model(0.64, 0.66), 'MG': model(0.65, 0.66), 'MC': model(0.63, 0.61),
                        'MCP': model(0.66, 0.65)},
             'bootstrap': {'Q1': boot('MC', 0.03), 'Q2': boot('MG', -0.015), 'Q3': boot('MC', 0.0)},
             'answers': {'Q1': {'MCP_better_on': ['death_1y', 'readmit_30d']},
                         'Q2': {'MP_better_on': [], 'MG_better_on': ['death_1y']}}}
    return {'n_boot': 1000, 'primary': panel, 'admission_time': panel}


def test_prognostic_tables():
    rows = body(paper_results.prognostic_table(prognostic_value()))
    assert rows[1] == '\\multicolumn{5}{@{}l}{\\textit{Primary analysis (diagnosis codes of the index admission)}} \\\\'
    assert rows[2] == 'Age and sex only & 0.570 & 0.570 & 0.600 & 0.600 \\\\'
    assert rows[3] == '+ Dementia topics & 0.640 & 0.640 & 0.660 & 0.660 \\\\'
    assert rows[6] == '+ Comorbidity scores and dementia topics & 0.660 & 0.660 & 0.650 & 0.650 \\\\'
    assert len(rows) == 1 + 2 * 6 and rows[7].startswith('\\multicolumn{5}{@{}l}{\\textit{Information available')
    rows = body(paper_results.prognostic_compare_table(prognostic_value()))
    cell = '+0.030 (+0.020 to +0.040)'
    assert rows[2] == (f'Scores and dementia topics minus scores & {cell} & {cell} & {cell} & {cell} & '
                       'topics add: 1-year death, readmission \\\\')
    assert rows[3].startswith('Dementia topics minus general topics & $-$0.015 ($-$0.025 to $-$0.005)')
    assert rows[3].endswith('& general better: 1-year death \\\\')
    assert rows[4].endswith('& -- \\\\') and len(rows) == 1 + 2 * 4


def with_calibration(pv):
    groups = [{'n': 64, 'mean_predicted': 0.05, 'observed': None}, {'n': 64, 'mean_predicted': 0.2, 'observed': 0.25}]
    cal = {m: {o: {s: {'slope': 1.234, 'intercept': -0.004, 'expected_observed': 0.9, 'groups': groups}
                   for s in ['test', 'temporal_test']} for o in ['death_1y', 'readmit_30d', 'in_hospital_death']}
           for m in ['M0', 'MP', 'MG', 'MC', 'MCP']}
    for key in ['primary', 'admission_time']:
        pv[key] = {**pv[key], 'calibration': cal}
    return pv


def test_calibration_table_and_figure(tmp_path):
    rows = body(paper_results.calibration_table(with_calibration(prognostic_value())))
    assert rows[1] == ('\\multicolumn{7}{@{}l}{\\textit{Primary analysis (diagnosis codes of the index admission): '
                       '1-year death}} \\\\')
    assert rows[2] == 'Age and sex only & 1.23 & 0.00 & 0.90 & 1.23 & 0.00 & 0.90 \\\\', 'no "-0.00"'
    assert rows[3].startswith('+ Dementia topics & ') and rows[6].startswith('+ Comorbidity scores and dementia')
    assert len(rows) == 1 + 2 * 3 * 6
    path = tmp_path / 'fig.pdf'
    paper_results.calibration_figure(with_calibration(prognostic_value()), path)
    assert path.stat().st_size > 0


def test_prognostic_tables_are_optional(written):
    _, out = written
    assert not (out / 'tab_prognostic.tex').exists(), 'optional'


def test_external_table_orders_topics_and_counts_matches():
    het = {'hospitals': 3, 'patients': 40, 'cosine': [0.75, 0.2]}
    rep = {'e1': {'cosine': [0.9, 0.5], 'accepted': False},
           'e2': {'mean_theta_mimic': [0.3, 0.7], 'mean_theta_eicu_applied': [0.6, 0.4],
                  'pearson_applied_rederived': [0.5, -0.1]},
           'e3': {'icu_patients': 1200, 'mean_theta_icu': [0.45, 0.55], 'cosine': [0.8, 0.71]},
           'e4': {'patients': 1501, 'deaths': 200, 'auroc_with_topics': [0.7, 0.65, 0.75],
                  'auroc_age_sex': [0.55, 0.5, 0.6], 'gain': [0.15, 0.1, 0.2],
                  'calibration_with_topics': {'expected_observed': 1.05, 'slope': 0.8},
                  'calibration_age_sex': {'expected_observed': 0.33}},
           'heterogeneity': {'largest_hospitals': het, 'other_hospitals': het}}
    ref = {'vocabulary': 10, 'against_a3_on_shared': {'matched_topic': [1, 0], 'cosine': [0.95, 0.6]}}
    feas = {'patients': 1869, 'hospitals': 155, 'gate': {'feasible': True},
            'share_with_token': {'hfrs:': 0.0, 'goc:': 0.0, 'lab:': 0.99}}
    text = paper_results.external_table(rep, ref, ['Falls', 'Sepsis_x'], [0.9, 0.8], [1, 0], feas, (74, 72, 0.9649))
    rows = body(text)
    assert rows[1] == 'Sepsis\\_x & 70\\% & 55\\% & 40\\% & \\textbf{0.95} & 0.50 & \\textbf{0.71} & $-$0.10 \\\\'
    assert rows[2].startswith('Falls & 30\\% & 45\\% & 60\\% & 0.60 & \\textbf{0.90}')
    assert rows[3] == 'Topics matched &  &  &  & 1/2 & 1/2 & 2/2 &  \\\\'
    assert 'not accepted' in text and 'AUROC 0.70 (0.65--0.75)' in text
    assert '1,501' not in text and '40 patients' not in text, 'no counts that could be subtracted from the cohort'
    assert 'Largest' not in text and 'largest hospitals' not in text, 'no hospital-size analysis'
    assert 'with at least one shared token' in text and 'cosine 0.80--0.90' in text
    assert '1,869 patients from 155 hospitals' in text and ': met.' in text
    assert 'No eICU patient had a frailty or goals-of-care token' in text
    assert '74 eICU names to 72 MIMIC-IV tests' in text and '96.5\\%' in text and '90\\%' in text
    assert paper_results.external_table(rep, ref, ['Falls', 'Sepsis_x'], [0.9, 0.8], [1, 0]).count('eICU cohort') == 0


def test_external_table_is_optional(written):
    assert not (written[1] / 'tab_external.tex').exists(), 'optional'


def test_cluster_table_rows_and_note():
    def outcome(rate1, hr, p):
        return {'by_cluster': {'0': {'rate': 0.4}, '1': {'rate': rate1}}, 'lr_p': p,
                'cox_age_sex_adjusted': {'hazard_ratio': {'1': hr}, 'lr_p': p},
                'logit_age_sex_adjusted': {'odds_ratio': {'1': hr}, 'lr_p': p}}
    split = {'reference_cluster': 0, 'death_1y': outcome(0.35, [0.9, 0.7, 1.2], 0.5),
             'readmit_30d': outcome(None, [0.55, 0.39, 0.77], 0.0004)}
    sec = {'k': 2, 'n_boot': 100,
           'cluster_sizes': {'train': [300, 100], 'temporal_test': [50, 50]},
           'stability': {'cluster_jaccard': [0.96, 0.93]},
           'k_selection': {'2': {'admissible': True, 'min_jaccard': 0.93}, '3': {'admissible': False}},
           'seed_stability': {'mean_ari': 0.19, 'range': [-0.004, 0.646], 'n_seeds': 6, 'accepted': False},
           'replication': {s: {'prediction_strength': 0.8, 'profile_spearman': {'0': 0.87, '1': 0.83}}
                           for s in ['test', 'temporal_test']},
           'outcomes': {'test': split, 'temporal_test': split},
           'confounding_dev': {'era_cramers_v': 0.035, 'data_density_eta2': 0.009}}
    text = paper_results.cluster_table(sec, {'1': 'Falls & trauma'})
    rows = body(text)
    assert rows[1].startswith('Cluster 1 & 75\\% & 50\\% & 0.96 & 0.87 & 0.87 & 40.0\\%; reference')
    assert rows[2].endswith('& 35.0\\%; 0.90 (0.70--1.20) & 35.0\\%; 0.90 (0.70--1.20) & --; 0.55 (0.39--0.77) '
                            '& --; 0.55 (0.39--0.77) \\\\')
    assert rows[2].startswith('Falls \\& trauma')
    assert '$K=3$: --' in text and 'range 0.00 to 0.65' in text and 'not accepted' in text
    assert 'readmission, temporal test: p < 0.001' in text


def test_cluster_sensitivity_table_marks_failures():
    def report(ari, accepted):
        out = {'death_1y': {'cox_age_sex_adjusted': {'hazard_ratio': {'1': [0.96, 0.82, 1.12]}}},
               'readmit_30d': {'logit_age_sex_adjusted': {'odds_ratio': {'1': [0.55, 0.39, 0.77]}}}}
        return {'k': 2, 'cluster_sizes': {'train': [3, 1]}, 'outcomes': {'temporal_test': out},
                'stability': {'min_jaccard': 0.93, 'accepted': True},
                'seed_stability': {'mean_ari': ari, 'accepted': accepted},
                'replication': {s: {'prediction_strength': 0.8} for s in ['test', 'temporal_test']}}
    reports = [('Primary', report(0.19, False)), ('k-means', report(0.7, True)), ('Failed', {'error': 'no K'})]
    rows = body(paper_results.cluster_sensitivity_table(reports))
    assert rows[1] == ('Primary & 2 & 75\\%, 25\\% & 0.93 & 0.19$^{\\times}$ & 0.80 & 0.80 & 0.96 (0.82--1.12) & '
                       '0.55 (0.39--0.77) \\\\')
    assert all(len(r.split(' & ')) == 9 for r in rows) and rows[2].split(' & ')[4] == '0.70'
    assert rows[3] == 'Failed & ' + ' & '.join(['--'] * 8) + ' \\\\'


def test_methods_table_rows_and_preference(written):
    text = written[0]['tab_methods.tex']
    assert text.startswith('\\begin{table*}') and text.rstrip().endswith('\\end{table*}'), 'two-column float'
    rows = body(text)
    assert rows[1] == 'VIGNETTE & 6 & 0.90 (0.85) & 2/2 & 1/2$^{\\times}$ & 1/2 & 0.20 & -- \\\\'
    by_name = {r.split(' & ')[0]: r for r in rows[2:]}
    assert by_name['LDA'].endswith('& VIGNETTE \\\\'), 'the primary model preferred over LDA'
    assert by_name['A3: structured data only'].endswith('& this method \\\\')
    assert by_name['A2r: knowledge edges, skip connections'].endswith('& post hoc \\\\')
    assert by_name['A1: feed-forward encoder'].endswith('& neither \\\\')
    assert by_name['A4: notes only'].split(' & ')[5] == 'n/a'


def test_methods_table_without_admissible_t():
    r = {'t': None, 't_selection': {str(t): {'admissible': False} for t in T_RANGE}}
    rows = body(paper_results.methods_table({'A5': r}, {'primary': 'P', 'preference': {}}))
    assert rows[1] == 'A5: mixture-of-Gaussians prior & none & ' + ' & '.join(['--'] * 6) + ' \\\\'


def test_prognostic_main_table():
    comp = comparison()
    rows = body(paper_results.prognostic_main_table(prognostic_value(), comp))
    assert rows[2] == 'Age and sex & 0.570 & 0.570 & 0.600 & 0.600 \\\\'
    assert rows[6] == '+ Comorbidity scores and dementia topics & 0.660 & 0.660 & 0.650 & 0.650 \\\\'
    assert rows[7] == '+ Coded dementia subtype & 0.560 & 0.560 & 0.560 & 0.560 \\\\', 'primary panel only'
    cell = '+0.030 (+0.020 to +0.040)'
    assert rows[8] == f'Scores and dementia topics minus scores & {cell} & {cell} & {cell} & {cell} \\\\'
    assert rows[9].startswith('Dementia topics minus general topics & $-$0.015')
    assert rows[1] == '\\textit{Primary analysis} &  &  &  &  \\\\'
    assert rows[10] == '\\textit{Information available at admission} &  &  &  &  \\\\'
    assert '\\multicolumn' not in paper_results.prognostic_main_table(prognostic_value(), comp)
    assert len(rows) == 1 + 9 + 8, 'Q3 is descriptive and stays in the supplementary table'
    text = paper_results.prognostic_main_table(prognostic_value())
    assert 'Coded dementia subtype' not in text
    assert ('Primary analysis: the topics add to the scores for 1-year death and readmission; general topics are '
            'better than dementia topics for 1-year death.') in text
    assert '(1,000 resamples)' in text


def test_specificity_main_table():
    s = {'A1_recurrence': {'topic_cosine_mean': [0.9, 0.6]},
         'A2_enrichment': {'ratio': [[0.7, 0.6, 0.75], [1.4, 1.3, 1.5]], 'flag': ['depleted', 'enriched']},
         'A3_effect_modification': {'reference_topic': 0,
                                    'death_1y': {'by_topic': {'1': {'interaction': [0.8, 0.7, 0.9], 'modified': True}}},
                                    'readmit_30d': {'error': 'X'}},
         'framing': ['shared presentation phenotype', 'dementia-specific']}
    first = {**s, 'framing': ['shared presentation phenotype', 'dementia-enriched']}
    text = paper_results.specificity_main_table(s, ['A', 'B'], [1, 0], first)
    rows = body(text)
    assert rows[1] == 'B & 0.60 & 1.40 (1.30--1.50) & yes & -- & dementia-specific & dementia-enriched \\\\'
    assert rows[2] == 'A & 0.90 & 0.70 (0.60--0.75) & reference & reference & shared presentation phenotype & ' \
                      'shared presentation phenotype \\\\'
    assert text.startswith('\\begin{table*}')
    single = paper_results.specificity_main_table(s, ['A', 'B'], [1, 0])
    assert single.startswith('\\begin{table}') and 'first-admission' not in body(single)[0]


def test_cluster_baselines_table():
    def rep(med, mn, acc, ps, ps_acc):
        return {'k': 2, 'stability': {'median_jaccard': med, 'min_jaccard': mn, 'accepted': acc},
                'replication': {s: {'prediction_strength': ps, 'accepted': ps_acc} for s in ['test', 'temporal_test']}}
    rows = body(paper_results.cluster_baselines_table([('PCA + GMM (whole-stay drugs)', rep(0.86, 0.85, True, 0.55, False)),
                                                       ('LCA', rep(0.96, 0.95, True, 0.87, True))]))
    assert rows[1] == 'PCA + GMM (whole-stay drugs) & 2 & 0.86 (0.85) & 0.55$^{\\times}$ & 0.55$^{\\times}$ \\\\'
    assert rows[2] == 'LCA & 2 & 0.96 (0.95) & 0.87 & 0.87 \\\\'


def test_main_tables_use_the_oup_form(written):
    text = written[0]['tab_methods.tex']
    assert '\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccccl@{\\extracolsep{\\fill}}}' in text
    assert '\\caption{Reproducibility and comparison of the topic models.\\label{tab:methods}}%' in text
    assert '\\botrule' in text and '\\bottomrule' not in text and 'adjustbox' not in text
    assert '\\begin{tablenotes}%\n\\item Stability:' in text
    text = paper_results.prognostic_main_table(prognostic_value())
    assert text.startswith('\\begin{table*}[t]') and '\\botrule' in text
    assert '\\bottomrule' in written[0]['tab_robustness.tex'], 'supplementary tables keep the booktabs form'


def test_cohort_table_suppresses_small_counts():
    summary = {'attrition': [['patients with an ADRD admission', 120], ['index admission has a discharge note', 100]],
               'cohort': {'patients': 100, 'female': 60, 'age_median_iqr': [84.0, 78.0, 89.0], 'death_1y': 30,
                          'hospital_expire_flag': 5, 'readmit_30d': 19, 'adrd_alzheimer': 40, 'adrd_vascular': 12,
                          'adrd_frontotemporal': 9, 'adrd_lewy_body': 10, 'adrd_senile_degeneration': '<10',
                          'adrd_other_specified': 20, 'adrd_unspecified': 50, 'adrd_principal': 11,
                          'anchor_year_group': {'2008 - 2010': 70, '2017 - 2019': 30},
                          'split': {'train': 60, 'validation': 10, 'test': 10, 'temporal_test': 20}}}
    text = paper_results.cohort_table(summary)
    rows = dict(r[:-3].split(' & ') for r in body(text)[1:])
    assert rows['Women'] == '60 (60.0\\%)' and rows['Age, median (IQR), years'] == '84 (78--89)'
    assert rows['In-hospital death'] == '$<$10' and rows['Frontotemporal dementia'] == '$<$10'
    assert rows['Senile degeneration of the brain'] == '$<$10', 'already suppressed in the summary'
    assert rows['Readmission within 30 days (of 95 discharged alive)'] == '19 (20.0\\%)'
    assert rows['2008--2010'] == '70 (70.0\\%)' and rows['Temporal test'] == '20 (20.0\\%)'
    assert '\\bottomrule' in text and 'adjustbox' in text, 'supplementary form'


def test_discrimination_table_joins_the_three_outcomes(written):
    text = written[0]['tab_discrimination.tex']
    rows = body(text)
    assert text.startswith('\\begin{sidewaystable}') and len(rows[0].split(' & ')) == 7
    assert rows[1] == 'Age and sex only & 0.600 & 0.600 & 0.600 & 0.600 & 0.600 & -- \\\\'
    cell = '0.650 (+0.050; +0.030 to +0.070)'
    assert rows[2] == 'VIGNETTE & ' + ' & '.join([cell] * 5) + ' & -- \\\\'
    assert rows[-1].startswith('Coded dementia subtype')


def test_cluster_sensitivity_names_the_primary_clusters():
    rep = {'k': 2, 'stability': {'min_jaccard': 0.9, 'accepted': True},
           'seed_stability': {'mean_ari': 0.2, 'accepted': False},
           'replication': {'test': {'prediction_strength': 0.8}, 'temporal_test': {'prediction_strength': 0.8}},
           'cluster_sizes': {'train': [75, 25]},
           'outcomes': {'temporal_test': {'death_1y': {'cox_age_sex_adjusted': {'hazard_ratio': {'1': [1.0, 0.9, 1.1]}}},
                                          'readmit_30d': {'logit_age_sex_adjusted': {'odds_ratio': {'1': [1.0, 0.9, 1.1]}}}}}}
    rows = body(paper_results.cluster_sensitivity_table([('Primary', rep), ('k-means', rep)], {'1': 'Falls'}))
    assert rows[1].split(' & ')[2] == '75\\%, Falls 25\\%'
    assert rows[2].split(' & ')[2] == '75\\%, 25\\%', 'other analyses can order clusters differently'
