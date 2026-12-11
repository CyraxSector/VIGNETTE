import argparse
import json
import os
import re
import sys

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# Arial (or the nearest sans-serif available), embedded as TrueType rather than Type 3, as journals ask
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
                     'pdf.fonttype': 42, 'ps.fonttype': 42})

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cohort'))
from build_cohort import LAB_BINS  # noqa: E402
from compare_methods import ICD  # noqa: E402

T_RANGE = [4, 6, 8, 10, 12, 15, 20]
# Report key -> (row label, input)
ROWS = {'P': ('P: GAT', 'notes + structured'), 'A1': ('A1: feed-forward', 'notes + structured'),
        'A2': ('A2: GAT, knowledge edges', 'notes + structured'),
        'A2r': ('A2r: GAT, knowledge edges, skip connections (post hoc)', 'notes + structured'),
        'A6': ('A6: GAT, skip connections', 'notes + structured'), 'A3': ('A3: GAT', 'structured'),
        'A4': ('A4: GAT', 'notes only'), 'LDA_notes': ('LDA', 'notes + structured'),
        'LDA_structured': ('LDA', 'structured')}
# Added after results were seen: shown, but outside the preference rule (spec change log 2026-11-16)
POST_HOC = {'A2r'}
# Configurations with no admissible T: reported in the T-selection table only
NO_T = {'A5': ('A5: GAT, mixture-of-Gaussians prior', 'notes + structured')}
SPLITS = [('test', 'Test'), ('temporal_test', 'Temporal test')]
# Main-text names, as in the Methods section
MAIN_NAMES = {'P': 'VIGNETTE', 'A1': 'A1: feed-forward encoder', 'A2': 'A2: knowledge edges',
              'A2r': 'A2r: knowledge edges, skip connections', 'A3': 'A3: structured data only',
              'A4': 'A4: notes only', 'A5': 'A5: mixture-of-Gaussians prior', 'A6': 'A6: skip connections',
              'LDA_notes': 'LDA', 'LDA_structured': 'LDA, structured data only'}
# Token prefix -> figure group; slots 1-3 of the reference categorical palette (light mode)
GROUPS = {'phe': 'Diagnoses and care codes', 'hfrs': 'Diagnoses and care codes', 'goc': 'Diagnoses and care codes',
          'dx': 'Diagnoses and care codes', 'lab': 'Labs and drugs', 'rx': 'Labs and drugs', 'note': 'Note concepts'}
COLORS = {'Diagnoses and care codes': '#2a78d6', 'Labs and drugs': '#eb6834', 'Note concepts': '#1baf7a'}
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def tex(s):
    return re.sub(r'([&%#_$])', r'\\\1', str(s))


def num(v, d=3):
    # Adding 0.0 turns a rounded -0.0 into 0.0, so no value prints as "-0.000"
    return '--' if v is None else f'{round(v, d) + 0.0:.{d}f}'.replace('-', '$-$')


def signed(v, d=3):
    return '--' if v is None else f'{round(v, d) + 0.0:+.{d}f}'.replace('-', '$-$')


def table(head, rows, spec, caption, label, note=None, wide=False, oup=False, landscape=False):
    # wide: a float across both columns of a two-column page. oup: the OUP template's form (tabular* at full width,
    # \botrule, tablenotes, no scaling), for main-text tables; otherwise booktabs and adjustbox, for the supplement
    # landscape: a supplementary table too wide for a portrait page (sidewaystable, package rotating)
    env = 'sidewaystable' if landscape else 'table*' if wide else 'table'
    if oup:
        width = '\\textwidth' if wide else '\\columnwidth'
        out = [f"\\begin{{{env}}}[{'t' if wide else '!t'}]", f'\\caption{{{caption}\\label{{{label}}}}}%', '\\tabcolsep=0pt%',
               f'\\begin{{tabular*}}{{{width}}}{{@{{\\extracolsep{{\\fill}}}}{spec}@{{\\extracolsep{{\\fill}}}}}}', '\\toprule',
               ' & '.join(head) + ' \\\\', '\\midrule']
        out += [' & '.join(r) + ' \\\\' for r in rows]
        out += ['\\botrule', '\\end{tabular*}']
        if note:
            out += ['\\begin{tablenotes}%', f'\\item {note}', '\\end{tablenotes}']
        return '\n'.join(out + [f'\\end{{{env}}}', ''])
    out = [f'\\begin{{{env}}}' + ('' if landscape else '[htbp]'), '\\centering', '\\small', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
           '\\begin{adjustbox}{max width=\\linewidth}', f'\\begin{{tabular}}{{{spec}}}', '\\toprule',
           ' & '.join(head) + ' \\\\', '\\midrule']
    out += [' & '.join(r) + ' \\\\' for r in rows]
    out += ['\\bottomrule', '\\end{tabular}', '\\end{adjustbox}']
    if note:
        out += ['\\par\\smallskip', f'\\parbox{{\\linewidth}}{{\\footnotesize {note}}}']
    return '\n'.join(out + [f'\\end{{{env}}}', ''])


def row_name(key):
    # The main-text names, so that supplementary tables match the paper
    name = MAIN_NAMES.get(key) or {**ROWS, **NO_T}[key][0]
    return tex(name) + (' (post hoc)' if key in POST_HOC else '')


SUBTYPE_ROWS = [('adrd_alzheimer', "Alzheimer's disease"), ('adrd_vascular', 'Vascular dementia'),
                ('adrd_frontotemporal', 'Frontotemporal dementia'), ('adrd_lewy_body', 'Lewy body dementia'),
                ('adrd_senile_degeneration', 'Senile degeneration of the brain'),
                ('adrd_other_specified', 'Dementia in other diseases'), ('adrd_unspecified', 'Unspecified dementia')]
SPLIT_NAMES = [('train', 'Training'), ('validation', 'Validation'), ('test', 'Test'), ('temporal_test', 'Temporal test')]


def count_pct(n, total):
    # Counts below 10 are shown as <10, without a percentage
    if isinstance(n, str) or n < 10:
        return '$<$10'
    return f'{n:,} ({100 * n / total:.1f}\\%)'


def cohort_table(summary):
    # Cohort characteristics from the build summary (aggregates only)
    c = summary['cohort']
    n = c['patients']
    survivors = n - c['hospital_expire_flag']
    age = c['age_median_iqr']
    rows = [['Patients', f'{n:,}'], ['Age, median (IQR), years', f'{age[0]:.0f} ({age[1]:.0f}--{age[2]:.0f})'],
            ['Women', count_pct(c['female'], n)],
            ['\\textit{Outcomes}', ''], ['Death within 1 year of discharge', count_pct(c['death_1y'], n)],
            ['In-hospital death', count_pct(c['hospital_expire_flag'], n)],
            [f'Readmission within 30 days (of {survivors:,} discharged alive)', count_pct(c['readmit_30d'], survivors)],
            ['\\textit{Dementia codes}', '']]
    rows += [[name, count_pct(c[key], n)] for key, name in SUBTYPE_ROWS]
    rows += [['Dementia as principal diagnosis', count_pct(c['adrd_principal'], n)], ['\\textit{Year group}', '']]
    rows += [[tex(g.replace(' - ', '--')), count_pct(v, n)] for g, v in c['anchor_year_group'].items()]
    rows += [['\\textit{Split}', '']] + [[name, count_pct(c['split'][key], n)] for key, name in SPLIT_NAMES]
    geq = '$\\geq$'
    attrition = '; '.join(f"{tex(step).replace('an ADRD', 'a dementia').replace('>=', geq)}: {k:,}"
                          for step, k in summary['attrition'])
    return table(['Characteristic', 'Patients with dementia'], rows, 'lr', 'Cohort characteristics.', 'tab:cohort',
                 'Index admission: the first admission with a dementia code. Patients can have codes of several '
                 f"subtypes (Supplementary Table S1). Year group: MIMIC-IV's three-year date groups; the latest "
                 f'forms the temporal test set. Selection: {attrition}. Counts below 10 are shown as $<$10.')


def t_selection_table(reports):
    rows = []
    for key, r in reports.items():
        sel = {t: r['t_selection'][str(t)] for t in T_RANGE}
        stab = {t: s['mean_stability'] for t, s in sel.items() if s.get('admissible')}
        if not stab:
            rows.append([row_name(key)] + ['--'] * (len(T_RANGE) + 1))
            continue
        best = max(stab, key=stab.get)
        cells = []
        for t in T_RANGE:
            if t not in stab:
                cells.append('--')
                continue
            v = num(stab[t])
            if t == r['t']:
                v = f'\\textbf{{{v}}}'
            if t == best and t != r['t']:
                v += '$^{\\dagger}$'
            if sel[t].get('topic_cosine'):
                v += f' ({num(np.std(sel[t]["topic_cosine"], ddof=1))})'
            cells.append(v)
        rows.append([row_name(key)] + cells + [num(stab[best] - 0.02)])
    return table(['Model'] + [f'$T={t}$' for t in T_RANGE] + ['Cut-off'], rows, 'l' + 'c' * (len(T_RANGE) + 1),
                 'Choice of the number of topics $T$: topic stability, the matched cosine of seeds 1--5 (bootstrap '
                 'refits for LDA) against the reference fit, as mean (SD) over the $T$ topics.',
                 'tab:tselect',
                 '-- inadmissible (a topic with mean share below 1\\% in validation patients or two topics with '
                 'cosine above 0.8). '
                 '$\\dagger$ most stable admissible $T$. Cut-off: its mean minus 0.02. Bold: chosen $T$, the smallest '
                 'admissible $T$ with mean at or above the cut-off. The SD describes how stability varies between '
                 'topics, not the uncertainty of the mean.')


def robustness_table(reports):
    # What main-text Table 1 leaves out: the replication cosines and the confounding flags
    rows = []
    for key, r in reports.items():
        cells = [row_name(key)]
        for s, _ in SPLITS:
            cos = r['replication'][s]['topic_cosine']
            cells.append(', '.join(f'{c:.2f}' for c in sorted(cos)))
        conf = list(r['confounding_dev'].values())
        era = [c['era_eta2'] for c in conf]
        rad = [c.get('radiology_eta2', 0) for c in conf]
        for vals in (era, rad):
            n, red = sum(v >= 0.06 for v in vals), sum(v >= 0.14 for v in vals)
            cells.append(f'{n}' + (f' ({red} strong)' if red else '') + f'; max {max(vals):.3f}')
        dens = [c['density_spearman'] for c in conf]
        cells.append(f"{sum(c['density_flag'] for c in conf)}; max {max(abs(d) for d in dens):.2f}")
        rows.append(cells)
    head = ['Method', 'Replication cosines: test', 'temporal', 'Coding era', 'Note availability', 'Data density']
    return table(head, rows, 'lccccc', 'Replication cosines and confounding flags at the chosen $T$.',
                 'tab:robustness',
                 'Replication cosines: matched $\\beta$ cosine of each topic of the model refitted on the held-out set '
                 'alone, in ascending order (replicated from 0.7). Confounding, in development patients: number of '
                 'topics flagged, with the largest value. Coding era and note availability: variance of the topic share '
                 'explained ($\\eta^2$) by the ICD version and by whether the admission had a radiology report, flagged '
                 'from 0.06 and strong from 0.14 (a strong flag counts against a method in the preference rule). Data '
                 'density: Spearman correlation of the topic share with the number of tokens, flagged from 0.5 in '
                 'absolute value.')


def methods_table(reports, comp):
    # Main-text Table 1: choice of T, reproducibility, coherence and the preference rule for every topic model
    primary, pref = comp['primary'], comp['preference']
    rows = []
    for key, r in reports.items():
        name = tex(MAIN_NAMES.get(key, key))
        if not r.get('t') or 'stability' not in r:
            rows.append([name, 'none'] + ['--'] * 6)
            continue
        st = r['stability']
        cells = [name, str(r['t']), f"{num(st['mean_stability'], 2)} ({min(st['topic_cosine']):.2f})"
                 + ('' if st['accepted'] else '$^{\\times}$')]
        for s, _ in SPLITS:
            cos = r['replication'][s]['topic_cosine']
            cells.append(f'{sum(c >= 0.7 for c in cos)}/{len(cos)}'
                         + ('' if r['replication'][s]['accepted'] else '$^{\\times}$'))
        used = [h['recovered'] for h in r['coherence']['hypotheses'].values() if h['recovered'] is not None]
        cells.append(f'{sum(used)}/{len(used)}' if used else 'n/a')
        cells.append(num(np.mean([v['npmi_top10'] for v in r['coherence']['topics'].values()]), 2))
        if key == primary:
            cells.append('--')
        elif key in POST_HOC:
            cells.append('post hoc')
        elif pref.get(f'{primary} over {key}', {}).get('preferred'):
            cells.append(tex(MAIN_NAMES[primary]))
        elif pref.get(f'{key} over {primary}', {}).get('preferred'):
            cells.append('this method')
        else:
            cells.append('neither')
        rows.append(cells)
    head = ['Method', '$T$', 'Stability (min)', 'Replication: test', 'temporal', 'Subgroups', 'NPMI',
            f'Preferred against {tex(MAIN_NAMES[primary])}']
    return table(head, rows, 'lccccccl', 'Reproducibility and comparison of the topic models.', 'tab:methods',
                 'Stability: mean (minimum) matched topic cosine across training seeds (LDA: bootstrap refits); '
                 'replication: topics of the model refitted on the held-out set alone matched at cosine $\\geq 0.7$. '
                 '$^{\\times}$ acceptance criterion not met. Subgroups: hypothesised subgroups recovered from marker '
                 'tokens (n/a: no marker in the vocabulary). NPMI: normalised pointwise mutual information of the ten '
                 'leading tokens, mean over topics. LDA: latent Dirichlet allocation. Preferred: the pre-specified rule; '
                 'post hoc analyses are outside it. $T$ none: no admissible number of topics. Discrimination '
                 'differences and the clustering baselines: Supplementary Tables S7 and S8.', wide=True, oup=True)


def cluster_baselines_table(baselines):
    # baselines: [(row name, harness report of a clustering baseline)]
    rows = []
    for name, r in baselines:
        st, rep = r['stability'], r['replication']
        rows.append([tex(name), str(r['k']),
                     f"{st['median_jaccard']:.2f} ({st['min_jaccard']:.2f})" + ('' if st['accepted'] else '$^{\\times}$')]
                    + [f"{rep[s]['prediction_strength']:.2f}" + ('' if rep[s]['accepted'] else '$^{\\times}$')
                       for s, _ in SPLITS])
    head = ['Baseline (input)', '$K$', 'Bootstrap Jaccard: median (min)', 'Prediction strength: test', 'temporal']
    return table(head, rows, 'lcccc', 'Clustering baselines.', 'tab:cluster_baselines',
                 '$K$ chosen by the minimum bootstrap Jaccard on validation patients (resamples of training '
                 'patients); accepted if every cluster reaches 0.6 and the median 0.75. Prediction strength of clusters '
                 'refitted on the held-out set alone; accepted from 0.6. $^{\\times}$ not accepted. The inputs differ '
                 'from that of VIGNETTE (Supplementary Section S1.4).')


def interval(lo_hi, d=3):
    return f'{signed(lo_hi[0], d)} to {signed(lo_hi[1], d)}'


def boot_row(comp, outcome, split):
    return comp['bootstrap'].get(f'{outcome}/{split}', {})


def outcomes_table(comp, keys, outcome, caption, label):
    name = 'C-index' if outcome == 'death_1y' else 'AUROC'
    rows = [['Age and sex only'] + [num(boot_row(comp, outcome, s).get('base')) for s, _ in SPLITS]]
    for key, title in [(k, row_name(k)) for k in keys] + [(ICD, 'Coded dementia subtype')]:
        cells = []
        for s, _ in SPLITS:
            m = boot_row(comp, outcome, s).get('methods', {}).get(key)
            cells.append('--' if m is None else f"{num(m['value'])} ({signed(m['gain'])}; {interval(m['gain_ci'])})")
        rows.append([title] + cells)
    return table(['Representation (with age and sex)'] + [n for _, n in SPLITS], rows, 'lcc', caption, label,
                 f'{name} on held-out patients: value (gain over age and sex; 95\\% paired bootstrap interval, '
                 f"{comp['n_boot']:,} resamples). Models fitted on development patients (train and validation); topic "
                 'shares enter per 10 percentage points, with the most prevalent topic as reference. -- not estimable.')


DISC_OUTCOMES = [('death_1y', '1-year death'), ('readmit_30d', 'Readmission'), ('in_hospital_death', 'In-hospital death')]


def discrimination_table(comp, keys):
    # The three outcome tables in one: value (gain over age and sex; 95% interval) per outcome and held-out set
    cols = [(o, s) for o, _ in DISC_OUTCOMES for s, _ in SPLITS]
    rows = [['Age and sex only'] + [num(boot_row(comp, o, s).get('base')) for o, s in cols]]
    for key, title in [(k, row_name(k)) for k in keys] + [(ICD, 'Coded dementia subtype')]:
        cells = []
        for o, s in cols:
            m = boot_row(comp, o, s).get('methods', {}).get(key)
            cells.append('--' if m is None else f"{num(m['value'])} ({signed(m['gain'])}; {interval(m['gain_ci'])})")
        rows.append([title] + cells)
    head = ['Method (with age and sex)'] + [f'{n}: {sn.lower()}' if i == 0 else sn.lower()
                                            for n_i, (_, n) in enumerate(DISC_OUTCOMES)
                                            for i, (_, sn) in enumerate(SPLITS)]
    return table(head, rows, 'l' + 'c' * len(cols), 'Discrimination of every method on held-out patients.',
                 'tab:discrimination',
                 'C-index (1-year death) or AUROC (30-day readmission, among hospital survivors; in-hospital death): '
                 'value (gain over age and sex; 95\\% paired bootstrap interval, '
                 f"{comp['n_boot']:,} resamples). Models fitted on development patients; topic shares enter per 10 "
                 'percentage points, against the most prevalent topic. In-hospital death is weak evidence, as diagnoses '
                 'are coded over the whole stay. -- not estimable.', landscape=True)


def comparison_table(comp, keys):
    primary = comp['primary']
    rows = []
    for key in [k for k in keys if k != primary] + [ICD]:
        cells = [row_name(key) if key in ROWS else 'Coded dementia subtype']
        for outcome in ['death_1y', 'readmit_30d']:
            for s, _ in SPLITS:
                m = boot_row(comp, outcome, s).get('methods', {}).get(key)
                cells.append('--' if m is None else f"{signed(m['primary_minus'])} ({interval(m['primary_minus_ci'])})")
        pref = comp['preference']
        if key == ICD or key in POST_HOC:
            cells += ['n/a', 'n/a']
        else:
            cells += ['yes' if pref.get(f'{primary} over {key}', {}).get('preferred') else 'no',
                      'yes' if pref.get(f'{key} over {primary}', {}).get('preferred') else 'no']
        rows.append(cells)
    name = tex(MAIN_NAMES[primary])
    head = ['Compared with', '1-year death: test', 'temporal', 'Readmission: test', 'temporal',
            f'{name} preferred', f'Preferred over {name}']
    return table(head, rows, 'lcccccc', f'Comparison of {name} with every other method.',
                 'tab:compare',
                 f'Difference in C-index (1-year death) and AUROC (30-day readmission), {name} minus the other '
                 'method, with 95\\% paired bootstrap interval. Preferred: the pre-specified rule (meets every '
                 'acceptance criterion the other meets; improves replication, discrimination or marker hypotheses; '
                 'no new red confounding flag). n/a: the coded subtype is not a topic model; post hoc analyses are outside the '
                 'rule.')


def auprc_table(comp, keys):
    outcomes = [('readmit_30d', 'Readmission'), ('in_hospital_death', 'In-hospital death')]
    cols = [(o, s) for o, _ in outcomes for s, _ in SPLITS]
    rows = [['Event rate (random score)'] + [num(boot_row(comp, o, s).get('event_rate')) for o, s in cols],
            ['Age and sex only'] + [num(boot_row(comp, o, s).get('base_auprc')) for o, s in cols]]
    for key, title in [(k, row_name(k)) for k in keys] + [(ICD, 'Coded dementia subtype')]:
        cells = []
        for o, s in cols:
            b = boot_row(comp, o, s)
            m = b.get('methods', {}).get(key)
            cells.append('--' if m is None else
                         f"{num(m['auprc'])} ({signed(m['auprc'] - b['base_auprc'])}; {interval(m['auprc_gain_ci'])})")
        rows.append([title] + cells)
    head = ['Method (with age and sex)'] + [f'{n}: {sn.lower()}' for _, n in outcomes for _, sn in SPLITS]
    return table(head, rows, 'lcccc', 'Area under the precision--recall curve (descriptive).', 'tab:auprc',
                 'AUPRC on held-out patients: value (gain over age and sex; 95\\% paired bootstrap interval, '
                 f"{comp['n_boot']:,} resamples, the same as for the AUROC). Added after the results were seen "
                 '(Supplementary Section S1.6); not part of the comparison rule. The event rate is the '
                 'AUPRC of a random score. Readmission: hospital survivors. -- not estimable.')


def coefficients_table(r, labels):
    o = r['outcomes']
    rows = []
    for t in topic_order(r):
        if t == o['reference_topic']:
            continue
        cells = [tex(labels.get(str(t), f'Topic {t}'))]
        for outcome, key in [('death_1y', 'hazard_ratio_dev'), ('readmit_30d', 'odds_ratio_dev'),
                             ('in_hospital_death', 'odds_ratio_dev')]:
            v = o.get(outcome, {}).get(key, {}).get(f'topic_{t}')
            cells.append('--' if v is None else f'{v[0]:.2f} ({v[1]:.2f}--{v[2]:.2f})')
        rows.append(cells)
    ref = labels.get(str(o['reference_topic']), f"Topic {o['reference_topic']}")
    return table(['Topic', 'HR 1-year death', 'OR 30-day readmission', 'OR in-hospital death'], rows, 'lccc',
                 'Outcome models of VIGNETTE: coefficients per 10 percentage points of topic share.',
                 'tab:coefficients',
                 f'Relative to the reference topic ({tex(ref)}), adjusted for age and sex; fitted on development '
                 'patients, with 95\\% confidence intervals. HR: hazard ratio (Cox). OR: odds ratio (logistic; '
                 'readmission in hospital survivors).')


def topic_order(r):
    return list(np.argsort(-np.array(r['mean_theta_dev'])))


def topics_table(r, labels):
    hr = r['outcomes']['death_1y'].get('hazard_ratio_dev', {})
    ref = r['outcomes']['reference_topic']
    aj = r['outcomes']['readmission_aj_by_dominant_topic']['temporal_test']
    rows = []
    for t in topic_order(r):
        h = hr.get(f'topic_{t}')
        cif = aj.get(str(t), {}).get('cif_30d')
        rows.append([tex(labels.get(str(t), f'Topic {t}')), f"{100 * r['mean_theta_dev'][t]:.0f}\\%",
                     f"{r['stability']['topic_cosine'][t]:.2f}",
                     f"{r['replication']['test']['topic_cosine'][t]:.2f}",
                     f"{r['replication']['temporal_test']['topic_cosine'][t]:.2f}",
                     f"{r['coherence']['topics'][str(t)]['npmi_top10']:.2f}",
                     'reference' if t == ref else f'{h[0]:.2f} ({h[1]:.2f}--{h[2]:.2f})',
                     '--' if cif is None else f'{100 * cif:.1f}\\%'])
    head = ['Topic', 'Share', 'Stability', 'Repl.\\ test', 'Repl.\\ temporal', 'NPMI', 'HR 1-year death (95\\% CI)',
            '30-day readmission']
    return table(head, rows, 'lccccccc', 'Topics of VIGNETTE ($T=4$).', 'tab:topics',
                 'Topic names: short forms of the names agreed in blinded clinician review. '
                 'Share: mean topic share in development patients. '
                 'Stability and replication: matched topic cosine. HR: hazard ratio of 1-year death per 10 percentage '
                 'points of topic share in place of the reference topic, adjusted for age and sex (development '
                 'patients). 30-day readmission: Aalen--Johansen cumulative incidence with death as competing risk, '
                 'in temporal-test survivors grouped by their dominant topic (-- fewer than 10 events or non-events).')


def ci(v, d=2):
    return f'{v[0]:.{d}f} ({v[1]:.{d}f}--{v[2]:.{d}f})'


def p_value(p):
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'


def specificity_table(s, names, order, caption, label):
    rec, enr, mod = s['A1_recurrence'], s['A2_enrichment'], s['A3_effect_modification']
    rows = []
    for t in order:
        cells = [names[t], f"{rec['topic_cosine_mean'][t]:.2f} ({rec['adrd_seed_stability'][t]:.2f})",
                 'yes' if rec['recurs_in_controls'][t] else 'no',
                 ci(enr['ratio'][t]) + ('' if enr['flag'][t] == 'none' else f" {enr['flag'][t]}")]
        for outcome in ['death_1y', 'readmit_30d']:
            m = mod[outcome]
            if t == mod['reference_topic']:
                cells.append('reference')
            elif 'by_topic' not in m:
                cells.append('--')
            else:
                b = m['by_topic'][str(t)]
                cells.append(ci(b['interaction']) + ('$^{*}$' if b['modified'] else ''))
        cells.append(s['framing'][t])
        rows.append(cells)
    tests = '; '.join(f"{name}: LR {mod[o]['lr_statistic']:.1f}, {mod[o]['df']} df, {p_value(mod[o]['p'])}"
                      for o, name in [('death_1y', '1-year death'), ('readmit_30d', 'readmission')] if 'p' in mod[o])
    head = ['Topic', 'Recurrence: cosine (ADRD stability)', 'Recurs', 'Enrichment: $\\theta$ ratio (95\\% CI)',
            'Effect modification: HR ratio, 1-year death', 'Effect modification: OR ratio, readmission', 'Label']
    return table(head, rows, 'lcccccl', caption, label,
                 'Recurrence: mean matched cosine of six refits on comparison patients, without dementia-defining '
                 'tokens (ADRD seed stability in brackets); a topic recurs if the cosine is at least 0.7. Enrichment: '
                 f"mean topic share, ADRD over matched comparison patients ({enr['pairs']:,} held-out pairs, 1,000 pair "
                 'bootstraps); enriched if the interval lies above 1.25, depleted if below 0.8. Effect modification: '
                 'interaction of topic share (per 10 '
                 'percentage points, against the reference topic) with dementia; values below 1 mean a weaker '
                 f'association in dementia. Global likelihood-ratio tests: {tests}. $^{{*}}$ modified: significant global '
                 'test and an interval excluding 1. Label: the pre-specified rule (main text, Section 2.8).')


def specificity_main_table(s, names, order, s_first=None):
    # Main-text Table 3: the three criteria per topic and the resulting label, with the original matching rule
    rec, enr, mod = s['A1_recurrence'], s['A2_enrichment'], s['A3_effect_modification']
    rows = []
    for t in order:
        cells = [names[t], f"{rec['topic_cosine_mean'][t]:.2f}", ci(enr['ratio'][t])]
        for o in ['death_1y', 'readmit_30d']:
            if t == mod['reference_topic']:
                cells.append('reference')
            elif 'by_topic' not in mod[o]:
                cells.append('--')
            else:
                cells.append('yes' if mod[o]['by_topic'][str(t)]['modified'] else 'no')
        cells.append(s['framing'][t])
        if s_first:
            cells.append(s_first['framing'][t])
        rows.append(cells)
    head = ['Topic', 'Recurrence cosine', 'Enrichment ratio (95\\% CI)', 'Modified: 1-year death', 'readmission',
            'Label'] + (['Label, first-admission matching'] if s_first else [])
    return table(head, rows, 'lccccl' + ('l' if s_first else ''), 'Dementia specificity of the topics.',
                 'tab:specificity_main',
                 'Recurrence: mean matched cosine of six refits on comparison patients without dementia (does not recur '
                 'below 0.7). Enrichment: mean topic share, patients with dementia over matched comparison patients in '
                 'held-out pairs (enriched if the 95\\% interval lies above 1.25). Modified: dementia modifies the '
                 'topic\'s association with the outcome (significant global interaction test and an interval excluding 1); '
                 'reference: the reference topic of the outcome models. Label: the pre-specified rule; as the model '
                 'replicated, a topic is dementia-specific if it does not recur or is modified, dementia-enriched if only '
                 'enriched, and otherwise a shared presentation phenotype. First-admission matching: comparison patients indexed '
                 'at their first eligible admission, as originally specified. Full results in Supplementary '
                 'Tables S16--S18.', wide=bool(s_first), oup=True)


def t8_names(step4_dir, labels):
    # Each T=8 topic named by its closest T=4 topic (beta cosine without dementia-defining tokens)
    from specificity import beta
    b4, b8 = (beta(os.path.join(step4_dir, 'runs', 'P', f'T{t}', 'seed0', 'topics.parquet')) for t in (4, 8))
    b4, b8 = (b / np.linalg.norm(b, axis=1, keepdims=True) for b in (b4, b8))
    cos = b8 @ b4.T
    near = cos.argmax(1)
    names = [f"{j + 1}: {tex(labels.get(str(near[j]), f'Topic {near[j]}'))} ({cos[j, near[j]]:.2f})" for j in range(8)]
    return names, sorted(range(8), key=lambda j: (near[j], -cos[j, near[j]]))


def persistence_table(b, names, order):
    groups = [('adrd_held_out', 'ADRD, held-out (primary)'), ('adrd_development', 'ADRD, development'),
              ('adrd_held_out_after_90_days', 'ADRD, held-out, later admission $>$ 90 days'),
              ('comparison_held_out', 'Comparison, held-out'), ('comparison_all', 'Comparison, all')]
    rows = []
    for key, title in groups:
        g = b[key]
        rows.append([title, f"{g['patients']:,}", ci(g['kappa']), f"{100 * g['same_dominant_topic']:.0f}\\%"]
                    + [f"{g['topic_r'][t]:.2f}" for t in order] + [g['level']])
    head = ['Patients', 'n', '$\\kappa$ (95\\% CI)', 'Same dominant topic'] + [names[t] for t in order] + ['Level']
    return table(head, rows, 'lccc' + 'c' * len(order) + 'l',
                 'Persistence of topics from the index admission to the first later admission with a discharge note.',
                 'tab:persistence',
                 "$\\kappa$: Cohen's kappa of the dominant topic (1,000 bootstrap resamples). Topic columns: Pearson "
                 'correlation of topic share between the two admissions (persistent if at least 0.4). Level: '
                 'patient-level if $\\kappa \\geq 0.4$ and its lower limit $> 0.2$; admission-level if $\\kappa < 0.2$; '
                 'partly persistent otherwise.')


def characteristics_table(c, names, order):
    titles = {'adrd_alzheimer': "Alzheimer's disease (coded)", 'adrd_vascular': 'Vascular dementia (coded)',
              'adrd_frontotemporal': 'Frontotemporal dementia (coded)', 'adrd_lewy_body': 'Lewy body dementia (coded)',
              'adrd_principal': 'Dementia as principal diagnosis', 'new_antipsychotic_after_24h':
              'Antipsychotic started after 24 h', 'discharge_to_care_facility': 'Discharge to a care facility',
              'length_of_stay_days': 'Length of stay (days)'}
    rows = [[titles.get(k, tex(k)), '--' if v['n_with'] is None else f"{v['n_with']:,}"]
            + [num(v['r'][t], 2) for t in order] for k, v in c.items()]
    return table(['Characteristic', 'Patients with'] + [names[t] for t in order], rows, 'lc' + 'c' * len(order),
                 'Dementia-related characteristics of held-out ADRD patients (descriptive).', 'tab:characteristics',
                 'Pearson correlation of topic share with each characteristic; none is a model input. Discharge '
                 'destination among hospital survivors.')


OUTCOME_NAMES = {'death_1y': '1-year death', 'readmit_30d': 'readmission'}
PV_MODELS = [('MP', 'Dementia topics'), ('MG', 'General topics'), ('MC', 'Comorbidity scores'),
             ('MCP', 'Comorbidity scores and dementia topics')]
PV_PANELS = [('primary', 'Primary analysis (diagnosis codes of the index admission)'),
             ('admission_time', 'Information available at admission')]
PV_MAIN = [('death_1y', 'c_age_sex', 'c_with_representation'), ('readmit_30d', 'auroc_age_sex',
                                                                 'auroc_with_representation')]
PV_QUESTIONS = [('Q1', 'MC', 'Scores and dementia topics minus scores'),
                ('Q2', 'MG', 'Dementia topics minus general topics'),
                ('Q3', 'MC', 'Dementia topics minus scores (descriptive)')]


def panel(title, width):
    return [f'\\multicolumn{{{width}}}{{@{{}}l}}{{\\textit{{{title}}}}}']


def prognostic_table(pv):
    rows = []
    for key, title in PV_PANELS:
        models = pv[key]['models']
        rows.append(panel(title, 5))
        rows.append(['Age and sex only'] + [num(models['MP'][o][s][base]) for o, base, _ in PV_MAIN
                                            for s, _ in SPLITS])
        for m, name in PV_MODELS:
            rows.append([f'+ {name}'] + [num(models[m][o][s][full]) for o, _, full in PV_MAIN for s, _ in SPLITS])
    head = ['Model (with age and sex)', '1-year death: test', 'temporal', 'Readmission: test', 'temporal']
    return table(head, rows, 'lcccc', 'Prognostic value against comorbidity and frailty scores and general topics.',
                 'tab:prognostic',
                 'C-index (1-year death) and AUROC (30-day readmission, hospital survivors) on held-out patients; '
                 'models fitted on development patients. Dementia topics: P ($T=4$). General topics: the same model '
                 'refitted on matched patients without dementia, applied to patients with dementia. Comorbidity '
                 'scores: Charlson (without dementia), Elixhauser (van Walraven) and the Hospital Frailty Risk Score '
                 '(without dementia categories). At admission: tokens from diagnosis codes removed, and scores from '
                 'admissions in the 2 years before (with an indicator for any such admission).')


def pv_verdicts(a):
    q1 = ', '.join(OUTCOME_NAMES[o] for o in a['answers']['Q1']['MCP_better_on']) or 'none'
    p, g = a['answers']['Q2']['MP_better_on'], a['answers']['Q2']['MG_better_on']
    q2 = (f"dementia better: {', '.join(OUTCOME_NAMES[o] for o in p)}" if p and not g else
          f"general better: {', '.join(OUTCOME_NAMES[o] for o in g)}" if g and not p else 'no consistent difference')
    return {'Q1': f'topics add: {q1}', 'Q2': q2}


def pv_sentence(a):
    # The pre-specified conclusions in words, for a table note
    join = lambda os_: ' and '.join(OUTCOME_NAMES[o] for o in os_)
    q1 = a['answers']['Q1']['MCP_better_on']
    p, g = a['answers']['Q2']['MP_better_on'], a['answers']['Q2']['MG_better_on']
    s1 = f'the topics add to the scores for {join(q1)}' if q1 else 'the topics do not add to the scores'
    s2 = (f'dementia topics are better than general topics for {join(p)}' if p and not g else
          f'general topics are better than dementia topics for {join(g)}' if g and not p else
          'no consistent difference between dementia and general topics')
    return f'{s1}; {s2}'


def pv_differences(a, questions):
    rows = []
    for q, other, name in questions:
        cells = []
        for o, _, _ in PV_MAIN:
            for s, _ in SPLITS:
                m = a['bootstrap'][q].get(f'{o}/{s}', {}).get('methods', {}).get(other)
                cells.append('--' if m is None else f"{signed(m['primary_minus'])} ({interval(m['primary_minus_ci'])})")
        rows.append([name] + cells)
    return rows


def prognostic_main_table(pv, comp=None):
    # Main-text Table 2: discrimination of each model and the two pre-specified comparisons, per analysis
    rows, verdicts = [], []
    for key, title in PV_PANELS:
        a, models = pv[key], pv[key]['models']
        # A plain first cell rather than \multicolumn, which fails inside the OUP template's tabular*
        rows.append([f"\\textit{{{title.split(' (')[0]}}}"] + [''] * 4)
        rows.append(['Age and sex'] + [num(models['MP'][o][s][base]) for o, base, _ in PV_MAIN for s, _ in SPLITS])
        rows += [[f'+ {name}'] + [num(models[m][o][s][full]) for o, _, full in PV_MAIN for s, _ in SPLITS]
                 for m, name in PV_MODELS]
        if key == 'primary' and comp:
            cells = []
            for o, _, _ in PV_MAIN:
                for s, _ in SPLITS:
                    m = boot_row(comp, o, s).get('methods', {}).get(ICD)
                    cells.append(num(None if m is None else m['value']))
            rows.append(['+ Coded dementia subtype'] + cells)
        rows += pv_differences(a, PV_QUESTIONS[:2])
        verdicts.append(f"{title.split(' (')[0]}: {pv_sentence(a)}.")
    head = ['Model', '1-year death: test', 'temporal', 'Readmission: test', 'temporal']
    return table(head, rows, 'lcccc', 'Prognostic value of the topics.', 'tab:prognostic_main',
                 'C-index (1-year death) and area under the ROC curve (AUROC; 30-day readmission, hospital survivors) '
                 'on held-out patients; models fitted on development patients, all with age and sex. Primary '
                 'analysis: diagnosis codes of the index admission included. Differences with 95\\% paired bootstrap intervals '
                 f"({pv['n_boot']:,} resamples); a model is better if the interval lies above 0 on at least one held-out "
                 'set and below 0 on none. Dementia topics: VIGNETTE; general topics: the same configuration refitted '
                 'on matched patients without dementia; scores: Charlson (without dementia), Elixhauser and the '
                 'Hospital Frailty Risk Score (without dementia categories); coded dementia subtype: indicators of the '
                 'subtype groups (Supplementary Section S1.4) in place of topics (primary analysis only). At admission: diagnosis tokens removed '
                 'without refitting, and scores from admissions in the prior two years. Conclusions by the '
                 f"pre-specified rule. {' '.join(verdicts)}", wide=True, oup=True)


def prognostic_compare_table(pv):
    rows = []
    for key, title in PV_PANELS:
        a = pv[key]
        rows.append(panel(title, 6))
        for (q, _, _), cells in zip(PV_QUESTIONS, pv_differences(a, PV_QUESTIONS)):
            rows.append(cells + [pv_verdicts(a).get(q, '--')])
    head = ['Difference', '1-year death: test', 'temporal', 'Readmission: test', 'temporal', 'Conclusion']
    return table(head, rows, 'lccccl', 'Paired comparisons of prognostic value.', 'tab:prognostic_compare',
                 f"Difference in C-index or AUROC with 95\\% paired bootstrap interval ({pv['n_boot']} resamples). "
                 'A model is better on an outcome if the interval lies above 0 on at least one held-out split and '
                 'below 0 on none.')


CAL_OUTCOMES = [('death_1y', '1-year death'), ('readmit_30d', '30-day readmission (hospital survivors)'),
                ('in_hospital_death', 'In-hospital death')]
CAL_MODELS = [('M0', 'Age and sex only')] + [(m, f'+ {name}') for m, name in PV_MODELS]


def calibration_table(pv):
    rows = []
    for key, title in PV_PANELS:
        for o, name in CAL_OUTCOMES:
            rows.append(panel(f'{title}: {name}', 7))
            for m, label in CAL_MODELS:
                c = pv[key]['calibration'][m][o]
                rows.append([label] + [num(c[s][k], 2) for s, _ in SPLITS
                                       for k in ['slope', 'intercept', 'expected_observed']])
    head = ['Model (with age and sex)', 'Test: slope', 'intercept', 'E/O', 'Temporal: slope', 'intercept', 'E/O']
    return table(head, rows, 'lcccccc', 'Calibration of the prognostic-value models on held-out patients '
                 '(descriptive).', 'tab:calibration',
                 'Slope: logistic regression of the outcome on the logit of the predicted risk (1 is ideal; above 1, '
                 'predictions too cautious; below 1, too extreme). Intercept: calibration-in-the-large, with the logit '
                 'as offset (0 is ideal; above 0, risks too low on average). E/O: expected over observed events. '
                 '1-year death: risk at 365 days from the Cox model with a Breslow baseline hazard from development '
                 'patients. No model was recalibrated.')


def calibration_figure(pv, path):
    # Primary analysis, main outcomes: observed against predicted risk by risk group; suppressed groups left out
    cal = pv['primary']['calibration']
    series = [('MP', 'Dementia topics'), ('MC', 'Comorbidity scores'), ('MCP', 'Scores and dementia topics')]
    colors = list(COLORS.values())
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.4))
    for row, (o, name) in zip(axes, CAL_OUTCOMES[:2]):
        groups = [g for m, _ in series for s, _ in SPLITS for g in cal[m][o][s]['groups']]
        hi = 1.1 * max([g['mean_predicted'] for g in groups] + [g['observed'] or 0 for g in groups])
        for ax, (s, split) in zip(row, SPLITS):
            ax.plot([0, hi], [0, hi], color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
            for (m, label), color in zip(series, colors):
                pts = [(g['mean_predicted'], g['observed']) for g in cal[m][o][s]['groups']
                       if g['observed'] is not None]
                if pts:
                    x, y = zip(*pts)
                    ax.plot(x, y, color=color, linewidth=2, marker='o', markersize=4.5, label=label,
                            markeredgecolor='white', markeredgewidth=0.8)
            ax.set_xlim(0, hi)
            ax.set_ylim(0, hi)
            ax.set_aspect('equal')
            ax.set_title(f'{name.split(" (")[0]}: {split.lower()}', fontsize=8.5, color=INK, loc='left',
                         fontweight='bold')
            ax.tick_params(colors=MUTED, labelsize=7, length=3)
            ax.grid(color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ['top', 'right']:
                ax.spines[side].set_visible(False)
            for side in ['bottom', 'left']:
                ax.spines[side].set_color(GRID)
    fig.supxlabel('Mean predicted risk in the group', fontsize=7.5, color=MUTED)
    fig.supylabel('Observed rate in the group', fontsize=7.5, color=MUTED)
    handles = [plt.Line2D([], [], color=c, linewidth=2, marker='o', markersize=4.5) for c in colors]
    handles.append(plt.Line2D([], [], color=MUTED, linewidth=0.8, linestyle=(0, (3, 3))))
    fig.legend(handles, [label for _, label in series] + ['Perfect calibration'], loc='upper center', ncol=4,
               frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path)
    plt.close(fig)


def cluster_table(sec, labels):
    # Secondary analysis for discrete clusters of the primary model's topic shares
    k = sec['k']
    sizes = np.array(sec['cluster_sizes']['train'])
    tem = np.array(sec['cluster_sizes']['temporal_test'])
    out = {s: sec['outcomes'][s] for s in ['test', 'temporal_test']}
    ref = out['temporal_test']['reference_cluster']
    rows = []
    for c in range(k):
        cells = [tex(labels.get(str(c), f'Cluster {c + 1}')), f'{100 * sizes[c] / sizes.sum():.0f}\\%',
                 f'{100 * tem[c] / tem.sum():.0f}\\%', f"{sec['stability']['cluster_jaccard'][c]:.2f}",
                 f"{sec['replication']['test']['profile_spearman'][str(c)]:.2f}",
                 f"{sec['replication']['temporal_test']['profile_spearman'][str(c)]:.2f}"]
        for o, model, key in [('death_1y', 'cox_age_sex_adjusted', 'hazard_ratio'),
                              ('readmit_30d', 'logit_age_sex_adjusted', 'odds_ratio')]:
            for s in ['test', 'temporal_test']:
                r = out[s][o]
                rate = r['by_cluster'][str(c)]['rate']
                v = r[model][key].get(str(c))
                cells.append(('--' if rate is None else f'{100 * rate:.1f}\\%') + '; '
                             + ('reference' if c == ref else '--' if v is None else ci(v)))
        rows.append(cells)
    sel = ', '.join(f"$K={kk}$: {v['min_jaccard']:.2f}" if v['admissible'] else f'$K={kk}$: --'
                    for kk, v in sec['k_selection'].items())
    seed, conf = sec['seed_stability'], sec['confounding_dev']
    tests = '; '.join(f"{name}, {split.lower()}: {p_value(out[s][o][m]['lr_p'])}"
                      for o, m, name in [('death_1y', 'cox_age_sex_adjusted', '1-year death'),
                                         ('readmit_30d', 'logit_age_sex_adjusted', 'readmission')]
                      for s, split in SPLITS)
    head = ['Cluster', 'Share: train', 'temporal', 'Bootstrap Jaccard', 'Profile $\\rho$: test', 'temporal',
            '1-year death: test', 'temporal', 'Readmission: test', 'temporal']
    return table(head, rows, 'l' + 'c' * 9, 'Secondary analysis: clusters of VIGNETTE\'s topic shares '
                 f'($T=4$; Gaussian mixture, $K={k}$).', 'tab:clusters',
                 'Gaussian mixture on the centred log-ratio transform of $\\theta$, fitted on training patients. '
                 f'Choice of $K$ by the minimum bootstrap Jaccard on validation patients ({sel}; -- a cluster below '
                 f"5\\%). Bootstrap Jaccard: {sec['n_boot']} resamples of training patients (stable if at least 0.75). "
                 f"Training-seed stability: mean ARI {seed['mean_ari']:.2f} (range {num(seed['range'][0], 2)} to "
                 f"{num(seed['range'][1], 2)}) over {seed['n_seeds']} seeds; "
                 f"{'accepted' if seed['accepted'] else 'not accepted'} (needs at least 0.6). Prediction strength of "
                 f"clusters re-derived on held-out patients: {sec['replication']['test']['prediction_strength']:.2f} "
                 f"(test) and {sec['replication']['temporal_test']['prediction_strength']:.2f} (temporal). Profile "
                 '$\\rho$: Spearman correlation of token prevalence with the matched training cluster. Outcome '
                 'columns: crude rate; hazard ratio (Cox) or odds ratio (logistic; readmission in hospital survivors) '
                 f'against the larger cluster, adjusted for age and sex, with 95\\% CI. Likelihood-ratio tests of '
                 f"cluster over age and sex: {tests}. Confounding (development patients): coding era Cram\\'er's V "
                 f"{conf['era_cramers_v']:.2f}, data density $\\eta^2$ {conf['data_density_eta2']:.3f}.")


def cluster_sensitivity_table(reports, labels=None):
    # reports: [(row name, harness report)], the primary clustering first; labels name the primary analysis's clusters
    labels = labels or {}
    rows = []
    for i, (name, r) in enumerate(reports):
        if 'k' not in r:
            rows.append([tex(name)] + ['--'] * 8)
            continue
        st, seed, rep = r['stability'], r['seed_stability'], r['replication']
        tem = r['outcomes']['temporal_test']
        hr = tem['death_1y']['cox_age_sex_adjusted']['hazard_ratio']
        orr = tem['readmit_30d']['logit_age_sex_adjusted']['odds_ratio']
        sizes = np.array(r['cluster_sizes']['train'])
        named = [f"{tex(labels[str(c)])} " if i == 0 and str(c) in labels else '' for c in range(len(sizes))]
        rows.append([tex(name), str(r['k']), ', '.join(f'{n}{100 * v / sizes.sum():.0f}\\%' for n, v in zip(named, sizes)),
                     f"{st['min_jaccard']:.2f}" + ('' if st['accepted'] else '$^{\\times}$'),
                     f"{seed['mean_ari']:.2f}" + ('' if seed['accepted'] else '$^{\\times}$'),
                     f"{rep['test']['prediction_strength']:.2f}", f"{rep['temporal_test']['prediction_strength']:.2f}",
                     '; '.join(ci(v) for v in hr.values()), '; '.join(ci(v) for v in orr.values())])
    head = ['Analysis', '$K$', 'Cluster shares (train)', 'Bootstrap Jaccard (min)', 'Seed ARI',
            'Prediction strength: test', 'temporal', 'HR 1-year death (temporal)', 'OR readmission (temporal)']
    return table(head, rows, 'lcccccccc', 'Secondary cluster analysis of VIGNETTE\'s topic shares ($T=4$) and its '
                 'sensitivity analyses.', 'tab:clusters_sensitivity',
                 'Primary: Gaussian mixture on the centred log-ratio of $\\theta$, fitted on training patients, $K$ '
                 'chosen by the minimum bootstrap Jaccard (Supplementary Section S1.5). $^{\\times}$ not accepted '
                 '(bootstrap Jaccard: every cluster at least 0.6 and median at least 0.75; seed ARI: mean adjusted Rand '
                 'index across the six training seeds, at least 0.6; prediction strength: at least 0.6). Hazard and '
                 'odds ratios (95\\% CI) against the largest cluster, adjusted for age and sex, in temporal-test '
                 'patients. k-means: the same embedding clustered by k-means. Without goals-of-care and frailty '
                 'tokens: the trained models applied unchanged with these tokens removed from the input.')


def external_names(ref_topics, p_topics, labels):
    # Each reference topic named by its matched primary-model topic (beta cosine on the reference tokens)
    import duckdb
    from eicu_replication import topics_beta
    from topic_harness import match
    tokens = duckdb.sql(f"SELECT token FROM '{ref_topics}'").df().token.tolist()
    cols, cos = match(topics_beta(ref_topics), topics_beta(p_topics, tokens))
    return cols.tolist(), [labels.get(str(c), f'Topic {c}') for c in cols], cos.astype(float).tolist()


def external_table(rep, ref, names, name_cos, order, feas=None, labs=None):
    # feas: feasibility.json of the eICU cohort; labs: (eICU lab names, MIMIC-IV items, agreement of the range rule)
    # Every list in rep is indexed by reference topic; ref compares the reference with the published model
    to_a3 = {r: c for r, c in zip(ref['against_a3_on_shared']['matched_topic'], ref['against_a3_on_shared']['cosine'])}
    cosines = [[to_a3[t] for t in range(len(names))], rep['e1']['cosine'], rep['e3']['cosine']]

    def cos(v):
        return f'\\textbf{{{v:.2f}}}' if v >= 0.7 else f'{v:.2f}'
    rows = []
    for t in order:
        rows.append([tex(names[t])] + [f'{100 * rep[k][s][t]:.0f}\\%' for k, s in
                                       [('e2', 'mean_theta_mimic'), ('e3', 'mean_theta_icu'),
                                        ('e2', 'mean_theta_eicu_applied')]]
                    + [cos(c[t]) for c in cosines] + [num(rep['e2']['pearson_applied_rederived'][t], 2)])
    rows.append(['Topics matched', '', '', ''] + [f'{sum(v >= 0.7 for v in c)}/{len(c)}' for c in cosines] + [''])
    e4 = rep['e4']
    head = ['Topic', 'Share: MIMIC', 'MIMIC ICU', 'eICU', 'Reference vs published', 'eICU refit', 'MIMIC ICU refit',
            'Applied vs refit ($r$)']
    cohort = ''
    if feas:
        gate = 'met' if feas['gate']['feasible'] else 'not met'
        absent = [p for p, v in [('frailty', feas['share_with_token'].get('hfrs:')),
                                 ('goals-of-care', feas['share_with_token'].get('goc:'))] if v == 0]
        cohort = ('eICU cohort: the earliest hospital stay with a dementia code per patient, aged 50 or over (``$>$ 89'' '
                  f"counted as 90), with known sex and discharge status; {feas['patients']:,} patients from "
                  f"{feas['hospitals']} hospitals, tokens from the first ICU stay. Feasibility, fixed before any eICU "
                  'data were read (at least 1,500 patients from 20 hospitals, at least 70\\% of every topic\'s '
                  '$\\beta$ on shared tokens, at least half of the patients with a laboratory and a drug token): '
                  f'{gate}. ')
        if absent:
            cohort += (f"No eICU patient had a {' or '.join(absent)} token, as eICU's problem-list diagnoses contain "
                       'none of these codes. ')
    if labs:
        cohort += (f'Laboratory tests mapped by name and unit ({labs[0]} eICU names to {labs[1]} MIMIC-IV tests); the '
                   f'reference-range rule agreed with MIMIC-IV\'s abnormal flag in {100 * labs[2]:.1f}\\% of results. '
                   'Drugs mapped by RxNorm ingredient and brand names. ')
    return table(head, rows, 'l' + 'c' * 7, 'External replication of the structured-data topics in eICU-CRD.',
                 'tab:external',
                 'Reference: the structured-data model (A3, $T=4$) refitted on MIMIC-IV training patients with the '
                 f"{ref['vocabulary']} tokens that can be derived in both databases. Share: mean topic share from the "
                 'reference model applied unchanged (MIMIC: all patients; MIMIC ICU: patients with an ICU stay in the '
                 'index admission; eICU: patients with at least one shared token, fewer than 10 excluded). '
                 'Cosine columns: matched $\\beta$ cosine with the reference, bold if at least 0.7. Reference vs '
                 'published: the reference against A3 on the shared tokens. eICU refit: refitted on eICU '
                 f"({'accepted' if rep['e1']['accepted'] else 'not accepted'}; acceptance needs at least 80\\% of "
                 'topics matched), trained on a random 90\\% of eICU patients with early stopping on the other 10\\%. '
                 f"MIMIC ICU refit: refitted on the {rep['e3']['icu_patients']:,} MIMIC ICU patients. "
                 '$r$: Pearson correlation in eICU between the applied topic share and that of the matched eICU-refit '
                 f"topic. In-hospital death in eICU ({e4['deaths']} deaths; weak evidence, since diagnoses are coded "
                 f"over the whole stay): AUROC {ci(e4['auroc_with_topics'])} with topic shares and age and sex, "
                 f"{ci(e4['auroc_age_sex'])} with age and sex only, gain {ci(e4['gain'])} "
                 '(95\\% paired bootstrap intervals); models fitted on MIMIC development patients. '
                 f"Expected/observed deaths {e4['calibration_with_topics']['expected_observed']:.2f} with topics "
                 f"(calibration slope {e4['calibration_with_topics']['slope']:.2f}) and "
                 f"{e4['calibration_age_sex']['expected_observed']:.2f} with age and sex only. Topics are named after "
                 f'the matched topic of VIGNETTE ($\\beta$ cosine {min(name_cos):.2f}--{max(name_cos):.2f} '
                 'on the shared tokens); their shares differ from those of VIGNETTE because the models differ. '
                 + cohort.rstrip())


def grid_table(grid):
    # Each encoder's selected setting is used by every model with that encoder (VIGNETTE's by A3, A4 and A5)
    names = {'ff': 'A1: feed-forward', 'gat': 'VIGNETTE (also A3, A4, A5)', 'gat_residual': 'A6: skip connections',
             'gat_knowledge': 'A2: knowledge edges',
             'gat_knowledge_residual': 'A2r: knowledge edges, skip connections (post hoc)'}
    rows = []
    for e, g in grid.items():
        sel = g['selected']
        best = next(r for r in g['runs'] if all(r[k] == v for k, v in sel.items()))
        adm = sum(r['admissible'] for r in g['runs'])
        rows.append([tex(names.get(e, e)), f"{sel['lr']:g}", f"{sel['dropout']:g}", f"{sel['mask_rate']:g}",
                     f"{sel['theta_dropout']:g}", num(best['val_completion']), str(best['best_epoch']),
                     f"{adm}/{len(g['runs'])}"])
    head = ['Model', 'Learning rate', 'Dropout', 'Mask rate', '$\\theta$ dropout', 'Completion', 'Best epoch',
            'Admissible']
    return table(head, rows, 'lccccccc', 'Hyperparameters selected by validation document completion ($T=8$, seed 0).',
                 'tab:grid', 'Completion: mean log-probability per hidden token, with 20\\% of each validation patient\'s tokens '
                 'hidden (higher is better). Admissible: grid points meeting the admissibility rule.')


def z_range(b):
    # Lab tokens name the upper edge of their z-score bin (cohort/build_cohort.py)
    if b == '>10':
        return 'z > 10'
    i = LAB_BINS.index(float(b))
    return f'z < {b}' if i == 0 else f'z {LAB_BINS[i - 1]:g} to {float(b):g}'


def pretty(token, label, overrides, width=36):
    if token in overrides:
        return overrides[token]
    label = re.sub(r' \(note\)', '', label)
    label = re.sub(r' \(\w+\) z-bin \((>?-?[\d.]+)\)', lambda m: f' ({z_range(m.group(1))})', label)
    return label if len(label) <= width else label[:width - 1].rstrip(' ,') + '…'


def topic_figure(r, labels, overrides, path, n=15):
    # n: features per topic, the 15 the clinicians reviewed
    order = topic_order(r)
    fig, axes = plt.subplots(2, 2, figsize=(178 / 25.4, 1.6 + 0.26 * n))
    lifts = [tok['lift'] for t in order for tok in r['coherence']['topics'][str(t)]['tokens'][:n]]
    lo, hi = 1, max(lifts) * 1.3
    for ax, t in zip(axes.ravel(), order):
        # Top features by the harness's relevance ranking, drawn in order of lift
        toks = sorted(r['coherence']['topics'][str(t)]['tokens'][:n], key=lambda tok: tok['lift'])
        y = np.arange(len(toks))
        colors = [COLORS[GROUPS[tok['token'].split(':')[0]]] for tok in toks]
        ax.barh(y, [tok['lift'] - lo for tok in toks], left=lo, height=0.7, color=colors, edgecolor='white', linewidth=0.8)
        ax.set_yticks(y, [pretty(tok['token'], tok['label'], overrides) for tok in toks], fontsize=6.5, color=INK)
        ax.set_xscale('log')
        ax.set_xlim(lo, hi)
        ax.set_xticks([1, 2, 5, 10, 20], ['1', '2', '5', '10', '20'], fontsize=6.5, color=MUTED)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.tick_params(axis='y', length=0)
        ax.tick_params(axis='x', colors=MUTED, length=3)
        ax.grid(axis='x', color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ['top', 'right', 'left']:
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(GRID)
        # Placeholder that reserves the title's space; the title is drawn after layout (below)
        ax.set_title(' ', fontsize=7.5)
    fig.supxlabel('Lift: probability in the topic / overall frequency (log scale)', fontsize=7, color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
    fig.legend(handles, list(COLORS), loc='upper center', ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.2)
    # Titles start at the left edge of the feature labels, so long titles fit within the figure
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    for ax, t in zip(axes.ravel(), order):
        left = min(lab.get_window_extent(renderer).x0 for lab in ax.get_yticklabels())
        x, y = to_fig.transform((left, ax.get_window_extent(renderer).y1))
        fig.text(x, y + 0.012, f"{labels.get(str(t), f'Topic {t}')} ({100 * r['mean_theta_dev'][t]:.0f}%)",
                 fontsize=7.5, color=INK, fontweight='bold', va='bottom')
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Write step-4 result tables and the topic figure')
    parser.add_argument('--step4_dir', type=str, required=True,
                        help='holds reports/<key>.json for every row of ROWS, comparison.json and runs/grid/prodlda/')
    parser.add_argument('--labels', type=str, help='JSON: {"topics": {"0": "label", ...}, "tokens": {token: label}, '
                        '"clusters": {"0": "label", ...}}')
    parser.add_argument('--eicu_dir', type=str, help='holds replication.json and reference.json of the eICU replication')
    parser.add_argument('--baseline', action='append', default=[],
                        help='NAME=report.json of a clustering baseline (harness report); repeatable')
    parser.add_argument('--summary', type=str, help='summary.json of the cohort build (aggregates), for the cohort table')
    parser.add_argument('--out_dir', type=str, required=True)
    args = parser.parse_args(argv)
    reports = {}
    for key in ROWS:
        with open(os.path.join(args.step4_dir, 'reports', f'{key}.json')) as f:
            reports[key] = json.load(f)
    with open(os.path.join(args.step4_dir, 'comparison.json')) as f:
        comp = json.load(f)
    with open(os.path.join(args.step4_dir, 'runs', 'grid', 'prodlda', 'grid_summary.json')) as f:
        grid = json.load(f)
    labels = {}
    if args.labels:
        with open(args.labels) as f:
            labels = json.load(f)
    no_t = {}
    for key in NO_T:
        path = os.path.join(args.step4_dir, 'reports', f'{key}.json')
        if os.path.exists(path):
            with open(path) as f:
                no_t[key] = json.load(f)
    os.makedirs(args.out_dir, exist_ok=True)
    p, keys = reports['P'], list(ROWS)
    tables = {
        'tab_tselect.tex': t_selection_table({**reports, **no_t}),
        'tab_robustness.tex': robustness_table(reports),
        'tab_death.tex': outcomes_table(comp, keys, 'death_1y', '1-year mortality.', 'tab:death'),
        'tab_readmission.tex': outcomes_table(comp, keys, 'readmit_30d', '30-day readmission (hospital survivors).',
                                              'tab:readmission'),
        'tab_inhospital.tex': outcomes_table(comp, keys, 'in_hospital_death',
                                             'In-hospital death (weak evidence: diagnoses are coded over the whole stay).',
                                             'tab:inhospital'),
        'tab_compare.tex': comparison_table(comp, keys),
        'tab_discrimination.tex': discrimination_table(comp, keys),
        'tab_auprc.tex': auprc_table(comp, keys),
        'tab_coefficients.tex': coefficients_table(p, labels.get('topics', {})),
        'tab_topics.tex': topics_table(p, labels.get('topics', {})),
        'tab_grid.tex': grid_table(grid),
        'tab_methods.tex': methods_table({**reports, **no_t}, comp),
    }
    if args.summary:
        with open(args.summary) as f:
            tables['tab_cohort.tex'] = cohort_table(json.load(f))
    if args.baseline:
        baselines = []
        for item in args.baseline:
            name, path = item.split('=', 1)
            with open(path) as f:
                baselines.append((name, json.load(f)))
        tables['tab_cluster_baselines.tex'] = cluster_baselines_table(baselines)
    spec_path = os.path.join(args.step4_dir, 'specificity_T4.json')
    if os.path.exists(spec_path):
        topics = labels.get('topics', {})
        order = topic_order(p)
        names = [tex(topics.get(str(t), f'Topic {t}')) for t in range(len(order))]
        with open(spec_path) as f:
            s4 = json.load(f)
        tables['tab_specificity.tex'] = specificity_table(
            s4, names, order, 'Dementia specificity of VIGNETTE ($T=4$): effect sizes.', 'tab:specificity')
        first_path = os.path.join(args.step4_dir, 'specificity_T4_first.json')
        s_first = None
        if os.path.exists(first_path):
            with open(first_path) as f:
                s_first = json.load(f)
        tables['tab_specificity_main.tex'] = specificity_main_table(s4, names, order, s_first)
        tables['tab_persistence.tex'] = persistence_table(s4['B_persistence'], names, order)
        tables['tab_characteristics.tex'] = characteristics_table(s4['C_characteristics'], names, order)
        for file, caption, label, t8 in [
                ('specificity_T4_first.json', 'Sensitivity analysis: comparison patients indexed at their first '
                 'eligible admission (VIGNETTE, $T=4$).', 'tab:specificity_first', False),
                ('specificity_T8.json', 'Sensitivity analysis: VIGNETTE at $T=8$. Topics are named by their closest $T=4$ '
                 'topic ($\\beta$ cosine).', 'tab:specificity_t8', True)]:
            path = os.path.join(args.step4_dir, file)
            if not os.path.exists(path):
                continue
            with open(path) as f:
                s = json.load(f)
            n, o = t8_names(args.step4_dir, topics) if t8 else (names, order)
            tables[f"tab_{file[:-5]}.tex"] = specificity_table(s, n, o, caption, label)
    pv_path = os.path.join(args.step4_dir, 'prognostic_value.json')
    if os.path.exists(pv_path):
        with open(pv_path) as f:
            pv = json.load(f)
        tables['tab_prognostic.tex'] = prognostic_table(pv)
        tables['tab_prognostic_compare.tex'] = prognostic_compare_table(pv)
        tables['tab_prognostic_main.tex'] = prognostic_main_table(pv, comp)
        if 'calibration' in pv['primary']:
            tables['tab_calibration.tex'] = calibration_table(pv)
            calibration_figure(pv, os.path.join(args.out_dir, 'fig_calibration.pdf'))
    sec_path = os.path.join(args.step4_dir, 'secondary', 'report_P_T4.json')
    if os.path.exists(sec_path):
        with open(sec_path) as f:
            primary = json.load(f)
        tables['tab_clusters.tex'] = cluster_table(primary, labels.get('clusters', {}))
        sens = [('Primary: Gaussian mixture', primary)]
        for file, name in [('report_P_T4_kmeans.json', 'k-means'),
                           ('report_P_T4_no_goc_hfrs.json', 'Without goals-of-care and frailty tokens')]:
            path = os.path.join(args.step4_dir, 'secondary', file)
            if os.path.exists(path):
                with open(path) as f:
                    sens.append((name, json.load(f)))
        if len(sens) > 1:
            tables['tab_clusters_sensitivity.tex'] = cluster_sensitivity_table(sens, labels.get('clusters', {}))
    if args.eicu_dir:
        with open(os.path.join(args.eicu_dir, 'replication.json')) as f:
            rep = json.load(f)
        with open(os.path.join(args.eicu_dir, 'reference.json')) as f:
            ref = json.load(f)
        matched, names, name_cos = external_names(os.path.join(args.eicu_dir, 'reference', 'run', 'topics.parquet'),
                                         os.path.join(args.step4_dir, 'runs', 'P', 'T4', 'seed0', 'topics.parquet'),
                                         labels.get('topics', {}))
        p_order = topic_order(p)
        order = sorted(range(len(matched)), key=lambda t: p_order.index(matched[t]))
        feas, labs = None, None
        feas_path = os.path.join(args.eicu_dir, 'feasibility.json')
        if os.path.exists(feas_path):
            with open(feas_path) as f:
                feas = json.load(f)
        lab_path = os.path.join(args.eicu_dir, 'lab_reference.csv')
        if os.path.exists(lab_path):
            import pandas as pd
            from eicu_cohort import EICU_LABS
            lr = pd.read_csv(lab_path)
            labs = (len(EICU_LABS), len(lr), float((lr.agreement * lr.n_rows).sum() / lr.n_rows.sum()))
        tables['tab_external.tex'] = external_table(rep, ref, names, name_cos, order, feas, labs)
    for name, text in tables.items():
        with open(os.path.join(args.out_dir, name), 'w') as f:
            f.write(text)
    topic_figure(p, labels.get('topics', {}), labels.get('tokens', {}), os.path.join(args.out_dir, 'fig_topics.pdf'))
    print(f"{len(tables)} tables and fig_topics.pdf written to {args.out_dir}")


if __name__ == '__main__':
    main()
