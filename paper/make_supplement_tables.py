"""Build the supplement's data tables (paper/supplement-tables/*.tex) from the saved outputs.

Reads outputs/tables/*.csv only: no data, no refits, and the test set is not reopened. Groups with fewer
than 30 students are left out. Run from anywhere:  .venv/bin/python paper/make_supplement_tables.py
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent  # research-m-ca1/paper
T = HERE.parent / 'outputs' / 'tables'
OUT = HERE / 'supplement-tables'
OUT.mkdir(exist_ok=True)
MIN_N = 30


def rd(name, **kw):
    return pd.read_csv(T / name, keep_default_na=False, na_values=[''], **kw)


def num(x, nd=3, sign=False):
    """Number with a real minus sign; '+' on request."""
    if pd.isna(x):
        return '--'
    if abs(round(float(x), nd)) == 0:
        return f'{0.0:.{nd}f}'
    s = f'{x:+.{nd}f}' if sign else f'{x:.{nd}f}'
    if s.startswith('-'):
        s = '$-$' + s[1:]
    return s


def ci(lo, hi, nd=3):
    return f'[{num(lo, nd, True)}, {num(hi, nd, True)}]'


def pct(x, nd=1):
    return num(x, nd)


def esc(s):
    return (str(s).replace('&', r'\&').replace('%', r'\%').replace('_', r'\_')
            .replace('<', r'$<$').replace('>', r'$>$').replace('#', r'\#'))


def clean_group(s):
    return {'Girls/other': 'Girls',
            "Can't afford leisure activities": 'Cannot afford leisure activities'}.get(s, s)


def clean_comp(s):
    return {
        'Boys vs girls/other': 'Boys vs girls',
        'Boys vs Girls/other': 'Boys vs girls',
        'Lowest vs highest SES quarter': 'Lowest vs highest SES',
        'Q1 (lowest) vs Q4 (highest)': 'Lowest vs highest SES',
        'Second-generation vs native': 'Second-generation vs native',
        'Second-generation vs Native': 'Second-generation vs native',
        'First-generation vs native': 'First-generation vs native',
        'First-generation vs Native': 'First-generation vs native',
        'Other home language vs English': 'Another language vs English',
        'Another language vs English': 'Another language vs English',
        "Can't afford leisure vs others": 'Cannot afford leisure vs others',
        "Can't afford leisure activities vs Other students": 'Cannot afford leisure vs others',
    }.get(s, s)


def band(s):
    return {'None': 'None', '<1h': '$<$1 h', '1-3h': '1--3 h', '3-5h': '3--5 h',
            '5-7h': '5--7 h', '7h+': '7+ h', '5h+': '5+ h'}.get(s, s)


def table(name, caption, label, colspec, header, rows, note=None, size=r'\small', sep=None, rowsep=None):
    end = rf' \\[{rowsep}]' if rowsep else r' \\'
    body = '\n'.join(' & '.join(r) + (end if i < len(rows) - 1 else r' \\')
                     if not r[0].startswith(r'\midrule') else r'\midrule'
                     for i, r in enumerate(rows))
    env = 'tabularx' if 'X' in colspec else 'tabular'
    width = '{\\textwidth}' if env == 'tabularx' else ''
    tex = [r'\begin{table}[htbp]', r'\centering', size] + ([rf'\setlength{{\tabcolsep}}{{{sep}}}'] if sep else []) + [
           rf'\caption{{{caption}}}\label{{{label}}}',
           rf'\begin{{{env}}}{width}{{{colspec}}}', r'\toprule', header + r' \\', r'\midrule',
           body, r'\bottomrule', rf'\end{{{env}}}']
    if note:
        tex.append(rf'\par\smallskip\parbox{{\linewidth}}{{\footnotesize {note}}}')
    tex.append(r'\end{table}')
    (OUT / f'{name}.tex').write_text('\n'.join(tex) + '\n')


MID = [r'\midrule']

# ---------------------------------------------------------------- S-C missing data
d = rd('evidence_missing_data_train.csv')
rows = [[esc(r['strategy']), esc(r['students scored']), num(r['AUC, complete students']),
         num(r['AUC, incomplete students']), num(r['AUC, everyone'])] for _, r in d.iterrows()]
table('sc_strategies', 'Four missing-data strategies, set A, five school folds (training students, weighted).',
      'tab:s-missing', 'lrrrr', 'Strategy and model & Scored & AUC, complete & AUC, with gaps & AUC, all',
      rows, note='Complete students answered every set A question. Complete cases score only them. '
      'Source: notebook 07, section 5.')

d = rd('xai_skipped_answers_train.csv')
rows = []
for v, g in d.groupby('variable', sort=False):
    for _, r in g.iterrows():
        rows.append([esc(v) if r['handling'] == 'fill + flag' else '', esc(r['handling'])]
                    + [num(r[b], 3, True) for b in ['None', '<1h', '3-5h', '5-7h', '7h+']])
table('sc_skipped', 'EBM curve for each social media item under three ways of handling skipped answers '
      '(log-odds, relative to 1--3 hours; training students).', 'tab:s-skipped', 'llrrrrr',
      r'Item & Skipped answers & None & $<$1 h & 3--5 h & 5--7 h & 7+ h', rows, size=r'\footnotesize',
      note='Fill + flag is the main strategy. Against it, no point from $<$1 hour to 7+ hours moves by more '
      'than 0.033, and ``None'' by no more than 0.047. Source: notebook 05, section 4.1.')

# ---------------------------------------------------------------- S-D flag share
d = rd('evidence_flag_share_train.csv')
rows = [[esc(r['flag share']), num(r['threshold'], 3), pct(r['TPR girls']), pct(r['TPR boys']),
         num(r['boys minus girls'], 1, True), pct(r['TPR SES Q1']), pct(r['TPR SES Q4']),
         num(r['Q1 minus Q4'], 1, True)] for _, r in d.iterrows()]
table('sd_flagshare', 'True positive rate (TPR, \\%) by gender and SES quarter at four flag shares '
      '(EBM, set A, training students, out-of-fold).', 'tab:s-flagshare', 'lrrrrrrr',
      r'Flagged & Threshold & Girls & Boys & Gap (pp) & Q1 & Q4 & Gap (pp)', rows,
      note='Q1 = lowest SES quarter, Q4 = highest. Source: notebook 07, section 9.3.')

# ---------------------------------------------------------------- S-E selection check
d = rd('evidence_selection_train.csv')
rows = [[esc(r['rule']), num(r['as decided']), num(r['chosen inside each fold']), num(r['change'], 4, True),
         f"{num(r['worst_fold'], 4, True)} to {num(r['best_fold'], 4, True)}"] for _, r in d.iterrows()]
table('se_selection', 'Selection check: feature sets chosen with all training students in view against sets '
      'chosen again inside each fold (AUC, five school folds).', 'tab:s-selection',
      '>{\\raggedright\\arraybackslash}Xrrrr', 'Rule & As decided & Inside folds & Change & Fold range', rows,
      note='Source: notebook 07, section 6.1.')

d = rd('all_countries_school_vs_student_folds_train.csv')
rows = []
for col, lab in [('logistic_change', 'Logistic regression'), ('boosting_change', 'Gradient boosting')]:
    x = d[col]
    rows.append([lab, num(x.mean(), 4, True), num(x.median(), 4, True), num(x.min(), 4, True),
                 num(x.max(), 4, True), f'{(x > 0).sum()} of {len(x)}'])
table('se_folds', 'Student folds minus school folds, AUC, in the 34 countries with school IDs '
      '(set A, training students).', 'tab:s-folds', 'lrrrrr',
      'Model & Mean & Median & Lowest & Highest & Higher with student folds', rows,
      note='Source: notebook 09, section 1.1.')

run = json.loads((T / 'final_test_run.json').read_text())

# ---------------------------------------------------------------- S-F blocks
d = rd('evidence_blocks_train.csv')
rows = [[esc(r['block added to the core']), str(r['variables']), num(r['change'], 4, True),
         f"{num(r['worst_fold'], 4, True)} to {num(r['best_fold'], 4, True)}", esc(r['folds_better'])]
        for _, r in d.iterrows()]
table('sf_blocks', 'AUC added by each block of candidate variables when added to the core '
      '(gradient boosting, five school folds, training students).', 'tab:s-blocks',
      '>{\\raggedright\\arraybackslash}Xrrrr', 'Block & Variables & Change & Fold range & Folds better', rows,
      note='Source: notebook 07, section 6.')

# ---------------------------------------------------------------- S-G all models
d = rd('tabpfn_comparison_train.csv')
order = ['Logistic regression', 'Random forest', 'Gradient boosting', 'EBM', 'Neural network',
         'Neural network (unweighted)', 'TabPFN v2', 'TabPFN 3.5']
sets = ['Core', 'Core + social media time (set A)', 'Extended (set B)']
rows = []
for m in order:
    r = [esc(m)]
    for s in sets:
        x = d[(d.model == m) & (d.feature_set == s)].iloc[0]
        r += [f"{num(x['auc'])} ({num(x['auc_fold_sd'])})", num(x['pr_auc']), num(x['brier'])]
    rows.append(r)
table('sg_models', 'Every model on each feature set: AUC (fold standard deviation), PR-AUC and Brier score '
      '(five school folds, training students, weighted scoring).', 'tab:s-models', 'lrrrrrrrrr',
      r' & \multicolumn{3}{c}{Core} & \multicolumn{3}{c}{Set A} & \multicolumn{3}{c}{Set B} \\'
      r' \cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}'
      r'Model & AUC & PR-AUC & Brier & AUC & PR-AUC & Brier & AUC & PR-AUC & Brier', rows,
      size=r'\scriptsize', sep='2.5pt',
      note='The first four models are the RQ1 models. The neural network is fitted with the weights scaled '
      'to average 1; its unweighted fit is kept for comparison. TabPFN is untuned and fitted without the '
      'weights. Sources: notebooks 04 and 04b.')

d = rd('evidence_model_screening_train.csv')
rows = [[esc(r['model']), num(r['AUC']), num(r['fold sd']), 'Yes' if r['survey weights in fit'] else 'No',
         'Yes' if r['in RQ1'] else 'No'] for _, r in d.iterrows()]
table('sg_screening', 'Screening of seven model families on set A (AUC, five school folds).',
      'tab:s-screening', 'lrrcc', 'Model & AUC & Fold SD & Weights in fit & In RQ1', rows,
      note='Source: notebook 07, section 8.1.')

d = rd('tabpfn_paired_train.csv')
lab = {'Core': 'Core', 'Core + social media time (set A)': 'Set A', 'Extended (set B)': 'Set B'}
rows = [[lab[r['feature_set']], esc(r['model']), esc(r['comparison']), num(r['auc_difference'], 4, True),
         f"{num(r['worst_fold'], 4, True)} to {num(r['best_fold'], 4, True)}", f"{r['folds_better']}/5"]
        for _, r in d.iterrows()]
table('sg_tabpfn', 'TabPFN against the RQ1 models, paired on the same folds (AUC difference).',
      'tab:s-tabpfn', 'll>{\\raggedright\\arraybackslash}Xrrr',
      'Set & Model & Comparison & Difference & Fold range & Folds higher', rows, size=r'\footnotesize',
      note='Source: notebook 04b.')

# ---------------------------------------------------------------- S-H reverse direction
d = rd('reverse_auc.csv')
rows = [[r['day'].capitalize(), esc(r['predicting']), esc(r['added']), f"{r['students']:,}", num(r['auc_core']),
         num(r['change'], 4, True), f"{num(r['worst_fold'], 4, True)} to {num(r['best_fold'], 4, True)}",
         f"{r['folds_better']}/5"] for _, r in d.iterrows()]
table('sh_auc', 'Both directions: AUC added to the core by low life satisfaction (predicting heavy browsing) '
      'and by heavy browsing (predicting low life satisfaction).', 'tab:s-reverse', 'lllrrrrr',
      'Day & Predicting & Added & Students & Base AUC & Change & Fold range & Folds', rows,
      size=r'\scriptsize', note='Heavy browsing = 5+ hours of social media browsing. Source: notebook 03b.')

d = rd('reverse_odds.csv')
rows = [[r['day'].capitalize(), band(r['heavy']), esc(r['model']),
         f"{num(r['forward_odds_ratio'], 2)} {ci(r['forward_ci_low'], r['forward_ci_high'], 2)}",
         f"{num(r['reverse_odds_ratio'], 2)} {ci(r['reverse_ci_low'], r['reverse_ci_high'], 2)}"]
        for _, r in d.iterrows()]
rows = [[c.replace('+', '') if i >= 3 else c for i, c in enumerate(r)] for r in rows]
table('sh_odds', 'Odds ratios for heavy browsing and low life satisfaction in each direction, unadjusted and '
      'adjusted, with 95\\% intervals.', 'tab:s-reverse-odds', 'lllrr',
      'Day & Heavy & Adjusted for & Forward & Reverse', rows, size=r'\footnotesize',
      note='Unadjusted, the two directions give the same odds ratio, a property of the odds ratio. With '
      'adjustment they differ by at most 0.16. Source: notebook 03b.')

# ---------------------------------------------------------------- S-I explainability
d = rd('xai_importance_train.csv').rename(columns={'Unnamed: 0': 'feature'})
rows = [[esc(r['feature']), num(r['EBM']), str(int(r['EBM rank'])), num(r['Gradient boosting (SHAP)']),
         str(int(r['SHAP rank']))] for _, r in d.iterrows()]
table('si_importance', 'Importance of the 16 set A features: EBM term importance and mean absolute SHAP value '
      'for gradient boosting, with ranks (training students).', 'tab:s-importance', 'lrrrr',
      'Feature & EBM & Rank & SHAP & Rank', rows,
      note='Rank agreement 0.86. Ties in the SHAP ranks are features gradient boosting does not use. '
      'Source: notebook 05, section 2.')

d = rd('xai_risk_by_band_train.csv')
rows = []
for v, g in d.groupby('variable', sort=False):
    for _, r in g.iterrows():
        rows.append([esc(v) if r['band'] == 'None' else '', band(r['band']), pct(r['observed %']),
                     pct(r['model, this item set %']), pct(r['model, all four items set %'])])
table('si_risk', 'Low life satisfaction (\\%) by browsing band: observed, and the EBM\'s average prediction '
      'with this item set to the band, or with all four social media items set to it.', 'tab:s-risk',
      'llrrr', r'Item & Band & Observed & Model, this item & Model, all four', rows,
      note='Training students, weighted. Source: notebook 05, section 3.')

d = rd('xai_gender_train.csv')
rows = []
for v, g in d.groupby('variable', sort=False):
    gg = g.pivot_table(index='band', columns='gender', values=['observed %', 'model %', 'students'],
                       aggfunc='first').reindex(['None', '<1h', '1-3h', '3-5h', '5-7h', '7h+'])
    for b, r in gg.iterrows():
        rows.append([esc(v) if b == 'None' else '', band(b),
                     pct(r[('observed %', 'Girls/other')]), pct(r[('model %', 'Girls/other')]),
                     f"{int(r[('students', 'Girls/other')]):,}",
                     pct(r[('observed %', 'Boys')]), pct(r[('model %', 'Boys')]), f"{int(r[('students', 'Boys')]):,}"])
table('si_gender', 'Low life satisfaction (\\%) by browsing band and gender: observed, the EBM with shared '
      'curves, and students per cell.', 'tab:s-gender', 'llrrrrrr',
      r'Item & Band & \multicolumn{3}{c}{Girls} & \multicolumn{3}{c}{Boys} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}'
      r' & & Observed & Model & Students & Observed & Model & Students', rows, size=r'\footnotesize',
      note='Training students, weighted. Cells with fewer than 100 students carry wide uncertainty. '
      'Source: notebook 05, section 5.')

d = rd('xai_stability_train.csv')
rows = []
for v, g in d.groupby('variable', sort=False):
    g = g.set_index('band')
    rows.append([esc(v)] + [ci(g.loc[b, 'lowest'], g.loc[b, 'highest'], 2)
                            for b in ['None', '<1h', '1-3h', '3-5h', '5-7h', '7h+']])
table('si_stability', 'Range of each social media curve point across five EBM refits '
      '(log-odds, [lowest, highest]).', 'tab:s-stability', 'lrrrrrr',
      r'Item & None & $<$1 h & 1--3 h & 3--5 h & 5--7 h & 7+ h', rows, size=r'\scriptsize', sep='2pt',
      note='Source: notebook 05, section 2.')

# ---------------------------------------------------------------- S-J fairness
def by_group(name, label, caption, src):
    d = rd(name)
    d = d[(d['group'] != 'Missing') & (d['students'] >= MIN_N)]
    rows = []
    for gname, g in d.groupby('grouping', sort=False):
        for _, r in g.iterrows():
            rows.append([esc(gname) if r.name == g.index[0] else '', esc(clean_group(r['group'])), f"{r['students']:,}",
                         pct(r['low LS %']), pct(r['mean predicted %']), num(r['AUC']), pct(r['Flagged %']),
                         pct(r['TPR %']), pct(r['FPR %']), pct(r['PPV %'])])
    table(label, caption, f'tab:s-{label}', 'llrrrrrrrr',
          'Grouping & Group & Students & LLS & Predicted & AUC & Flagged & TPR & FPR & PPV', rows,
          size=r'\scriptsize', note='Percentages, weighted. Groups with fewer than 30 students and '
          f'missing answers are not shown. Source: {src}.')


by_group('fairness_by_group_ebm_set_a_top16_train.csv', 'sj_train',
         'Fairness by group, training students (EBM, set A, top 16\\% flagged, out-of-fold).', 'notebook 06')
by_group('final_test_fairness_by_group.csv', 'sj_test',
         'Fairness by group, test students (EBM, set A, top 16\\% of test students flagged).', 'notebook 10')

GAP_COLS = r'>{\raggedright\arraybackslash}p{2.05cm}rrrrrrr'


def stack_cell(val, sub):
    return rf'\begin{{tabular}}[t]{{@{{}}r@{{}}}}{val}\\[1pt]{{{sub}}}\end{{tabular}}'


d = rd('fairness_summary_ebm_set_a_top16_train.csv').rename(columns={'Unnamed: 0': 'comparison'})
rows = []
for _, r in d.iterrows():
    cells = [esc(clean_comp(r['comparison']))]
    for c in d.columns[1:]:
        s = esc(r[c]).replace('+0.000', '0.000').replace('-0.000', '0.000').replace('-', '$-$')
        if ' [' in s:
            v, sub = s.split(' [', 1)
            cells.append(stack_cell(v, '[' + sub))
        elif ' (p' in s:
            v, sub = s.split(' (p', 1)
            cells.append(stack_cell(v, '(p' + sub))
        else:
            cells.append(s)
    rows.append(cells)
table('sj_gaps_train', 'Gaps between groups with 95\\% intervals, training students (EBM, set A, top 16\\% '
      'flagged). Rates in percentage points.', 'tab:s-gaps-train',
      GAP_COLS,
      'Comparison & AUC & ABROCA (p) & Flagged & TPR & FPR & PPV & Calibration', rows, size=r'\scriptsize', sep='2.5pt', rowsep='3pt',
      note='Intervals from resampling schools. ABROCA p from permutation. Calibration = mean predicted minus '
      'observed. Source: notebook 06.')

g = rd('final_test_fairness_gaps.csv')
a = rd('final_test_abroca.csv')
rows = []
for comp, gg in g.groupby('comparison', sort=False):
    gg = gg.set_index('metric')
    ab = a.set_index('comparison').loc[comp]
    cells = [esc(clean_comp(comp))]
    for m in ['AUC', 'Flagged', 'TPR', 'FPR', 'PPV', 'Calibration']:
        k = 1 if m == 'AUC' else 100
        nd = 3 if m == 'AUC' else 1
        cells.append(stack_cell(num(gg.loc[m, 'gap'] * k, nd, True),
                                ci(gg.loc[m, 'ci_low'] * k, gg.loc[m, 'ci_high'] * k, nd)))
    cells.insert(2, num(ab['ABROCA']))
    rows.append(cells)
table('sj_gaps_test', 'Gaps between groups with 95\\% intervals, test students (EBM, set A, top 16\\% flagged). '
      'Rates in percentage points.', 'tab:s-gaps-test', GAP_COLS,
      'Comparison & AUC & ABROCA & Flagged & TPR & FPR & PPV & Calibration', rows, size=r'\scriptsize', sep='2.5pt', rowsep='3pt',
      note='Intervals from resampling the 34 test schools. No test ABROCA is larger than chance (permutation '
      'p 0.17--0.97). The material-deprivation row has $n = 20$ test students who cannot afford leisure '
      'activities and carries wide uncertainty. Source: notebook 10.')

d = rd('fairness_suppression_top16_train.csv')
d = d[d.metric.isin(['AUC', 'TPR'])]
rows = []
for (m, comp), gg in d.groupby(['model', 'comparison'], sort=False):
    gg = gg.set_index('metric')
    rows.append([esc(m) if comp.startswith('Boys') else '', esc(clean_comp(comp)),
                 num(gg.loc['AUC', 'gap before'], 3, True), num(gg.loc['AUC', 'gap after'], 3, True),
                 num(gg.loc['TPR', 'gap before'], 1, True), num(gg.loc['TPR', 'gap after'], 1, True),
                 f"{num(gg.loc['TPR', 'change'], 1, True)} {ci(gg.loc['TPR', 'ci_low'], gg.loc['TPR', 'ci_high'], 1)}"])
table('sj_setc', 'Leaving out the protected answers (set C against set A): AUC and TPR gaps before and after '
      '(training students, quick settings).', 'tab:s-setc', 'llrrrrr',
      r'Model & Comparison & \multicolumn{2}{c}{AUC gap} & \multicolumn{2}{c}{TPR gap (pp)} & TPR change \\'
      r' \cmidrule(lr){3-4}\cmidrule(lr){5-6} & & Set A & Set C & Set A & Set C & [95\% interval]', rows,
      size=r'\scriptsize', note='Source: notebook 06, section 8.')

d = rd('fairness_gender_slices_train.csv')
rows = []
for s, gg in d.groupby('features', sort=False):
    for _, r in gg.iterrows():
        rows.append([s if r.name == gg.index[0] else '', esc(r['model']), num(r['AUC all']),
                     num(r['AUC girls/other']), num(r['AUC boys']), num(r['ABROCA']),
                     num(r['chance (95th pct)']), num(r['TPR gap, points'], 1, True)])
    rows.append(MID)
rows = rows[:-1]
table('sj_models', 'The gender gap across models and feature sets (training students, out-of-fold, top 16\\% '
      'flagged).', 'tab:s-gender-models', 'llrrrrrr',
      'Set & Model & AUC & AUC girls & AUC boys & ABROCA & Chance (95th) & TPR gap (pp)', rows,
      size=r'\scriptsize', note='Chance = 95th percentile of ABROCA under permutation. Source: notebook 06b.')

d = rd('fairness_gender_blocks_quick_train.csv')
rows = []
for _, r in d.iterrows():
    first = r['features'] == 'Set A'
    rows.append([esc(r['model']) if first else '', esc(r['features']), num(r['AUC all']), num(r['AUC gap'], 3, True),
                 num(r['ABROCA']), num(r['TPR gap, points'], 1, True),
                 '' if first else ci(r['AUC gap change low'], r['AUC gap change high'])])
table('sj_blocks', 'Each set B block added to set A on its own: the gender gap (training students, quick '
      'settings).', 'tab:s-gender-blocks', 'llrrrrr',
      'Model & Features & AUC & AUC gap & ABROCA & TPR gap (pp) & AUC gap change [95\\%]', rows,
      size=r'\scriptsize', note='Source: notebook 06b, section 4.')

d = rd('fairness_gender_threshold_rules_set_a_train.csv')
rows = [[esc(r['rule']), pct(r['Flagged %']), pct(r['TPR boys %']), pct(r['TPR girls/other %']),
         f"{num(r['TPR gap, points'], 1, True)} {ci(r['TPR gap low'], r['TPR gap high'], 1)}",
         num(r['FPR gap, points'], 1, True), pct(r['flag decided by gender %'])] for _, r in d.iterrows()]
table('sj_rules', 'Three threshold rules for the gender gap, thresholds set on the other four school folds '
      '(EBM, set A, training students).', 'tab:s-rules', 'lrrrrrr',
      'Rule & Flagged & TPR boys & TPR girls & TPR gap (pp) [95\\%] & FPR gap & Decided by gender', rows,
      size=r'\scriptsize', note='Percentages. ``Decided by gender'' = students whose flag differs from the '
      'common threshold. Source: notebook 06c.')

d = rd('fairness_gender_threshold_knock_on_train.csv')
rows = [[esc(clean_comp(r['comparison']))] + [num(r[c], 1, True) for c in d.columns[1:]] for _, r in d.iterrows()]
table('sj_knockon', 'Knock-on effects: TPR gaps (pp) for each grouping under the three threshold rules.',
      'tab:s-knockon', 'lrrr', 'Comparison & Common & Boys\' own & Equal TPR', rows,
      note='Source: notebook 06c, section 4.')

# ---------------------------------------------------------------- S-K countries
auc = pd.read_csv(T / 'all_countries_auc_train.csv', header=[0, 1], index_col=0)
auc = auc.drop(index=[i for i in auc.index if i in ('country',)], errors='ignore')
ebm_a = auc[('Core + social media time (set A)', 'EBM')].astype(float)
desc = rd('all_countries_description_train.csv').set_index('country')
sm = rd('all_countries_social_media_train.csv').set_index('country')
gen = rd('all_countries_gender_train.csv').set_index('country')
lev = rd('all_countries_levels_train.csv').set_index('country')
rows = []
for c in desc.sort_index().index:
    x = desc.loc[c]
    rows.append([c + ('$^{\\ast}$' if x['split_by'] == 'student' else ''), 'Yes' if x['oecd'] else '',
                 f"{int(x['students']):,}", f"{pct(x['low_ls_pct'])} ({pct(x['low_ls_pct_se'])})",
                 num(ebm_a.loc[c]), num(sm.loc[c, 'EBM'], 4, True),
                 f"{num(gen.loc[c, 'AUC gap'], 3, True)} {ci(gen.loc[c, 'AUC gap low'], gen.loc[c, 'AUC gap high'])}",
                 num(gen.loc[c, 'low LS gap, points'], 1, True), num(lev.loc[c, 'predicted minus observed'], 1, True)])
table('sk_countries', '37 countries, training students: LLS, the pooled EBM\'s AUC on set A, the AUC added by '
      'social media time, the gender gaps, and predicted minus observed LLS.', 'tab:s-countries',
      'llrrrrrrr', r'Country & OECD & Students & LLS \% (SE) & AUC & \shortstack{Social\\media} & '
      r'\shortstack{AUC gap, boys $-$ girls\\ $[$95\% interval$]$} & \shortstack{LLS gap\\(pp)} & '
      r'\shortstack{Predicted $-$\\observed (pp)}', rows, size=r'\scriptsize', sep='3pt',
      note=r'$^{\ast}$Split and folded by student (no school IDs in the public file). Three-letter PISA codes. '
      'Sources: notebooks 08 and 09.')

d = rd('all_countries_selected_profiles_train.csv')
cols = ['EBM AUC (set A)', 'AUC added by social media time (EBM)', 'weekend: low LS at 5h+ vs 1-3h', 'low LS %',
        'expected %', 'boys minus girls/other: AUC', 'boys minus girls/other: TPR, points']
heads = [r'\shortstack{AUC\\(rank)}', r'\shortstack{Social media\\(rank)}', r'\shortstack{Weekend 5+ h\\vs 1--3 h (rank)}',
         r'LLS \%', r'\shortstack{Predicted\\\%}', r'\shortstack{AUC gap,\\boys $-$ girls}', r'\shortstack{TPR gap\\(pp)}']
rows = []
for _, r in d.iterrows():
    cells = [esc(r['country'])]
    for c in cols:
        v = r[c]
        nd = 3 if 'AUC' in c else (2 if 'weekend' in c else 1)
        s = num(v, nd, sign=('minus' in c))
        rk = r.get(c + ': rank')
        if isinstance(rk, float) and not pd.isna(rk):
            s += f' ({int(rk)})'
        cells.append(s)
    rows.append(cells)
table('sk_profiles', 'Profiles of Ireland, Korea, Finland and Mongolia against the median of the 37 countries.',
      'tab:s-profiles', 'lrrrrrrr', 'Country & ' + ' & '.join(heads), rows, size=r'\scriptsize',
      note='Ranks out of 37 (1 = highest). The weekend column is the ratio of LLS rates. Source: notebook 09.')

d = rd('all_countries_vs_ireland_train.csv')
rows = [[('Set A' if 'set A' in r['feature_set'] else 'Core'), esc(r['model']), num(r['irish_only_auc']),
         num(r['pooled_auc']), num(r['change'], 4, True),
         f"{num(r['worst_fold'], 4, True)} to {num(r['best_fold'], 4, True)}", esc(r['folds_better'])]
        for _, r in d.iterrows()]
table('sk_pooled', 'Irish students scored by Ireland\'s own models and by the pooled models (AUC, Irish training '
      'folds).', 'tab:s-pooled', 'llrrrrr', 'Set & Model & Ireland only & Pooled & Change & Fold range & Folds',
      rows, note='Source: notebook 09.')

print('settings', run['settings'])
print('ok', sorted(p.name for p in OUT.iterdir()))
