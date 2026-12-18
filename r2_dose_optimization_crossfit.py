#!/usr/bin/env python3
"""Revision 3: cross-fitted (fully out-of-sample) dose optimization.

Reviewer 3 asked whether the patients used to evaluate dose optimization were
excluded from training both outcome models. In r2_dose_optimization.py they
were not: the production models were trained on 80% of the cohort, and each
model's 80/20 split was stratified on its own outcome, so only 49 patients were
held out from both.

This script repeats the optimization with cross-fitting so that every patient is
scored only by models that never saw that patient:

* One shared 5-fold split (StratifiedKFold, seed 42), stratified on the joint
  nephrotoxicity x cure outcome, so both models use the same folds.
* In each fold, the post-dose nephrotoxicity and cure models are re-tuned and
  refit on the other four folds with the Phase 4 production procedure (scaler,
  Optuna TPE with 100 trials on an inner 80/20 split, refit; see
  r2_ml_analyses.tune_model). Features, dose grids, objective, dose-feature
  scaling and the ground-truth (simulator) check are those of
  r2_dose_optimization.py.
* Each patient's candidate doses are scored by the two models of the fold that
  held that patient out. The production optimization is rerun in the same
  process for a per-patient comparison.
* Uncertainty: percentile bootstrap over patients (2,000 resamples), conditional
  on the fitted fold models; variability between fold models is not propagated.

Outputs (results/revision2/):
    dose_optimization_crossfit_patients.csv   per-patient doses and outcomes (fold, baseline weights)
    dose_optimization_crossfit_summary.json   summaries, fold diagnostics, comparison with production

Usage:
    python r2_dose_optimization_crossfit.py
    python r2_dose_optimization_crossfit.py --smoke   # 3 Optuna trials; writes *_smoke outputs
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from r2_dose_optimization import (N_BOOT, TROUGH_SCENARIOS, WEIGHT_PROFILES, WEIGHTS, OUT_DIR,
                                  optimise_profile, prepare, production_predictor, score_grids,
                                  summarise)
from r2_ml_analyses import tune_model
from r2_tables import single_sample_window_ids

warnings.filterwarnings('ignore')

N_FOLDS = 5
FOLD_SEED = 42
MODELS = ('nephrotoxicity_postdose', 'clinical_cure')
BASE = 'Baseline (0.40/0.30/0.20/0.10)'


def fit_fold_models(ctx, n_trials):
    """Shared folds and, for each fold, both post-dose models fitted on the other folds."""
    setup, pipe = ctx['setup'], ctx['pipe']
    y_neph, y_cure = setup['nephrotoxicity_postdose']['y'], setup['clinical_cure']['y']
    strata = 2 * y_neph + y_cure
    fold = np.full(len(strata), -1)
    models, diag = [], []
    splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=FOLD_SEED)
    for k, (tr, te) in enumerate(splitter.split(np.zeros(len(strata)), strata)):
        fold[te] = k
        fm, d = {}, {'fold': k, 'n_train': int(len(tr)), 'n_test': int(len(te)),
                     'events_test': {'nephrotoxicity': int(y_neph[te].sum()), 'cure': int(y_cure[te].sum())}}
        for name in MODELS:
            e = setup[name]
            t0 = time.time()
            sc, model, val = tune_model(pipe, e['X'].values, e['y'], tr, n_trials=n_trials)
            fm[name] = (sc, model, e['features'])
            d[f'{name}_inner_val_auc'] = float(val)
            print(f'  fold {k + 1}/{N_FOLDS} {name:<24} inner val AUC {val:.3f}  '
                  f'({time.time() - t0:.0f} s)', flush=True)
        models.append(fm)
        diag.append(d)
    assert (fold >= 0).all()
    return fold, models, diag


def crossfit_predictor(fold, models):
    """Predictor for score_grids: each row scored by the models of its own held-out fold."""
    def predict(X_eng, rows):
        f = fold[rows]
        out = {name: np.full(len(rows), np.nan) for name in MODELS}
        for k, fm in enumerate(models):
            m = f == k
            if not m.any():
                continue
            for name in MODELS:
                sc, model, feats = fm[name]
                out[name][m] = model.predict_proba(sc.transform(X_eng.loc[m, feats].values))[:, 1]
        assert not any(np.isnan(v).any() for v in out.values())
        return out['nephrotoxicity_postdose'], out['clinical_cure']
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='3 Optuna trials; *_smoke outputs')
    a = ap.parse_args()
    n_trials = 3 if a.smoke else 100
    sfx = '_smoke' if a.smoke else ''

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx = prepare()
    pat, setup = ctx['pat'], ctx['setup']

    print(f'Fitting fold models ({N_FOLDS} folds x {len(MODELS)} models, {n_trials} Optuna trials) ...',
          flush=True)
    t_fit = time.time()
    fold, models, diag = fit_fold_models(ctx, n_trials)
    t_fit = time.time() - t_fit
    predictor = crossfit_predictor(fold, models)

    # Out-of-fold discrimination at the administered dose (r = 1)
    rows = np.arange(len(pat))
    p_aki, p_cure = predictor(ctx['X1'], rows)
    oof_auc = {'nephrotoxicity_postdose': float(roc_auc_score(setup['nephrotoxicity_postdose']['y'], p_aki)),
               'clinical_cure': float(roc_auc_score(setup['clinical_cure']['y'], p_cure))}
    print(f'Out-of-fold AUROC at the administered dose: {oof_auc}', flush=True)

    t_opt = time.time()
    grid_cf = score_grids(ctx, predictor)
    grid_prod = score_grids(ctx, production_predictor(setup))
    t_opt = time.time() - t_opt

    prof_cf = {p: optimise_profile(grid_cf, pat, w, None) for p, w in WEIGHT_PROFILES.items()}
    base = prof_cf[BASE]
    prod = optimise_profile(grid_prod, pat, WEIGHTS, None)
    base.insert(1, 'fold', fold)
    base.to_csv(OUT_DIR / f'dose_optimization_crossfit_patients{sfx}.csv', index=False)

    auc0 = single_sample_window_ids(ctx['conc'])
    summary = {'all': summarise(base)}
    for drug in ['amikacin', 'gentamicin']:
        summary[drug] = summarise(base[base['drug'] == drug])
    for rg, g in base.groupby('renal_group', observed=True):
        summary[f'renal: {rg}'] = summarise(g)
    summary['excluding_auc24_single_sample_window'] = summarise(base[~base['patient_id'].isin(auc0)])
    summary['weight_profiles'] = {
        p: {'weights': WEIGHT_PROFILES[p],
            **{k: s[k] for k in ['optimal_dose_mg', 'dose_change_pct', 'pred_aki_change_pp',
                                 'pred_cure_change_pp', 'true_aki_change_pp', 'true_cure_change_pp',
                                 'pct_improved_true_objective']}}
        for p, s in ((p, summarise(df)) for p, df in prof_cf.items())}
    summary['trough_scenarios'] = {
        name: summarise(optimise_profile(grid_cf, pat, WEIGHTS, lim)) for name, lim in TROUGH_SCENARIOS.items()}

    assert (prod['patient_id'].to_numpy() == base['patient_id'].to_numpy()).all()
    dd = base['optimal_dose'].to_numpy() - prod['optimal_dose'].to_numpy()
    p_all = summarise(prod)
    summary['comparison_with_production'] = {
        'production_all': {k: p_all[k] for k in ['optimal_dose_mg', 'dose_change_pct', 'true_aki_change_pp',
                                                 'true_cure_change_pp', 'pct_improved_true_objective',
                                                 'corr_ml_oracle_dose']},
        'corr_optimal_dose': float(np.corrcoef(base['optimal_dose'], prod['optimal_dose'])[0, 1]),
        'pct_same_optimal_dose': float(100 * (dd == 0).mean()),
        'median_abs_dose_difference_pct': float(np.median(100 * np.abs(dd) / prod['optimal_dose'])),
        'mean_dose_difference_mg': float(dd.mean()),
    }
    summary['diagnostics'] = {'out_of_fold_auroc_at_administered_dose': oof_auc, 'folds': diag}
    summary['settings'] = {
        'folds': N_FOLDS, 'fold_seed': FOLD_SEED, 'stratification': 'joint nephrotoxicity x cure outcome',
        'tuning': f'Phase 4 procedure (r2_ml_analyses.tune_model), Optuna TPE seed 42, {n_trials} trials',
        'models': list(MODELS), 'weights': WEIGHTS,
        'ci_method': (f'percentile bootstrap over patients, {N_BOOT} resamples; conditional on the fold '
                      'models (between-fold model variability not propagated)')}
    summary['timing'] = {'fit_seconds': t_fit, 'scoring_seconds': t_opt,
                         'total_seconds': time.time() - t_start}
    (OUT_DIR / f'dose_optimization_crossfit_summary{sfx}.json').write_text(
        json.dumps(summary, indent=2, default=float))

    s, c = summary['all'], summary['comparison_with_production']
    print(json.dumps(summary['timing'], indent=1))
    for k in ['n', 'optimal_dose_mg', 'dose_change_pct', 'pred_aki_change_pp', 'pred_cure_change_pp',
              'true_aki_change_pp', 'true_cure_change_pp', 'pct_improved_true_objective',
              'pct_worse_true_objective', 'corr_ml_oracle_dose']:
        print(f'  {k:<32} {s[k]}')
    for k in ['corr_optimal_dose', 'pct_same_optimal_dose', 'median_abs_dose_difference_pct']:
        print(f'  {k:<32} {c[k]}')


if __name__ == '__main__':
    main()
