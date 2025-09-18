import numpy as np
import xarray as xr
from sklearn.metrics import r2_score
from typing import Dict, List, Tuple
from tqdm.auto import tqdm

from dual_regularized_ridge import DualRegularizedRidge
from hyperparameter_optimizer import (
    BayesianOptimizer,
    OptimizedBayesianOptimizer,
    QuasiRandomOptimizer
)


def _zscore_columns(data_2d: np.ndarray, fit_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Z-score columns using only rows indicated by fit_idx (no leakage).
    Returns: (standardized_data, mean, std)
    """
    mu = data_2d[fit_idx].mean(axis=0)
    sd = data_2d[fit_idx].std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    return (data_2d - mu) / sd, mu, sd

def _valid_targets(indices: np.ndarray, p: int) -> np.ndarray:
    """
    From a set of frame indices for a split, return only those indices t
    whose all p lags (t-1...t-p) are also inside the same split.
    This prevents leakage across split boundaries.
    """
    idx_set = set(indices.tolist())
    valid = [t for t in indices if all((t - k) in idx_set for k in range(1, p + 1))]
    return np.array(valid, dtype=int)

# Lagged matrix construction with exogenous terms
def _build_mvarx_xy(X_neural_std: np.ndarray, 
                   X_exog_std: np.ndarray,
                   indices: np.ndarray, 
                   p: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, slice]]:
    """
    Build combined design matrix with neuronal lags + exogenous regressors.
    
    Args:
        X_neural_std: Standardized neural data (T, N)
        X_exog_std: Standardized exogenous regressors (T, K) - already includes appropriate lags from design matrix
        indices: Frame indices for this fold
        p: Number of neuronal lags (only applies to neural-to-neural connections)
    
    Returns:
        X_combined: (T*, p*N + K) combined design matrix
        Y: (T*, N) targets
        partition_info: Dict with slices for neuronal vs exogenous terms
    """

    targets = _valid_targets(indices, p)
    if targets.size == 0:
        N, K = X_neural_std.shape[1], X_exog_std.shape[1]
        return (np.empty((0, p*N + K)), 
                np.empty((0, N)), 
                {'neuronal': slice(0, p*N), 'exogenous': slice(p*N, p*N + K)})
    
    N = X_neural_std.shape[1]  # Number of neurons
    K = X_exog_std.shape[1]    # Number of exogenous regressors
    
    # Build neuronal lag terms: [r_{t-1}, r_{t-2}, ..., r_{t-p}]
    X_neural_blocks = [X_neural_std[targets - k, :] for k in range(1, p + 1)]
    X_neural = np.concatenate(X_neural_blocks, axis=1)  # (T*, p*N)
    
    # Add exogenous terms - use the same target indices (no additional lag)
    # The design matrix already contains the appropriate lags for exogenous variables
    X_exog_subset = X_exog_std[targets, :]  # (T*, K)
    
    # Combine: [neuronal_lags | exogenous]
    X_combined = np.concatenate([X_neural, X_exog_subset], axis=1)  # (T*, p*N + K)
    Y = X_neural_std[targets, :]  # (T*, N)
    
    # Track which columns correspond to neuronal vs exogenous terms
    partition_info = {
        'neuronal': slice(0, p*N),
        'exogenous': slice(p*N, p*N + K)
    }
    
    return X_combined, Y, partition_info


def _fit_dual_ridge(X: np.ndarray, Y: np.ndarray, 
                   alpha_neuronal: float, alpha_exogenous: float,
                   partition_info: Dict[str, slice],
                   use_cholesky: bool = True,
                   use_sparse: bool = False) -> DualRegularizedRidge:
    """Fit optimized dual-regularized ridge regression."""
    if X.shape[0] == 0:
        raise ValueError("Empty training set after lag filtering.")
    
    # Decide whether to use sparse based on data size
    T, D = X.shape
    auto_sparse = use_sparse or (T > 2000 and D > 1000)
    
    model = DualRegularizedRidge(
        alpha_neuronal, alpha_exogenous, 
        fit_intercept=False, 
        use_cholesky=use_cholesky,
        use_sparse=auto_sparse
    )
    model.fit(X, Y, partition_info)
    return model

# Shared evaluation helpers
def _cv_mean_r2_for_alphas(X_neural_std, X_exog_std, inner_folds, p, alpha_n, alpha_e):
    """
    Compute mean validation R² for an (alpha_n, alpha_e) pair.
    Assumes X_neural_std and X_exog_std are already standardized using OUTER TRAIN indices.
    Avoids per-inner-fold re-scaling to keep neuronal vs exogenous feature scales consistent.
    """
    fold_scores = []
    for inner in inner_folds:
        train_idx = np.array(inner['train'], dtype=int)
        val_idx = np.array(inner['validation'], dtype=int)
        Xtr, Ytr, part = _build_mvarx_xy(X_neural_std, X_exog_std, train_idx, p)
        Xva, Yva, _ = _build_mvarx_xy(X_neural_std, X_exog_std, val_idx, p)
        if Xtr.shape[0] == 0 or Xva.shape[0] == 0:
            fold_scores.append(np.nan)
            continue
        model = _fit_dual_ridge(Xtr, Ytr, alpha_n, alpha_e, part)
        Yhat = model.predict(Xva)
        fold_scores.append(r2_score(Yva, Yhat, multioutput='uniform_average'))
    return (np.nanmean(fold_scores) if fold_scores else -np.inf, fold_scores)

def _fit_eval_overfitting(X_neural_std, X_exog_std, train_idx, test_idx, p, alpha_n, alpha_e):
    """
    Fit final model on outer train and evaluate on outer test using
    already outer-standardized data (no additional scaling).
    """
    Xtr, Ytr, part = _build_mvarx_xy(X_neural_std, X_exog_std, train_idx, p)
    Xte, Yte, _ = _build_mvarx_xy(X_neural_std, X_exog_std, test_idx, p)
    if Xtr.shape[0] == 0 or Xte.shape[0] == 0:
        return np.nan, np.nan, np.nan, part, {'coef_shape': None}
    model = _fit_dual_ridge(Xtr, Ytr, alpha_n, alpha_e, part)
    Ytr_hat = model.predict(Xtr)
    Yte_hat = model.predict(Xte)
    train_r2 = r2_score(Ytr, Ytr_hat, multioutput='uniform_average')
    test_r2 = r2_score(Yte, Yte_hat, multioutput='uniform_average')
    gap = train_r2 - test_r2
    return train_r2, test_r2, gap, part, {
        'coef_shape': tuple(model.coef_.shape),
        'alpha_neuronal': float(alpha_n),
        'alpha_exogenous': float(alpha_e),
        'solver_log': getattr(model, 'training_log', None)
    }

# Validation helpers
def _validate_inner_folds(inner_folds):
    if not inner_folds:
        raise ValueError("Inner folds list is empty; cannot perform hyperparameter selection.")
    required = {'train', 'validation'}
    for i, fold in enumerate(inner_folds):
        if not required.issubset(fold):
            raise ValueError(f"Inner fold {i} missing required keys {required}; found {list(fold.keys())}")

# Unified dual-alpha selection
def _select_dual_alphas(inner_folds,
                        X_neural_std,
                        X_exog_std,
                        p: int,
                        method: str,
                        alpha_neuronal_grid=np.logspace(1, 6, 7),
                        alpha_exogenous_grid=np.logspace(0, 5, 7),
                        alpha_neuronal_bounds=(1e1, 1e6),
                        alpha_exogenous_bounds=(1e0, 1e5),
                        n_initial_samples=5,
                        n_iterations=15,
                        progress=True,
                        outer_idx=None):
    """
    Unified selector.
    method ∈ {'grid','bayesian_standard','bayesian_optimized','bayesian_quasi_random'}
    for Bayesian methods draw initial samples log-uniform
    """
    if p < 1:
        raise ValueError(f"p must be >= 1, got {p}")
    method = method.lower()
    allowed = {'grid', 'bayesian_standard', 'bayesian_optimized', 'bayesian_quasi_random'}
    if method not in allowed:
        raise ValueError(f"Unknown method '{method}'. Allowed: {allowed}")
    _validate_inner_folds(inner_folds)

    if method == 'grid':
        if progress:
            print(f"  Grid: {len(alpha_neuronal_grid)}×{len(alpha_exogenous_grid)}")
        best = (-np.inf, None, None)
        score_grid = {}
        total = len(alpha_neuronal_grid) * len(alpha_exogenous_grid)
        pbar = tqdm(total=total, leave=False,
                    desc=f"Outer {outer_idx} | p={p} | Grid") if progress else None
        for an in alpha_neuronal_grid:
            for ae in alpha_exogenous_grid:
                mean_r2, folds = _cv_mean_r2_for_alphas(X_neural_std, X_exog_std, inner_folds, p, an, ae)
                score_grid[(float(an), float(ae))] = {'mean_score': mean_r2, 'fold_scores': folds}
                if mean_r2 > best[0]:
                    best = (mean_r2, float(an), float(ae))
                if pbar: pbar.update(1)
        if pbar: pbar.close()
        return best[1], best[2], score_grid

    # --------------- Bayesian methods with progress bar ---------------
    bayesian_cls_map = {
        'bayesian_standard': BayesianOptimizer,
        'bayesian_optimized': OptimizedBayesianOptimizer,
        'bayesian_quasi_random': QuasiRandomOptimizer
    }
    opt_cls = bayesian_cls_map.get(method)
    bounds = [alpha_neuronal_bounds, alpha_exogenous_bounds]
    optimizer = opt_cls(bounds=bounds, random_state=42 + (outer_idx or 0))

    if progress:
        label_verbose = {
            'bayesian_standard': 'Bayesian (standard)',
            'bayesian_optimized': 'Bayesian (optimized)',
            'bayesian_quasi_random': 'Bayesian (quasi-random)'
        }[method]
        label_short = {
            'bayesian_standard': 'BO-Std',
            'bayesian_optimized': 'BO-Opt',
            'bayesian_quasi_random': 'BO-QR'
        }[method]
        print(f"  {label_verbose}: {n_initial_samples} initial + {n_iterations} opt")
        total_evals = n_initial_samples + n_iterations
        pbar = tqdm(total=total_evals, leave=False,
                    desc=f"Outer {outer_idx} | p={p} | {label_short}")
    else:
        pbar = None

    # Initial random (log-uniform) samples
    for _ in range(n_initial_samples):
        an = 10 ** np.random.uniform(np.log10(bounds[0][0]), np.log10(bounds[0][1]))
        ae = 10 ** np.random.uniform(np.log10(bounds[1][0]), np.log10(bounds[1][1]))
        params = np.array([an, ae])
        mean_r2, _ = _cv_mean_r2_for_alphas(X_neural_std, X_exog_std, inner_folds, p, params[0], params[1])
        optimizer.update(params, mean_r2)
        if pbar: pbar.update(1)

    # Sequential acquisition
    for _ in range(n_iterations):
        params = optimizer.suggest_next_params()
        mean_r2, _ = _cv_mean_r2_for_alphas(X_neural_std, X_exog_std, inner_folds, p, params[0], params[1])
        optimizer.update(params, mean_r2)
        if pbar: pbar.update(1)

    if pbar: pbar.close()

    best_params, best_score = optimizer.get_best_params()
    return float(best_params[0]), float(best_params[1]), {
        'best_score': float(best_score),
        'method': method,
        'n_initial_samples': int(n_initial_samples),
        'n_iterations': int(n_iterations),
        'total_evaluations': int(n_initial_samples + n_iterations)
    }

# -----------------
# Main MVARX function
# -----------------
def run_mvarx_nested_cv(activity_traces: xr.DataArray,
                       design_matrix: xr.DataArray,
                       frame_nested_folds: Dict[int, Dict],
                       lag_grid: List[int] = [1, 2, 3],
                       hyperopt_method: str = 'grid',
                       alpha_neuronal_grid: np.ndarray = np.logspace(1, 6, 7),
                       alpha_exogenous_grid: np.ndarray = np.logspace(0, 5, 7),
                       alpha_neuronal_bounds: Tuple[float, float] = (1e1, 1e6),
                       alpha_exogenous_bounds: Tuple[float, float] = (1e0, 1e5),
                       n_initial_samples: int = 8,
                       n_bo_iterations: int = 15,
                       progress: bool = True) -> Dict:
    """
    Nested CV for MVARX with dual-regularized ridge.

    hyperopt_method:
      'grid'
      'bayesian_standard'      (GP + L-BFGS-B acquisition opt)
      'bayesian_optimized'     (vectorized candidate EI search)
      'bayesian_quasi_random'  (quasi-random adaptive sampling)
    """
    allowed_methods = {'grid', 'bayesian_standard', 'bayesian_optimized', 'bayesian_quasi_random'}
    if hyperopt_method not in allowed_methods:
        raise ValueError(f"hyperopt_method must be one of {allowed_methods}, got '{hyperopt_method}'")

    print("MVARX with dual-alpha optimization")
    print(f"Method: {hyperopt_method}")
    print(f"Neuronal lag orders to test: {lag_grid}")

    if hyperopt_method == 'grid':
        print(f"Grid size: {len(alpha_neuronal_grid)}×{len(alpha_exogenous_grid)}")
    else:
        print(f"Neuronal bounds: [{alpha_neuronal_bounds[0]:.1e}, {alpha_neuronal_bounds[1]:.1e}]")
        print(f"Exogenous bounds: [{alpha_exogenous_bounds[0]:.1e}, {alpha_exogenous_bounds[1]:.1e}]")
        print(f"Iterations: {n_initial_samples} initial + {n_bo_iterations} optimization")

    if any(p < 1 for p in lag_grid):
        raise ValueError(f"All lag values must be >=1, received: {lag_grid}")

    assert ('timestamps' in activity_traces.dims) and ('cell_roi_id' in activity_traces.dims)
    # Ensure (T, N) array
    data_2d = activity_traces.transpose('timestamps', 'cell_roi_id').values
    if not isinstance(data_2d, np.ndarray):
        data_2d = np.asarray(data_2d)
    
    # Determine regressor dimension
    if 'regressor' in design_matrix.dims:
        reg_dim = 'regressor'
    elif 'feature' in design_matrix.dims:
        reg_dim = 'feature'
    else:
        non_time_dims = [d for d in design_matrix.dims if d != 'timestamps']
        if len(non_time_dims) != 1:
            raise ValueError("design_matrix must have exactly one non-'timestamps' dimension")
        reg_dim = non_time_dims[0]
    
    X_exog_full = design_matrix.transpose('timestamps', reg_dim).values
    if not isinstance(X_exog_full, np.ndarray):
        X_exog_full = np.asarray(X_exog_full)
    if data_2d.shape[0] != X_exog_full.shape[0]:
        raise ValueError("Time dimension mismatch between activity and design matrix")
    
    if not frame_nested_folds:
        raise ValueError("frame_nested_folds is empty.")
    for o_idx, outer in frame_nested_folds.items():
        if not {'train', 'test', 'inner_folds'}.issubset(outer):
            raise ValueError(f"Outer fold {o_idx} missing required keys; found {list(outer.keys())}")
        _validate_inner_folds(outer.get('inner_folds', []))

    results = {
        'config': {
            'lag_grid': list(lag_grid),
            'hyperopt_method': hyperopt_method,
        },
        'outer_folds': {},
        'summary': {},
    }
    
    for p in lag_grid:
        if progress:
            print(f"\n=== Evaluating p={p} ===")
        test_r2_list, train_r2_list, overfit_gap_list = [], [], []
        fold_records = {}
        
        # NEW: overall outer-fold progress bar
        outer_keys = sorted(frame_nested_folds.keys())
        outer_pbar = tqdm(total=len(outer_keys),
                          desc=f"p={p} | Outer folds",
                          leave=False) if progress else None
    
        for outer_idx in sorted(frame_nested_folds.keys()):
            fold = frame_nested_folds[outer_idx]
            train_idx = np.array(fold['train'], dtype=int)
            test_idx = np.array(fold['test'], dtype=int)
            inner_folds = fold.get('inner_folds', [])
    
            if progress:
                print(f"\n-- Outer fold {outer_idx}: train={len(train_idx)} test={len(test_idx)}")
    
            # Dual normalization
            neural_std, neural_mu, neural_sd = _zscore_columns(data_2d, train_idx)
            exog_std, exog_mu, exog_sd = _zscore_columns(X_exog_full, train_idx)
    
            if hyperopt_method == 'grid':
                best_alpha_n, best_alpha_e, inner_info = _select_dual_alphas(
                    inner_folds=inner_folds,
                    X_neural_std=neural_std,
                    X_exog_std=exog_std,
                    p=p,
                    method='grid',
                    alpha_neuronal_grid=alpha_neuronal_grid,
                    alpha_exogenous_grid=alpha_exogenous_grid,
                    progress=progress,
                    outer_idx=outer_idx
                )
            else:
                best_alpha_n, best_alpha_e, inner_info = _select_dual_alphas(
                    inner_folds=inner_folds,
                    X_neural_std=neural_std,
                    X_exog_std=exog_std,
                    p=p,
                    method=hyperopt_method,
                    alpha_neuronal_bounds=alpha_neuronal_bounds,
                    alpha_exogenous_bounds=alpha_exogenous_bounds,
                    n_initial_samples=n_initial_samples,
                    n_iterations=n_bo_iterations,
                    progress=progress,
                    outer_idx=outer_idx
                )
    
            train_r2, test_r2, gap, _, model_summary = _fit_eval_overfitting(
                neural_std, exog_std, train_idx, test_idx, p, best_alpha_n, best_alpha_e
            )
            if progress:
                print(f"  → Fold {outer_idx} | train R²={train_r2:.4f} | test R²={test_r2:.4f} | gap={gap:.4f}")
    
            fold_records[outer_idx] = {
                'p': p,
                'outer_fold_sizes': {'train_T': int(len(train_idx)), 'test_T': int(len(test_idx))},
                'alphas': {'neuronal': float(best_alpha_n), 'exogenous': float(best_alpha_e)},
                'hyperopt_details': inner_info,
                'train_r2': float(train_r2) if np.isfinite(train_r2) else np.nan,
                'test_r2': float(test_r2) if np.isfinite(test_r2) else np.nan,
                'overfitting_score': float(gap) if np.isfinite(gap) else np.nan,
                'model': model_summary,
                'solver': model_summary.get('solver_log', {}),
                'normalization': {
                    'neuronal_mean': neural_mu.tolist(),
                    'neuronal_std': neural_sd.tolist(),
                    'exogenous_mean': exog_mu.tolist(),
                    'exogenous_std': exog_sd.tolist()
                }
            }
            test_r2_list.append(test_r2)
            train_r2_list.append(train_r2)
            overfit_gap_list.append(gap)
            
            if outer_pbar:
                outer_pbar.update(1)

        if outer_pbar:
            outer_pbar.close()
    
        mean_test_r2 = float(np.nanmean(test_r2_list)) if test_r2_list else np.nan
        std_test_r2 = float(np.nanstd(test_r2_list)) if test_r2_list else np.nan
        mean_train_r2 = float(np.nanmean(train_r2_list)) if train_r2_list else np.nan
        std_train_r2 = float(np.nanstd(train_r2_list)) if train_r2_list else np.nan
        mean_gap = float(np.nanmean(overfit_gap_list)) if overfit_gap_list else np.nan
        std_gap = float(np.nanstd(overfit_gap_list)) if overfit_gap_list else np.nan
    
        severity = ('na' if not np.isfinite(mean_gap)
                    else 'high' if mean_gap > 0.1
                    else 'moderate' if mean_gap > 0.05
                    else 'low')
    
        results['outer_folds'][p] = fold_records
        results['summary'][p] = {
            'mean_test_r2': mean_test_r2,
            'std_test_r2': std_test_r2,
            'mean_train_r2': mean_train_r2,
            'std_train_r2': std_train_r2,
            'mean_overfitting_gap': mean_gap,
            'std_overfitting_gap': std_gap,
            'n_folds': int(len(test_r2_list)),
            'overfitting_severity': severity
        }
        if progress:
            print(f"\n=== Summary p={p} ===")
            print(f"  Train R²: {mean_train_r2:.4f} ± {std_train_r2:.4f}")
            print(f"  Test  R²: {mean_test_r2:.4f} ± {std_test_r2:.4f}")
            if np.isfinite(mean_gap):
                print(f"  Gap (train - test): {mean_gap:.4f} ± {std_gap:.4f} [{severity} overfitting]")
            else:
                print("  Gap (train - test): nan (insufficient data)")
    
    if progress:
        print("\nDone.")
    return results

