import numpy as np
import xarray as xr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from typing import Dict, List, Tuple, Optional
from tqdm.auto import tqdm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from scipy.optimize import minimize
from scipy.stats import norm
import warnings
from scipy.sparse import csc_matrix, issparse
from scipy.linalg import cholesky, solve_triangular, LinAlgError
from scipy.sparse.linalg import spsolve

from hyperparameter_optimizer import (
    BayesianOptimizer,
    OptimizedBayesianOptimizer,
    QuasiRandomOptimizer,
    GridSearchOptimizer
)


# ----------------------------
# Step 2: Lagged matrix construction with exogenous terms
# ----------------------------

def _build_mvarx_xy(Z_neural: np.ndarray, 
                   X_exog: np.ndarray,
                   indices: np.ndarray, 
                   p: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, slice]]:
    """
    Build combined design matrix with neuronal lags + exogenous regressors.
    
    Args:
        Z_neural: Standardized neural data (T, N)
        X_exog: Exogenous regressors (T, K) - already includes appropriate lags from design matrix
        indices: Frame indices for this fold
        p: Number of neuronal lags (only applies to neural-to-neural connections)
    
    Returns:
        X_combined: (T*, p*N + K) combined design matrix
        Y: (T*, N) targets
        partition_info: Dict with slices for neuronal vs exogenous terms
    """
    from mvar import _valid_targets  # Import helper from existing MVAR module
    
    targets = _valid_targets(indices, p)
    if targets.size == 0:
        N, K = Z_neural.shape[1], X_exog.shape[1]
        return (np.empty((0, p*N + K)), 
                np.empty((0, N)), 
                {'neuronal': slice(0, p*N), 'exogenous': slice(p*N, p*N + K)})
    
    N = Z_neural.shape[1]  # Number of neurons
    K = X_exog.shape[1]    # Number of exogenous regressors
    
    # Build neuronal lag terms: [r_{t-1}, r_{t-2}, ..., r_{t-p}]
    X_neural_blocks = [Z_neural[targets - k, :] for k in range(1, p + 1)]
    X_neural = np.concatenate(X_neural_blocks, axis=1)  # (T*, p*N)
    
    # Add exogenous terms - use the same target indices (no additional lag)
    # The design matrix already contains the appropriate lags for exogenous variables
    X_exog_subset = X_exog[targets, :]  # (T*, K)
    
    # Combine: [neuronal_lags | exogenous]
    X_combined = np.concatenate([X_neural, X_exog_subset], axis=1)  # (T*, p*N + K)
    Y = Z_neural[targets, :]  # (T*, N)
    
    # Track which columns correspond to neuronal vs exogenous terms
    partition_info = {
        'neuronal': slice(0, p*N),
        'exogenous': slice(p*N, p*N + K)
    }
    
    return X_combined, Y, partition_info

# ----------------------------
# Step 3: Optimized Dual-regularization Ridge regression
# ----------------------------

class DualRegularizedRidge:
    """
    Optimized Ridge regression with separate regularization for different feature groups.
    Uses vectorized operations and Cholesky decomposition for numerical stability.
    """
    
    def __init__(self, alpha_neuronal: float, alpha_exogenous: float, 
                 fit_intercept: bool = False, use_cholesky: bool = True,
                 use_sparse: bool = False):
        self.alpha_neuronal = alpha_neuronal
        self.alpha_exogenous = alpha_exogenous  
        self.fit_intercept = fit_intercept
        self.use_cholesky = use_cholesky
        self.use_sparse = use_sparse
        self.coef_ = None
        self.intercept_ = None
        
    def fit(self, X: np.ndarray, Y: np.ndarray, partition_info: Dict[str, slice]):
        """
        Vectorized fit with separate penalties for neuronal and exogenous terms.
        Solves for all neurons simultaneously using efficient linear algebra.
        """
        T, D = X.shape
        _, N = Y.shape
        
        # Create penalty vector (diagonal elements)
        penalty = np.zeros(D)
        penalty[partition_info['neuronal']] = self.alpha_neuronal
        penalty[partition_info['exogenous']] = self.alpha_exogenous
        
        # Convert to sparse if requested and beneficial
        if self.use_sparse and T > 1000 and D > 1000:
            X_sparse = csc_matrix(X)
            coef = self._fit_sparse(X_sparse, Y, penalty)
        else:
            coef = self._fit_dense(X, Y, penalty)
        
        self.coef_ = coef  # (N, D): each row = coefficients for one output neuron
        self.intercept_ = np.zeros(N) if not self.fit_intercept else None
        
        return self
    
    def _fit_dense(self, X: np.ndarray, Y: np.ndarray, penalty: np.ndarray) -> np.ndarray:
        """Dense matrix solver with vectorized operations."""
        # Compute X'X once
        XTX = X.T @ X  # (D, D)
        XTY = X.T @ Y  # (D, N)
        
        # Add penalty to diagonal
        regularized_XTX = XTX + np.diag(penalty)  # (D, D)
        
        if self.use_cholesky:
            try:
                # Use Cholesky decomposition for better numerical stability
                L = cholesky(regularized_XTX, lower=True)
                # Solve L @ L.T @ coef.T = XTY
                # First solve L @ z = XTY
                z = solve_triangular(L, XTY, lower=True)
                # Then solve L.T @ coef.T = z
                coef_T = solve_triangular(L.T, z, lower=False)
                coef = coef_T.T  # (N, D)
            except LinAlgError:
                # Fallback to standard solve if Cholesky fails
                coef = np.linalg.solve(regularized_XTX, XTY).T
        else:
            # Standard approach - solve all neurons at once
            try:
                coef = np.linalg.solve(regularized_XTX, XTY).T  # (N, D)
            except np.linalg.LinAlgError:
                # Fallback to pseudo-inverse
                coef = np.linalg.pinv(regularized_XTX) @ XTY
                coef = coef.T
        
        return coef
    
    def _fit_sparse(self, X_sparse, Y: np.ndarray, penalty: np.ndarray) -> np.ndarray:
        """Sparse matrix solver for large datasets."""
        from scipy.sparse import diags
        
        # Compute X'X for sparse matrix
        XTX = X_sparse.T @ X_sparse
        XTY = X_sparse.T @ Y
        
        # Add penalty as diagonal matrix
        penalty_diag = diags(penalty, format='csc')
        regularized_XTX = XTX + penalty_diag
        
        # Solve for each neuron (sparse solver doesn't handle multiple RHS well)
        coef_list = []
        for n in range(Y.shape[1]):
            try:
                beta = spsolve(regularized_XTX, XTY[:, n])
                coef_list.append(beta)
            except:
                # Fallback to dense if sparse fails
                beta = np.linalg.pinv(regularized_XTX.toarray()) @ XTY[:, n]
                coef_list.append(beta)
        
        coef = np.array(coef_list)  # (N, D)
        return coef
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Vectorized prediction."""
        if self.coef_ is None:
            raise ValueError("Model not fitted yet")
        return X @ self.coef_.T  # (T, N)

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
def _cv_mean_r2_for_alphas(data_2d, X_exog, inner_folds, p, alpha_n, alpha_e):
    """Return (mean_r2, per_fold_scores) for given alpha pair."""
    from mvar import _zscore_on_indices
    fold_scores = []
    for inner in inner_folds:
        train_idx = np.array(inner['train'], dtype=int)
        val_idx = np.array(inner['validation'], dtype=int)
        Z, _, _ = _zscore_on_indices(data_2d, fit_idx=train_idx)
        Xtr, Ytr, part = _build_mvarx_xy(Z, X_exog, train_idx, p)
        Xva, Yva, _ = _build_mvarx_xy(Z, X_exog, val_idx, p)
        if Xtr.shape[0] == 0 or Xva.shape[0] == 0:
            fold_scores.append(np.nan)
            continue
        model = _fit_dual_ridge(Xtr, Ytr, alpha_n, alpha_e, part)
        Yhat = model.predict(Xva)
        fold_scores.append(r2_score(Yva, Yhat, multioutput='uniform_average'))
    return (np.nanmean(fold_scores) if fold_scores else -np.inf, fold_scores)

def _fit_eval_overfitting(Z, X_exog, train_idx, test_idx, p, alpha_n, alpha_e):
    """Fit final model and compute train/test R² + gap."""
    Xtr, Ytr, part = _build_mvarx_xy(Z, X_exog, train_idx, p)
    Xte, Yte, _ = _build_mvarx_xy(Z, X_exog, test_idx, p)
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
    }

# Unified dual-alpha selection
def _select_dual_alphas(inner_folds,
                        data_2d,
                        X_exog,
                        p: int,
                        method: str,
                        alpha_neuronal_grid=None,
                        alpha_exogenous_grid=None,
                        alpha_neuronal_bounds=(1e-2, 1e3),
                        alpha_exogenous_bounds=(1e-2, 1e3),
                        n_initial_samples=5,
                        n_iterations=15,
                        progress=True,
                        outer_idx=None):
    """
    Unified selector.
    method ∈ {'grid','bayesian_standard','bayesian_optimized','bayesian_quasi_random'}
    """
    method = method.lower()

    if method == 'grid':
        if alpha_neuronal_grid is None:
            alpha_neuronal_grid = np.logspace(-2, 3, 7)
        if alpha_exogenous_grid is None:
            alpha_exogenous_grid = np.logspace(-2, 3, 7)
        if progress:
            print(f"  Grid: {len(alpha_neuronal_grid)}×{len(alpha_exogenous_grid)}")
        best = (-np.inf, None, None)
        score_grid = {}
        total = len(alpha_neuronal_grid) * len(alpha_exogenous_grid)
        pbar = tqdm(total=total, leave=False,
                    desc=f"Outer {outer_idx} | p={p} | Grid") if progress else None
        for an in alpha_neuronal_grid:
            for ae in alpha_exogenous_grid:
                mean_r2, folds = _cv_mean_r2_for_alphas(data_2d, X_exog, inner_folds, p, an, ae)
                score_grid[(float(an), float(ae))] = {'mean_score': mean_r2, 'fold_scores': folds}
                if mean_r2 > best[0]:
                    best = (mean_r2, float(an), float(ae))
                if pbar: pbar.update(1)
        if pbar: pbar.close()
        return best[1], best[2], score_grid

    bayesian_cls_map = {
        'bayesian_standard': BayesianOptimizer,
        'bayesian_optimized': OptimizedBayesianOptimizer,
        'bayesian_quasi_random': QuasiRandomOptimizer
    }
    opt_cls = bayesian_cls_map.get(method)
    if opt_cls is None:
        raise ValueError(f"Unknown method '{method}'. Expected one of "
                         f"{list(bayesian_cls_map.keys()) + ['grid']}")
    bounds = [alpha_neuronal_bounds, alpha_exogenous_bounds]
    optimizer = opt_cls(bounds=bounds, random_state=42 + (outer_idx or 0))
    if progress:
        label = {
            'bayesian_standard': 'Bayesian (standard)',
            'bayesian_optimized': 'Bayesian (optimized)',
            'bayesian_quasi_random': 'Bayesian (quasi-random)'
        }[method]
        print(f"  {label}: {n_initial_samples} initial + {n_iterations} opt")
    for _ in range(n_initial_samples):
        params = np.array([np.random.uniform(*bounds[0]),
                           np.random.uniform(*bounds[1])])
        mean_r2, _ = _cv_mean_r2_for_alphas(data_2d, X_exog, inner_folds, p, params[0], params[1])
        optimizer.update(params, mean_r2)
    for _ in range(n_iterations):
        params = optimizer.suggest_next_params()
        mean_r2, _ = _cv_mean_r2_for_alphas(data_2d, X_exog, inner_folds, p, params[0], params[1])
        optimizer.update(params, mean_r2)
    best_params, best_score = optimizer.get_best_params()
    return float(best_params[0]), float(best_params[1]), {
        'best_score': float(best_score),
        'method': method
    }

# Main MVARX function
def run_mvarx_nested_cv(activity_traces: xr.DataArray,
                       design_matrix: xr.DataArray,
                       frame_nested_folds: Dict[int, Dict],
                       lag_grid: List[int] = [1, 2, 3],
                       hyperopt_method: str = 'grid',
                       alpha_neuronal_grid: np.ndarray = None,
                       alpha_exogenous_grid: np.ndarray = None,
                       alpha_neuronal_bounds: Tuple[float, float] = (1e1, 1e6),
                       alpha_exogenous_bounds: Tuple[float, float] = (1e0, 1e5),
                       n_initial_samples: int = 8,
                       n_bo_iterations: int = 15,
                       progress: bool = True) -> Dict:
    """
    Simplified MVARX nested cross-validation with 2-step adaptive hyperparameter optimization.
    
    Args:
        lag_grid: Lag orders to test for NEURONAL connections only
        hyperopt_method: 'grid' or 'bayesian'
    """
    print(f"MVARX with 2-Step Adaptive Hyperparameter Optimization")
    print(f"Method: {hyperopt_method}")
    print(f"Neuronal lag orders to test: {lag_grid}")
    
    if hyperopt_method == 'grid':
        if alpha_neuronal_grid is None:
            alpha_neuronal_grid = np.logspace(-2, 3, 7)
        if alpha_exogenous_grid is None:
            alpha_exogenous_grid = np.logspace(-2, 3, 7)
        print(f"Initial grid size: {len(alpha_neuronal_grid)}×{len(alpha_exogenous_grid)}")
    elif hyperopt_method == 'bayesian':
        print(f"Neuronal bounds: [{alpha_neuronal_bounds[0]:.1e}, {alpha_neuronal_bounds[1]:.1e}]")
        print(f"Exogenous bounds: [{alpha_exogenous_bounds[0]:.1e}, {alpha_exogenous_bounds[1]:.1e}]")
        print(f"BO config: {n_initial_samples} initial + {n_bo_iterations} iterations")
    
    assert ('timestamps' in activity_traces.dims) and ('cell_roi_id' in activity_traces.dims)
    # Ensure (T, N) ordering
    data_2d = activity_traces.transpose('timestamps', 'cell_roi_id').values
    if not isinstance(data_2d, np.ndarray):
        data_2d = np.asarray(data_2d)

    # Extract exogenous matrix as (T, K)
    # Try common names; fall back to "the other dim"
    if 'regressor' in design_matrix.dims:
        reg_dim = 'regressor'
    elif 'feature' in design_matrix.dims:
        reg_dim = 'feature'
    else:
        non_time_dims = [d for d in design_matrix.dims if d != 'timestamps']
        if len(non_time_dims) != 1:
            raise ValueError(
                "design_matrix must have exactly one non-'timestamps' dimension "
                f"(found {design_matrix.dims})"
            )
        reg_dim = non_time_dims[0]

    X_exog_full = design_matrix.transpose('timestamps', reg_dim).values
    if not isinstance(X_exog_full, np.ndarray):
        X_exog_full = np.asarray(X_exog_full)

    # Sanity checks on time alignment
    T_y = data_2d.shape[0]
    T_x = X_exog_full.shape[0]
    if T_y != T_x:
        raise ValueError(f"Time dimension mismatch: activity T={T_y}, design T={T_x}")

    # Results containers
    results = {
        'config': {
            'lag_grid': list(lag_grid),
            'hyperopt_method': hyperopt_method,
        },
        'outer_folds': {},  # keyed by p, then outer_idx
        'summary': {},      # keyed by p
    }

    # Iterate over neuronal lag orders
    for p in lag_grid:
        if progress:
            print(f"\n=== Evaluating neuronal lag p={p} ===")

        # Collect fold metrics to summarize
        test_r2_list = []
        train_r2_list = []
        overfit_gap_list = []
        fold_records = {}

        # Iterate outer folds in a stable order
        for outer_idx in sorted(frame_nested_folds.keys()):
            fold = frame_nested_folds[outer_idx]
            train_idx = np.array(fold['train'], dtype=int)
            test_idx = np.array(fold['test'], dtype=int)
            inner_folds = fold.get('inner_folds', [])

            if progress:
                print(f"\n-- Outer fold {outer_idx}: "
                      f"train={len(train_idx)} frames, test={len(test_idx)} frames")

            # -----------------
            # Inner CV selection (refactored)
            # -----------------
            if hyperopt_method == 'grid':
                best_alpha_n, best_alpha_e, inner_info = _select_dual_alphas(
                    inner_folds=inner_folds,
                    data_2d=data_2d,
                    X_exog=X_exog_full,
                    p=p,
                    method='grid',
                    alpha_neuronal_grid=alpha_neuronal_grid,
                    alpha_exogenous_grid=alpha_exogenous_grid,
                    progress=progress,
                    outer_idx=outer_idx
                )
            else:  # bayesian
                best_alpha_n, best_alpha_e, inner_info = _select_dual_alphas(
                    inner_folds=inner_folds,
                    data_2d=data_2d,
                    X_exog=X_exog_full,
                    p=p,
                    method='bayesian_optimized',
                    alpha_neuronal_bounds=alpha_neuronal_bounds,
                    alpha_exogenous_bounds=alpha_exogenous_bounds,
                    n_initial_samples=n_initial_samples,
                    n_iterations=n_bo_iterations,
                    progress=progress,
                    outer_idx=outer_idx
                )

            # -----------------
            # Outer fit/eval with chosen alphas
            # -----------------
            from mvar import _zscore_on_indices  # use the same standardization helper

            # Z-score using train stats only; apply to all timepoints
            Z, _, _ = _zscore_on_indices(data_2d, fit_idx=train_idx)

            # Fit and evaluate
            train_r2, test_r2, overfit_gap, partition, model_summary = _fit_eval_overfitting(
                Z, X_exog_full, train_idx, test_idx, p, best_alpha_n, best_alpha_e
            )

            if progress:
                print(f"  → Outer {outer_idx} | p={p} | train R² = {train_r2:.4f} | "
                      f"test R² = {test_r2:.4f} | gap(train-test) = {overfit_gap:.4f}")

            # Store fold record
            fold_records[outer_idx] = {
                'p': p,
                'outer_fold_sizes': {
                    'train_T': int(len(train_idx)),
                    'test_T': int(len(test_idx)),
                },
                'alphas': {
                    'neuronal': float(best_alpha_n),
                    'exogenous': float(best_alpha_e),
                },
                'hyperopt_details': inner_info,
                'train_r2': float(train_r2) if np.isfinite(train_r2) else np.nan,
                'test_r2': float(test_r2) if np.isfinite(test_r2) else np.nan,
                'overfitting_score': float(overfit_gap) if np.isfinite(overfit_gap) else np.nan,
                'model': model_summary,
            }

            test_r2_list.append(test_r2)
            train_r2_list.append(train_r2)
            overfit_gap_list.append(overfit_gap)

        # Per-p summary
        mean_test_r2 = float(np.nanmean(test_r2_list)) if test_r2_list else np.nan
        std_test_r2 = float(np.nanstd(test_r2_list)) if test_r2_list else np.nan
        mean_train_r2 = float(np.nanmean(train_r2_list)) if train_r2_list else np.nan
        std_train_r2 = float(np.nanstd(train_r2_list)) if train_r2_list else np.nan
        mean_gap = float(np.nanmean(overfit_gap_list)) if overfit_gap_list else np.nan
        std_gap = float(np.nanstd(overfit_gap_list)) if overfit_gap_list else np.nan

        results['outer_folds'][p] = fold_records
        results['summary'][p] = {
            'mean_test_r2': mean_test_r2,
            'std_test_r2': std_test_r2,
            'mean_train_r2': mean_train_r2,
            'std_train_r2': std_train_r2,
            'mean_overfitting_gap': mean_gap,
            'std_overfitting_gap': std_gap,
            'n_folds': int(len(test_r2_list)),
            'overfitting_severity': (
                'high' if (mean_gap is not np.nan and mean_gap > 0.1)
                else 'moderate' if (mean_gap is not np.nan and mean_gap > 0.05)
                else 'low'
            )
        }
        if progress:
            print(f"\n=== Summary p={p} ===")
            print(f"  Train R²: {mean_train_r2:.4f} ± {std_train_r2:.4f}")
            print(f"  Test  R²: {mean_test_r2:.4f} ± {std_test_r2:.4f}")
            print(f"  Gap (train - test): {mean_gap:.4f} ± {std_gap:.4f} "
                  f"[{results['summary'][p]['overfitting_severity']} overfitting]")

    if progress:
        print("\nDone.")

    return results

