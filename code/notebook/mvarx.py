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

from hyperparameter_bayesian import BayesianOptimizer, OptimizedBayesianOptimizer, QuasiRandomOptimizer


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

# ----------------------------
# Grid Search with 2-Step Adaptive Refinement
# ----------------------------

def _inner_cv_select_dual_alphas_grid(data_2d: np.ndarray,
                                     X_exog: np.ndarray,
                                     inner_folds: List[Dict[str, List[int]]],
                                     p: int,
                                     alpha_neuronal_grid: np.ndarray = None,
                                     alpha_exogenous_grid: np.ndarray = None,
                                     progress: bool = True,
                                     outer_idx: int = None) -> Tuple[float, float, Dict]:
    """
    2-Step Adaptive Grid Search:
    Step 1: Coarse grid search with default resolution
    Step 2: Fine grid search around best region if optimal is at boundary
    """
    from mvar import _zscore_on_indices
    
    # Default grids if not provided
    if alpha_neuronal_grid is None:
        alpha_neuronal_grid = np.logspace(-2, 3, 7)  # 0.01 to 1000
    if alpha_exogenous_grid is None:
        alpha_exogenous_grid = np.logspace(-2, 3, 7)  # 0.01 to 1000
    
    if progress:
        print(f"  2-Step Grid Search: Initial {len(alpha_neuronal_grid)}×{len(alpha_exogenous_grid)} grid")
    
    def evaluate_grid(neuro_grid, exog_grid, desc_suffix=""):
        """Evaluate a grid of alpha combinations."""
        score_grid = {}
        best_score = -np.inf
        best_alphas = (neuro_grid[0], exog_grid[0])
        
        total_combinations = len(neuro_grid) * len(exog_grid)
        pbar = None
        if progress:
            pbar = tqdm(total=total_combinations * len(inner_folds),
                       desc=f"Outer {outer_idx} | p={p} | Grid{desc_suffix}",
                       leave=False)
        
        for alpha_n in neuro_grid:
            for alpha_e in exog_grid:
                fold_scores = []
                
                for inner in inner_folds:
                    train_idx = np.array(inner['train'], dtype=int)
                    val_idx = np.array(inner['validation'], dtype=int)
                    
                    Z, _, _ = _zscore_on_indices(data_2d, fit_idx=train_idx)
                    Xtr, Ytr, partition = _build_mvarx_xy(Z, X_exog, train_idx, p)
                    Xva, Yva, _ = _build_mvarx_xy(Z, X_exog, val_idx, p)
                    
                    if Xtr.shape[0] == 0 or Xva.shape[0] == 0:
                        fold_scores.append(np.nan)
                        if pbar: pbar.update(1)
                        continue
                    
                    model = _fit_dual_ridge(Xtr, Ytr, alpha_n, alpha_e, partition)
                    Yhat = model.predict(Xva)
                    r2 = r2_score(Yva, Yhat, multioutput='uniform_average')
                    fold_scores.append(r2)
                    
                    if pbar: pbar.update(1)
                
                mean_score = np.nanmean(fold_scores) if fold_scores else -np.inf
                score_grid[(float(alpha_n), float(alpha_e))] = {
                    'mean_score': mean_score,
                    'fold_scores': fold_scores
                }
                
                if mean_score > best_score:
                    best_score = mean_score
                    best_alphas = (float(alpha_n), float(alpha_e))
        
        if pbar:
            pbar.close()
            
        return best_alphas, best_score, score_grid
    
    # Step 1: Initial coarse grid search
    best_alphas, best_score, initial_score_grid = evaluate_grid(
        alpha_neuronal_grid, alpha_exogenous_grid
    )
    best_alpha_n, best_alpha_e = best_alphas
    
    # Step 2: Check if refinement is needed (optimal at boundary)
    neuro_at_boundary = (best_alpha_n == alpha_neuronal_grid.min() or 
                        best_alpha_n == alpha_neuronal_grid.max())
    exog_at_boundary = (best_alpha_e == alpha_exogenous_grid.min() or 
                       best_alpha_e == alpha_exogenous_grid.max())
    
    final_score_grid = initial_score_grid
    
    if neuro_at_boundary or exog_at_boundary:
        if progress:
            boundary_params = []
            if neuro_at_boundary: boundary_params.append(f"neuronal({best_alpha_n:.1e})")
            if exog_at_boundary: boundary_params.append(f"exogenous({best_alpha_e:.1e})")
            print(f"  → Boundary detected: {', '.join(boundary_params)}")
            print(f"  → Expanding search space for refinement")
        
        # Create expanded refined grids
        refined_neuro_grid = alpha_neuronal_grid.copy()
        refined_exog_grid = alpha_exogenous_grid.copy()
        
        # Expand neuronal grid if at boundary
        if neuro_at_boundary:
            if best_alpha_n == alpha_neuronal_grid.min():
                # Extend lower bound
                new_min = max(best_alpha_n / 100, 1e-6)
                refined_neuro_grid = np.logspace(np.log10(new_min), np.log10(best_alpha_n * 10), 7)
            else:  # at max
                # Extend upper bound  
                new_max = min(best_alpha_n * 100, 1e6)
                refined_neuro_grid = np.logspace(np.log10(best_alpha_n / 10), np.log10(new_max), 7)
        else:
            # Focus around best value
            neuro_idx = np.argmin(np.abs(alpha_neuronal_grid - best_alpha_n))
            start_idx = max(0, neuro_idx - 1)
            end_idx = min(len(alpha_neuronal_grid), neuro_idx + 2)
            if end_idx - start_idx >= 2:
                refined_neuro_grid = np.logspace(
                    np.log10(alpha_neuronal_grid[start_idx]), 
                    np.log10(alpha_neuronal_grid[end_idx-1]), 5
                )
        
        # Expand exogenous grid if at boundary
        if exog_at_boundary:
            if best_alpha_e == alpha_exogenous_grid.min():
                # Extend lower bound
                new_min = max(best_alpha_e / 100, 1e-6) 
                refined_exog_grid = np.logspace(np.log10(new_min), np.log10(best_alpha_e * 10), 7)
            else:  # at max
                # Extend upper bound
                new_max = min(best_alpha_e * 100, 1e6)
                refined_exog_grid = np.logspace(np.log10(best_alpha_e / 10), np.log10(new_max), 7)
        else:
            # Focus around best value
            exog_idx = np.argmin(np.abs(alpha_exogenous_grid - best_alpha_e))
            start_idx = max(0, exog_idx - 1)
            end_idx = min(len(alpha_exogenous_grid), exog_idx + 2)
            if end_idx - start_idx >= 2:
                refined_exog_grid = np.logspace(
                    np.log10(alpha_exogenous_grid[start_idx]),
                    np.log10(alpha_exogenous_grid[end_idx-1]), 5
                )
        
        if progress:
            print(f"  → Refined grid: {len(refined_neuro_grid)}×{len(refined_exog_grid)}")
        
        # Step 2: Refined grid search
        refined_best_alphas, refined_best_score, refined_score_grid = evaluate_grid(
            refined_neuro_grid, refined_exog_grid, " (Refined)"
        )
        
        # Use refined results if better
        if refined_best_score > best_score:
            best_alpha_n, best_alpha_e = refined_best_alphas
            final_score_grid = refined_score_grid
    
    if progress:
        print(f"  → Final: α_neuronal={best_alpha_n:.2e}, α_exogenous={best_alpha_e:.2e}")
        ratio = best_alpha_n / best_alpha_e if best_alpha_e > 0 else np.inf
        print(f"  → Regularization ratio: {ratio:.1f}x")
    
    return best_alpha_n, best_alpha_e, final_score_grid

# ----------------------------
# Bayesian Optimization with Adaptive Bounds
# ----------------------------



def _inner_cv_select_dual_alphas_bayesian(data_2d: np.ndarray,
                                         X_exog: np.ndarray,
                                         inner_folds: List[Dict[str, List[int]]],
                                         p: int,
                                         alpha_neuronal_bounds: Tuple[float, float] = (1e-2, 1e3),
                                         alpha_exogenous_bounds: Tuple[float, float] = (1e-2, 1e3),
                                         n_initial_samples: int = 8,
                                         n_bo_iterations: int = 15,
                                         boundary_tolerance: float = 0.1,
                                         max_expansions: int = 1,
                                         expansion_factor: float = 100.0,
                                         progress: bool = True,
                                         outer_idx: int = None) -> Tuple[float, float, Dict]:
    """
    2-Step Adaptive Bayesian Optimization:
    Step 1: Initial Bayesian optimization within given bounds
    Step 2: If optimal is near boundary, expand bounds and refine
    """
    from mvar import _zscore_on_indices
    
    if progress:
        print(f"  2-Step Bayesian optimization: {n_initial_samples} initial + {n_bo_iterations} BO iterations")
    
    def evaluate_params(alpha_neuronal: float, alpha_exogenous: float) -> float:
        """Evaluate hyperparameters via cross-validation."""
        fold_scores = []
        
        for inner in inner_folds:
            train_idx = np.array(inner['train'], dtype=int)
            val_idx = np.array(inner['validation'], dtype=int)
            
            Z, _, _ = _zscore_on_indices(data_2d, fit_idx=train_idx)
            Xtr, Ytr, partition = _build_mvarx_xy(Z, X_exog, train_idx, p)
            Xva, Yva, _ = _build_mvarx_xy(Z, X_exog, val_idx, p)
            
            if Xtr.shape[0] == 0 or Xva.shape[0] == 0:
                fold_scores.append(np.nan)
                continue
                
            model = _fit_dual_ridge(Xtr, Ytr, alpha_neuronal, alpha_exogenous, partition)
            Yhat = model.predict(Xva)
            r2 = r2_score(Yva, Yhat, multioutput='uniform_average')
            fold_scores.append(r2)
        
        return np.nanmean(fold_scores) if fold_scores else -np.inf
    
    def run_bayesian_round(neuro_bounds, exog_bounds, desc_suffix=""):
        """Run one round of Bayesian optimization."""
        bounds = [neuro_bounds, exog_bounds]
        
        bo = BayesianOptimizer(
            bounds=bounds,
            acquisition_func='ei',
            xi=0.01,
            random_state=42 + (outer_idx if outer_idx else 0)
        )
        
        total_evaluations = n_initial_samples + n_bo_iterations
        pbar = None
        if progress:
            pbar = tqdm(total=total_evaluations,
                       desc=f"Outer {outer_idx} | p={p} | Bayesian{desc_suffix}",
                       leave=False)
        
        # Phase 1: Random initialization
        for i in range(n_initial_samples):
            params = np.array([
                np.random.uniform(*neuro_bounds),
                np.random.uniform(*exog_bounds)
            ])
            
            score = evaluate_params(params[0], params[1])
            bo.update(params, score)
            
            if pbar: pbar.update(1)
        
        # Phase 2: Bayesian optimization iterations
        for i in range(n_bo_iterations):
            next_params = bo.suggest_next_params()
            score = evaluate_params(next_params[0], next_params[1])
            bo.update(next_params, score)
            
            if pbar: pbar.update(1)
        
        if pbar: pbar.close()
        
        return bo.get_best_params()
    
    # Step 1: Initial Bayesian optimization
    best_params, best_score = run_bayesian_round(
        alpha_neuronal_bounds, alpha_exogenous_bounds
    )
    
    # Step 2: Check if refinement is needed (optimal near boundary)
    best_alpha_n, best_alpha_e = best_params
    
    neuro_range = alpha_neuronal_bounds[1] - alpha_neuronal_bounds[0]
    exog_range = alpha_exogenous_bounds[1] - alpha_exogenous_bounds[0]
    
    neuro_near_boundary = ((best_alpha_n - alpha_neuronal_bounds[0]) / neuro_range < boundary_tolerance or
                          (alpha_neuronal_bounds[1] - best_alpha_n) / neuro_range < boundary_tolerance)
    exog_near_boundary = ((best_alpha_e - alpha_exogenous_bounds[0]) / exog_range < boundary_tolerance or
                         (alpha_exogenous_bounds[1] - best_alpha_e) / exog_range < boundary_tolerance)
    
    evaluation_history = {'n_expansions': 0, 'expansion_details': []}
    
    if (neuro_near_boundary or exog_near_boundary) and max_expansions > 0:
        if progress:
            boundary_params = []
            if neuro_near_boundary: boundary_params.append(f"neuronal({best_alpha_n:.1e})")
            if exog_near_boundary: boundary_params.append(f"exogenous({best_alpha_e:.1e})")
            print(f"  → Boundary proximity detected: {', '.join(boundary_params)}")
            print(f"  → Expanding search space for refinement")
        
        # Expand bounds
        if neuro_near_boundary:
            center = best_alpha_n
            expanded_neuro_bounds = (
                max(center / expansion_factor, 1e-6),
                min(center * expansion_factor, 1e6)
            )
        else:
            expanded_neuro_bounds = alpha_neuronal_bounds
            
        if exog_near_boundary:
            center = best_alpha_e  
            expanded_exog_bounds = (
                max(center / expansion_factor, 1e-6),
                min(center * expansion_factor, 1e6)
            )
        else:
            expanded_exog_bounds = alpha_exogenous_bounds
        
        if progress:
            print(f"  → Expanded neuronal: [{expanded_neuro_bounds[0]:.1e}, {expanded_neuro_bounds[1]:.1e}]")
            print(f"  → Expanded exogenous: [{expanded_exog_bounds[0]:.1e}, {expanded_exog_bounds[1]:.1e}]")
        
        # Step 2: Refined Bayesian optimization
        refined_best_params, refined_best_score = run_bayesian_round(
            expanded_neuro_bounds, expanded_exog_bounds, " (Refined)"
        )
        
        if refined_best_score > best_score:
            best_params = refined_best_params
            best_score = refined_best_score
        
        evaluation_history = {
            'n_expansions': 1,
            'expansion_details': [{
                'original_bounds': (alpha_neuronal_bounds, alpha_exogenous_bounds),
                'expanded_bounds': (expanded_neuro_bounds, expanded_exog_bounds),
                'boundary_triggers': {
                    'neuronal': neuro_near_boundary,
                    'exogenous': exog_near_boundary
                }
            }]
        }
    
    best_alpha_n, best_alpha_e = best_params
    
    if progress:
        print(f"  → Final: α_neuronal={best_alpha_n:.2e}, α_exogenous={best_alpha_e:.2e}")
        ratio = best_alpha_n / best_alpha_e if best_alpha_e > 0 else np.inf
        print(f"  → Regularization ratio: {ratio:.1f}x")
        print(f"  → Best CV score: {best_score:.4f}")
    
    return best_alpha_n, best_alpha_e, evaluation_history


def _inner_cv_select_dual_alphas_fast_bayesian(data_2d: np.ndarray,
                                              X_exog: np.ndarray,
                                              inner_folds: List[Dict[str, List[int]]],
                                              p: int,
                                              alpha_neuronal_bounds: Tuple[float, float] = (1e-2, 1e3),
                                              alpha_exogenous_bounds: Tuple[float, float] = (1e-2, 1e3),
                                              n_initial_samples: int = 5,  # Reduced
                                              n_bo_iterations: int = 10,   # Reduced 
                                              progress: bool = True,
                                              outer_idx: int = None) -> Tuple[float, float, Dict]:
    """
    Fast Bayesian optimization with reduced overhead.
    """
    from mvar import _zscore_on_indices
    
    if progress:
        print(f"  Fast Bayesian: {n_initial_samples} initial + {n_bo_iterations} iterations")
    
    def evaluate_params(alpha_neuronal: float, alpha_exogenous: float) -> float:
        """Evaluate hyperparameters via cross-validation."""
        fold_scores = []
        
        for inner in inner_folds:
            train_idx = np.array(inner['train'], dtype=int)
            val_idx = np.array(inner['validation'], dtype=int)
            
            Z, _, _ = _zscore_on_indices(data_2d, fit_idx=train_idx)
            Xtr, Ytr, partition = _build_mvarx_xy(Z, X_exog, train_idx, p)
            Xva, Yva, _ = _build_mvarx_xy(Z, X_exog, val_idx, p)
            
            if Xtr.shape[0] == 0 or Xva.shape[0] == 0:
                fold_scores.append(np.nan)
                continue
                
            model = _fit_dual_ridge(Xtr, Ytr, alpha_neuronal, alpha_exogenous, partition)
            Yhat = model.predict(Xva)
            r2 = r2_score(Yva, Yhat, multioutput='uniform_average')
            fold_scores.append(r2)
        
        return np.nanmean(fold_scores) if fold_scores else -np.inf
    
    # Use optimized Bayesian optimizer
    bounds = [alpha_neuronal_bounds, alpha_exogenous_bounds]
    bo = OptimizedBayesianOptimizer(bounds=bounds, random_state=42)
    
    total_evaluations = n_initial_samples + n_bo_iterations
    
    # Random initialization
    for i in range(n_initial_samples):
        params = np.array([
            np.random.uniform(*alpha_neuronal_bounds),
            np.random.uniform(*alpha_exogenous_bounds)
        ])
        score = evaluate_params(params[0], params[1])
        bo.update(params, score)
    
    # Optimized BO iterations  
    for i in range(n_bo_iterations):
        next_params = bo.suggest_next_params()
        score = evaluate_params(next_params[0], next_params[1])
        bo.update(next_params, score)
    
    best_params, best_score = bo.get_best_params()
    
    return best_params[0], best_params[1], {'method': 'fast_bayesian'}

# ----------------------------
# Main MVARX function (simplified)
# ----------------------------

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
            # Inner CV: pick alphas
            # -----------------
            if hyperopt_method == 'grid':
                best_alpha_n, best_alpha_e, inner_info = _inner_cv_select_dual_alphas_grid(
                    data_2d=data_2d,
                    X_exog=X_exog_full,
                    inner_folds=inner_folds,
                    p=p,
                    alpha_neuronal_grid=alpha_neuronal_grid,
                    alpha_exogenous_grid=alpha_exogenous_grid,
                    progress=progress,
                    outer_idx=outer_idx
                )
            elif hyperopt_method == 'bayesian':
                best_alpha_n, best_alpha_e, inner_info = _inner_cv_select_dual_alphas_bayesian(
                    data_2d=data_2d,
                    X_exog=X_exog_full,
                    inner_folds=inner_folds,
                    p=p,
                    alpha_neuronal_bounds=alpha_neuronal_bounds,
                    alpha_exogenous_bounds=alpha_exogenous_bounds,
                    n_initial_samples=n_initial_samples,
                    n_bo_iterations=n_bo_iterations,
                    progress=progress,
                    outer_idx=outer_idx
                )
            else:
                raise ValueError("hyperopt_method must be 'grid' or 'bayesian'")

            # -----------------
            # Outer fit/eval with chosen alphas
            # -----------------
            from mvar import _zscore_on_indices  # use the same standardization helper

            # Z-score using train stats only; apply to all timepoints
            Z, mu, sigma = _zscore_on_indices(data_2d, fit_idx=train_idx)

            # Build designs
            Xtr, Ytr, partition = _build_mvarx_xy(Z, X_exog_full, train_idx, p)
            Xte, Yte, _ = _build_mvarx_xy(Z, X_exog_full, test_idx, p)

            if Xtr.shape[0] == 0 or Xte.shape[0] == 0:
                if progress:
                    print("  ! Empty train/test after lag filtering; recording NaN R²")
                test_r2 = np.nan
                model_summary = {'coef_shape': None}
            else:
                model = _fit_dual_ridge(
                    X=Xtr,
                    Y=Ytr,
                    alpha_neuronal=best_alpha_n,
                    alpha_exogenous=best_alpha_e,
                    partition_info=partition
                )
                Yhat = model.predict(Xte)
                test_r2 = r2_score(Yte, Yhat, multioutput='uniform_average')
                model_summary = {
                    'coef_shape': tuple(model.coef_.shape),
                    'alpha_neuronal': float(best_alpha_n),
                    'alpha_exogenous': float(best_alpha_e),
                }

            if progress:
                print(f"  → Outer {outer_idx} | p={p} | test R² = {test_r2:.4f}")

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
                'test_r2': float(test_r2) if np.isfinite(test_r2) else np.nan,
                'model': model_summary,  # keep lightweight summary (coeffs can be huge)
            }

            test_r2_list.append(test_r2)

        # Per-p summary
        mean_r2 = float(np.nanmean(test_r2_list)) if len(test_r2_list) else np.nan
        std_r2 = float(np.nanstd(test_r2_list)) if len(test_r2_list) else np.nan

        results['outer_folds'][p] = fold_records
        results['summary'][p] = {
            'mean_test_r2': mean_r2,
            'std_test_r2': std_r2,
            'n_folds': int(len(test_r2_list)),
        }

        if progress:
            print(f"\n=== Summary p={p}: mean R²={mean_r2:.4f} ± {std_r2:.4f} "
                  f"(n={len(test_r2_list)}) ===")

    if progress:
        print("\nDone.")

    return results

