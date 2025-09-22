import numpy as np
import xarray as xr
from typing import Dict, List, Tuple
from tqdm.auto import tqdm

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import r2_score

# ----------------------------
# Helpers: standardization & lagged matrices
# ----------------------------

def _zscore_on_indices(data_2d: np.ndarray, fit_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Z-score columns (neurons) using only rows in fit_idx. Returns (Z, mean, std).
    data_2d: shape (T, N)
    fit_idx: 1D array of frame indices to compute mean/std
    """
    mu = data_2d[fit_idx].mean(axis=0)
    sd = data_2d[fit_idx].std(axis=0, ddof=0)
    sd[sd == 0] = 1.0  # avoid NaNs
    Z = (data_2d - mu) / sd
    return Z, mu, sd

def _valid_targets(indices: np.ndarray, p: int) -> np.ndarray:
    """
    From a set of frame indices for a split, return only those indices t
    whose all p lags (t-1...t-p) are also inside the same split.
    This prevents leakage across split boundaries.
    """
    idx_set = set(indices.tolist())
    valid = [t for t in indices if all((t - k) in idx_set for k in range(1, p + 1))]
    return np.array(valid, dtype=int)

def _build_xy(Z: np.ndarray, indices: np.ndarray, p: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build lagged design (X) and targets (Y) for MVAR with p lags.
    Z: standardized data, shape (T, N)
    indices: 1D array of frame indices to use as candidate targets
    returns: X (n_samples, p*N), Y (n_samples, N)
    """
    targets = _valid_targets(indices, p)
    if targets.size == 0:
        return np.empty((0, p * Z.shape[1])), np.empty((0, Z.shape[1]))
    N = Z.shape[1]
    # Stack lags: [r_{t-1}, r_{t-2}, ..., r_{t-p}]
    X_blocks = [Z[targets - k, :] for k in range(1, p + 1)]
    X = np.concatenate([blk for blk in X_blocks], axis=1)   # (T*, p*N)
    Y = Z[targets, :]                                       # (T*, N)
    return X, Y


def _build_xy_allow_cross(Z: np.ndarray, indices: np.ndarray, p: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build X,Y for given target indices allowing lags from anywhere in the session.
    Returns X, Y, targets_used.
    """
    if p == 0:
        targets = np.array(indices, dtype=int)
        return np.empty((targets.size, 0)), Z[targets], targets
    valid = [t for t in indices if t - p >= 0]  # only need lags inside global range
    if not valid:
        return np.empty((0, p * Z.shape[1])), np.empty((0, Z.shape[1])), np.array([], dtype=int)
    targets = np.array(valid, dtype=int)
    N = Z.shape[1]
    X_blocks = [Z[targets - k, :] for k in range(1, p + 1)]
    X = np.concatenate(X_blocks, axis=1)
    Y = Z[targets, :]
    return X, Y, targets


# ----------------------------
# Solver-agnostic fit/predict utilities (multi-output)
# ----------------------------

def _fit_multioutput(
    X: np.ndarray,
    Y: np.ndarray,
    solver: str,
    alpha: float,
    l1_ratio: float = 0.5,
    max_iter: int = 5000,
    tol: float = 1e-4
) -> Dict[str, np.ndarray]:
    """
    Fit a multi-output linear model with the requested solver.
    Always fits an intercept (fit_intercept=True), regardless of standardization.
    Returns dict with keys: 'coef' (N,D), 'intercept' (N,)
    """
    if X.shape[0] == 0:
        raise ValueError("Empty training set after lag filtering.")
    solver = solver.lower()
    T, D = X.shape
    N = Y.shape[1]

    if solver == 'ridge':
        model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=None)
        model.fit(X, Y)
        coef = model.coef_            # (N, D)
        intercept = model.intercept_  # (N,)
        return {'coef': coef, 'intercept': intercept}

    elif solver == 'lasso':
        coef = np.zeros((N, D), dtype=float)
        intercept = np.zeros((N,), dtype=float)
        # Fit each output independently (no shared-support coupling)
        for j in range(N):
            m = Lasso(alpha=float(alpha), fit_intercept=True, max_iter=max_iter, tol=tol, selection="cyclic")
            m.fit(X, Y[:, j])
            coef[j, :] = m.coef_
            intercept[j] = m.intercept_
        return {'coef': coef, 'intercept': intercept}

    elif solver == 'elasticnet':
        coef = np.zeros((N, D), dtype=float)
        intercept = np.zeros((N,), dtype=float)
        for j in range(N):
            m = ElasticNet(alpha=float(alpha), l1_ratio=float(l1_ratio),
                           fit_intercept=True, max_iter=max_iter, tol=tol, selection="cyclic")
            m.fit(X, Y[:, j])
            coef[j, :] = m.coef_
            intercept[j] = m.intercept_
        return {'coef': coef, 'intercept': intercept}

    else:
        raise ValueError(f"Unknown solver '{solver}'. Choose from 'ridge', 'lasso', 'elasticnet'.")

def _predict_multioutput_from_coef(X: np.ndarray, coef: np.ndarray, intercept: np.ndarray) -> np.ndarray:
    """Vectorized prediction given coef (N,D) and intercept (N,)."""
    if X.shape[0] == 0:
        return np.empty((0, coef.shape[0]))
    return X @ coef.T + intercept[np.newaxis, :]

def _coef_to_A(coef: np.ndarray, p: int, N: int) -> List[np.ndarray]:
    """
    Convert coefficients into list of A_k (each N x N), where rows = outputs (neurons),
    columns = predictors. coef is (N, p*N) containing only lag terms (no intercepts).
    """
    A_ks = []
    for k in range(p):
        sl = slice(k * N, (k + 1) * N)
        A_k = coef[:, sl]
        A_ks.append(A_k)
    return A_ks

# ----------------------------
# Inner-CV: choose hyperparams for given p
# ----------------------------

def _inner_cv_select_hyperparams(
    data_2d: np.ndarray,
    inner_folds: List[Dict[str, List[int]]],
    p: int,
    solver: str,
    alpha_grid: np.ndarray,
    l1_ratio_grid: np.ndarray = None,
    progress: bool = True,
    outer_idx: int = None,
    max_iter: int = 5000,
    tol: float = 1e-4
) -> Tuple[Tuple[float, float], Dict]:
    """
    For a fixed lag order p, run inner CV.
    Returns (best_alpha, best_l1_ratio) where best_l1_ratio is np.nan if not used.
    Also returns a dict of scores keyed by (alpha,) or (alpha,l1_ratio).
    """
    solver = solver.lower()
    use_l1_ratio = (solver == 'elasticnet')
    if not use_l1_ratio:
        l1_ratio_grid = np.array([np.nan], dtype=float)

    # Prepare score dict
    key_fmt = (lambda a, r: (float(a), float(r))) if use_l1_ratio else (lambda a, r: (float(a),))
    scores = {key_fmt(a, r): [] for a in alpha_grid for r in l1_ratio_grid}

    total_iters = len(inner_folds) * len(alpha_grid) * len(l1_ratio_grid)
    pbar = tqdm(total=total_iters, desc=f"Outer {outer_idx} | p={p} | Inner-CV", leave=False) if progress else None

    for inner in inner_folds:
        train_idx = np.array(inner['train'], dtype=int)
        val_idx   = np.array(inner['validation'], dtype=int)

        # Standardize on inner-train only
        Z, _, _ = _zscore_on_indices(data_2d, fit_idx=train_idx)

        # Build train/val matrices (respect lags)
        Xtr, Ytr = _build_xy(Z, train_idx, p)
        Xva, Yva = _build_xy(Z, val_idx, p)

        if Xtr.shape[0] == 0 or Xva.shape[0] == 0:
            for a in alpha_grid:
                for r in l1_ratio_grid:
                    scores[key_fmt(a, r)].append(np.nan)
                    if pbar is not None: pbar.update(1)
            continue

        for a in alpha_grid:
            for r in l1_ratio_grid:
                params = dict(alpha=float(a))
                if use_l1_ratio:
                    params['l1_ratio'] = float(r)
                fitted = _fit_multioutput(Xtr, Ytr, solver=solver, max_iter=max_iter, tol=tol, **params)
                Yhat = _predict_multioutput_from_coef(Xva, fitted['coef'], fitted['intercept'])
                r2 = r2_score(Yva, Yhat, multioutput='uniform_average')
                scores[key_fmt(a, r)].append(r2)
                if pbar is not None: pbar.update(1)

    if pbar is not None:
        pbar.close()

    # Aggregate & choose best (prefer larger alpha on ties for stability; and mid l1_ratio ~0.5 on ties)
    def tie_breaker(key, mean_score):
        if use_l1_ratio:
            a, r = key
            return (mean_score, -a, -abs(r - 0.5))
        else:
            (a,) = key
            return (mean_score, -a)

    mean_scores = {k: (np.nanmean(v) if len(v) else -np.inf) for k, v in scores.items()}
    best_key = max(mean_scores.items(), key=lambda kv: tie_breaker(kv[0], kv[1]))[0]
    if use_l1_ratio:
        best_alpha, best_l1 = best_key
        return (float(best_alpha), float(best_l1)), {'mean_scores': mean_scores, 'raw': scores}
    else:
        (best_alpha,) = best_key
        return (float(best_alpha), float('nan')), {'mean_scores': mean_scores, 'raw': scores}

# ----------------------------
# Outer-CV: evaluate chosen hyperparams and collect results
# ----------------------------

def run_mvar_nested_cv(
    activity_traces: xr.DataArray,
    frame_nested_folds: Dict[int, Dict],
    lag_grid: List[int] = [1],
    alpha_grid: np.ndarray = None,
    solver: str = 'ridge',
    l1_ratio_grid: np.ndarray = None,
    max_iter: int = 5000,
    tol: float = 1e-4,
    progress: bool = True
) -> Dict:
    """
    activity_traces: xarray DataArray with dims ('timestamps', 'cell_roi_id')
    frame_nested_folds: nested folds (outer -> {train, test, inner_folds})
    lag_grid: list of p values to try
    alpha_grid: hyperparameter grid for alpha (λ). Defaults depend on solver.
    solver: 'ridge' | 'lasso' | 'elasticnet'
    l1_ratio_grid: only used when solver='elasticnet' (defaults to np.linspace(0.1, 0.9, 9))
    """
    solver = solver.lower()
    if alpha_grid is None:
        # Conservative defaults
        alpha_grid = np.logspace(-1, 5, 20) if solver == 'ridge' else np.logspace(-2, 4, 20)
    if (solver == 'elasticnet') and (l1_ratio_grid is None):
        l1_ratio_grid = np.linspace(0.1, 0.9, 9)
    if (solver != 'elasticnet') and (l1_ratio_grid is not None):
        # ignore provided l1_ratio_grid for non-elasticnet solvers
        l1_ratio_grid = None

    assert ('timestamps' in activity_traces.dims) and ('cell_roi_id' in activity_traces.dims)
    data_2d = activity_traces.transpose('timestamps', 'cell_roi_id').values  # (T, N)
    T, N = data_2d.shape

    results = {
        'config': {
            'solver': solver,
            'alpha_grid': np.asarray(alpha_grid).tolist(),
            'l1_ratio_grid': (np.asarray(l1_ratio_grid).tolist() if l1_ratio_grid is not None else None),
            'lag_grid': list(lag_grid),
            'fit_intercept': True,
            'max_iter': int(max_iter),
            'tol': float(tol)
        },
        'outer_folds': {},
        'summary': {}
    }

    # Top-level progress over outer folds
    outer_keys = list(frame_nested_folds.keys())
    outer_iter = tqdm(outer_keys, desc="Outer folds", leave=True) if progress else outer_keys

    for outer_idx in outer_iter:
        results['outer_folds'][outer_idx] = {}
        outer = frame_nested_folds[outer_idx]
        outer_train_idx = np.array(outer['train'], dtype=int)
        outer_test_idx  = np.array(outer['test'], dtype=int)
        inner_folds     = outer['inner_folds']

        # Progress over lag orders within this outer fold
        lag_iter = tqdm(lag_grid, desc=f"Outer {outer_idx} | lag orders", leave=False) if progress else lag_grid

        for p in lag_iter:
            # Select hyperparams by inner CV
            (best_alpha, best_l1), inner_info = _inner_cv_select_hyperparams(
                data_2d=data_2d,
                inner_folds=inner_folds,
                p=p,
                solver=solver,
                alpha_grid=np.asarray(alpha_grid),
                l1_ratio_grid=(np.asarray(l1_ratio_grid) if l1_ratio_grid is not None else None),
                progress=progress,
                outer_idx=outer_idx,
                max_iter=max_iter,
                tol=tol
            )

            # Refit on outer-train (standardize on outer-train only), eval on outer-test
            Z_outer, _, _ = _zscore_on_indices(data_2d, fit_idx=outer_train_idx)
            Xtr, Ytr = _build_xy(Z_outer, outer_train_idx, p)
            Xte, Yte = _build_xy(Z_outer, outer_test_idx, p)

            if Xtr.shape[0] == 0 or Xte.shape[0] == 0:
                test_r2_mean = np.nan
                test_r2_per_neuron = np.full((N,), np.nan)
                train_r2_mean = np.nan
                train_r2_per_neuron = np.full((N,), np.nan)
                A_ks = [np.full((N, N), np.nan) for _ in range(p)]
                intercept = np.full((N,), np.nan)
                coef = np.full((N, p * N), np.nan)
            else:
                fit_kwargs = dict(alpha=best_alpha)
                if solver == 'elasticnet':
                    fit_kwargs['l1_ratio'] = best_l1
                fitted = _fit_multioutput(Xtr, Ytr, solver=solver, max_iter=max_iter, tol=tol, **fit_kwargs)
                coef = fitted['coef']
                intercept = fitted['intercept']

                # Train / test predictions & per-neuron R^2
                Yhat_tr = _predict_multioutput_from_coef(Xtr, coef, intercept)
                Yhat_te = _predict_multioutput_from_coef(Xte, coef, intercept)
                train_r2_per_neuron = np.array([r2_score(Ytr[:, j], Yhat_tr[:, j]) for j in range(N)])
                test_r2_per_neuron  = np.array([r2_score(Yte[:, j], Yhat_te[:, j]) for j in range(N)])
                train_r2_mean = float(np.nanmean(train_r2_per_neuron))
                test_r2_mean  = float(np.nanmean(test_r2_per_neuron))
                A_ks = _coef_to_A(coef, p=p, N=N)

            results['outer_folds'][outer_idx][p] = {
                'best_alpha': float(best_alpha),
                'best_l1_ratio': (float(best_l1) if solver == 'elasticnet' else None),
                'inner_val_scores': inner_info,  # contains mean_scores and raw fold-wise scores
                'outer_train_r2_mean': float(train_r2_mean),
                'outer_train_r2_per_neuron': train_r2_per_neuron,
                'outer_test_r2_mean': float(test_r2_mean),
                'outer_test_r2_per_neuron': test_r2_per_neuron,
                'A_matrices': A_ks,             # list of A_k (N x N)
                'intercept': intercept           # (N,)
            }

        if progress and isinstance(lag_iter, tqdm):
            lag_iter.close()

    # Summary across outer folds
    summary = {'cell_roi_id': activity_traces['cell_roi_id'].values.tolist()}
    for p in lag_grid:
        test_means = []
        for outer_idx in results['outer_folds']:
            test_means.append(results['outer_folds'][outer_idx][p]['outer_test_r2_mean'])
        summary[p] = {
            'mean_outer_test_r2': float(np.nanmean(test_means)),
            'std_outer_test_r2': float(np.nanstd(test_means)),
        }
    results['summary'] = summary
    return results

# ----------------------------
# Example usage
# ----------------------------
# results = run_mvar_nested_cv(
#     activity_traces=activity_trace,
#     frame_nested_folds=frame_nested_folds,
#     lag_grid=[1,2,3],
#     solver='elasticnet',               # 'ridge' | 'lasso' | 'elasticnet'
#     alpha_grid=np.logspace(-3, 1, 12),
#     l1_ratio_grid=np.linspace(0.1, 0.9, 9),
#     max_iter=10000,
#     tol=1e-4,
#     progress=True
# )
# print("Mean outer-test R² by lag:", results['summary'])
