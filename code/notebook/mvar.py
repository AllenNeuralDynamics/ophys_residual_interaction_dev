import numpy as np
import xarray as xr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from typing import Dict, List, Tuple
from tqdm.auto import tqdm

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

def _fit_ridge_multioutput(X: np.ndarray, Y: np.ndarray, alpha: float) -> Ridge:
    """
    Fit multioutput ridge (shared alpha) with no intercept (data already z-scored).
    """
    if X.shape[0] == 0:
        raise ValueError("Empty training set after lag filtering.")
    model = Ridge(alpha=alpha, fit_intercept=False, solver='auto', random_state=None)
    model.fit(X, Y)  # Sklearn fits targets column-wise with same penalty
    return model

def _predict_multioutput(model: Ridge, X: np.ndarray) -> np.ndarray:
    if X.shape[0] == 0:
        return np.empty((0, model.coef_.shape[0]))
    return model.predict(X)

def _coef_to_A(model: Ridge, p: int, N: int) -> List[np.ndarray]:
    """
    Convert ridge coefficients into list of A_k (each N x N), where rows = outputs (neurons),
    columns = predictors. Sklearn's coef_ has shape (N, p*N).
    """
    A_ks = []
    for k in range(p):
        sl = slice(k * N, (k + 1) * N)
        # coef_: (N_out, p*N). We want A_k with shape (N_out, N_in)
        A_k = model.coef_[:, sl]
        A_ks.append(A_k)
    return A_ks

# ----------------------------
# Inner-CV: choose alpha for given p
# ----------------------------

def _inner_cv_select_alpha(data_2d: np.ndarray,
                           inner_folds: List[Dict[str, List[int]]],
                           p: int,
                           alphas: np.ndarray,
                           progress: bool = True,
                           outer_idx: int = None) -> Tuple[float, Dict[float, List[float]]]:
    """
    For a fixed lag order p, run inner CV over a grid of alphas.
    Adds tqdm progress over (inner folds × alphas) when progress=True.
    """
    alpha_scores = {float(a): [] for a in alphas}

    # Total iterations = (#inner folds that have data) * len(alphas)
    # We'll build the bar incrementally to keep code simple.
    pbar = None
    if progress:
        pbar = tqdm(total=len(inner_folds) * len(alphas),
                    desc=f"Outer {outer_idx} | p={p} | Inner-CV",
                    leave=False)

    for inner in inner_folds:
        train_idx = np.array(inner['train'], dtype=int)
        val_idx   = np.array(inner['validation'], dtype=int)

        # Standardize on inner-train only (no leakage)
        Z, _, _ = _zscore_on_indices(data_2d, fit_idx=train_idx)

        # Build train/val matrices
        Xtr, Ytr = _build_xy(Z, train_idx, p)
        Xva, Yva = _build_xy(Z, val_idx, p)

        if Xtr.shape[0] == 0 or Xva.shape[0] == 0:
            # No samples for this split at this p → record NaNs and advance bar
            for a in alphas:
                alpha_scores[float(a)].append(np.nan)
                if pbar is not None: pbar.update(1)
            continue

        for a in alphas:
            model = _fit_ridge_multioutput(Xtr, Ytr, alpha=float(a))
            Yhat = _predict_multioutput(model, Xva)
            r2 = r2_score(Yva, Yhat, multioutput='uniform_average')
            alpha_scores[float(a)].append(r2)
            if pbar is not None: pbar.update(1)

    if pbar is not None:
        pbar.close()

    # Aggregate (ignore NaNs)
    mean_scores = {a: (np.nanmean(sc) if len(sc) else -np.inf) for a, sc in alpha_scores.items()}
    # Pick alpha with best mean score; tie-breaker prefers larger alpha for stability
    best_alpha = max(mean_scores.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return best_alpha, alpha_scores

# ----------------------------
# Outer-CV: evaluate chosen alpha and collect results
# ----------------------------

def run_mvar_nested_cv(activity_traces: xr.DataArray,
                       frame_nested_folds: Dict[int, Dict],
                       lag_grid: List[int] = [1, 2, 3],
                       alpha_grid: np.ndarray = None,
                       progress: bool = True) -> Dict:
    """
    activity_traces: xarray DataArray with dims ('timestamps', 'cell_roi_id')
    frame_nested_folds: nested folds (outer -> {train, test, inner_folds})
    lag_grid: list of p values to try
    alpha_grid: ridge alphas (logspace by default)
    progress: show tqdm progress bars if True
    """
    if alpha_grid is None:
        alpha_grid = np.logspace(-4, 4, 20)

    assert ('timestamps' in activity_traces.dims) and ('cell_roi_id' in activity_traces.dims)
    data_2d = activity_traces.transpose('timestamps', 'cell_roi_id').values  # (T, N)
    T, N = data_2d.shape

    results = {'outer_folds': {}, 'summary': {}}

    # Top-level progress over outer folds
    outer_keys = list(frame_nested_folds.keys())
    outer_iter = outer_keys
    if progress:
        outer_iter = tqdm(outer_keys, desc="Outer folds", leave=True)

    for outer_idx in outer_iter:
        results['outer_folds'][outer_idx] = {}
        outer = frame_nested_folds[outer_idx]
        outer_train_idx = np.array(outer['train'], dtype=int)
        outer_test_idx  = np.array(outer['test'], dtype=int)
        inner_folds     = outer['inner_folds']

        # Progress over lag orders within this outer fold
        lag_iter = lag_grid
        lag_bar = None
        if progress:
            lag_bar = tqdm(lag_grid, desc=f"Outer {outer_idx} | lag orders", leave=False)

        for p in lag_iter:
            # Inner-CV select alpha (shows its own nested bar)
            best_alpha, inner_scores = _inner_cv_select_alpha(
                data_2d=data_2d,
                inner_folds=inner_folds,
                p=p,
                alphas=alpha_grid,
                progress=progress,
                outer_idx=outer_idx
            )

            # Refit on outer-train (standardize on outer-train only), eval on outer-test
            Z_outer, _, _ = _zscore_on_indices(data_2d, fit_idx=outer_train_idx)
            Xtr, Ytr = _build_xy(Z_outer, outer_train_idx, p)
            Xte, Yte = _build_xy(Z_outer, outer_test_idx, p)

            if Xtr.shape[0] == 0 or Xte.shape[0] == 0:
                test_r2_mean = np.nan
                test_r2_per_neuron = np.full((N,), np.nan)
                A_ks = [np.full((N, N), np.nan) for _ in range(p)]
            else:
                model = _fit_ridge_multioutput(Xtr, Ytr, alpha=best_alpha)
                Yhat = _predict_multioutput(model, Xte)
                test_r2_per_neuron = np.array([r2_score(Yte[:, j], Yhat[:, j]) for j in range(N)])
                test_r2_mean = float(np.nanmean(test_r2_per_neuron))
                A_ks = _coef_to_A(model, p=p, N=N)

            results['outer_folds'][outer_idx][p] = {
                'best_alpha': best_alpha,
                'inner_val_scores': inner_scores,
                'outer_test_r2_mean': float(test_r2_mean),
                'outer_test_r2_per_neuron': test_r2_per_neuron,
                'A_matrices': A_ks,
            }

            if lag_bar is not None:
                lag_bar.update(1)

        if lag_bar is not None:
            lag_bar.close()

    # Summary across outer folds
    summary = {}
    for p in lag_grid:
        fold_means = []
        for outer_idx in results['outer_folds']:
            fold_means.append(results['outer_folds'][outer_idx][p]['outer_test_r2_mean'])
        summary[p] = {
            'mean_outer_test_r2': float(np.nanmean(fold_means)),
            'std_outer_test_r2': float(np.nanstd(fold_means)),
        }
    results['summary'] = summary
    return results

# ----------------------------
# Example usage (assuming you already built frame_nested_folds)
# ----------------------------
# results = run_mvar_nested_cv(activity_trace, frame_nested_folds, lag_grid=[1,2,3])
# print("Mean outer-test R2 by lag:", results['summary'])
# Choose p with the highest mean_outer_test_r2 (optionally one-SE rule if close).
