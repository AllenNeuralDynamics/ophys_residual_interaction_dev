import numpy as np
import xarray as xr
from typing import Dict, List, Tuple
from sklearn.metrics import r2_score
from tqdm.auto import tqdm
from sklearn.decomposition import PCA

from single_dim_optimizer import SingleDimBayesianOptimizer

# --- Utilities (minimal copies, no lag logic needed) ---
def _zscore_columns(data_2d: np.ndarray, fit_idx: np.ndarray):
    mu = data_2d[fit_idx].mean(axis=0)
    sd = data_2d[fit_idx].std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    return (data_2d - mu) / sd, mu, sd

def _validate_inner_folds(inner_folds):
    if not inner_folds:
        raise ValueError("Inner folds list is empty.")
    req = {'train', 'validation'}
    for i, f in enumerate(inner_folds):
        if not req.issubset(f):
            raise ValueError(f"Inner fold {i} missing keys {req}")

# --- Single-alpha ridge fit ---
def _fit_ridge(X: np.ndarray, Y: np.ndarray, alpha: float, use_cholesky: bool = True):
    T, D = X.shape
    XTX = X.T @ X
    XTY = X.T @ Y
    XTX_reg = XTX.copy()
    diag = np.diag_indices(D)
    XTX_reg[diag] += alpha
    if use_cholesky:
        try:
            from scipy.linalg import cholesky, solve_triangular
            L = cholesky(XTX_reg, lower=True)
            z = solve_triangular(L, XTY, lower=True)
            coef_T = solve_triangular(L.T, z, lower=False)
            return coef_T.T
        except Exception:
            pass
    # fallback
    try:
        return np.linalg.solve(XTX_reg, XTY).T
    except np.linalg.LinAlgError:
        return (np.linalg.pinv(XTX_reg) @ XTY).T


# --- Vectorized ridge with SVD and per-neuron alphas ---
def _r2_per_neuron(Y_true: np.ndarray, Y_pred: np.ndarray) -> np.ndarray:
    """
    Vectorized per-neuron R² over rows (samples). Returns (N,)
    """
    # Y_true, Y_pred: (n_samples, N)
    resid = Y_true - Y_pred
    rss = np.sum(resid**2, axis=0)
    ybar = np.mean(Y_true, axis=0)
    tss = np.sum((Y_true - ybar[np.newaxis, :])**2, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        r2 = 1.0 - rss / tss
    r2[~np.isfinite(r2)] = np.nan
    return r2

def _svd_fit_objects(X: np.ndarray):
    """
    Economy SVD of X: X = U S V^T  (full_matrices=False)
    Returns (U, S, V) where V is D x r
    """
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    V = Vt.T
    return U, S, V

def _ridge_coef_shared_alpha_from_svd(U, S, V, Ytr, alpha: float) -> np.ndarray:
    """
    Multi-output ridge with a single alpha, using precomputed SVD of X_train.
    Returns coef as (N, D).
    """
    T = U.T @ Ytr                  # (r, N)
    d = S / (S**2 + alpha)         # (r,)
    B = V @ (d[:, None] * T)       # (D, N)
    return B.T                     # (N, D)

def _ridge_coef_per_neuron_alpha_from_svd(U, S, V, Ytr, alphas_vec: np.ndarray) -> np.ndarray:
    """
    Multi-output ridge with a possibly different alpha for each neuron.
    alphas_vec: (N,) of nonnegative ridge penalties.
    Returns coef as (N, D), no loops over neurons.
    """
    # Shapes: U:(ntr,r), S:(r,), V:(D,r), Ytr:(ntr,N)
    T = U.T @ Ytr                  # (r, N)
    # Build r x N scaling: for each neuron i, use S/(S^2+alpha_i)
    Dmat = (S[:, None]) / (S[:, None]**2 + alphas_vec[None, :])   # (r, N)
    B = V @ (Dmat * T)            # (D, N)
    return B.T                    # (N, D)

def _select_alphas_per_neuron_grid(
    inner_folds, Y_std: np.ndarray, X_std: np.ndarray,
    alpha_grid: np.ndarray, progress: bool = True, outer_idx=None
):
    """
    Inner-CV to choose α per neuron via a grid, using one SVD per inner split.
    Returns (best_alphas: (N,), info: dict with mean_scores matrix [A x N]).
    """
    N = Y_std.shape[1]
    A = len(alpha_grid)
    sum_scores = np.zeros((A, N), dtype=float)
    counts = np.zeros((A, N), dtype=float)

    pbar = tqdm(total=len(inner_folds)*A, desc=f"Outer {outer_idx} | per-cell α CV", leave=False) if progress else None

    for inner in inner_folds:
        tr = np.asarray(inner['train'], dtype=int)
        va = np.asarray(inner['validation'], dtype=int)
        if tr.size == 0 or va.size == 0:
            if pbar: pbar.update(A)
            continue

        Xtr, Ytr = X_std[tr, :], Y_std[tr, :]
        Xva, Yva = X_std[va, :], Y_std[va, :]

        if Xtr.shape[0] == 0 or Xva.shape[0] == 0:
            if pbar: pbar.update(A)
            continue

        U, S, V = _svd_fit_objects(Xtr)      # one SVD per inner split
        T = U.T @ Ytr                        # (r, N)
        XV = Xva @ V                         # (n_val, r)

        for ai, a in enumerate(alpha_grid):
            d = S / (S**2 + a)               # (r,)
            Yhat = XV @ (d[:, None] * T)     # (n_val, N)
            r2_vec = _r2_per_neuron(Yva, Yhat)    # (N,)
            ok = np.isfinite(r2_vec)
            sum_scores[ai, ok] += r2_vec[ok]
            counts[ai, ok] += 1.0
            if pbar: pbar.update(1)

    if pbar: pbar.close()

    with np.errstate(invalid='ignore'):
        mean_scores = sum_scores / counts
    # choose α maximizing mean R² per neuron (ties → larger α for stability)
    best_idx = np.nanargmax(mean_scores, axis=0)   # (N,)
    best_alphas = alpha_grid[best_idx]             # (N,)
    info = {
        'alpha_grid': alpha_grid.tolist(),
        'mean_scores_per_cell': mean_scores  # shape [A x N]
    }
    return best_alphas.astype(float), info


# --- Hyperparameter selection ---
def _cv_mean_r2(inner_folds, activity_std, design_std, alpha: float):
    scores = []
    for f in inner_folds:
        tr = np.asarray(f['train'], dtype=int)
        va = np.asarray(f['validation'], dtype=int)
        if tr.size == 0 or va.size == 0:
            scores.append(np.nan)
            continue
        Xtr = design_std[tr, :]
        Ytr = activity_std[tr, :]
        Xva = design_std[va, :]
        Yva = activity_std[va, :]
        coef = _fit_ridge(Xtr, Ytr, alpha)
        Yhat = Xva @ coef.T
        scores.append(r2_score(Yva, Yhat, multioutput='uniform_average'))
    return (np.nanmean(scores) if scores else -np.inf), scores

def _select_alpha(inner_folds,
                  activity_std,
                  design_std,
                  method: str,
                  alpha_grid=np.logspace(0, 6, 13),
                  alpha_bounds=(1e0, 1e6),
                  n_initial_samples=4,
                  n_iterations=10,
                  progress=True,
                  outer_idx=None):
    method = method.lower()
    allowed = {'grid', 'bayesian'}
    if method not in allowed:
        raise ValueError(f"method must be one of {allowed}")
    _validate_inner_folds(inner_folds)

    if method == 'grid':
        best = (-np.inf, None)
        info = {}
        pbar = tqdm(total=len(alpha_grid), leave=False,
                    desc=f"Outer {outer_idx} | Grid-α") if progress else None
        for a in alpha_grid:
            m, folds = _cv_mean_r2(inner_folds, activity_std, design_std, a)
            info[float(a)] = {'mean_score': m, 'fold_scores': folds}
            if m > best[0]:
                best = (m, float(a))
            if pbar: pbar.update(1)
        if pbar: pbar.close()
        return best[1], info

    # bayesian
    opt = SingleDimBayesianOptimizer(bounds=alpha_bounds, random_state=42 + (outer_idx or 0))
    if progress:
        print(f"  Bayesian α: {n_initial_samples} init + {n_iterations} opt")
    total = n_initial_samples + n_iterations
    pbar = tqdm(total=total, leave=False,
                desc=f"Outer {outer_idx} | BO-α") if progress else None
    # initial random log-uniform
    for _ in range(n_initial_samples):
        a = 10 ** np.random.uniform(np.log10(alpha_bounds[0]), np.log10(alpha_bounds[1]))
        m, _ = _cv_mean_r2(inner_folds, activity_std, design_std, a)
        opt.update(a, m)
        if pbar: pbar.update(1)
    for _ in range(n_iterations):
        a = opt.suggest()
        m, _ = _cv_mean_r2(inner_folds, activity_std, design_std, a)
        opt.update(a, m)
        if pbar: pbar.update(1)
    if pbar: pbar.close()
    best_alpha, best_score = opt.best()
    return float(best_alpha), {
        'best_score': float(best_score),
        'method': 'bayesian',
        'evaluations': len(opt.X)
    }

# --- PCA addition to design matrix ---
def add_pcs_to_design(
    Y_std: np.ndarray,
    X_std: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_PCs: int,
    base_regressor_labels: List[str],
    progress: bool = False
) -> Tuple[np.ndarray, List[str], Dict, Dict]:
    """
    Fit PCA on Y_std[train_idx], project all timestamps, z-score PC scores by train stats,
    and append to the standardized design X_std.

    Returns:
      X_aug_std                : np.ndarray, (T, D + K)
      regressor_labels_aug     : list[str], base + ['PC_1', ..., 'PC_K']
      coeff_partition_update   : {'pca': {'start': int, 'stop': int}}  (empty if K=0)
      pc_block                 : dict with train/test VE per PC (+ cumulative), K used, labels, normalization
    """
    regressor_labels_aug = list(base_regressor_labels)
    coeff_partition_update = {}
    pc_block = {
        'n_PCs_used': 0,
        'pc_regressor_labels': [],
        'train_explained_variance_ratio': [],
        'train_cumulative_explained_variance_ratio': [],
        'test_explained_variance_ratio': [],
        'test_cumulative_explained_variance_ratio': [],
        'pc_normalization': {'pc_mean': [], 'pc_std': []}
    }

    if n_PCs is None or n_PCs <= 0:
        return X_std, regressor_labels_aug, coeff_partition_update, pc_block

    # Max feasible PCs given data rank/size
    K = int(min(n_PCs, Y_std.shape[1], len(train_idx)))
    if K <= 0:
        return X_std, regressor_labels_aug, coeff_partition_update, pc_block

    # Fit PCA on outer-train (data already standardized by train stats per neuron)
    pca = PCA(n_components=K, svd_solver='full')
    pca.fit(Y_std[train_idx, :])

    # Scores for all timestamps in the *train-fitted* basis
    Z_all_raw = pca.transform(Y_std)                  # (T, K)

    # Z-score PC scores using train subset (so PCs act like other standardized regressors)
    Z_all_std, z_mu, z_sd = _zscore_columns(Z_all_raw, train_idx)

    # Append to design
    start = X_std.shape[1]
    X_aug_std = np.hstack([X_std, Z_all_std])
    pc_labels = [f"PC_{i+1}" for i in range(K)]
    regressor_labels_aug += pc_labels
    coeff_partition_update['pca'] = {'start': int(start), 'stop': int(start + K)}

    # Variance explained: train via PCA ratios; test via projected variance share
    ve_train = pca.explained_variance_ratio_.astype(float)        # (K,)
    cum_train = np.cumsum(ve_train)

    total_var_test = float(np.sum(np.var(Y_std[test_idx, :], axis=0, ddof=0)))
    ev_test = np.var(Z_all_raw[test_idx, :], axis=0, ddof=0)      # component variances on test
    if total_var_test > 0:
        ve_test = (ev_test / total_var_test).astype(float)
    else:
        ve_test = np.zeros(K, dtype=float)
    cum_test = np.cumsum(ve_test)

    pc_block.update({
        'n_PCs_used': K,
        'pc_regressor_labels': pc_labels,
        'train_explained_variance_ratio': ve_train.tolist(),
        'train_cumulative_explained_variance_ratio': cum_train.tolist(),
        'test_explained_variance_ratio': ve_test.tolist(),
        'test_cumulative_explained_variance_ratio': cum_test.tolist(),
        'pc_normalization': {
            'pc_mean': z_mu.tolist(),
            'pc_std': z_sd.tolist()
        }
    })

    if progress:
        print(f"     PCs used: {K} | train cum-VE={cum_train[-1]:.3f} | test cum-VE={cum_test[-1]:.3f}")

    return X_aug_std, regressor_labels_aug, coeff_partition_update, pc_block


def _build_leave_one_out_population_mean(
    Y_std: np.ndarray,
    train_idx: np.ndarray,
    progress: bool = False
):
    """
    For each neuron i, compute population mean over OTHER neurons (columns != i),
    then z-score that vector using outer-train indices. Returns list length N with
    arrays shape (T,1) and a metadata block.
    """
    T, N = Y_std.shape
    pm_features = [None] * N
    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        # Mean over other neurons (already standardized per neuron)
        pm_raw = np.nanmean(Y_std[:, mask], axis=1)  # (T,)
        mu = pm_raw[train_idx].mean()
        sd = pm_raw[train_idx].std(ddof=0)
        if sd == 0:
            sd = 1.0
        pm_std = (pm_raw - mu) / sd
        pm_features[i] = pm_std[:, None]  # (T,1)
    meta = {
        'mode': 'leave_one_out',
        'description': 'Population mean per neuron excluding itself (computed on standardized activity).',
        'regressor_label': 'population_mean'
    }
    if progress:
        print("     LOO population mean: built per-neuron feature.")
    return pm_features, meta


# --- Main GLM nested CV ---
def run_glm_nested_cv(activity_traces: xr.DataArray,
                      design_matrix: xr.DataArray,
                      frame_nested_folds: Dict[int, Dict],
                      hyperopt_method: str = 'grid',
                      per_neuron_alpha: bool = True,
                      alpha_grid: np.ndarray = np.logspace(0, 6, 13),
                      alpha_bounds: Tuple[float, float] = (1e0, 1e6),
                      n_initial_samples: int = 6,
                      n_bo_iterations: int = 12,
                      n_PCs: int = 0,
                      add_population_mean: bool = True,
                      population_mean_leave_one_out: bool = False,
                      progress: bool = True) -> Dict:
    """
    Nested CV GLM using only design_matrix (already contains any temporal structure).
    Optimizes single ridge alpha. Returns stitched residuals across all timestamps
    (NaN where a timestamp was never a test sample).
    Parameters (new):
      add_population_mean : if True, append (z-scored) population mean activity
                            as an additional regressor (computed each outer fold
                            from Y_std then standardized using train indices).
    """
    if hyperopt_method not in {'grid', 'bayesian'}:
        raise ValueError("hyperopt_method must be 'grid' or 'bayesian'.")

    if progress:
        print("GLM (design-matrix only) nested CV")
        print(f"Method: {hyperopt_method}")
        if hyperopt_method == 'grid':
            print(f"Alpha grid size: {len(alpha_grid)}")
        else:
            print(f"Alpha bounds: [{alpha_bounds[0]:.1e}, {alpha_bounds[1]:.1e}]")
            print(f"Iterations: {n_initial_samples} init + {n_bo_iterations} opt")

    assert ('timestamps' in activity_traces.dims) and ('cell_roi_id' in activity_traces.dims)
    # Ensure (T, N) arrays
    Y_full_da = activity_traces.transpose('timestamps', 'cell_roi_id')
    Y_full = Y_full_da.values
    if not isinstance(Y_full, np.ndarray):
        Y_full = np.asarray(Y_full)

    # Determine regressor dimension name
    if 'regressor' in design_matrix.dims:
        reg_dim = 'regressor'
    elif 'feature' in design_matrix.dims:
        reg_dim = 'feature'
    elif 'weights' in design_matrix.dims:
        reg_dim = 'weights'
    else:
        non_time_dims = [d for d in design_matrix.dims if d != 'timestamps']
        if len(non_time_dims) != 1:
            raise ValueError("design_matrix must have exactly one non-'timestamps' dimension")
        reg_dim = non_time_dims[0]

    X_full_da = design_matrix.transpose('timestamps', reg_dim)
    X_full = X_full_da.values
    if not isinstance(X_full, np.ndarray):
        X_full = np.asarray(X_full)

    # Time dimension must match
    if Y_full.shape[0] != X_full.shape[0]:
        raise ValueError("Time dimension mismatch between activity and design matrix")

    # Validate folds
    if not frame_nested_folds:
        raise ValueError("frame_nested_folds is empty.")
    for o_idx, outer in frame_nested_folds.items():
        if not {'train', 'test', 'inner_folds'}.issubset(outer):
            raise ValueError(f"Outer fold {o_idx} missing required keys; found {list(outer.keys())}")
        _validate_inner_folds(outer.get('inner_folds', []))

    # ----- labels and stitched buffers -----
    cell_roi_labels = list(map(str, list(Y_full_da['cell_roi_id'].values)))
    if reg_dim in X_full_da.coords:
        regressor_labels_base = list(map(str, list(X_full_da[reg_dim].values)))
    else:
        regressor_labels_base = [f"{reg_dim}_{i}" for i in range(X_full.shape[1])]

    # Adjust config regressor labels / exogenous size if population mean requested
    regressor_labels_base_config = regressor_labels_base + (['population_mean'] if add_population_mean else [])
    exog_stop_config = X_full.shape[1] + (1 if add_population_mean else 0)

    T, N = Y_full.shape
    stitched_residuals = np.full((T, N), np.nan, dtype=float)
    stitched_predictions = np.full((T, N), np.nan, dtype=float)
    filled_mask = np.zeros(T, dtype=bool)

    results = {
        'config': {
            'hyperopt_method': hyperopt_method,
            'alpha_grid': alpha_grid.tolist() if isinstance(alpha_grid, np.ndarray) else list(alpha_grid),
            'alpha_bounds': list(alpha_bounds),
            'labels': {'cell_roi_id': cell_roi_labels, reg_dim: regressor_labels_base_config},
            'regressor_dim': reg_dim,
            'n_PCs_requested': int(n_PCs),
            'add_population_mean': bool(add_population_mean),
            'coeff_partition_info': {'exogenous': {'start': 0, 'stop': exog_stop_config}}
        },
        'outer_folds': {},
        'summary': {},
        'stitched': {'residuals': None, 'predictions': None}
    }

    test_r2_list, train_r2_list, overfit_gap_list = [], [], []
    alpha_records = {}
    test_r2_per_cell_all, train_r2_per_cell_all = [], []

    outer_keys = sorted(frame_nested_folds.keys())
    outer_pbar = tqdm(total=len(outer_keys), desc="GLM | Outer folds", leave=False) if progress else None
    per_cell_design_matrices = None 
    for outer_idx in outer_keys:
        alphas_for_fold = None
        best_alpha = None
        best_alphas_vec = None
        inner_info = {}
        loo_popmean_block = None
        pc_block = {}
        regressor_labels = list(regressor_labels_base_config)  # will be updated later
        coeff_partition_info = {'exogenous': {'start': 0, 'stop': X_full.shape[1]}}
        coef = None
        fold = frame_nested_folds[outer_idx]
        train_idx = np.array(fold['train'], dtype=int)
        test_idx = np.array(fold['test'], dtype=int)
        inner_folds = fold.get('inner_folds', [])

        if progress:
            print(f"\n-- Outer fold {outer_idx}: train={len(train_idx)} test={len(test_idx)}")

        # Standardize base data by outer-train
        Y_std, y_mu, y_sd = _zscore_columns(Y_full, train_idx)
        X_std, x_mu, x_sd = _zscore_columns(X_full, train_idx)

        # Optionally add (standardized) population mean regressor
        base_regressor_labels_fold = list(regressor_labels_base)

        loo_popmean_block = None
        loo_popmean_features = None
        if add_population_mean:
            if population_mean_leave_one_out:
                # Build per-cell leave-one-out pop mean features (standardized)
                loo_popmean_features, loo_popmean_block = _build_leave_one_out_population_mean(
                    Y_std=Y_std,
                    train_idx=train_idx,
                    progress=progress
                )
                # Do NOT modify X_std here; per-neuron concatenation happens later in per-cell path
                base_regressor_labels_fold.append('population_mean')
            else:
                pop_mean_raw = np.nanmean(Y_std, axis=1)              # (T,)
                pm_train = pop_mean_raw[train_idx]
                pm_mu = pm_train.mean()
                pm_sd = pm_train.std(ddof=0)
                if pm_sd == 0:
                    pm_sd = 1.0
                pop_mean_std = (pop_mean_raw - pm_mu) / pm_sd
                X_std = np.hstack([X_std, pop_mean_std[:, None]])
                base_regressor_labels_fold.append('population_mean')
        if add_population_mean and population_mean_leave_one_out:
            # Optional PCA (we replicate add_pcs_to_design logic minimally for shared PCs)
            pc_block = {}
            K = 0
            if n_PCs and n_PCs > 0:
                K = int(min(n_PCs, Y_std.shape[1], len(train_idx)))
                if K > 0:
                    pca = PCA(n_components=K, svd_solver='full')
                    pca.fit(Y_std[train_idx, :])
                    Z_all_raw = pca.transform(Y_std)                  # (T,K)
                    Z_all_std, z_mu_pc, z_sd_pc = _zscore_columns(Z_all_raw, train_idx)
                    ve_train = pca.explained_variance_ratio_.astype(float)
                    total_var_test = float(np.sum(np.var(Y_std[test_idx, :], axis=0, ddof=0)))
                    ev_test = np.var(Z_all_raw[test_idx, :], axis=0, ddof=0)
                    if total_var_test > 0:
                        ve_test = (ev_test / total_var_test).astype(float)
                    else:
                        ve_test = np.zeros(K, dtype=float)
                    pc_block = {
                        'mode': 'global_after_loo_popmean',
                        'n_PCs_used': int(K),
                        'train_variance_explained': ve_train.tolist(),
                        'train_cumulative_variance_explained': np.cumsum(ve_train).tolist(),
                        'test_variance_explained': ve_test.tolist(),
                        'test_cumulative_variance_explained': np.cumsum(ve_test).tolist(),
                        'pc_zscore': {'mean': z_mu_pc.tolist(), 'sd': z_sd_pc.tolist()}
                    }
                    pc_labels = [f"PC_{i+1}" for i in range(K)]
                else:
                    Z_all_std = np.zeros((Y_std.shape[0], 0))
                    pc_labels = []
            else:
                Z_all_std = np.zeros((Y_std.shape[0], 0))
                pc_labels = []

            # Build per-neuron augmented design matrices in order:
            # [exogenous base X_std] + [population_mean (per neuron)] + [PCs (shared)]
            D_base = X_std.shape[1]
            coeff_partition_info = {
                'exogenous': {'start': 0, 'stop': D_base},
                'population_mean': {'start': D_base, 'stop': D_base + 1}
            }
            if K > 0:
                coeff_partition_info['pca'] = {
                    'start': D_base + 1,
                    'stop': D_base + 1 + K
                }

            regressor_labels = base_regressor_labels_fold + pc_labels
            # Store list of per-cell design matrices for downstream fit code
            per_cell_design_matrices = []
            for i in range(Y_std.shape[1]):
                Xi = np.hstack([X_std, loo_popmean_features[i], Z_all_std])
                per_cell_design_matrices.append(Xi)
            # Signal no single shared augmented matrix
            X_aug_std = None
        else:
            # add PCs via helper (no-op if n_PCs==0) for global path
            X_aug_std, regressor_labels, coeff_part_update, pc_block = add_pcs_to_design(
                Y_std=Y_std,
                X_std=X_std,
                train_idx=train_idx,
                test_idx=test_idx,
                n_PCs=n_PCs,
                base_regressor_labels=base_regressor_labels_fold,
                progress=progress
            )
            coeff_partition_info = {'exogenous': {'start': 0, 'stop': X_std.shape[1]}, **coeff_part_update}
            if add_population_mean and not population_mean_leave_one_out:
                coeff_partition_info['population_mean'] = {
                    'start': X_std.shape[1] - 1,
                    'stop': X_std.shape[1]
                }

        # Hyperopt on augmented design
        if per_cell_design_matrices is not None:
            N = Y_std.shape[1]
            # Shared alpha
            if not per_neuron_alpha:
                alpha_scores = []
                for a in alpha_grid:
                    fold_scores = []
                    for inner in inner_folds:
                        tr_in = np.asarray(inner['train'], dtype=int)
                        va_in = np.asarray(inner['validation'], dtype=int)
                        if tr_in.size == 0 or va_in.size == 0:
                            continue
                        per_cell_scores = []
                        for n_idx in range(N):
                            Xn = per_cell_design_matrices[n_idx]
                            Xtr_in = Xn[tr_in, :]
                            Ytr_in = Y_std[tr_in, n_idx:n_idx+1]
                            Xva_in = Xn[va_in, :]
                            Yva_in = Y_std[va_in, n_idx]
                            coef_n = _fit_ridge(Xtr_in, Ytr_in, a)
                            yhat = (Xva_in @ coef_n.T).ravel()
                            r2 = _r2_per_neuron(Yva_in[:, None], yhat[:, None])[0]
                            if np.isfinite(r2):
                                per_cell_scores.append(r2)
                        if per_cell_scores:
                            fold_scores.append(np.mean(per_cell_scores))
                    alpha_scores.append(np.mean(fold_scores) if fold_scores else -np.inf)
                best_alpha = float(alpha_grid[int(np.nanargmax(alpha_scores))])
                inner_info = {
                    'mode': 'shared_alpha_leave_one_out_population_mean',
                    'alpha_grid': alpha_grid.tolist(),
                    'mean_scores': alpha_scores
                }
                best_alphas_vec = np.full(N, best_alpha, dtype=float)
                alphas_for_fold = None
            else:
                # Per-neuron alpha
                best_alphas_vec = np.zeros(N, dtype=float)
                per_cell_details = []
                for n_idx in range(N):
                    Xn = per_cell_design_matrices[n_idx]
                    scores_alpha = []
                    for a in alpha_grid:
                        fold_scores = []
                        for inner in inner_folds:
                            tr_in = np.asarray(inner['train'], dtype=int)
                            va_in = np.asarray(inner['validation'], dtype=int)
                            if tr_in.size == 0 or va_in.size == 0:
                                continue
                            Xtr_in = Xn[tr_in, :]
                            Ytr_in = Y_std[tr_in, n_idx:n_idx+1]
                            Xva_in = Xn[va_in, :]
                            Yva_in = Y_std[va_in, n_idx]
                            coef_n = _fit_ridge(Xtr_in, Ytr_in, a)
                            yhat = (Xva_in @ coef_n.T).ravel()
                            r2 = _r2_per_neuron(Yva_in[:, None], yhat[:, None])[0]
                            if np.isfinite(r2):
                                fold_scores.append(r2)
                        scores_alpha.append(np.mean(fold_scores) if fold_scores else -np.inf)
                    best_a = float(alpha_grid[int(np.nanargmax(scores_alpha))])
                    best_alphas_vec[n_idx] = best_a
                    per_cell_details.append({
                        'cell_index': int(n_idx),
                        'best_alpha': best_a,
                        'scores': scores_alpha
                    })
                inner_info = {
                    'mode': 'per_neuron_alpha_leave_one_out_population_mean',
                    'alpha_grid': alpha_grid.tolist(),
                    'per_cell': per_cell_details
                }
                best_alpha = np.nan
                alphas_for_fold = best_alphas_vec.tolist()
        else:
            if not per_neuron_alpha:
                # ---- shared α path (unchanged behavior) ----
                best_alpha, inner_info = _select_alpha(
                    inner_folds=inner_folds,
                    activity_std=Y_std,
                    design_std=X_aug_std,
                    method=('grid' if hyperopt_method=='grid' else 'bayesian'),
                    alpha_grid=alpha_grid,
                    alpha_bounds=alpha_bounds,
                    n_initial_samples=n_initial_samples,
                    n_iterations=n_bo_iterations,
                    progress=progress,
                    outer_idx=outer_idx
                )
                # Fit with shared α via SVD (fast) or your existing solver
                U, S, V = _svd_fit_objects(X_aug_std[train_idx, :])
                coef = _ridge_coef_shared_alpha_from_svd(U, S, V, Y_std[train_idx, :], best_alpha)
                alphas_for_fold = None
            else:
                # ---- per-neuron α path (grid CV via SVD) ----
                best_alphas_vec, inner_info = _select_alphas_per_neuron_grid(
                    inner_folds, Y_std, X_aug_std, np.asarray(alpha_grid), progress=progress, outer_idx=outer_idx
                )
                U, S, V = _svd_fit_objects(X_aug_std[train_idx, :])
                coef = _ridge_coef_per_neuron_alpha_from_svd(U, S, V, Y_std[train_idx, :], best_alphas_vec)
                best_alpha = np.nan  # not used in this mode
                alphas_for_fold = best_alphas_vec.tolist()
        
        # Predictions / R²
        Ytr = Y_std[train_idx, :]
        Yte = Y_std[test_idx, :]
        if per_cell_design_matrices is not None:
            # Per-cell design (leave-one-out population mean path)
            N = Y_std.shape[1]
            Yhat_tr = np.zeros((len(train_idx), N), dtype=float)
            Yhat_te = np.zeros((len(test_idx), N), dtype=float)

            # Ensure we have per-cell alphas
            if per_neuron_alpha:
                alphas_vec_use = best_alphas_vec
            else:
                alphas_vec_use = np.full(N, best_alpha if 'best_alpha' in locals() else alpha_grid[0], dtype=float)

            # Preallocate coefficient matrix (D_aug from first per-cell design matrix)
            D_aug = per_cell_design_matrices[0].shape[1]
            coef = np.zeros((N, D_aug), dtype=float)

            for n_idx in range(N):
                Xn = per_cell_design_matrices[n_idx]
                # Fit ridge for this neuron with its alpha
                a = float(alphas_vec_use[n_idx])
                Xtr_n = Xn[train_idx, :]
                Ytr_n = Y_std[train_idx, n_idx:n_idx+1]
                coef_n = _fit_ridge(Xtr_n, Ytr_n, a)  # shape (1, D_aug_n)                
                coef[n_idx, :] = coef_n[0]
                # Predictions
                Yhat_tr[:, n_idx] = (Xn[train_idx, :] @ coef_n.T).ravel()
                Yhat_te[:, n_idx] = (Xn[test_idx, :] @ coef_n.T).ravel()
        else:
            Xtr = X_aug_std[train_idx, :]
            Xte = X_aug_std[test_idx, :]
            Yhat_tr = Xtr @ coef.T
            Yhat_te = Xte @ coef.T
        train_r2_vec = _r2_per_neuron(Ytr, Yhat_tr)
        test_r2_vec  = _r2_per_neuron(Yte, Yhat_te)
        train_r2 = float(np.nanmean(train_r2_vec))
        test_r2  = float(np.nanmean(test_r2_vec))
        gap = float(train_r2 - test_r2)

        # Unstandardize preds for stitched residuals
        yhat_te_orig = (Yhat_te * y_sd[np.newaxis, :]) + y_mu[np.newaxis, :]
        resid_te_orig = Y_full[test_idx, :] - yhat_te_orig
        stitched_predictions[test_idx, :] = yhat_te_orig
        stitched_residuals[test_idx, :]   = resid_te_orig
        filled_mask[test_idx] = True

        # Save fold details (note: alphas_per_cell if per_neuron_alpha=True)
        results['outer_folds'][outer_idx] = {
            'outer_fold_sizes': {'train_T': int(len(train_idx)), 'test_T': int(len(test_idx))},
            'alpha': (None if per_neuron_alpha else float(best_alpha) if 'best_alpha' in locals() else None),
            'alphas_per_cell': (alphas_for_fold if 'alphas_for_fold' in locals() else None),
            'hyperopt_details': inner_info,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'train_r2_per_cell': np.asarray(train_r2_vec).tolist(),
            'test_r2_per_cell': np.asarray(test_r2_vec).tolist(),
            'overfitting_score': gap,
            'normalization': {
                'y_mean': y_mu.tolist(), 'y_std': y_sd.tolist(),
                'x_mean': x_mu.tolist(), 'x_std': x_sd.tolist()
            },
            'model': {
                'coef': coef.tolist(),
                'coef_shape': {
                    'n_cells': int(Y_full.shape[1]),
                    'n_regressors': int(len(regressor_labels))
                },
                'cell_roi_id': cell_roi_labels,
                'regressor_labels': regressor_labels
            },
            'coeff_partition_info': coeff_partition_info,
            'population_mean': loo_popmean_block,
            'pca': pc_block
        }

        # Accumulate summaries
        test_r2_list.append(test_r2); train_r2_list.append(train_r2); overfit_gap_list.append(gap)
        test_r2_per_cell_all.append(np.asarray(test_r2_vec, dtype=float))
        train_r2_per_cell_all.append(np.asarray(train_r2_vec, dtype=float))
        if outer_pbar: outer_pbar.update(1)

    if outer_pbar: outer_pbar.close()

    # ---- summary + stitched outputs (unchanged) ----
    mean_test_r2 = float(np.nanmean(test_r2_list)) if test_r2_list else np.nan
    std_test_r2  = float(np.nanstd(test_r2_list)) if test_r2_list else np.nan
    mean_train_r2 = float(np.nanmean(train_r2_list)) if train_r2_list else np.nan
    std_train_r2  = float(np.nanstd(train_r2_list)) if train_r2_list else np.nan
    mean_gap = float(np.nanmean(overfit_gap_list)) if overfit_gap_list else np.nan
    std_gap  = float(np.nanstd(overfit_gap_list)) if overfit_gap_list else np.nan
    severity = ('na' if not np.isfinite(mean_gap) else 'high' if mean_gap > 0.1 else 'moderate' if mean_gap > 0.05 else 'low')

    if test_r2_per_cell_all:
        test_mat = np.stack(test_r2_per_cell_all, axis=0)
        train_mat = np.stack(train_r2_per_cell_all, axis=0)
        mean_test_per_cell  = np.nanmean(test_mat, axis=0).tolist()
        std_test_per_cell   = np.nanstd(test_mat, axis=0).tolist()
        mean_train_per_cell = np.nanmean(train_mat, axis=0).tolist()
        std_train_per_cell  = np.nanstd(train_mat, axis=0).tolist()
    else:
        mean_test_per_cell = std_test_per_cell = mean_train_per_cell = std_train_per_cell = []

    results['summary'] = {
        'mean_test_r2': mean_test_r2, 'std_test_r2': std_test_r2,
        'mean_train_r2': mean_train_r2, 'std_train_r2': std_train_r2,
        'mean_overfitting_gap': mean_gap, 'std_overfitting_gap': std_gap,
        'n_folds': int(len(test_r2_list)), 'overfitting_severity': severity,
        'alphas': {int(k): float(v) for k, v in alpha_records.items()},
        'per_cell': {
            'cell_roi_id': cell_roi_labels,
            'mean_test_r2_per_cell': mean_test_per_cell,
            'std_test_r2_per_cell': std_test_per_cell,
            'mean_train_r2_per_cell': mean_train_per_cell,
            'std_train_r2_per_cell': std_train_per_cell
        }
    }

    results['stitched']['residuals'] = xr.DataArray(
        stitched_residuals, dims=('timestamps', 'cell_roi_id'),
        coords={'timestamps': activity_traces['timestamps'].values,
                'cell_roi_id': activity_traces['cell_roi_id'].values}
    )
    results['stitched']['predictions'] = xr.DataArray(
        stitched_predictions, dims=('timestamps', 'cell_roi_id'),
        coords={'timestamps': activity_traces['timestamps'].values,
                'cell_roi_id': activity_traces['cell_roi_id'].values}
    )

    if progress:
        print("\n=== GLM Summary ===")
        print(f"  Train R²: {mean_train_r2:.4f} ± {std_train_r2:.4f}")
        print(f"  Test  R²: {mean_test_r2:.4f} ± {std_test_r2:.4f}")
        if np.isfinite(mean_gap):
            print(f"  Gap (train - test): {mean_gap:.4f} ± {std_gap:.4f} [{severity} overfitting]")

    return results


