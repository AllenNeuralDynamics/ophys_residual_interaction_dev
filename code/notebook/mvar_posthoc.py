import numpy as np
import xarray as xr
from typing import Dict, List, Tuple
from scipy import stats
import matplotlib.pyplot as plt


# -----------------------------
# 0) Grab the per-fold A matrices for p=1
# -----------------------------
def collect_A_stack(results: Dict, p: int = 1) -> np.ndarray:
    """
    Returns A_stack with shape (n_folds, N, N) for lag p=1.
    """
    A_list = []
    for outer_idx in sorted(results['outer_folds'].keys()):
        A_ks = results['outer_folds'][outer_idx][p]['A_matrices']
        if len(A_ks) == 0:
            continue
        A1 = A_ks[0]  # p=1
        A_list.append(A1)
    A_stack = np.stack(A_list, axis=0)  # (F, N, N)
    return A_stack

# -----------------------------
# 1) Aggregate: mean / median, sign-consistency, variability
# -----------------------------
def summarize_A(A_stack: np.ndarray) -> Dict[str, np.ndarray]:
    """
    A_stack: (F, N, N)
    Returns dict of summary matrices.
    """
    mean_A   = np.nanmean(A_stack, axis=0)
    median_A = np.nanmedian(A_stack, axis=0)
    # fraction of folds with the same sign as the median (ignore exact zeros)
    med_sign = np.sign(median_A)
    same_sign = (np.sign(A_stack) == med_sign[None, :, :])
    sign_consistency = np.nanmean(same_sign, axis=0)  # in [0,1]
    # across-fold std and coefficient of variation (guard zeros)
    std_A = np.nanstd(A_stack, axis=0, ddof=1)
    mean_abs = np.nanmean(np.abs(A_stack), axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        cv_abs = std_A / (mean_abs + 1e-12)
    return dict(mean_A=mean_A, median_A=median_A,
                sign_consistency=sign_consistency, std_A=std_A, cv_abs=cv_abs)

# -----------------------------
# 2) Simple “significance”: t-test vs 0 + BH-FDR + stability filter
# -----------------------------
def bh_fdr(pvals: np.ndarray, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """
    Benjamini–Hochberg FDR for a matrix of p-values.
    Returns (reject_mask, qvalues) with same shape as pvals.
    """
    m = pvals.size
    flat = pvals.ravel()
    order = np.argsort(flat)
    ranked = flat[order]
    # q = p * m / rank
    ranks = np.arange(1, m + 1, dtype=float)
    qflat = ranked * m / ranks
    # ensure monotonicity of adjusted q (cummin from end)
    qflat = np.minimum.accumulate(qflat[::-1])[::-1]
    # unpermute
    qvals = np.empty_like(qflat)
    qvals[order] = qflat
    qvals = qvals.reshape(pvals.shape)
    reject = qvals <= alpha
    return reject, qvals

def edge_significance_ttest(A_stack: np.ndarray,
                            alpha_fdr: float = 0.05,
                            min_sign_consistency: float = 0.8) -> Dict[str, np.ndarray]:
    """
    One-sample t-test over folds for each edge (i,j) against H0: mean=0.
    Then BH-FDR, and intersect with sign-consistency threshold.
    Returns masks and q-values.
    """
    F, N, _ = A_stack.shape
    # t-test along axis=0
    tvals = np.zeros((N, N))
    pvals = np.ones((N, N))
    for i in range(N):
        trow = []
        prow = []
        for j in range(N):
            a = A_stack[:, i, j]
            if np.all(np.isnan(a)) or np.all(a == 0):
                t, p = 0.0, 1.0
            else:
                t, p = stats.ttest_1samp(a, popmean=0.0, alternative='two-sided', nan_policy='omit')
            trow.append(t); prow.append(p)
        tvals[i, :] = np.array(trow); pvals[i, :] = np.array(prow)

    reject, qvals = bh_fdr(pvals, alpha=alpha_fdr)

    # stability filter
    med = np.nanmedian(A_stack, axis=0)
    med_sign = np.sign(med)
    sign_consistency = np.nanmean((np.sign(A_stack) == med_sign[None, :, :]), axis=0)

    stable = sign_consistency >= min_sign_consistency
    sig_mask = reject & stable

    return dict(tvals=tvals, pvals=pvals, qvals=qvals,
                reject_bh=reject, sign_consistency=sign_consistency,
                significant_mask=sig_mask)

# -----------------------------
# 3) Predictive importance via edge ablation on held-out test
# -----------------------------
def _zscore_on_indices(data_2d: np.ndarray, fit_idx: np.ndarray):
    mu = data_2d[fit_idx].mean(axis=0)
    sd = data_2d[fit_idx].std(axis=0, ddof=0); sd[sd==0] = 1.0
    return (data_2d - mu) / sd, mu, sd

def _valid_targets(indices: np.ndarray, p: int):
    idx_set = set(indices.tolist())
    return np.array([t for t in indices if all((t-k) in idx_set for k in range(1, p+1))], dtype=int)

def _build_xy(Z: np.ndarray, indices: np.ndarray, p: int=1):
    targs = _valid_targets(indices, p)
    if targs.size == 0:
        return np.empty((0, Z.shape[1])), np.empty((0, Z.shape[1]))
    X = Z[targs-1, :]  # p=1 only here
    Y = Z[targs,   :]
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


def edge_ablation_importance(activity_traces: xr.DataArray,
                             frame_nested_folds: Dict[int, Dict],
                             results: Dict,
                             p: int = 1) -> Dict[str, np.ndarray]:
    """
    For each outer fold, builds test X,Y (standardized by outer-train stats),
    computes baseline test R2, then for each edge j->i zeroes that coefficient
    and recomputes R2. Returns mean ΔR2 across folds per edge and per-source/node summaries.
    """
    assert p == 1, "This ablation utility is written for p=1."
    data_2d = activity_traces.transpose('timestamps', 'cell_roi_id').values  # (T,N)
    outer_keys = sorted(results['outer_folds'].keys())
    # Collect ΔR2 per fold per edge
    deltas = []
    for k in outer_keys:
        outer = frame_nested_folds[k]
        train_idx = np.array(outer['train'], dtype=int)
        test_idx  = np.array(outer['test'], dtype=int)
        Z, _, _ = _zscore_on_indices(data_2d, fit_idx=train_idx)
        Xte, Yte = _build_xy(Z, test_idx, p=1)
        if Xte.shape[0] == 0:
            continue
        A1 = results['outer_folds'][k][p]['A_matrices'][0]  # (N,N)
        # Baseline prediction
        Yhat_base = Xte @ A1.T
        # Per-neuron R2 baseline
        r2_base = np.array([stats.pearsonr(Yte[:, j], Yhat_base[:, j])[0]**2 if np.std(Yte[:, j])>0 else np.nan
                            for j in range(Yte.shape[1])])
        # ΔR2 for each edge j->i
        N = A1.shape[0]
        delta = np.zeros((N, N)) * np.nan
        for j in range(N):
            A_mod = A1.copy()
            A_mod[:, j] = 0.0  # zero column j (remove source j to all targets)
            Yhat_mod = Xte @ A_mod.T
            r2_mod = np.array([stats.pearsonr(Yte[:, m], Yhat_mod[:, m])[0]**2 if np.std(Yte[:, m])>0 else np.nan
                               for m in range(N)])
            # per-target change due to removing j: (baseline - mod)
            delta[:, j] = r2_base - r2_mod
        deltas.append(delta)
    if len(deltas) == 0:
        raise RuntimeError("No test samples were available for ablation (check folds vs. lag).")
    deltas = np.stack(deltas, axis=0)  # (F, N, N)
    mean_delta = np.nanmean(deltas, axis=0)          # (N,N): edge-level ΔR2 (i,j)
    source_importance = np.nanmean(mean_delta, axis=0)  # (N,): avg impact of source j across targets
    target_suscept    = np.nanmean(mean_delta, axis=1)  # (N,): avg sensitivity of target i
    return dict(mean_delta_R2=mean_delta,
                source_importance=source_importance,
                target_susceptibility=target_suscept)

# -----------------------------
# 4) Example flow
# -----------------------------
# A_stack = collect_A_stack(results, p=1)           # (5, N, N)
# agg = summarize_A(A_stack)
# sig = edge_significance_ttest(A_stack, alpha_fdr=0.05, min_sign_consistency=0.8)
# imp = edge_ablation_importance(activity_trace, frame_nested_folds, results, p=1)

# Now you can visualize:
# - agg['median_A'] with sig['significant_mask'] overlaid
# - imp['mean_delta_R2'] as an importance heatmap
# - imp['source_importance'] to rank putative "drivers"



### PLOTTING

def plot_lag_comparison(results: Dict):
    """
    Bar plot comparing mean outer test R² across different lag orders,
    with error bars showing std deviation across outer folds.
    """

    # Extract data from results['summary']
    lag_values = list(results['summary'].keys())
    mean_r2 = [results['summary'][lag]['mean_outer_test_r2'] for lag in lag_values]
    std_r2 = [results['summary'][lag]['std_outer_test_r2'] for lag in lag_values]

    # Create the plot
    fig, ax = plt.subplots(figsize=(8, 6))

    # Bar plot with error bars
    bars = ax.bar(lag_values, mean_r2, yerr=std_r2, capsize=5, 
                color='steelblue', alpha=0.7, edgecolor='black')

    # Customize the plot
    ax.set_xlabel('Lag Order', fontsize=12)
    ax.set_ylabel('Mean Outer Test R²', fontsize=12)
    ax.set_title('Model Performance Across Different Lag Orders', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for i, (bar, mean_val, std_val) in enumerate(zip(bars, mean_r2, std_r2)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + std_val + 0.002,
                f'{mean_val:.3f}±{std_val:.3f}',
                ha='center', va='bottom', fontsize=10)

    # Set y-axis limits with some padding
    y_min = min(mean_r2) - max(std_r2) - 0.01
    y_max = max(mean_r2) + max(std_r2) + 0.02
    ax.set_ylim(y_min, y_max)

    # Set x-axis ticks
    ax.set_xticks(lag_values)

    plt.tight_layout()
    plt.show()
