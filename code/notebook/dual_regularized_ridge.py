import numpy as np
from scipy.linalg import cholesky, solve_triangular, LinAlgError
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve
from typing import Optional, Dict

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
        self._x_mean = None
        self._y_mean = None
        self.used_sparse = False
        self.used_cholesky = False
        self.cholesky_failed = False
        self.sparse_solver_failures = 0
        self.training_log = {}
        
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
        
        # Optional centering for intercept
        if self.fit_intercept:
            self._x_mean = X.mean(axis=0)
            self._y_mean = Y.mean(axis=0)
            Xc = X - self._x_mean
            Yc = Y - self._y_mean
        else:
            Xc, Yc = X, Y
        
        # Convert to sparse if requested and beneficial
        if self.use_sparse and T > 1000 and D > 1000:
            self.used_sparse = True
            X_sparse = csc_matrix(Xc)
            coef = self._fit_sparse(X_sparse, Yc, penalty)
        else:
            self.used_sparse = False
            coef = self._fit_dense(Xc, Yc, penalty)
        
        self.coef_ = coef  # (N, D): each row = coefficients for one output neuron
        if self.fit_intercept:
            # intercept_i = y_mean_i - x_mean @ coef_i
            self.intercept_ = self._y_mean - self._x_mean @ self.coef_.T
        else:
            self.intercept_ = np.zeros(Y.shape[1])
        
        self.training_log = {
            'used_sparse': bool(self.used_sparse),
            'used_cholesky': bool(self.used_cholesky),
            'cholesky_failed': bool(self.cholesky_failed),
            'sparse_solver_failures': int(self.sparse_solver_failures),
            'n_samples': int(T),
            'n_features': int(D),
            'n_outputs': int(N),
            'alpha_neuronal': float(self.alpha_neuronal),
            'alpha_exogenous': float(self.alpha_exogenous),
            'fit_intercept': bool(self.fit_intercept)
        }
        
        return self
    
    def _fit_dense(self, X: np.ndarray, Y: np.ndarray, penalty: np.ndarray) -> np.ndarray:
        """Dense matrix solver with vectorized operations."""
        T, D = X.shape
        XTX = X.T @ X  # (D, D)
        XTY = X.T @ Y  # (D, N)
        
        # Efficient diagonal add
        XTX_reg = XTX.copy()
        diag_idx = np.diag_indices(D)
        XTX_reg[diag_idx] += penalty
        
        if self.use_cholesky:
            try:
                # Use Cholesky decomposition for better numerical stability
                L = cholesky(XTX_reg, lower=True)
                self.used_cholesky = True
                # Solve L @ L.T @ coef.T = XTY
                # First solve L @ z = XTY
                z = solve_triangular(L, XTY, lower=True)
                # Then solve L.T @ coef.T = z
                coef_T = solve_triangular(L.T, z, lower=False)
                coef = coef_T.T  # (N, D)
            except LinAlgError:
                self.cholesky_failed = True
                self.used_cholesky = False
                # Fallback to standard solve if Cholesky fails
                try:
                    coef = np.linalg.solve(XTX_reg, XTY).T
                except np.linalg.LinAlgError:
                    coef = (np.linalg.pinv(XTX_reg) @ XTY).T
        else:
            self.used_cholesky = False
            # Standard approach - solve all neurons at once
            try:
                coef = np.linalg.solve(XTX_reg, XTY).T  # (N, D)
            except np.linalg.LinAlgError:
                # Fallback to pseudo-inverse
                coef = (np.linalg.pinv(XTX_reg) @ XTY).T
        
        # Optional condition number (cheap enough for dense)
        try:
            self.training_log['XTX_reg_cond'] = float(np.linalg.cond(XTX_reg))
        except Exception:
            self.training_log['XTX_reg_cond'] = None
        
        return coef
    
    def _fit_sparse(self, X_sparse, Y: np.ndarray, penalty: np.ndarray) -> np.ndarray:
        """Sparse matrix solver for large datasets."""
        from scipy.sparse import diags
        
        # Compute X'X for sparse matrix
        XTX = X_sparse.T @ X_sparse
        XTY = X_sparse.T @ Y
        
        # Add penalty as diagonal matrix
        penalty_diag = diags(penalty, format='csc')
        XTX_reg = XTX + penalty_diag
        
        # Solve for each neuron (sparse solver doesn't handle multiple RHS well)
        coef_list = []
        for n in range(Y.shape[1]):
            try:
                beta = spsolve(XTX_reg, XTY[:, n])
            except Exception:
                self.sparse_solver_failures += 1
                # Fallback to dense if sparse fails
                beta = np.linalg.solve(XTX_reg.toarray(), XTY[:, n])
            coef_list.append(beta)
        
        # Record sparse fallback info
        self.training_log['sparse_fallback_used'] = self.sparse_solver_failures > 0
        
        coef = np.vstack(coef_list)  # (N, D)
        return coef
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Vectorized prediction."""
        if self.coef_ is None:
            raise ValueError("Model not fitted yet")
        Yhat = X @ self.coef_.T
        if self.intercept_ is not None:
            Yhat = Yhat + self.intercept_
        return Yhat

    def get_params(self) -> Dict[str, float]:
        return {
            'alpha_neuronal': self.alpha_neuronal,
            'alpha_exogenous': self.alpha_exogenous,
            'fit_intercept': self.fit_intercept
        }

    def set_params(self, **kwargs):
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
        return self