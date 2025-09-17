from abc import ABC, abstractmethod
from typing import List, Tuple, Optional
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from scipy.optimize import minimize
from scipy.stats import norm


class HyperparameterOptimizer(ABC):
    """Abstract base class for hyperparameter optimization strategies."""
    
    def __init__(self, bounds: List[Tuple[float, float]], random_state: int = 42):
        self.bounds = bounds
        self.dim = len(bounds)
        self.random_state = random_state
        self.X_evaluated = []
        self.y_evaluated = []
        np.random.seed(random_state)
    
    @abstractmethod
    def suggest_next_params(self) -> np.ndarray:
        """Suggest next hyperparameters to evaluate."""
        pass
    
    def update(self, params: np.ndarray, score: float):
        """Update with new evaluation result."""
        self.X_evaluated.append(params.copy())
        self.y_evaluated.append(score)
    
    def get_best_params(self) -> Tuple[np.ndarray, float]:
        """Return best parameters and score found so far."""
        if not self.y_evaluated:
            raise ValueError("No evaluations yet")
        best_idx = np.argmax(self.y_evaluated)
        return np.array(self.X_evaluated[best_idx]), self.y_evaluated[best_idx]
    
    def _normalize_params(self, params: np.ndarray) -> np.ndarray:
        """Normalize parameters to [0, 1] range."""
        if params.ndim == 1:
            params = params.reshape(1, -1)
        
        normalized = np.zeros_like(params)
        for i, (low, high) in enumerate(self.bounds):
            normalized[:, i] = (params[:, i] - low) / (high - low)
        
        return normalized
    
    def _denormalize_params(self, normalized_params: np.ndarray) -> np.ndarray:
        """Denormalize parameters from [0, 1] to original bounds."""
        if normalized_params.ndim == 1:
            normalized_params = normalized_params.reshape(1, -1)
        
        denormalized = np.zeros_like(normalized_params)
        for i, (low, high) in enumerate(self.bounds):
            denormalized[:, i] = normalized_params[:, i] * (high - low) + low
        
        return denormalized


class BayesianOptimizer(HyperparameterOptimizer):
    """
    Standard Bayesian optimizer using Gaussian Process with L-BFGS-B optimization.
    Refactored for cleaner architecture but maintains original approach.
    """
    
    def __init__(self, bounds: List[Tuple[float, float]], 
                 acquisition_func: str = 'ei',
                 xi: float = 0.01,
                 n_restarts_optimizer: int = 5,
                 random_state: int = 42):
        super().__init__(bounds, random_state)
        self.acquisition_func = acquisition_func
        self.xi = xi
        self.n_restarts_optimizer = n_restarts_optimizer
        
        # GP setup
        kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-4)
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=n_restarts_optimizer,
            alpha=1e-5,
            random_state=random_state,
            normalize_y=True
        )
    
    def suggest_next_params(self) -> np.ndarray:
        """Suggest next hyperparameters using acquisition function optimization."""
        if len(self.X_evaluated) < 2:
            # Random sampling for initial points
            return np.array([np.random.uniform(low, high) for low, high in self.bounds])
        
        # Fit GP on normalized data
        try:
            X_norm = self._normalize_params(np.array(self.X_evaluated))
            y = np.array(self.y_evaluated)
            self.gp.fit(X_norm, y)
        except Exception:
            # Fallback to random if GP fitting fails
            return np.array([np.random.uniform(low, high) for low, high in self.bounds])
        
        # Optimize acquisition function
        best_x = None
        best_acq = -np.inf
        
        # Multiple restarts for global optimization
        for _ in range(10):
            x0 = np.random.uniform(0, 1, self.dim)
            
            try:
                result = minimize(
                    fun=lambda x: -self._acquisition_function(x.reshape(1, -1))[0],
                    x0=x0,
                    bounds=[(0, 1)] * self.dim,
                    method='L-BFGS-B'
                )
                
                if result.success and -result.fun > best_acq:
                    best_acq = -result.fun
                    best_x = result.x
            except Exception:
                continue
        
        if best_x is None:
            # Fallback to random if optimization fails
            return np.array([np.random.uniform(low, high) for low, high in self.bounds])
        
        # Denormalize and return
        return self._denormalize_params(best_x.reshape(1, -1))[0]
    
    def _acquisition_function(self, X_norm: np.ndarray) -> np.ndarray:
        """Evaluate acquisition function at normalized points."""
        if len(self.X_evaluated) == 0:
            return np.random.random(X_norm.shape[0])
        
        if self.acquisition_func == 'ei':
            return self._expected_improvement(X_norm)
        else:
            raise ValueError(f"Unknown acquisition function: {self.acquisition_func}")
    
    def _expected_improvement(self, X_norm: np.ndarray) -> np.ndarray:
        """Expected Improvement acquisition function."""
        try:
            mu, sigma = self.gp.predict(X_norm, return_std=True)
            sigma = np.maximum(sigma, 1e-9)
            
            mu_best = np.max(self.y_evaluated)
            z = (mu - mu_best - self.xi) / sigma
            ei = (mu - mu_best - self.xi) * norm.cdf(z) + sigma * norm.pdf(z)
            ei[sigma <= 1e-9] = 0.0
            
            return ei
        except Exception:
            return np.random.random(X_norm.shape[0])


class OptimizedBayesianOptimizer(HyperparameterOptimizer):
    """
    Optimized Bayesian optimizer with caching and vectorized operations.
    Designed for speed while maintaining BO principles.
    """
    
    def __init__(self, bounds: List[Tuple[float, float]], 
                 acquisition_func: str = 'ei',
                 xi: float = 0.01,
                 random_state: int = 42):
        super().__init__(bounds, random_state)
        self.acquisition_func = acquisition_func
        self.xi = xi
        
        # Optimized GP setup
        kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-4)
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=2,  # Reduced for speed
            alpha=1e-5,
            random_state=random_state,
            normalize_y=True
        )
        
        # Caching mechanism
        self._gp_fitted = False
        self._last_fit_size = 0
    
    def suggest_next_params(self, n_candidates: int = 1000) -> np.ndarray:
        """Fast parameter suggestion using vectorized acquisition evaluation."""
        self._fit_gp_if_needed()
        
        if not self._gp_fitted:
            # Random sampling when GP not ready
            return np.array([np.random.uniform(low, high) for low, high in self.bounds])
        
        # Generate random candidates (vectorized)
        candidates = np.random.uniform(
            low=[b[0] for b in self.bounds],
            high=[b[1] for b in self.bounds],
            size=(n_candidates, self.dim)
        )
        
        # Vectorized acquisition evaluation
        X_norm = self._normalize_params(candidates)
        ei_values = self._expected_improvement(X_norm)
        
        # Return best candidate
        best_idx = np.argmax(ei_values)
        return candidates[best_idx]
    
    def _fit_gp_if_needed(self):
        """Only refit GP when new data is added."""
        if len(self.y_evaluated) <= self._last_fit_size or len(self.y_evaluated) < 2:
            return
            
        try:
            X_norm = self._normalize_params(np.array(self.X_evaluated))
            y = np.array(self.y_evaluated)
            self.gp.fit(X_norm, y)
            self._gp_fitted = True
            self._last_fit_size = len(self.y_evaluated)
        except Exception:
            self._gp_fitted = False
    
    def _expected_improvement(self, X_norm: np.ndarray) -> np.ndarray:
        """Vectorized Expected Improvement calculation."""
        if not self._gp_fitted:
            return np.random.random(X_norm.shape[0])
        
        try:
            mu, sigma = self.gp.predict(X_norm, return_std=True)
            sigma = np.maximum(sigma, 1e-9)
            
            mu_best = np.max(self.y_evaluated)
            z = (mu - mu_best - self.xi) / sigma
            ei = (mu - mu_best - self.xi) * norm.cdf(z) + sigma * norm.pdf(z)
            ei[sigma <= 1e-9] = 0.0
            
            return ei
        except Exception:
            return np.random.random(X_norm.shape[0])


class QuasiRandomOptimizer(HyperparameterOptimizer):
    """Fast quasi-random search with adaptive focus around best regions."""
    
    def __init__(self, bounds: List[Tuple[float, float]], 
                 focus_threshold: int = 5,
                 std_scale: float = 0.3,
                 random_state: int = 42):
        super().__init__(bounds, random_state)
        self.focus_threshold = focus_threshold
        self.std_scale = std_scale
    
    def suggest_next_params(self) -> np.ndarray:
        """Suggest parameters using quasi-random sampling with adaptive focus."""
        if len(self.y_evaluated) < self.focus_threshold:
            # Pure random for initial points
            return np.array([np.random.uniform(low, high) for low, high in self.bounds])
        
        # Focus sampling around best region
        best_idx = np.argmax(self.y_evaluated)
        best_params = np.array(self.X_evaluated[best_idx])
        
        # Gaussian perturbation around best point
        candidate = best_params.copy()
        
        for i, (low, high) in enumerate(self.bounds):
            range_size = high - low
            noise = np.random.normal(0, self.std_scale * range_size)
            candidate[i] = np.clip(candidate[i] + noise, low, high)
        
        return candidate