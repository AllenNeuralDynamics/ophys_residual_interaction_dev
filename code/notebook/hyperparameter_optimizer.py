from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Dict
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from scipy.optimize import minimize
from scipy.stats import norm


class HyperparameterOptimizer(ABC):
    """Abstract base class for hyperparameter optimization strategies with boundary shifting."""
    
    def __init__(self, bounds: List[Tuple[float, float]],
                 bounds_cap: List[Tuple[float, float]] = [(1e-6, 1e6), (1e-6, 1e6)],
                 boundary_tolerance: float = 0.1,
                 max_shifts: int = 1,
                 minimal_span_decades: float = 1.0,
                 random_state: int = 42):
        # --- validation additions ---
        for b in bounds:
            if len(b) != 2:
                raise ValueError(f"Each bounds entry must be length-2, got {b}")
            if b[0] <= 0 or b[1] <= 0:
                raise ValueError(f"Bounds must be positive (log-scale required), got {b}")
            if not (b[1] > b[0]):
                raise ValueError(f"Upper bound must be > lower bound, got {b}")
        if len(bounds_cap) != len(bounds):
            if len(bounds_cap) == 1:
                bounds_cap = bounds_cap * len(bounds)
            else:
                raise ValueError("bounds_cap length must match bounds length or be length 1.")
        # ---------------------------
        self.original_bounds = bounds
        self.current_bounds = bounds
        self.bounds_cap = bounds_cap
        self.boundary_tolerance = boundary_tolerance
        self.max_shifts = max_shifts
        self.minimal_span_decades = minimal_span_decades  # used if original span collapses
        self.dim = len(bounds)
        self.random_state = random_state
        self.X_evaluated = []
        self.y_evaluated = []
        self.n_shifts = 0
        self.shift_history = []
        
        # Calculate original log-scale spans (ratios) for each dimension
        self.original_log_spans = []
        for low, high in bounds:
            if low <= 0 or high <= 0:
                raise ValueError(f"All bounds must be positive for log-scale operations: ({low}, {high})")
            log_span = high / low  # This is the multiplicative span in log-scale
            self.original_log_spans.append(log_span)
        
        np.random.seed(random_state)
    
    @abstractmethod
    def suggest_next_params(self) -> np.ndarray:
        """Suggest next hyperparameters to evaluate."""
        pass
    
    def update(self, params: np.ndarray, score: float):
        """Update with new evaluation result."""
        self.X_evaluated.append(params.copy())
        self.y_evaluated.append(score)
        
        # Check for boundary shift after sufficient evaluations
        self._check_and_shift_bounds()
    
    def _check_and_shift_bounds(self):
        """Check if bounds need shifting based on best parameters."""
        if (len(self.y_evaluated) < 5 or
            self.n_shifts >= self.max_shifts or
            not hasattr(self, '_should_check_shift') or
            not self._should_check_shift()):
            return
        best_idx = np.argmax(self.y_evaluated)
        best_params = np.array(self.X_evaluated[best_idx])
        needs_shift = False
        new_bounds = list(self.current_bounds)
        shift_details = {}
        previous_bounds_snapshot = list(self.current_bounds)
        for i, (param_val, (low, high)) in enumerate(zip(best_params, self.current_bounds)):
            log_param = np.log10(param_val)
            raw_log_span_width = np.log10(self.original_log_spans[i])
            if not np.isfinite(raw_log_span_width) or raw_log_span_width <= 0:
                log_span_width = self.minimal_span_decades
                degenerate = True
            else:
                log_span_width = raw_log_span_width
                degenerate = False
            at_lower = self._is_at_boundary(param_val, low, high, 'lower')
            at_upper = self._is_at_boundary(param_val, low, high, 'upper')
            if not (at_lower or at_upper):
                continue
            needs_shift = True
            direction = 'lower' if at_lower else 'upper'
            center = log_param
            new_log_low = center - log_span_width / 2
            new_log_high = center + log_span_width / 2
            new_low = max(10**new_log_low, self.bounds_cap[i][0])
            new_high = min(10**new_log_high, self.bounds_cap[i][1])
            if new_high <= new_low:
                new_high = min(self.bounds_cap[i][1], new_low * 10.0)
            if new_high <= new_low:
                shift_details[f'dim_{i}'] = {
                    'direction': direction,
                    'old_bound': (low, high),
                    'new_bound': (low, high),
                    'shift_type': 'skipped_invalid',
                    'reason': 'caps_too_tight'
                }
                continue
            if (new_high / new_low) < 1.0001:
                new_high = min(self.bounds_cap[i][1], new_low * 1.0001)
            new_bounds[i] = (new_low, new_high)
            entry = {
                'direction': direction,
                'old_bound': (low, high),
                'new_bound': (new_low, new_high),
                'shift_type': 'centered_shift',
                'center_param': float(param_val),
                'log_span_width': float(log_span_width)
            }
            if degenerate:
                entry['degenerate_original_span'] = True
            shift_details[f'dim_{i}'] = entry
        if needs_shift:
            self.current_bounds = new_bounds
            self.n_shifts += 1
            self.shift_history.append({
                'shift_num': self.n_shifts,
                'trigger_params': best_params.copy(),
                'previous_bounds': previous_bounds_snapshot,
                'old_bounds': previous_bounds_snapshot,
                'updated_bounds': new_bounds,
                'new_bounds': new_bounds,
                'details': shift_details
            })
            self._on_bounds_shifted()
    
    def _is_at_boundary(self, param_val: float, low: float, high: float, direction: str) -> bool:
        """
        Unified boundary check in log-scale (multiplicative distance).
        Measures fractional distance of log10(param) to the nearer boundary.
        """
        if param_val <= 0 or low <= 0 or high <= 0:
            # Fallback to linear if non-positive (should not happen with current design)
            span = high - low
            if span <= 0:
                return False
            if direction == 'lower':
                return (param_val - low) / span < self.boundary_tolerance
            else:
                return (high - param_val) / span < self.boundary_tolerance

        log_param = np.log10(param_val)
        log_low = np.log10(low)
        log_high = np.log10(high)
        log_span = log_high - log_low
        if log_span <= 0:
            return False
        if direction == 'lower':
            return (log_param - log_low) / log_span < self.boundary_tolerance
        else:
            return (log_high - log_param) / log_span < self.boundary_tolerance
    
    def _should_check_shift(self) -> bool:
        """Determine if shift check should be performed (subclasses can override)."""
        return True

    def _on_bounds_shifted(self):
        """Called when bounds are shifted (subclasses can override)."""
        pass

    def get_best_params(self) -> Tuple[np.ndarray, float]:
        """Return best parameters and score found so far."""
        if not self.y_evaluated:
            raise ValueError("No evaluations yet")
        best_idx = np.argmax(self.y_evaluated)
        return np.array(self.X_evaluated[best_idx]), self.y_evaluated[best_idx]
    
    def get_shift_info(self) -> Dict:
        """Get information about boundary shifts."""
        return {
            'n_shifts': self.n_shifts,
            'max_shifts': self.max_shifts,
            'shift_history': self.shift_history,
            'current_bounds': self.current_bounds,
            'original_bounds': self.original_bounds
        }
    
    def _normalize_params(self, params: np.ndarray) -> np.ndarray:
        """Normalize parameters to [0, 1] range using current bounds."""
        if params.ndim == 1:
            params = params.reshape(1, -1)
        
        normalized = np.zeros_like(params)
        for i, (low, high) in enumerate(self.current_bounds):
            normalized[:, i] = (params[:, i] - low) / (high - low)
        
        return normalized
    
    def _denormalize_params(self, normalized_params: np.ndarray) -> np.ndarray:
        """Denormalize parameters from [0, 1] to current bounds."""
        if normalized_params.ndim == 1:
            normalized_params = normalized_params.reshape(1, -1)
        
        denormalized = np.zeros_like(normalized_params)
        for i, (low, high) in enumerate(self.current_bounds):
            denormalized[:, i] = normalized_params[:, i] * (high - low) + low
        
        return denormalized

    def _create_default_gp(self, n_restarts: int = 5) -> GaussianProcessRegressor:
        """Create default GP with standard kernel configuration."""
        kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1e-4)
        return GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=n_restarts,
            alpha=1e-5,
            random_state=self.random_state,
            normalize_y=True
        )
    
    def _expected_improvement_base(self, gp: GaussianProcessRegressor, X_norm: np.ndarray, 
                                  xi: float = 0.01) -> np.ndarray:
        """Shared Expected Improvement calculation."""
        if len(self.y_evaluated) == 0:
            return np.random.random(X_norm.shape[0])
        
        try:
            mu, sigma = gp.predict(X_norm, return_std=True)
            sigma = np.maximum(sigma, 1e-9)
            
            mu_best = np.max(self.y_evaluated)
            z = (mu - mu_best - xi) / sigma
            ei = (mu - mu_best - xi) * norm.cdf(z) + sigma * norm.pdf(z)
            ei[sigma <= 1e-9] = 0.0
            
            return ei
        except Exception:
            return np.random.random(X_norm.shape[0])


class BayesianOptimizer(HyperparameterOptimizer):
    """
    Bayesian optimizer with automatic boundary shifting.
    """
    
    def __init__(self, bounds: List[Tuple[float, float]], 
                 acquisition_func: str = 'ei',
                 xi: float = 0.01,
                 n_restarts_optimizer: int = 5,
                 boundary_tolerance: float = 0.1,
                 max_shifts: int = 1,
                 random_state: int = 42):
        super().__init__(bounds, boundary_tolerance=boundary_tolerance,
                         max_shifts=max_shifts, random_state=random_state)
        self.acquisition_func = acquisition_func
        self.xi = xi
        self.n_restarts_optimizer = n_restarts_optimizer
        
        # Use shared GP setup
        self.gp = self._create_default_gp(n_restarts_optimizer)
        self._gp_needs_refit = True
    
    def suggest_next_params(self) -> np.ndarray:
        """Suggest next hyperparameters using acquisition function optimization."""
        if len(self.X_evaluated) < 2:
            # Random sampling for initial points
            return np.array([np.random.uniform(low, high) for low, high in self.current_bounds])
        
        # Fit GP if needed
        if self._gp_needs_refit:
            try:
                X_norm = self._normalize_params(np.array(self.X_evaluated))
                y = np.array(self.y_evaluated)
                self.gp.fit(X_norm, y)
                self._gp_needs_refit = False
            except Exception:
                # Fallback to random if GP fitting fails
                return np.array([np.random.uniform(low, high) for low, high in self.current_bounds])
        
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
            return np.array([np.random.uniform(low, high) for low, high in self.current_bounds])
        
        # Denormalize and return
        return self._denormalize_params(best_x.reshape(1, -1))[0]
    
    def _should_check_shift(self) -> bool:
        """Check shift after every few evaluations."""
        return len(self.y_evaluated) % 5 == 0
    
    def _on_bounds_shifted(self):
        """Force GP refit when bounds change."""
        self._gp_needs_refit = True
    
    def _acquisition_function(self, X_norm: np.ndarray) -> np.ndarray:
        """Evaluate acquisition function at normalized points."""
        if self.acquisition_func == 'ei':
            return self._expected_improvement_base(self.gp, X_norm, self.xi)
        else:
            raise ValueError(f"Unknown acquisition function: {self.acquisition_func}")


class OptimizedBayesianOptimizer(HyperparameterOptimizer):
    """
    Optimized Bayesian optimizer with caching and boundary shifting.
    Uses random candidate sampling (n_candidates) instead of local L-BFGS-B
    to reduce per-iteration overhead; suitable when acquisition surface is
    sufficiently smooth and dimensionality is low (2–5). For higher dims
    increase n_candidates or switch to BayesianOptimizer which performs
    gradient-based acquisition maximization.
    """
    
    def __init__(self, bounds: List[Tuple[float, float]], 
                 acquisition_func: str = 'ei',
                 xi: float = 0.01,
                 boundary_tolerance: float = 0.1,
                 max_shifts: int = 1,
                 n_restarts_optimizer: int = 2,
                 n_candidates: int = 1000,
                 random_state: int = 42):
        super().__init__(bounds, boundary_tolerance=boundary_tolerance,
                         max_shifts=max_shifts, random_state=random_state)
        self.acquisition_func = acquisition_func
        self.xi = xi
        self.n_candidates = n_candidates
        # Configurable restarts for consistency with BayesianOptimizer
        self.gp = self._create_default_gp(n_restarts=n_restarts_optimizer)
        
        # Caching mechanism
        self._gp_fitted = False
        self._last_fit_size = 0
    
    def suggest_next_params(self, n_candidates: Optional[int] = None) -> np.ndarray:
        """Fast parameter suggestion using vectorized acquisition evaluation."""
        if n_candidates is None:
            n_candidates = self.n_candidates
        self._fit_gp_if_needed()
        
        if not self._gp_fitted:
            # Random sampling when GP not ready
            return np.array([np.random.uniform(low, high) for low, high in self.current_bounds])
        
        # Generate random candidates (vectorized)
        candidates = np.random.uniform(
            low=[b[0] for b in self.current_bounds],
            high=[b[1] for b in self.current_bounds],
            size=(n_candidates, self.dim)
        )
        
        # Vectorized acquisition evaluation using shared method
        X_norm = self._normalize_params(candidates)
        ei_values = self._expected_improvement_base(self.gp, X_norm, self.xi)
        
        # Return best candidate
        best_idx = np.argmax(ei_values)
        return candidates[best_idx]
    
    def _should_check_shift(self) -> bool:
        """Check shift after every few evaluations."""
        return len(self.y_evaluated) % 5 == 0
    
    def _on_bounds_shifted(self):
        """Force GP refit when bounds change."""
        self._gp_fitted = False
        self._last_fit_size = 0
    
    def _fit_gp_if_needed(self):
        """Only refit GP when new data is added or bounds changed."""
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


class QuasiRandomOptimizer(HyperparameterOptimizer):
    """Quasi-random search with adaptive focus and boundary shifting."""
    
    def __init__(self, bounds: List[Tuple[float, float]], 
                 focus_threshold: int = 5,
                 std_scale: float = 0.3,
                 boundary_tolerance: float = 0.1,
                 max_shifts: int = 1,
                 random_state: int = 42):
        super().__init__(bounds, boundary_tolerance=boundary_tolerance,
                         max_shifts=max_shifts, random_state=random_state)
        self.focus_threshold = focus_threshold
        self.std_scale = std_scale
    
    def suggest_next_params(self) -> np.ndarray:
        """Suggest parameters using quasi-random sampling with adaptive focus."""
        if len(self.y_evaluated) < self.focus_threshold:
            # Pure random for initial points
            return np.array([np.random.uniform(low, high) for low, high in self.current_bounds])
        
        # Focus sampling around best region
        best_idx = np.argmax(self.y_evaluated)
        best_params = np.array(self.X_evaluated[best_idx])
        
        # Gaussian perturbation around best point
        candidate = best_params.copy()
        
        for i, (low, high) in enumerate(self.current_bounds):
            range_size = high - low
            noise = np.random.normal(0, self.std_scale * range_size)
            candidate[i] = np.clip(candidate[i] + noise, low, high)
        
        return candidate
    
    def _is_at_boundary(self, param_val: float, low: float, high: float, direction: str) -> bool:
        """More sensitive boundary detection (half tolerance) without mutating state."""
        if param_val <= 0 or low <= 0 or high <= 0:
            span = high - low
            if span <= 0:
                return False
            tol = self.boundary_tolerance * 0.5
            if direction == 'lower':
                return (param_val - low) / span < tol
            return (high - param_val) / span < tol
        log_param = np.log10(param_val)
        log_low = np.log10(low)
        log_high = np.log10(high)
        log_span = log_high - log_low
        if log_span <= 0:
            return False
        tol = self.boundary_tolerance * 0.5
        if direction == 'lower':
            return (log_param - log_low) / log_span < tol
        return (log_high - log_param) / log_span < tol
    
    def _should_check_shift(self) -> bool:
        """Check shift after focus threshold is reached."""
        return len(self.y_evaluated) >= self.focus_threshold and len(self.y_evaluated) % 3 == 0


class GridSearchOptimizer(HyperparameterOptimizer):
    """
    2-step adaptive grid search with boundary shifting and refinement.
    Uses exhaustive evaluation over a logarithmic grid – slower but
    deterministic baseline contrasting stochastic acquisition strategies.
    """
    
    def __init__(self, bounds: List[Tuple[float, float]], 
                 n_points_per_dim: int = 7,
                 refine_scale: float = 0.3,
                 refined_points_per_dim: int = 5,
                 boundary_tolerance: float = 0.0,  # Exact boundary for grid
                 max_shifts: int = 1,
                 random_state: int = 42):
        super().__init__(bounds, boundary_tolerance=boundary_tolerance,
                         max_shifts=max_shifts, random_state=random_state)
        self.refine_scale = refine_scale
        self.n_points_per_dim = n_points_per_dim
        self.refined_points_per_dim = refined_points_per_dim
        
        # Phase tracking
        self._phase = 'initial'  # 'initial', 'shifted', 'refined'
        self._generate_initial_grid()
        self._current_idx = 0
        self._shifted_grid = None
        self._shifted_idx = 0
        self._refined_grid = None
        self._refined_idx = 0
        
    def _generate_grid_points(self, bounds: List[Tuple[float, float]], n_points: int) -> np.ndarray:
        """Shared grid generation logic."""
        grids = []
        for low, high in bounds:
            grids.append(np.logspace(np.log10(low), np.log10(high), n_points))
        
        mesh = np.meshgrid(*grids, indexing='ij')
        return np.column_stack([g.ravel() for g in mesh])
        
    def _generate_initial_grid(self):
        """Generate initial coarse grid in log space."""
        self.initial_grid_points = self._generate_grid_points(self.current_bounds, self.n_points_per_dim)
        
    def _generate_shifted_grid(self):
        """Generate shifted grid after boundary detection."""
        return self._generate_grid_points(self.current_bounds, self.n_points_per_dim)
        
    def _generate_refined_grid(self):
        """Generate refined grid around best region."""
        if len(self.y_evaluated) == 0:
            return None
            
        # Find best point from all evaluations
        best_idx = np.argmax(self.y_evaluated)
        best_params = np.array(self.X_evaluated[best_idx])
        
        # Create refined grids around best point
        refined_bounds = []
        for param_val, (low, high) in zip(best_params, self.current_bounds):
            # Create focused range around best parameter
            param_range = high - low
            focus_range = param_range * self.refine_scale # Focus on a portion around best
            
            refined_low = max(param_val - focus_range/2, low)
            refined_high = min(param_val + focus_range/2, high)
            refined_bounds.append((refined_low, refined_high))
        
        return self._generate_grid_points(refined_bounds, self.refined_points_per_dim)
    
    def suggest_next_params(self) -> np.ndarray:
        """Suggest next parameters with 3-phase approach: initial -> shifted -> refined."""
        
        if self._phase == 'initial':
            # Phase 1: Initial grid
            if self._current_idx >= len(self.initial_grid_points):
                # Initial phase complete, check if shift happened
                if self.n_shifts > 0 and self._shifted_grid is not None:
                    self._phase = 'shifted'
                    return self._shifted_grid[0]
                else:
                    # No shift, go to refinement
                    self._refined_grid = self._generate_refined_grid()
                    if self._refined_grid is not None:
                        self._phase = 'refined'
                        return self._refined_grid[0]
                    else:
                        # No refinement possible, return random
                        return np.array([np.random.uniform(low, high) for low, high in self.current_bounds])
            
            # Return next initial grid point
            params = self.initial_grid_points[self._current_idx]
            self._current_idx += 1
            return params
            
        elif self._phase == 'shifted':
            # Phase 2: shifted grid (after boundary shift)
            if self._shifted_idx >= len(self._shifted_grid):
                # shifted phase complete, go to refinement
                self._refined_grid = self._generate_refined_grid()
                if self._refined_grid is not None:
                    self._phase = 'refined'
                    return self._refined_grid[0]
                else:
                    # No refinement, return random
                    return np.array([np.random.uniform(low, high) for low, high in self.current_bounds])
            
            params = self._shifted_grid[self._shifted_idx]
            self._shifted_idx += 1
            return params
            
        elif self._phase == 'refined':
            # Phase 3: Refined grid
            if self._refined_idx >= len(self._refined_grid):
                # All phases complete, return random
                return np.array([np.random.uniform(low, high) for low, high in self.current_bounds])
            
            params = self._refined_grid[self._refined_idx]
            self._refined_idx += 1
            return params
    
    def _is_at_boundary(self, param_val: float, low: float, high: float, direction: str) -> bool:
        """Exact boundary match (grid points are deterministic)."""
        if direction == 'lower':
            return abs(param_val - low) < 1e-12
        else:
            return abs(param_val - high) < 1e-12
    
    def _should_check_shift(self) -> bool:
        """Check shift only after initial grid is complete."""
        return self._phase == 'initial' and self._current_idx >= len(self.initial_grid_points)
    
    def _on_bounds_shifted(self):
        """Generate shifted grid when bounds change."""
        self._shifted_grid = self._generate_shifted_grid()
        self._shifted_idx = 0
    
    def get_phase_info(self) -> Dict:
        """Get information about current optimization phase."""
        info = {
            'current_phase': self._phase,
            'initial_grid_size': f"{self.n_points_per_dim}^{self.dim}",
            'total_initial_points': len(self.initial_grid_points),
            'initial_complete': self._current_idx >= len(self.initial_grid_points),
            'has_shifted_grid': self._shifted_grid is not None,
            'has_refined_grid': self._refined_grid is not None
        }
        
        if self._shifted_grid is not None:
            info['shifted_grid_size'] = len(self._shifted_grid)
            info['shifted_progress'] = f"{self._shifted_idx}/{len(self._shifted_grid)}"
            
        if self._refined_grid is not None:
            info['refined_grid_size'] = len(self._refined_grid)
            info['refined_progress'] = f"{self._refined_idx}/{len(self._refined_grid)}"
            
        return info
