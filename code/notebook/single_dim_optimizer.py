import numpy as np
from typing import List, Tuple
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from scipy.stats import norm

class SingleDimBayesianOptimizer:
    """
    Simple 1-D Bayesian optimizer (Expected Improvement) for a single hyperparameter (alpha).
    """
    def __init__(self,
                 bounds: Tuple[float, float],
                 xi: float = 0.01,
                 random_state: int = 42):
        low, high = bounds
        if not (low > 0 and high > low):
            raise ValueError("Bounds must be positive and high > low.")
        self.bounds = bounds
        self.xi = xi
        self.rng = np.random.RandomState(random_state)
        kernel = ConstantKernel(1.0) * Matern(length_scale=0.3, nu=1.5) + WhiteKernel(noise_level=1e-4)
        self.gp = GaussianProcessRegressor(kernel=kernel,
                                           alpha=1e-6,
                                           normalize_y=True,
                                           n_restarts_optimizer=3,
                                           random_state=random_state)
        self.X = []  # raw alpha values
        self.y = []
        self._gp_ready = False

    def _normalize(self, a: np.ndarray) -> np.ndarray:
        low, high = self.bounds
        return (a - low) / (high - low)

    def _denormalize(self, z: np.ndarray) -> np.ndarray:
        low, high = self.bounds
        return z * (high - low) + low

    def update(self, alpha: float, score: float):
        self.X.append(alpha)
        self.y.append(score)
        self._gp_ready = len(self.X) >= 2

    def _expected_improvement(self, Z: np.ndarray) -> np.ndarray:
        if not self._gp_ready:
            return self.rng.rand(len(Z))
        mu, sigma = self.gp.predict(Z.reshape(-1, 1), return_std=True)
        sigma = np.maximum(sigma, 1e-12)
        best = np.max(self.y)
        z = (mu - best - self.xi) / sigma
        ei = (mu - best - self.xi) * norm.cdf(z) + sigma * norm.pdf(z)
        ei[sigma <= 1e-12] = 0.0
        return ei

    def suggest(self) -> float:
        if len(self.X) < 2:
            # Random (log-uniform) early exploration
            low, high = self.bounds
            return 10 ** self.rng.uniform(np.log10(low), np.log10(high))
        # fit GP on normalized alpha
        A = np.array(self.X).reshape(-1, 1)
        Z = self._normalize(A)
        try:
            self.gp.fit(Z, np.array(self.y))
        except Exception:
            return 10 ** self.rng.uniform(np.log10(self.bounds[0]), np.log10(self.bounds[1]))
        # dense candidate grid (1-D fast)
        cand = np.linspace(0, 1, 400)
        ei = self._expected_improvement(cand)
        best_idx = int(np.argmax(ei))
        return float(self._denormalize(cand[best_idx])[0])

    def best(self):
        if not self.y:
            raise ValueError("No evaluations yet.")
        i = int(np.argmax(self.y))
        return float(self.X[i]), float(self.y[i])
