import numpy as np
from scipy.optimize import minimize

class PortfolioOptimizer:
    def __init__(self, expected_returns, cov_matrix, risk_free_rate=0.04):
        self.mu = np.array(expected_returns)
        self.cov = np.array(cov_matrix)
        self.rf = risk_free_rate
        self.num_assets = len(expected_returns)
        self.tickers = list(cov_matrix.columns)

    def portfolio_performance(self, weights):
        weights = np.array(weights)
        ret = np.sum(self.mu * weights)
        vol = np.sqrt(np.dot(weights.T, np.dot(self.cov, weights)))
        return ret, vol

    def neg_sharpe_ratio(self, weights):
        ret, vol = self.portfolio_performance(weights)
        return -(ret - self.rf) / (vol + 1e-6)

    def optimize_mvo(self, max_weight=0.35):
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, max_weight) for _ in range(self.num_assets))
        init_guess = self.num_assets * [1. / self.num_assets]

        result = minimize(self.neg_sharpe_ratio, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
        return dict(zip(self.tickers, result.x))

    def optimize_risk_parity(self):
        # Inverse volatility weighting
        vols = np.sqrt(np.diag(self.cov))
        inv_vols = 1.0 / (vols + 1e-6)
        weights = inv_vols / np.sum(inv_vols)
        return dict(zip(self.tickers, weights))