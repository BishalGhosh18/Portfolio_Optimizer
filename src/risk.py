import numpy as np
import pandas as pd

def calculate_metrics(returns, risk_free_rate=0.0):
    if len(returns) < 2:
        return {}
    
    mean_ret = returns.mean() * 252
    vol = returns.std() * np.sqrt(252)
    sharpe = (mean_ret - risk_free_rate) / (vol + 1e-6)
    
    # Max Drawdown
    cum_returns = (1 + returns).cumprod()
    running_max = cum_returns.cummax()
    drawdown = (cum_returns - running_max) / running_max
    max_dd = drawdown.min()
    
    return {
        "annual_return": mean_ret,
        "annual_volatility": vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd
    }

def calculate_var_cvar(returns, confidence_level=0.05):
    if len(returns) == 0:
        return 0.0, 0.0
        
    sorted_rets = np.sort(returns)
    index = int(confidence_level * len(sorted_rets))
    var = abs(sorted_rets[index])
    cvar = abs(sorted_rets[:index].mean())
    return var, cvar

def get_covariance_matrix(price_data, lookback=252):
    df_prices = pd.DataFrame(price_data).dropna()
    returns = df_prices.pct_change().dropna().tail(lookback)
    return returns.cov() * 252