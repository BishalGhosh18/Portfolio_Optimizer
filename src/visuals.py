import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

def plot_price_history(df_dict):
    fig = go.Figure()
    for ticker, df in df_dict.items():
        # Normalize to 100
        norm_price = (df['close'] / df['close'].iloc[0]) * 100
        fig.add_trace(go.Scatter(x=df.index, y=norm_price, name=ticker))
    fig.update_layout(title="Normalized Price History (Base=100)", xaxis_title="Date", yaxis_title="Normalized Price")
    return fig

def plot_efficient_frontier(mu, cov, num_portfolios=200):
    results = []
    num_assets = len(mu)
    # Check if we have valid data
    if num_assets < 2:
        return go.Figure()

    for _ in range(num_portfolios):
        weights = np.random.random(num_assets)
        weights /= np.sum(weights)
        ret = np.sum(mu * weights)
        vol = np.sqrt(np.dot(weights.T, np.dot(cov, weights)))
        results.append([vol, ret])
        
    results = np.array(results)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=results[:, 0], y=results[:, 1], mode='markers',
        marker=dict(color=results[:, 1]/results[:, 0], colorscale='Viridis', showscale=True),
        name="Random Portfolios"
    ))
    fig.update_layout(title="Efficient Frontier Simulation", xaxis_title="Volatility", yaxis_title="Return")
    return fig

def plot_weights(weights_dict):
    df = pd.DataFrame(list(weights_dict.items()), columns=['Ticker', 'Weight'])
    # Decrease figure size
    fig = px.bar(df, x='Ticker', y='Weight', title="Optimized Portfolio Weights", width=600, height=400)
    return fig