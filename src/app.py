import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import shap

# Local imports
from utils import load_config, setup_logging, set_seed
from data import download_data
from features import engineering_features
from models import ModelManager
from optimize import PortfolioOptimizer
from risk import get_covariance_matrix
from ai_assistant import AIAssistant
import visuals

setup_logging()
set_seed()
CONFIG = load_config()

st.set_page_config(page_title="AI Portfolio Optimizer", layout="wide")
st.title("🤖 AI-Assisted Stock Portfolio Optimizer")

# --- Sidebar ---
st.sidebar.header("Configuration")
tickers_input = st.sidebar.text_area("Tickers (comma separated)", 
                                     value="AAPL, MSFT, GOOGL, AMZN, NVDA")
tickers = [t.strip() for t in tickers_input.split(",")]

start_date = st.sidebar.date_input("Start Date", value=pd.to_datetime("2020-01-01"))
model_type = st.sidebar.selectbox("Model Type", ["XGBoost", "LSTM", "Linear Regression"])
target_date_input = st.sidebar.date_input("Predict Price By Date", value=pd.to_datetime("today") + pd.Timedelta(days=30))

opt_method = st.sidebar.selectbox("Optimizer", ["Mean-Variance (Sharpe)", "Risk Parity"])
max_weight = st.sidebar.slider("Max Weight per Asset", 0.1, 1.0, 0.35)

run_btn = st.sidebar.button("Run Analysis")

if run_btn:
    with st.spinner(f"Training {model_type} Models & Optimizing..."):
        # 1. Data
        data_map = download_data(tickers, start_date=str(start_date))
        if not data_map:
            st.error("No data found.")
            st.stop()
            
        # 2. Modeling
        model_mgr = ModelManager(CONFIG)
        predictions = {}
        metrics_summary = []
        explanation_obj = None
        
        # Determine days ahead for future plot
        days_ahead = (pd.to_datetime(target_date_input) - pd.to_datetime("today")).days
        if days_ahead < 1: days_ahead = 1
        
        future_forecasts = {} # Store forecast DFs
        
        for ticker in tickers:
            if ticker not in data_map: continue
            df = data_map[ticker]
            
            # Feature Engineering
            df_feat = engineering_features(df, CONFIG)
            
            if len(df_feat) < 60:
                st.warning(f"Not enough data for {ticker}")
                continue
                
            # Train
            res = model_mgr.train_evaluate(ticker, df_feat, model_type=model_type)
            
            # Predict Next Day (for Portfolio Opt)
            next_ret = model_mgr.predict_next(ticker, res['latest_features'])
            predictions[ticker] = next_ret
            
            # Store Metrics
            metrics_summary.append({
                "Ticker": ticker,
                "MAE": round(res['mae'], 4),
                "RMSE": round(res['rmse'], 4),
                "R2 Score": round(res['r2'], 4),
                "Dir Acc": f"{res['directional_acc']:.1%}",
                "Next Day Pred": f"{next_ret:.2%}"
            })
            
            # Future Prediction Loop (Only run if user asked for >1 day)
            if days_ahead > 0:
                future_df = model_mgr.predict_future_sequence(ticker, df, days_ahead, engineering_features)
                future_forecasts[ticker] = future_df
            
            # Save SHAP (Only for Tree models like XGBoost)
            if explanation_obj is None and model_type == "XGBoost":
                try:
                    explainer = shap.TreeExplainer(model_mgr.models[ticker])
                    X_sample = df_feat.drop(columns=['target', 'open','high','low','close','volume','adj close'], errors='ignore').sample(min(100, len(df_feat)))
                    shap_values = explainer.shap_values(X_sample)
                    explanation_obj = (explainer, shap_values, X_sample)
                except: pass

        st.success("Modeling Complete!")
        
        # 3. Optimization Logic
        price_df = pd.DataFrame({t: data_map[t]['close'] for t in tickers if t in data_map})
        cov_matrix = get_covariance_matrix(price_df)
        valid_tickers = [t for t in tickers if t in predictions]
        
        # Filter covariance matrix
        cov_matrix = cov_matrix.loc[valid_tickers, valid_tickers]
        expected_returns = np.array([predictions[t] for t in valid_tickers]) * 252 # Annualize
        
        optimizer = PortfolioOptimizer(expected_returns, cov_matrix)
        
        if opt_method == "Mean-Variance (Sharpe)":
            weights = optimizer.optimize_mvo(max_weight=max_weight)
        else:
            weights = optimizer.optimize_risk_parity()
            
        port_ret, port_vol = optimizer.portfolio_performance(list(weights.values()))
        risk_metrics = {
            "annual_return": port_ret,
            "annual_volatility": port_vol,
            "sharpe_ratio": (port_ret - 0.04) / (port_vol + 1e-6)
        }
        
        # --- Dashboard Layout ---
        
        # Top Metrics
        st.subheader("📊 Portfolio Performance Estimates")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Exp. Annual Return", f"{port_ret:.1%}")
        col2.metric("Exp. Volatility", f"{port_vol:.1%}")
        col3.metric("Sharpe Ratio", f"{risk_metrics['sharpe_ratio']:.2f}")
        avg_acc = np.mean([float(m['Dir Acc'].strip('%'))/100 for m in metrics_summary])
        col4.metric("Avg Directional Acc", f"{avg_acc:.1%}")

        # Charts Row
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Optimized Allocation")
            st.plotly_chart(visuals.plot_weights(weights), use_container_width=True)
        with col_right:
            st.subheader("Efficient Frontier")
            st.plotly_chart(visuals.plot_efficient_frontier(expected_returns, cov_matrix), use_container_width=True)

        # Future Predictions Plot
        st.markdown("---")
        st.subheader(f"🔮 Price Prediction until {target_date_input}")
        
        fig_future = go.Figure()
        for ticker, f_df in future_forecasts.items():
            if not f_df.empty:
                # Get last actual price to connect the line
                last_actual = data_map[ticker]['close'].iloc[-1]
                last_date = data_map[ticker].index[-1]
                
                # Prepend last actual to forecast for smooth line
                plot_dates = [last_date] + f_df['Date'].tolist()
                plot_prices = [last_actual] + f_df['Predicted_Price'].tolist()
                
                fig_future.add_trace(go.Scatter(x=plot_dates, y=plot_prices, name=f"{ticker} Forecast", mode='lines+markers'))
        
        fig_future.update_layout(title="Future Price Projections (Recursive Forecast)", xaxis_title="Date", yaxis_title="Price ($)")
        st.plotly_chart(fig_future, use_container_width=True)

        # Detailed Model Accuracy Table
        st.markdown("---")
        st.subheader("📉 Model Accuracy & Metrics")
        st.dataframe(pd.DataFrame(metrics_summary))
        
        if explanation_obj:
            st.subheader("Feature Importance (XGBoost Only)")
            explainer, shap_vals, X_samp = explanation_obj
            fig_shap, ax = plt.subplots()
            shap.summary_plot(shap_vals, X_samp, plot_type="bar", show=False)
            st.pyplot(fig_shap)

        # AI Section
        st.markdown("---")
        st.header("🧠 AI Assistant")
        ai = AIAssistant(weights, risk_metrics, None)
        
        col_ai_1, col_ai_2 = st.columns(2)
        with col_ai_1:
            st.subheader("Auto-Insights")
            for insight in ai.generate_insights():
                st.markdown(insight)
        
        with col_ai_2:
            st.subheader("Ask the Analyst")
            user_q = st.text_input("Ask about your portfolio:", "What is the expected volatility?")
            if user_q:
                st.info(ai.answer_query(user_q))