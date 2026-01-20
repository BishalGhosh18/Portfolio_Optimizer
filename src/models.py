import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import logging
import streamlit as st  # <--- FIXED: Added this import

# Try importing tensorflow, handle gracefully if not installed
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    HAS_TF = True
except ImportError:
    HAS_TF = False

logger = logging.getLogger(__name__)

class LSTMRegressor:
    """Wrapper for Keras LSTM to make it look like an sklearn estimator."""
    def __init__(self, units=50, dropout=0.2, epochs=10, batch_size=32):
        self.units = units
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None

    def fit(self, X, y):
        # Reshape X to (samples, time_steps, features)
        if hasattr(X, "values"):
            X_vals = X.values
        else:
            X_vals = X
            
        X_reshaped = np.reshape(X_vals, (X_vals.shape[0], 1, X_vals.shape[1]))
        
        self.model = Sequential()
        self.model.add(LSTM(units=self.units, return_sequences=False, input_shape=(1, X_vals.shape[1])))
        self.model.add(Dropout(self.dropout))
        self.model.add(Dense(1))
        
        self.model.compile(optimizer='adam', loss='mean_squared_error')
        self.model.fit(X_reshaped, y, epochs=self.epochs, batch_size=self.batch_size, verbose=0)
        return self

    def predict(self, X):
        if hasattr(X, "values"):
            X_vals = X.values
        else:
            X_vals = X
            
        X_reshaped = np.reshape(X_vals, (X_vals.shape[0], 1, X_vals.shape[1]))
        return self.model.predict(X_reshaped, verbose=0).flatten()

class ModelManager:
    def __init__(self, config):
        self.config = config
        self.models = {}

    def train_evaluate(self, ticker, df, model_type="XGBoost"):
        # Prepare Data
        features = [c for c in df.columns if c not in ['target', 'open','high','low','close','volume','adj close']]
        X = df[features]
        y = df['target']
        
        tscv = TimeSeriesSplit(n_splits=self.config['models']['cv_folds'])
        
        scores = {
            "mae": [], "rmse": [], "r2": []
        }
        
        preds = []
        actuals = []
        
        # Check for TensorFlow once before loop to avoid spamming warnings
        if model_type == "LSTM" and not HAS_TF:
            st.warning(f"TensorFlow not installed. Falling back to Linear Regression for {ticker}.")
        
        for train_index, test_index in tscv.split(X):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]
            
            if model_type == "LSTM":
                if not HAS_TF:
                    # Fallback
                    model = LinearRegression()
                else:
                    lstm_cfg = self.config['models']['lstm']
                    model = LSTMRegressor(
                        units=lstm_cfg['units'], 
                        dropout=lstm_cfg['dropout'],
                        epochs=lstm_cfg['epochs'],
                        batch_size=lstm_cfg['batch_size']
                    )
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
                
            elif model_type == "XGBoost":
                xgb_params = self.config['models']['xgboost']
                model = xgb.XGBRegressor(
                    n_estimators=xgb_params['n_estimators'],
                    max_depth=xgb_params['max_depth'],
                    learning_rate=xgb_params['learning_rate'],
                    objective='reg:squarederror',
                    n_jobs=-1
                )
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
            
            else: # Linear Regression Baseline
                model = LinearRegression()
                model.fit(X_train, y_train)
                pred = model.predict(X_test)

            scores["mae"].append(mean_absolute_error(y_test, pred))
            scores["rmse"].append(np.sqrt(mean_squared_error(y_test, pred)))
            scores["r2"].append(r2_score(y_test, pred))
            
            # Store for directional accuracy
            preds.extend(pred)
            actuals.extend(y_test)

        # Final Retrain on ALL data
        if model_type == "LSTM" and HAS_TF:
            lstm_cfg = self.config['models']['lstm']
            final_model = LSTMRegressor(units=lstm_cfg['units'], dropout=lstm_cfg['dropout'], epochs=lstm_cfg['epochs'])
            final_model.fit(X, y)
        elif model_type == "XGBoost":
            final_model = xgb.XGBRegressor(
                n_estimators=self.config['models']['xgboost']['n_estimators'],
                max_depth=self.config['models']['xgboost']['max_depth'],
                learning_rate=self.config['models']['xgboost']['learning_rate'],
                n_jobs=-1
            )
            final_model.fit(X, y)
        else:
            final_model = LinearRegression()
            final_model.fit(X, y)
            
        self.models[ticker] = final_model
        
        direction_acc = 0.0
        if len(actuals) > 0:
            direction_acc = np.mean(np.sign(preds) == np.sign(actuals))
        
        return {
            "mae": np.mean(scores["mae"]),
            "rmse": np.mean(scores["rmse"]),
            "r2": np.mean(scores["r2"]),
            "directional_acc": direction_acc,
            "latest_features": X.iloc[[-1]]
        }

    def predict_next(self, ticker, latest_features):
        if ticker in self.models:
            return self.models[ticker].predict(latest_features)[0]
        return 0.0

    def predict_future_sequence(self, ticker, current_df, days_ahead, feature_engine_func):
        """
        Recursively predict prices into the future.
        """
        model = self.models.get(ticker)
        if not model: return pd.DataFrame()

        future_dates = []
        future_prices = []
        
        # Working copy of the dataframe
        sim_df = current_df.copy()
        
        last_date = sim_df.index[-1]
        last_price = sim_df['close'].iloc[-1]
        
        for i in range(days_ahead):
            # 1. Re-engineer features on recent history
            df_feat = feature_engine_func(sim_df.tail(100), self.config)
            
            # 2. Extract the very last row of features
            features_cols = [c for c in df_feat.columns if c not in ['target', 'open','high','low','close','volume','adj close']]
            if features_cols:
                latest_feat = df_feat[features_cols].iloc[[-1]]
                
                # 3. Predict Return
                pred_ret = model.predict(latest_feat)[0]
                
                # 4. Calculate New Price
                new_price = last_price * np.exp(pred_ret)
                new_date = last_date + pd.Timedelta(days=1)
                
                # 5. Append to history for next iteration
                new_row = pd.DataFrame({
                    'open': [new_price], 'high': [new_price], 'low': [new_price], 
                    'close': [new_price], 'adj close': [new_price], 'volume': [0]
                }, index=[new_date])
                
                sim_df = pd.concat([sim_df, new_row])
                
                future_dates.append(new_date)
                future_prices.append(new_price)
                
                last_date = new_date
                last_price = new_price
            
        return pd.DataFrame({"Date": future_dates, "Predicted_Price": future_prices})