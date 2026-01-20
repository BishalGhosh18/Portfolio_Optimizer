import yfinance as yf
import pandas as pd
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

def download_data(tickers, start_date, end_date=None, cache_dir="outputs/cache"):
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
    if end_date is None:
        end_date = datetime.today().strftime('%Y-%m-%d')
    data_map = {}
    
    # SPY
    spy_path = os.path.join(cache_dir, "SPY.parquet")
    if os.path.exists(spy_path):
        data_map["SPY"] = pd.read_parquet(spy_path)
    else:
        df = yf.download("SPY", start=start_date, end=end_date, progress=False)
        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                try: df = df.xs("SPY", level=1, axis=1)
                except: pass
            df.columns = [c.lower() for c in df.columns]
            df.to_parquet(spy_path)
            data_map["SPY"] = df

    # Tickers
    for ticker in tickers:
        file_path = os.path.join(cache_dir, f"{ticker}.parquet")
        if os.path.exists(file_path):
            data_map[ticker] = pd.read_parquet(file_path)
        else:
            try:
                df = yf.download(ticker, start=start_date, end=end_date, progress=False)
                if df.empty: continue
                if isinstance(df.columns, pd.MultiIndex):
                    try: df = df.xs(ticker, level=1, axis=1)
                    except: pass
                df.columns = [c.lower() for c in df.columns]
                df.to_parquet(file_path)
                data_map[ticker] = df
            except Exception as e:
                print(f"Error {ticker}: {e}")
    return data_map