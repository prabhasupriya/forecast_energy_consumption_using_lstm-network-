import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def handle_missing_values(df):
    """Handle missing values appropriately."""
    return df.fillna(method='ffill')

def create_temporal_features(df):
    """Engineer features from timestamp (Requirement: day, month, hour)."""
    df = df.copy()
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month
    # Lag features (Requirement: provide historical context)
    df['lag_24h'] = df.iloc[:, 0].shift(24)
    return df.dropna()

def sliding_window(data, window_size=72, horizon=24):
    """Implement sliding window (Requirement: 72h past to predict 24h future)."""
    X, y = [], []
    for i in range(len(data) - window_size - horizon):
        X.append(data[i : i + window_size])
        y.append(data[i + window_size : i + window_size + horizon])
    return np.array(X), np.array(y)