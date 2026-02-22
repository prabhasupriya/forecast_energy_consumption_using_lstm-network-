import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input

def build_lstm_model(window_size=72, horizon=24):
    """
    Builds the specific Stacked LSTM model used in the analysis.
    Architecture:
    - Input Layer: 72 time steps
    - LSTM Layer 1: 100 units (return sequences)
    - Dropout: 0.2
    - LSTM Layer 2: 50 units
    - Dropout: 0.2
    - Dense Output: 24 units (Horizon)
    """
    model = Sequential([
        Input(shape=(window_size, 1)),
        LSTM(100, return_sequences=True),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(horizon)
    ])

    model.compile(optimizer='adam', loss='mse')
    return model