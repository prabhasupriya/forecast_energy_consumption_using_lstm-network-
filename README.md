# Energy Consumption Forecasting using LSTM

## Project Overview
This project builds a robust time series forecasting model using Long Short-Term Memory (LSTM) networks to predict the next 24 hours of energy consumption for the PJME grid.
##  Key Technical Features
- **Data Pipeline:** Handled missing values and normalized data using `MinMaxScaler` for optimal neural network performance.
- **Feature Engineering:** Extracted temporal features (Hour, Day of Week, Month) and engineered **Lag Features** for historical context.
- **Sliding Window:** Implemented a sequence-to-sequence approach taking **72 hours of history** to predict a **24-hour horizon**.
- **Data Splitting:** Followed a strict **chronological split** (70% Train, 15% Val, 15% Test) to simulate real-world forecasting.

##  Model Architecture
- **Layer 1:** LSTM (100 units, return sequences = True)
- **Dropout:** 0.2 (to prevent overfitting)
- **Layer 2:** LSTM (50 units)
- **Dropout:** 0.2
- **Output:** Dense Layer (24 units for 24-hour forecast)
- **Training Strategy:** Adam Optimizer with **Early Stopping** (patience=5) to ensure the best model weights are restored.

##  Performance Metrics (Inverse-Transformed)
The model was evaluated on the original MW scale:
- **MAE (Mean Absolute Error):** 1486.61
- **RMSE (Root Mean Squared Error):** 2086.07
- **MAPE (Mean Absolute Percentage Error):** 4.71% (**95.29% Accuracy**)

##  Repository Structure
- `data/`: Contains `PJME_hourly.csv`.
- `notebooks/`: `energy_forecasting.ipynb` (Full documented process and visuals).
- `src/`: Modular code for `data_preprocessing.py` and `model.py`.
- `pjme_lstm_model.h5`: The trained model file.
- `requirements.txt`: Environment dependencies.

##  How to Run
1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`.
3. Open `notebooks/energy_forecasting.ipynb` and run all cells to reproduce results.

##  Visual Results & Conclusion
The model successfully captures the cyclical daily peaks and valleys of the electricity grid. The **Residual Analysis** shows a normal distribution of errors centered at zero, indicating that the model is unbiased and robust.


**Dataset Source:** [Kaggle - PJM Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)


Click the link below to watch the full technical explanation and model demonstration on YouTube:

**[Click here to watch the Project Video](https://youtu.be/iPBNFiMHAZs)**