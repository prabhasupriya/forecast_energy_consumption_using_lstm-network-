# Energy Consumption Forecasting using LSTM

## Project Overview
This project builds a robust time series forecasting model using Long Short-Term Memory (LSTM) networks to predict the next 24 hours of energy consumption for the PJME grid.

## Model Architecture
- **Input:** 72 hours of past consumption data.
- **Architecture:** Stacked LSTM (100 units -> 50 units) with Dropout layers (0.2) and a Dense output layer for 24-hour prediction.
- **Loss Function:** Mean Squared Error (MSE).
- **Optimization:** Adam Optimizer with Early Stopping.

## Performance Metrics
- **MAE:** 1486.61
- **RMSE:** 2086.07
- **MAPE:** 4.71%

## How to Run
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`.
3. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption).
4. Run the Jupyter Notebook in the `notebooks/` folder.