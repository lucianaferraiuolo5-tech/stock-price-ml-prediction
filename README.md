# Stock Price Movement Prediction (Machine Learning Project)

## Overview
This project builds a machine learning pipeline to predict the short-term movement of stock prices (up/down) using historical market data.
The system is designed with a **production-oriented approach**, integrating:
- PostgreSQL for data storage
- Feature engineering for financial signals
- Machine learning models for prediction
- Real-time-like inference pipeline

---

# Problem Statement
Predict whether the next price movement of a stock will be:
-  Up (1)
- Down (0)

This is framed as a **binary classification problem** using time series data.

---

## Project Structure
## Data Pipeline

- Data stored in PostgreSQL (`stock_prices` table)
- Loaded using Python (psycopg)
- Sorted by time to preserve temporal structure

---

## Feature Engineering

The model uses the following features:

- `return_1`: percentage change (short-term return)
- `ma_3`: 3-period moving average
- `volatility_3`: rolling standard deviation
- `momentum_3`: 3-period momentum

These features capture:
- Trend
- Volatility
- Price momentum

---

##  Models Used

### 1. Logistic Regression
- Baseline model
- Balanced class weights

### 2. Random Forest (Final Model)
- Non-linear relationships
- Better performance on this dataset

---

##  Model Performance

**Random Forest Results:**

- Accuracy: ~72%
- Balanced performance across classes

Confusion Matrix:

---

##  Feature Importance

Key drivers of prediction:

1. `return_1` (most important)
2. `momentum_3`
3. `ma_3`
4. `volatility_3`

---

## Prediction Pipeline

A separate script (`predict.py`) simulates real-world usage:

- Pulls latest data from PostgreSQL
- Recomputes features
- Loads trained model
- Outputs prediction + probabilities

Example output:

---

##  Key Learnings

- Importance of feature engineering in financial data
- Handling time series correctly (no random split)
- Model evaluation beyond accuracy
- Building end-to-end ML pipelines

---

##  Tech Stack

- Python
- Pandas
- Scikit-learn
- PostgreSQL
- Psycopg

---

##  Future Improvements

- Add more advanced indicators (RSI, MACD)
- Hyperparameter tuning
- Time-series cross-validation
- Deployment (API)

---

##  Author
Luciana Ferraiuolo