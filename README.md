# Household Power Consumption Forecasting

Time series models that estimate household power use, with a Streamlit app.

**Data:** the household power consumption dataset from Kaggle, reduced to its last 1,000 rows (about 16 hours of readings).

## Results

| Model | MAE | RMSE |
|---|---|---|
| Prophet | 1.073 | 1.335 |
| Exponential Smoothing (ETS) | 1.110 | 1.435 |
| **Prophet with extra features** | **0.025** | **0.041** |

The extra features are current intensity, voltage, sub-metering 3, hour, day of week and month.

## Steps

1. Convert data types and fill missing values by mean imputation and linear interpolation
2. Explore distributions, correlations, outliers and autocorrelation
3. Split by time: first 80% for training, last 20% for testing
4. Compare the models and tune Prophet with cross-validation
5. Serve the best model with Streamlit

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Known limitations

- Current intensity is measured at the same moment as power and is almost the same signal (correlation 0.99). The best model therefore estimates power from live readings and is not a true forecast of the future.
- 16 hours of data cannot show weekly or seasonal patterns.

## Author

Sujan Aryal · [GitHub](https://github.com/sujan7787)
