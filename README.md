# Aircraft Taxi-Out Time Prediction

Predicting aircraft taxi-out duration in minutes using a Keras neural network and six machine learning models.

The target variable is `taxi_out_min`.

## Models

| Model | Implementation |
|---|---|
| Linear Regression | LinearRegression |
| K-Nearest Neighbors | KNeighborsRegressor |
| Decision Tree | DecisionTreeRegressor |
| Support Vector Machine | SVR with an RBF kernel |
| Random Forest | RandomForestRegressor |
| XGBoost | XGBRegressor |
| Neural Network | Keras feedforward network |

## Dataset

The project uses the
[Arimancy BTS Flights and Weather dataset](https://huggingface.co/datasets/Arimancy/bts-flights-weather),
based on US DOT BTS flight records and NOAA weather observations.

The notebook streams the first 50,000 rows from the
`flights_weather_recent_24mo` configuration by default.

Dataset attribution: Arimancy LLC. Dataset license: CC BY 4.0.

## Preprocessing

- Remove rows with missing target values.
- Exclude flight outcomes and `oracle_*` and `reported_*` columns to reduce information leakage.
- Extract day, hour and minute from scheduled local departure and arrival times.
- Impute missing numerical values and apply MinMax scaling.
- Encode categorical features using one-hot encoding.
- Fit preprocessing transformations on the training set only.

## Experimental Setup

All seven models use the same training rows, transformed features and test set.

- Training: approximately 64%
- Validation: approximately 16%
- Test: 20%
- Random seed: 1

The Keras model uses validation data for early stopping.
The other models use fixed initial hyperparameters.

## Evaluation

Models are compared using:

- MAE, measured in minutes
- RMSE, measured in minutes
- R²
- Training and prediction time

The notebook generates a comparison table, metric charts and individual flight predictions.

## How to Run

Install the dependencies and start Jupyter:

```bash
pip install -r requirements.txt
jupyter notebook
```

Open `Taxi_Out_Keras_and_ML.ipynb` and select **Restart & Run All**.

Internet access is required to load the dataset.
For a quicker trial, reduce `N_SAMPLES` and rerun all cells.
SVR training can be slow on larger samples.

## Project Files

- `Taxi_Out_Keras_and_ML.ipynb`: preprocessing, training and evaluation
- `requirements.txt`: Python dependencies
- `README.md`: project documentation

## Validation and Limitations

The implementation has been smoke-tested using synthetic data.
Full flight-data benchmark scores are not reported here.

The experiment uses a random split. A separate chronological evaluation is needed to assess performance on future flights.
