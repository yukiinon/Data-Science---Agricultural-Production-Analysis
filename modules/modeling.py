import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

def train_linear_regression(X, y):
    model = LinearRegression()
    model.fit(X, y)

    y_pred = model.predict(X)
    residuals = y - y_pred

    results = {
        "R2": r2_score(y, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y, y_pred)),
        "Coefficients": pd.DataFrame({
            "Feature": X.columns,
            "Coefficient": model.coef_
        }),
        "Intercept": model.intercept_,
        "Residuals": residuals,
        "Fitted": y_pred
    }
    return results
