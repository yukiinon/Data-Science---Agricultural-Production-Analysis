import pandas as pd
import numpy as np
from scipy.stats import skew
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ------------------------
# Statistik Deskriptif
# ------------------------
def summary_statistics(df):
    stats = pd.DataFrame({
        "Mean": df.mean(),
        "Std": df.std(),
        "Min": df.min(),
        "Max": df.max(),
        "Skewness": df.apply(skew)
    })
    return stats.round(3)

# ------------------------
# Handling Outlier (IQR)
# ------------------------
def iqr_outlier_removal(df, cols):
    clean_df = df.copy()
    for col in cols:
        Q1 = clean_df[col].quantile(0.25)
        Q3 = clean_df[col].quantile(0.75)
        IQR = Q3 - Q1
        clean_df = clean_df[
            (clean_df[col] >= Q1 - 1.5 * IQR) &
            (clean_df[col] <= Q3 + 1.5 * IQR)
        ]
    return clean_df.reset_index(drop=True)

# ------------------------
# VIF
# ------------------------
def calculate_vif(df):
    vif_data = pd.DataFrame()
    vif_data["Feature"] = df.columns
    vif_data["VIF"] = [
        variance_inflation_factor(df.values, i)
        for i in range(df.shape[1])
    ]
    return vif_data.round(2)
