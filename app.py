import streamlit as st
import pandas as pd

from modules.data_loader import load_data
from modules.preprocessing import summary_statistics, iqr_outlier_removal, calculate_vif
from modules.visualization import histogram, boxplot, barplot, residual_plot
from modules.modeling import train_linear_regression
from modules.export_utils import download_csv, export_data_pdf, export_fig_to_pdf

# ------------------------
# PAGE CONFIG
# ------------------------
st.set_page_config(page_title="Agricultural Production Analysis", layout="wide")
st.title("📊 Agricultural Production Analysis ")

# ------------------------
# LOAD DATA
# ------------------------
df = load_data()

st.sidebar.header("🔍 Studi Kasus")
st.sidebar.write("""
Analisis faktor produksi pertanian di Asia menggunakan:
- Outlier Handling (IQR)
- Multikolinearitas (VIF)
- Regresi Linear
""")

numeric_cols = df.select_dtypes(include="number").columns.tolist()
numeric_cols.remove("Production")

# ------------------------
# DATA OVERVIEW
# ------------------------
st.subheader("1️⃣ Data Overview")
st.dataframe(df.head())

# ------------------------
# Sidebar interaktif: Country & Year
# ------------------------
countries = ["All"] + sorted(df["Country"].unique())
country_sel = st.sidebar.selectbox("Pilih Negara", countries)

year_min = int(df["Year"].min())
year_max = int(df["Year"].max())
year_sel = st.sidebar.slider("Rentang Tahun", year_min, year_max, (year_min, year_max))

df_filtered = df.copy()
if country_sel != "All":
    df_filtered = df_filtered[df_filtered["Country"] == country_sel]

df_filtered = df_filtered[(df_filtered["Year"] >= year_sel[0]) & (df_filtered["Year"] <= year_sel[1])]
st.subheader("2️⃣ Data Filtered")
st.dataframe(df_filtered)

# ------------------------
# Statistik Sebelum Outlier
# ------------------------
st.subheader("3️⃣ Statistik Sebelum Outlier Removal")
st.dataframe(summary_statistics(df_filtered[numeric_cols + ["Production"]]))

# ------------------------
# Outlier Handling IQR
# ------------------------
st.subheader("4️⃣ Handling Outlier (IQR)")
selected_cols = st.multiselect(
    "Pilih kolom untuk IQR:",
    numeric_cols,
    default=numeric_cols
)

df_clean = iqr_outlier_removal(df_filtered, selected_cols)
st.write(f"📉 Jumlah data sebelum: {df_filtered.shape[0]}")
st.write(f"📈 Jumlah data sesudah: {df_clean.shape[0]}")

# ------------------------
# Statistik Sesudah Outlier
# ------------------------
st.subheader("5️⃣ Statistik Sesudah Outlier Removal")
st.dataframe(summary_statistics(df_clean[numeric_cols + ["Production"]]))

# ------------------------
# Visualisasi Before vs After
# ------------------------
st.subheader("6️⃣ Visualisasi Before vs After")
col_var = st.selectbox("Pilih variabel:", numeric_cols)
st.pyplot(histogram(df_filtered, col_var, f"Histogram Before: {col_var}"))
st.pyplot(histogram(df_clean, col_var, f"Histogram After: {col_var}"))
st.pyplot(boxplot(df_filtered, col_var, f"Boxplot Before: {col_var}"))
st.pyplot(boxplot(df_clean, col_var, f"Boxplot After: {col_var}"))

# ------------------------
# VIF
# ------------------------
st.subheader("7️⃣ Multikolinearitas (VIF)")
X_vif = df_clean[numeric_cols]
vif_df = calculate_vif(X_vif)
st.dataframe(vif_df)
st.pyplot(barplot(vif_df, "Feature", "VIF", "VIF Score"))

# ------------------------
# Regresi Linear
# ------------------------
st.subheader("8️⃣ Regresi Linear")
y = df_clean["Production"]
model_results = train_linear_regression(X_vif, y)

st.metric("R²", round(model_results["R2"], 3))
st.metric("RMSE", round(model_results["RMSE"], 3))

st.subheader("Koefisien Regresi")
st.dataframe(model_results["Coefficients"])

# ------------------------
# Diagnostic
# ------------------------
st.subheader("9️⃣ Diagnostic Model")
st.pyplot(residual_plot(model_results["Fitted"], model_results["Residuals"]))

# ------------------------
# Interpretasi Koefisien
# ------------------------
st.subheader("🔟 Interpretasi Koefisien")
for _, row in model_results["Coefficients"].iterrows():
    st.write(
        f"📌 Setiap kenaikan 1 unit **{row['Feature']}** "
        f"akan meningkatkan **Production** sebesar "
        f"**{row['Coefficient']:.2f} unit**, "
        f"dengan asumsi variabel lain konstan."
    )

# ------------------------
# Export / Download
# ------------------------
st.subheader("📥 Download / Export")
download_csv(df_clean)

stats_clean = summary_statistics(df_clean[numeric_cols + ["Production"]])
export_data_pdf(df_clean, stats_clean, filename="report_agriculture.pdf")

fig_example = histogram(df_clean, numeric_cols[0], f"Histogram {numeric_cols[0]}")
export_fig_to_pdf(fig_example, filename=f"{numeric_cols[0]}_histogram.pdf")
