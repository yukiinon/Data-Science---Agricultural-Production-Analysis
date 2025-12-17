import pandas as pd
import streamlit as st
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

# ------------------------
# Download CSV
# ------------------------
def download_csv(df, filename="data_clean.csv"):
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️ Download Data CSV",
        data=csv,
        file_name=filename,
        mime="text/csv"
    )

# ------------------------
# Export Figure ke PDF
# ------------------------
def export_fig_to_pdf(fig, filename="figure.pdf"):
    buf = BytesIO()
    fig.savefig(buf, format="pdf")
    buf.seek(0)
    st.download_button(
        label="⬇️ Download Plot PDF",
        data=buf,
        file_name=filename,
        mime="application/pdf"
    )

# ------------------------
# Export Data + Statistik ke PDF
# ------------------------
def export_data_pdf(df, stats, filename="report.pdf"):
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    # Judul
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "Agricultural Production Analysis Report")

    # Data overview (5 baris pertama)
    c.setFont("Helvetica", 10)
    c.drawString(50, height - 80, "Data Overview (Top 5 Rows):")
    y = height - 100
    for i, row in df.head().iterrows():
        c.drawString(50, y, str(list(row.values)))
        y -= 12

    # Statistik deskriptif
    c.drawString(50, y - 10, "Descriptive Statistics:")
    y -= 30
    for col in stats.index:
        text = f"{col}: Mean={stats.loc[col,'Mean']}, Std={stats.loc[col,'Std']}, Min={stats.loc[col,'Min']}, Max={stats.loc[col,'Max']}"
        c.drawString(50, y, text)
        y -= 12
        if y < 50:
            c.showPage()
            y = height - 50

    c.save()
    buffer.seek(0)
    st.download_button(
        label="⬇️ Download Report PDF",
        data=buffer,
        file_name=filename,
        mime="application/pdf"
    )
