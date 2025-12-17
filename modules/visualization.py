import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------
# Histogram
# ------------------------
def histogram(df, col, title):
    fig, ax = plt.subplots()
    sns.histplot(df[col], kde=True, ax=ax)
    ax.set_title(title)
    return fig

# ------------------------
# Boxplot
# ------------------------
def boxplot(df, col, title):
    fig, ax = plt.subplots()
    sns.boxplot(y=df[col], ax=ax)
    ax.set_title(title)
    return fig

# ------------------------
# Barplot
# ------------------------
def barplot(df, x, y, title):
    fig, ax = plt.subplots()
    sns.barplot(x=x, y=y, data=df, ax=ax)
    ax.set_title(title)
    return fig

# ------------------------
# Residual Plot
# ------------------------
def residual_plot(fitted, residuals):
    fig, ax = plt.subplots()
    sns.scatterplot(x=fitted, y=residuals, ax=ax)
    ax.axhline(0, color="red", linestyle="--")
    ax.set_title("Residual vs Fitted")
    return fig
