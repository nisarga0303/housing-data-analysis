# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde
import io

st.set_page_config(page_title="Housing Data Analysis", layout="wide")

st.title(" Housing Data Analysis")



# -----------------------
#  IMPORT DATA
# -----------------------
st.header(" Import Data")

uploaded = st.file_uploader("Upload Housing.csv (or leave empty to use local file)", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    df = pd.read_csv("Housing.csv")

st.subheader("Preview of Data")
st.dataframe(df.head())

# --- DATA CLEANING: Ensure correct types for categorical features ---
# This is a common issue if the CSV has binary 0/1 instead of 'no'/'yes'.
# We will convert them back to strings to ensure they are treated as categories.
binary_cols_to_map = [
    'mainroad', 'guestroom', 'basement', 'hotwaterheating', 
    'airconditioning', 'prefarea'
]

for col in binary_cols_to_map:
    if col in df.columns and df[col].dtype in [np.int64, np.int32, np.float64]:
        # Check if the column contains only 0s and 1s
        if df[col].isin([0, 1]).all():
            st.write(f"ℹ️ Converting binary column '{col}' to categorical ('yes'/'no').")
            df[col] = df[col].map({1: 'yes', 0: 'no'})


# identify numeric and categorical columns
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

# -----------------------
# CHECK INCONSISTENCIES
# -----------------------
st.header(" Check Data for Inconsistencies")

c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("Info / Types")
    
    buffer = io.StringIO()
    df.info(buf=buffer)
    s = buffer.getvalue()
    
    st.text(s)

with c2:
    st.subheader("Missing Values")
    st.write(df.isnull().sum())

with c3:
    st.subheader("Duplicate Rows")
    st.write(int(df.duplicated().sum()))

st.subheader("Basic Description ")
st.write(df.describe(include="all").transpose())

# -----------------------
# SUMMARY STATISTICS
# -----------------------
st.header(" Summary Statistics (Mean, Median, etc.)")

st.subheader("Numeric Summary")
st.write(df[num_cols].describe().transpose())

st.subheader("Central Tendency")
sum_col = st.selectbox("Select column for detailed stats", num_cols, index=0)

if sum_col:
    st.write(f"Mean of **{sum_col}**: {df[sum_col].mean():.2f}")
    st.write(f"Median of **{sum_col}**: {df[sum_col].median():.2f}")
    st.write(f"Mode of **{sum_col}**: {df[sum_col].mode().iloc[0]:.2f}")
    st.write(f"25th percentile: {df[sum_col].quantile(0.25):.2f}")
    st.write(f"75th percentile: {df[sum_col].quantile(0.75):.2f}")

# -----------------------
# BOX PLOT & PRIMARY VISUALIZATIONS
# -----------------------
st.header(" Box Plot & Primary Visualizations")

st.subheader("Boxplot for Small-Scale Numeric Features")
st.markdown("""
A boxplot is a great way to visualize the distribution of data. However, features like `price` and `area` are on such a large scale that they make other numeric features like `bedrooms` or `bathrooms` unreadable on the same chart.

Therefore, the plot below focuses only on these **small-scale features** to allow for a clear comparison of their distributions.
""")

# Define columns for each plot
small_scale_cols = [col for col in num_cols if col not in ['price', 'area']]

fig_small, ax_small = plt.subplots(figsize=(8, 5))
sns.boxplot(data=df[small_scale_cols], ax=ax_small, medianprops={'color': 'red', 'linewidth': 2})
ax_small.set_xticklabels(ax_small.get_xticklabels(), rotation=45)
st.pyplot(fig_small)

st.markdown("""
**💡 Interpretation:**
- A **boxplot** visualizes the distribution of numeric data. The box represents the middle 50% of the data (the Interquartile Range or IQR).
- The **red line** inside the box is the **median** (the middle value). We've highlighted it in red to make it visible, as it can sometimes overlap with the edges of the box.
- The "whiskers" extend to show the range of the data, and points beyond the whiskers are potential **outliers**.
- This chart allows us to compare the distributions of `bedrooms`, `bathrooms`, `stories`, and `parking`.

**Skewness Analysis (Why the median isn't always in the middle):**
- **`bedrooms`**: The median is in the center of the box, indicating a **roughly symmetrical** distribution.
- **`bathrooms`**: The median is at the bottom of the box (at the 25th percentile). This shows a **strong positive (right) skew**. Most houses have 1 bathroom, with a smaller number having 2 or 3.
- **`stories`**: The median is at the top of the box (at the 75th percentile). This shows a **negative (left) skew**. Most houses have 1 or 2 stories, with fewer having more.
- **`parking`**: The median is at the bottom of the box, indicating a **strong positive (right) skew**. A large number of houses have no parking, with a tail of houses having 1, 2, or 3 parking spots.
""")


st.subheader("Pairplot of Selected Numeric Columns")
pair_cols = st.multiselect(
    "Select numeric columns for pairplot (max 5 for speed)",
    num_cols,
    default=num_cols[:4]
)
if len(pair_cols) > 1:
    fig2 = sns.pairplot(df[pair_cols])
    st.pyplot(fig2.fig)
    st.markdown("""
    **💡 Interpretation for the Default Columns (`price`, `area`, `bedrooms`, `bathrooms`)**
    
    A pairplot is a grid that helps us see two things at once: the distribution of single variables (on the diagonal) and the relationships between pairs of variables (the scatter plots).
    
    **1. On the Diagonal (Histograms):**
    - `price` and `area`: Both show a **positive (right) skew**, with most data points clustered at the lower end and a long tail of higher values.
    - `bedrooms` and `bathrooms`: These show distributions concentrated on a few integer values (e.g., 2-3 bedrooms, 1-2 bathrooms).
    
    **2. Off the Diagonal (Scatter Plots):**
    - **`price` vs. `area`**: This is the clearest relationship. The points form an upward trend from left to right, confirming a **strong positive correlation**. As area increases, price tends to increase.
    - **`price` vs. `bathrooms`**: There's a noticeable positive trend here as well. Houses with more bathrooms tend to have a higher price. The relationship appears in distinct vertical clusters because `bathrooms` is a discrete number.
    - **`price` vs. `bedrooms`**: A positive trend exists, but it's weaker and less defined than with `area` or `bathrooms`. While more bedrooms generally mean a higher price, there is a lot of overlap.
    - **`area` vs. `bedrooms`/`bathrooms`**: A slight positive trend can be seen. Larger houses naturally tend to have more bedrooms and bathrooms, but it's not a strict rule.
    
    ---
    
    **Why start with only 4 columns?**
    Pairplots are computationally expensive. We select a few key columns by default to keep the app fast and responsive. You can always add more columns using the dropdown menu above!
    """)


# -----------------------
# STEP F: VARIABILITY METRICS
# -----------------------
st.header(" Variability Metrics (Std Dev, MAD, IQR)")

# Standard deviation
std_dev = df[num_cols].std()

# Mean Absolute Deviation (manual implementation)
mad = df[num_cols].apply(lambda x: (x - x.mean()).abs().mean())

# Interquartile Range
iqr = df[num_cols].quantile(0.75) - df[num_cols].quantile(0.25)

var_tab = pd.DataFrame({
    "Std_Dev": std_dev,
    "MAD": mad,
    "IQR": iqr
})

st.write(var_tab)
st.markdown("""
**💡 Interpretation:**
- **Standard Deviation (Std_Dev):** Measures how spread out the data is from the mean. A higher value means more variation.
- **Mean Absolute Deviation (MAD):** Similar to standard deviation, but it's less sensitive to extreme outliers.
- **Interquartile Range (IQR):** The range of the middle 50% of the data. It's a robust measure of spread, not affected by outliers.

Features like `price` and `area` have high variability, which is consistent with what we saw in the boxplot.
""")


# -----------------------
# STEP G: HISTOGRAM & DENSITY PLOT
# -----------------------
st.header("Histogram & Density Plots")
st.markdown("""
A **histogram** shows the frequency of data points within specified ranges, while a **Kernel Density Estimate (KDE) or density plot** provides a smoothed view of the distribution's shape.
Both are excellent for understanding the underlying distribution of continuous variables like `price` and `area`.
""")

hist_cols = st.multiselect(
    "Select numeric columns for plots (e.g., price, area)",
    num_cols,
    default=[col for col in ['price', 'area'] if col in num_cols]
)

if hist_cols:
    for col in hist_cols:
        st.subheader(f"Distribution of '{col}'")
        c1, c2 = st.columns(2)
        with c1:
            fig_hist, ax_hist = plt.subplots(figsize=(6, 4))
            ax_hist.hist(df[col], bins=30, color='skyblue', edgecolor='black')
            ax_hist.set_title(f"Histogram of {col}")
            ax_hist.set_xlabel(col)
            ax_hist.set_ylabel("Frequency")
            st.pyplot(fig_hist)

        with c2:
            fig_kde, ax_kde = plt.subplots(figsize=(6, 4))
            sns.kdeplot(df[col], fill=True, ax=ax_kde, color='salmon')
            ax_kde.set_title(f"Density Plot of {col}")
            ax_kde.set_xlabel(col)
            ax_kde.set_ylabel("Density")
            st.pyplot(fig_kde)
        st.markdown("---")

# -----------------------
# STEP H: CORRELATION MATRIX
# -----------------------
st.header(" Correlation Matrix")

corr_method = st.selectbox(
    "Select Correlation Method",
    ['spearman', 'pearson'],
    index=0,
    help="**Spearman (default)**: Measures monotonic relationships (rank-based). Better for skewed data, outliers, or non-linear trends. **Pearson**: Measures linear relationships. Best for continuous, normally distributed data."
)

corr = df[num_cols].corr(method=corr_method)

fig5, ax5 = plt.subplots(figsize=(10, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax5)
ax5.set_title(f"{corr_method.capitalize()} Correlation Matrix (Numeric Features)")
st.pyplot(fig5)
st.markdown("""
**💡 Interpretation:**
- The **correlation matrix** shows the correlation coefficient between pairs of numeric variables. Values range from -1 to 1.
- **Closer to 1 (dark red):** Strong positive correlation (as one variable increases, the other tends to increase).
- **Closer to -1 (dark blue):** Strong negative correlation (as one variable increases, the other tends to decrease).
- **Closer to 0 (light colors):** Weak or no linear correlation.

**Why use Spearman?**
Spearman correlation is based on the ranks of the data, not the raw values. This makes it more robust to outliers and better at capturing relationships that are not perfectly linear, which is common in real-world data like this.
""")

# -----------------------
# STEP H-2: DETAILED CORRELATION WITH P-VALUE
# -----------------------
st.header("Detailed Correlation Analysis (with P-value)")
st.markdown("""
The correlation matrix shows the strength of a relationship, but the **p-value** tells us if that relationship is statistically significant.

- A **low p-value (e.g., < 0.05)** suggests that the correlation is not due to random chance.
- A **high p-value (e.g., > 0.05)** suggests the observed correlation could be a random fluke.

Select two variables below to see their correlation and the associated p-value.
""")

from scipy.stats import pearsonr, spearmanr

c1_corr, c2_corr = st.columns(2)
with c1_corr:
    var1 = st.selectbox("Select the first variable", num_cols, index=0, key="corr_var1")
with c2_corr:
    var2 = st.selectbox("Select the second variable", num_cols, index=1, key="corr_var2")

detailed_corr_method = st.radio(
    "Select Correlation Method for Detailed Analysis",
    ['spearman', 'pearson'],
    index=0,
    horizontal=True
)

if var1 and var2:
    if var1 == var2:
        st.warning("Please select two different variables.")
    else:
        corr_func = spearmanr if detailed_corr_method == 'spearman' else pearsonr
        corr_val, p_val = corr_func(df[var1], df[var2])
        
        # Format p-value for clear interpretation
        p_val_display = f"{p_val:.4f}"
        if p_val < 0.0001:
            p_val_display = "< 0.0001"

        st.metric(label=f"{detailed_corr_method.capitalize()} Correlation between '{var1}' and '{var2}'", value=f"{corr_val:.3f}")
        st.metric(label="P-value", value=p_val_display)
        if p_val < 0.05:
            st.success("The correlation is statistically significant (p < 0.05).")
        else:
            st.error("The correlation is not statistically significant (p >= 0.05).")

# -----------------------
# STEP I: RELATIONSHIP VISUALIZATIONS
# -----------------------
st.header(" Relationship Visualizations")

st.subheader("Scatter Plot")

x_scatter = st.selectbox("X-axis (numeric)", num_cols, index=0, key="x_scatter")
y_scatter = st.selectbox("Y-axis (numeric)", num_cols, index=1, key="y_scatter")

fig6, ax6 = plt.subplots(figsize=(7, 5))
ax6.scatter(df[x_scatter], df[y_scatter], alpha=0.6)
ax6.set_xlabel(x_scatter)
ax6.set_ylabel(y_scatter)
ax6.set_title(f"Scatter Plot: {x_scatter} vs {y_scatter}")
st.pyplot(fig6)
st.markdown("""
**💡 Interpretation:**
- A **scatter plot** is the classic way to visualize the relationship between two numeric variables.
- Each dot represents a single data point (a house). You can observe patterns, clusters, and outliers. For `area` vs. `price`, the upward trend is clear, confirming their positive correlation.
""")

st.subheader("Hexbin Plot")

fig7, ax7 = plt.subplots(figsize=(7, 5))
hb = ax7.hexbin(df[x_scatter], df[y_scatter], gridsize=25)
ax7.set_xlabel(x_scatter)
ax7.set_ylabel(y_scatter)
ax7.set_title(f"Hexbin: {x_scatter} vs {y_scatter}")
plt.colorbar(hb, ax=ax7)
st.pyplot(fig7)
st.markdown("""
**💡 Interpretation:**
- A **hexbin plot** is useful for visualizing the relationship between two numeric variables when you have a lot of data points.
- Instead of plotting individual points, it groups them into hexagonal bins and colors the bins based on the number of points they contain.

""")

st.subheader("Contour Plot (KDE)")

x = df[x_scatter].values
y = df[y_scatter].values
xy = np.vstack([x, y])
kde = gaussian_kde(xy)
xi, yi = np.mgrid[x.min():x.max():200j, y.min():y.max():200j]
zi = kde(np.vstack([xi.flatten(), yi.flatten()]))

fig8, ax8 = plt.subplots(figsize=(7, 5))
cs = ax8.contour(xi, yi, zi.reshape(xi.shape))
ax8.clabel(cs, inline=1, fontsize=8)
ax8.set_xlabel(x_scatter)
ax8.set_ylabel(y_scatter)
ax8.set_title(f"Contour Plot: {x_scatter} vs {y_scatter}")
st.pyplot(fig8)
st.markdown("""
**💡 Interpretation:**
- A **contour plot** (or KDE plot) shows the estimated density of data points. The lines (contours) connect points of equal density.
- Think of it as a topographical map for your data. The innermost rings represent the areas with the highest concentration of data points.
- This plot also highlights that the majority of houses are clustered in the lower-left quadrant (lower price and area).
""")

st.subheader("Violin Plot (Category vs Numeric)")

if len(cat_cols) > 0:
    cat_for_violin = st.selectbox("Select categorical column", cat_cols, index=0)
    num_for_violin = st.selectbox("Select numeric column", num_cols, index=0, key="num_violin")

    fig9, ax9 = plt.subplots(figsize=(8, 5))
    sns.violinplot(x=cat_for_violin, y=num_for_violin, data=df, ax=ax9)
    ax9.set_title(f"Violin Plot: {num_for_violin} by {cat_for_violin}")
    plt.xticks(rotation=45)
    st.pyplot(fig9)
    st.markdown("""
    **💡 Interpretation: What is a Violin Plot?**

    A violin plot is a powerful way to see how a numeric variable (like `price`) is distributed across different categories (like `furnishingstatus`). It's like a box plot and a density plot combined.

    -   **Shape (The "Violin")**: The width of the violin shows the density of data. Where it's wider, there are more data points.
    -   **White Dot**: This is the **median** (the middle value).
    -   **Thick Black Bar**: This is the interquartile range (IQR), the middle 50% of the data.
    -   **Thin Black Line**: These are the "whiskers," showing the rest of the data's range.

    **What is happening in the graph? (Example: `price` by `furnishingstatus`)**

    By default, we are comparing house `price` across the three `furnishingstatus` categories.
    -   **`unfurnished`**: The violin is widest at the bottom, showing that most unfurnished houses are in the lower price range. The median price is the lowest of the three categories.
    -   **`semi-furnished`**: The median price is higher than for unfurnished houses, and the price distribution is more spread out.
    -   **`furnished`**: This category has the highest median price. The violin shape is the most stretched-out vertically, indicating that furnished houses have the widest range of prices, including the most expensive properties in the dataset.

    **✔ Conclusion:** Furnishing status clearly impacts price. Furnished houses command the highest prices on average, while unfurnished houses are the most affordable.
    """)

else:
    st.info("No categorical columns found for violin plot.")

# -----------------------
# STEP J: BINNED VIOLIN PLOT (Numeric vs. Binned Numeric)
# -----------------------
st.header(" Binned Violin Plot")
st.markdown("""
A standard violin plot needs a categorical column. But what if we want to see how `price` is distributed across different ranges of `area`?

We can do this by a process called **binning**, where we convert a numeric column like `area` into categorical groups (e.g., 'Small', 'Medium', 'Large'). This gives us powerful insights.
""")

# Create a temporary copy of the dataframe for binning
df_binned = df.copy()
# Use pd.qcut to create 4 bins with an equal number of houses in each.
df_binned['area_binned'] = pd.qcut(df_binned['area'], q=4, labels=['Small', 'Medium', 'Large', 'Very Large'])

fig10, ax10 = plt.subplots(figsize=(8, 5))
sns.violinplot(x='area_binned', y='price', data=df_binned, ax=ax10)
ax10.set_title("Violin Plot: Price Distribution by Binned Area")
ax10.set_xlabel("Area Category (Binned)")
ax10.set_ylabel("Price")
st.pyplot(fig10)

st.markdown("""
**💡 Interpretation: Price by Area Category**

This plot clearly shows the relationship between a house's area and its price. We've grouped the houses into four equal-sized categories based on their area.

- As you move from the **'Small'** category to the **'Very Large'** category, the entire violin shifts upwards. This means the **median price (the white dot) consistently increases**.
- The violins also become taller and more stretched out for larger area categories, indicating that prices for larger homes are **more variable and spread out**.
- **✔ Conclusion:** This visualization provides strong evidence that **area is a primary driver of house price**. Larger houses are not only more expensive on average, but they also occupy a wider price segment in the market.
""")
# -----------------------
# FINAL CONCLUSIONS (Improved & Easy to Understand)
# -----------------------
st.header("Conclusions")


# 1. Most Correlated Features
st.subheader("Features Most Strongly Related to House Price")

corr_price = df[num_cols].corr()["price"].sort_values(ascending=False)
st.write(corr_price)

top_corr = corr_price.index[1]
top_corr_value = corr_price.iloc[1]

st.markdown(f"""
**➡ The feature most strongly related to house price is _{top_corr}_ (correlation = {top_corr_value:.3f}).**  

This means that as **{top_corr} increases, house prices also tend to increase**.
A high correlation value suggests that this feature is a strong indicator of price.
""")

# 2. Skewness
st.subheader("Is the Distribution of Price and Area Skewed?")

price_skew = df["price"].skew()
area_skew = df["area"].skew()

skew_text_price = (
    "positively skewed (more cheaper houses and a few very expensive ones)"
    if price_skew > 0 else
    "negatively skewed"
)

skew_text_area = (
    "positively skewed (more smaller houses and fewer very large ones)"
    if area_skew > 0 else
    "negatively skewed"
)

st.markdown(f"""
- **Price skewness:** {price_skew:.3f} → The price distribution is **{skew_text_price}**.  
- **Area skewness:** {area_skew:.3f} → The area distribution is **{skew_text_area}**.

✔ This indicates that a small number of houses have **very high price and very large area**, which pulls the distribution to the right.
""")


# 3. Outlier Detection
st.subheader("Are There Outliers in Price and Area?")

def detect_outliers(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - (1.5 * IQR)
    upper = Q3 + (1.5 * IQR)
    outliers = series[(series < lower) | (series > upper)]
    return len(outliers), lower, upper

price_outliers, p_low, p_high = detect_outliers(df["price"])
area_outliers, a_low, a_high = detect_outliers(df["area"])

st.markdown(f"""
- **Price outliers detected:** {price_outliers}  
- **Area outliers detected:** {area_outliers}  

### ✔ Interpretation:
Outliers in **price** likely represent very luxurious or premium houses.  
Outliers in **area** suggest a few houses have extremely large land/plot sizes.  
These values are **expected in real estate datasets**, where a small portion of properties
are much higher-end than the rest.
""")

st.success("Conclusion section updated with easy-to-understand insights!")
