import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================================================
# CONFIG
# Keep app.py, the CSV, and both .pkl files in one folder.
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "food_delivery_time_prediction_dataset.csv"
MODEL_PATH = BASE_DIR / "food_delivery_model.pkl"
COLUMNS_PATH = BASE_DIR / "model_columns.pkl"

st.set_page_config(
    page_title="Food Delivery Time Prediction",
    page_icon="🚴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# STYLE
# =========================================================
sns.set_theme(style="whitegrid", context="notebook")
st.markdown("""
<style>
    .stApp { background: #f5f7fb; }
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .hero {
        padding: 1.7rem 2rem; border-radius: 18px;
        background: linear-gradient(115deg, #101f3c 0%, #164e63 55%, #0f766e 100%);
        color: white; margin-bottom: 1.2rem;
    }
    .hero h1 { color: white; font-size: 2.2rem; margin: 0; }
    .hero p { color: #d9f3f0; margin: .45rem 0 0 0; font-size: 1rem; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e5eaf1;
        padding: 15px 17px; border-radius: 14px;
        box-shadow: 0 3px 12px rgba(15, 23, 42, .045);
    }
    .insight {
        background: #ffffff; border-left: 4px solid #0f766e;
        padding: .85rem 1rem; border-radius: 8px;
        margin: .45rem 0 1rem 0; color: #243447;
    }
    .small-muted { color: #64748b; font-size: .9rem; }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0f766e, #0e7490);
        border: 0; border-radius: 10px; font-weight: 650;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🚴 Food Delivery Time Prediction</h1>
  <p>Understand delivery patterns • Compare machine-learning models • Predict delivery time</p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# LOAD PROJECT FILES AUTOMATICALLY
# No interviewer upload controls are needed.
# =========================================================
required_files = [DATA_PATH, MODEL_PATH, COLUMNS_PATH]
missing_files = [p.name for p in required_files if not p.exists()]

if missing_files:
    st.error(
        "Some project files are missing from the GitHub repository. "
        "Please add these files in the same folder as app.py: "
        + ", ".join(missing_files)
    )
    st.stop()

try:
    original_df = pd.read_csv(DATA_PATH)
    saved_model = joblib.load(MODEL_PATH)
    model_columns = joblib.load(COLUMNS_PATH)
except Exception as exc:
    st.error(f"Could not load the project files: {exc}")
    st.stop()

required_columns = [
    "Distance_km", "Weather", "Traffic_Level",
    "Preparation_Time_min", "Courier_Experience_yrs",
    "Delivery_Time_min"
]
missing_columns = [c for c in required_columns if c not in original_df.columns]
if missing_columns:
    st.error("Dataset is missing required columns: " + ", ".join(missing_columns))
    st.stop()

df = original_df[required_columns].copy()
numeric_cols = [
    "Distance_km", "Preparation_Time_min",
    "Courier_Experience_yrs", "Delivery_Time_min"
]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna().drop_duplicates()

if df.empty:
    st.error("The dataset has no usable rows after cleaning.")
    st.stop()

# Same encoding and split used in the notebook
X = df.drop(columns="Delivery_Time_min")
y = df["Delivery_Time_min"]
X_encoded = pd.get_dummies(
    X, columns=["Weather", "Traffic_Level"],
    drop_first=True, dtype=int
)
X_encoded = X_encoded.reindex(columns=model_columns, fill_value=0)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42
)

model_definitions = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=1.0)
}
model_results = {}
score_records = []

for model_name, estimator in model_definitions.items():
    estimator.fit(X_train, y_train)
    predictions = estimator.predict(X_test)
    model_results[model_name] = {
        "estimator": estimator,
        "predictions": predictions
    }
    score_records.append({
        "Model": model_name,
        "MAE": mean_absolute_error(y_test, predictions),
        "MSE": mean_squared_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R² Score": r2_score(y_test, predictions)
    })

scores = pd.DataFrame(score_records)
best_name = scores.sort_values("R² Score", ascending=False).iloc[0]["Model"]
best_scores = scores.loc[scores["Model"] == best_name].iloc[0]

# =========================================================
# NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown("## 🧭 Navigation")
    st.caption("Choose a section to explore the project.")
    st.markdown("---")
    st.markdown("**Project:** Food Delivery Time Prediction")
    st.markdown("**Algorithm:** Regression")
    st.markdown("**Best evaluated model:** " + best_name)
    st.markdown("---")
    st.caption("Dataset: simulated educational dataset")

overview_tab, insights_tab, performance_tab, prediction_tab = st.tabs([
    "🏠 Overview", "📊 Exploratory Analysis", "🎯 Model Evaluation", "🔮 Make a Prediction"
])

# =========================================================
# OVERVIEW
# =========================================================
with overview_tab:
    st.subheader("Project dashboard")
    st.write("A machine-learning project that studies delivery factors and estimates order delivery time.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Orders in dataset", f"{len(df):,}")
    k2.metric("Average delivery time", f"{df.Delivery_Time_min.mean():.1f} min")
    k3.metric("Average delivery distance", f"{df.Distance_km.mean():.1f} km")
    k4.metric("Best test R²", f"{best_scores['R² Score']:.1%}")

    st.markdown("### Dataset preview")
    st.dataframe(df.head(8), use_container_width=True, hide_index=True)

    st.markdown("### Key project information")
    a, b = st.columns(2)
    with a:
        st.markdown("**Input features**")
        st.markdown("- Delivery distance\n- Weather condition\n- Traffic level\n- Food preparation time\n- Courier experience")
    with b:
        st.markdown("**Workflow**")
        st.markdown("- Exploratory data analysis\n- One-Hot Encoding\n- Train-test split (80/20)\n- Linear, Ridge and Lasso Regression\n- Evaluation and new-order prediction")

    st.markdown("""
    <div class="insight"><b>Dataset note:</b> This project uses a simulated dataset created for learning and demonstrating a regression workflow. It is not real company delivery data.</div>
    """, unsafe_allow_html=True)

# =========================================================
# EXPLORATORY ANALYSIS WITH DYNAMIC CONCLUSIONS
# =========================================================
with insights_tab:
    st.subheader("Exploratory Data Analysis")
    st.caption("Charts are generated from the dataset included with this project.")

    # 1 Distribution
    st.markdown("#### 1. Delivery time distribution")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.histplot(df["Delivery_Time_min"], bins=24, kde=True, color="#0f766e",
                 edgecolor="white", alpha=.88, ax=ax)
    ax.axvline(df["Delivery_Time_min"].mean(), color="#e76f51", linestyle="--",
               linewidth=2, label=f"Mean: {df['Delivery_Time_min'].mean():.1f} min")
    ax.set_xlabel("Delivery time (minutes)")
    ax.set_ylabel("Number of orders")
    ax.legend(frameon=False)
    sns.despine()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    most_common_bin = pd.cut(df["Delivery_Time_min"], bins=10).value_counts().idxmax()
    st.markdown(
        f'<div class="insight"><b>Conclusion:</b> Average delivery time is '
        f'{df.Delivery_Time_min.mean():.1f} minutes. The most populated time interval '
        f'is approximately {most_common_bin} minutes. The histogram shows how delivery times are distributed.</div>',
        unsafe_allow_html=True
    )

    # 2 Distance
    st.markdown("#### 2. Distance vs delivery time")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.regplot(data=df, x="Distance_km", y="Delivery_Time_min",
                scatter_kws={"alpha": .38, "s": 35, "color": "#0e7490"},
                line_kws={"color": "#e76f51", "linewidth": 2.5}, ax=ax)
    ax.set_xlabel("Delivery distance (km)")
    ax.set_ylabel("Delivery time (minutes)")
    sns.despine()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    distance_corr = df["Distance_km"].corr(df["Delivery_Time_min"])
    st.markdown(
        f'<div class="insight"><b>Conclusion:</b> Distance has a correlation of '
        f'{distance_corr:.2f} with delivery time. The fitted trend line '
        f'{"rises" if distance_corr > 0 else "falls"} as distance changes, indicating a '
        f'{"positive" if distance_corr > 0 else "negative"} relationship in this dataset.</div>',
        unsafe_allow_html=True
    )

    # 3 Traffic and weather
    c1, c2 = st.columns(2)
    traffic_order = ["Low", "Medium", "High"]
    weather_order = ["Clear", "Cloudy", "Foggy", "Rainy"]
    with c1:
        st.markdown("#### 3. Delivery time by traffic")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.boxplot(data=df, x="Traffic_Level", y="Delivery_Time_min",
                    order=traffic_order, palette=["#99d5c9", "#55a6a0", "#176b70"], ax=ax)
        ax.set_xlabel("Traffic level")
        ax.set_ylabel("Delivery time (minutes)")
        sns.despine()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    traffic_means = df.groupby("Traffic_Level")["Delivery_Time_min"].mean().sort_values()
    traffic_low = traffic_means.index[0]
    traffic_high = traffic_means.index[-1]
    st.markdown(
        f'<div class="insight"><b>Conclusion:</b> {traffic_high} traffic has the highest '
        f'average delivery time ({traffic_means.iloc[-1]:.1f} min), while {traffic_low} '
        f'traffic has the lowest ({traffic_means.iloc[0]:.1f} min).</div>',
        unsafe_allow_html=True
    )

    with c2:
        st.markdown("#### 4. Delivery time by weather")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.boxplot(data=df, x="Weather", y="Delivery_Time_min",
                    order=weather_order, palette=["#a8dadc", "#8ecae6", "#f4a261", "#e76f51"], ax=ax)
        ax.set_xlabel("Weather")
        ax.set_ylabel("Delivery time (minutes)")
        sns.despine()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    weather_means = df.groupby("Weather")["Delivery_Time_min"].mean().sort_values()
    st.markdown(
        f'<div class="insight"><b>Conclusion:</b> {weather_means.index[-1]} weather has '
        f'the highest average delivery time ({weather_means.iloc[-1]:.1f} min), while '
        f'{weather_means.index[0]} has the lowest ({weather_means.iloc[0]:.1f} min).</div>',
        unsafe_allow_html=True
    )

    # 5 Preparation and courier experience
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 5. Preparation time vs delivery time")
        prep_means = df.groupby("Preparation_Time_min")["Delivery_Time_min"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.lineplot(data=prep_means, x="Preparation_Time_min", y="Delivery_Time_min",
                     marker="o", color="#0f766e", ax=ax)
        ax.set_xlabel("Preparation time (minutes)")
        ax.set_ylabel("Average delivery time (minutes)")
        sns.despine()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        prep_corr = df["Preparation_Time_min"].corr(df["Delivery_Time_min"])
        st.markdown(
            f'<div class="insight"><b>Conclusion:</b> Preparation time has a '
            f'{prep_corr:.2f} correlation with delivery time. Longer preparation is '
            f'associated with longer overall delivery time in this dataset.</div>',
            unsafe_allow_html=True
        )

    with c2:
        st.markdown("#### 6. Courier experience vs delivery time")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.regplot(data=df, x="Courier_Experience_yrs", y="Delivery_Time_min",
                    scatter_kws={"alpha": .35, "s": 30, "color": "#64748b"},
                    line_kws={"color": "#e76f51", "linewidth": 2.5}, ax=ax)
        ax.set_xlabel("Courier experience (years)")
        ax.set_ylabel("Delivery time (minutes)")
        sns.despine()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        exp_corr = df["Courier_Experience_yrs"].corr(df["Delivery_Time_min"])
        st.markdown(
            f'<div class="insight"><b>Conclusion:</b> Courier experience has a '
            f'{exp_corr:.2f} correlation with delivery time, which is a '
            f'{"weak negative" if exp_corr < 0 and abs(exp_corr) < .3 else "negative" if exp_corr < 0 else "positive"} relationship.</div>',
            unsafe_allow_html=True
        )

    # 7 Correlation heatmap
    st.markdown("#### 7. Correlation heatmap")
    numeric_corr = df.select_dtypes(include=np.number).corr()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.heatmap(numeric_corr, annot=True, fmt=".2f", cmap="vlag", center=0,
                linewidths=.7, square=True, cbar_kws={"shrink": .8}, ax=ax)
    ax.set_title("Correlation between numerical features", pad=14, weight="bold")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    strongest = numeric_corr["Delivery_Time_min"].drop("Delivery_Time_min").abs().sort_values(ascending=False)
    strongest_feature = strongest.index[0]
    st.markdown(
        f'<div class="insight"><b>Conclusion:</b> Among the numerical input features, '
        f'{strongest_feature.replace("_", " ")} has the strongest absolute correlation '
        f'with delivery time ({numeric_corr.loc[strongest_feature, "Delivery_Time_min"]:.2f}). '
        f'Correlation indicates association, not proof of causation. Categorical weather and traffic are not included in this numeric-only heatmap.</div>',
        unsafe_allow_html=True
    )

# =========================================================
# MODEL EVALUATION
# =========================================================
with performance_tab:
    st.subheader("Model performance comparison")
    st.caption("All three models are trained and evaluated on the same 80/20 split.")

    display_scores = scores.copy()
    st.dataframe(
        display_scores.style.format({
            "MAE": "{:.3f}", "MSE": "{:.3f}",
            "RMSE": "{:.3f}", "R² Score": "{:.4f}"
        }).highlight_min(subset=["MAE", "MSE", "RMSE"], color="#d9f2e6")
          .highlight_max(subset=["R² Score"], color="#d9f2e6"),
        use_container_width=True, hide_index=True
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Top model by R²", best_name)
    s2.metric("MAE", f"{best_scores['MAE']:.2f} min")
    s3.metric("RMSE", f"{best_scores['RMSE']:.2f} min")
    s4.metric("R² score", f"{best_scores['R² Score']:.2%}")

    st.markdown("#### R² score comparison")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=scores, x="Model", y="R² Score",
                hue="Model", palette=["#164e63", "#0f766e", "#e09f3e"],
                legend=False, ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("R² score")
    ax.set_xlabel("")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3)
    sns.despine()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown(
        f'<div class="insight"><b>Conclusion:</b> {best_name} has the highest R² '
        f'({best_scores["R² Score"]:.3f}) on this test split. A lower MAE/RMSE means '
        f'predictions are closer to actual delivery times. Compare all metrics together '
        f'rather than selecting a model using R² alone.</div>',
        unsafe_allow_html=True
    )

    # Saved Ridge model diagnostic plots, matching the notebook workflow
    ridge_predictions = saved_model.predict(X_test)
    residuals = y_test.to_numpy() - ridge_predictions
    left, right = st.columns(2)

    with left:
        st.markdown("#### Residual analysis — saved Ridge model")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter(ridge_predictions, residuals, alpha=.65, color="#176b87", edgecolors="white", linewidth=.4)
        ax.axhline(0, color="#e76f51", linestyle="--", linewidth=2)
        ax.set_xlabel("Predicted delivery time (minutes)")
        ax.set_ylabel("Residual (actual − predicted)")
        sns.despine()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown(
            '<div class="insight"><b>How to read:</b> Residuals scattered around zero '
            'without a strong pattern are generally desirable. Large patterns may indicate '
            'the model is missing structure in the data.</div>',
            unsafe_allow_html=True
        )

    with right:
        st.markdown("#### Actual vs predicted — saved Ridge model")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter(y_test, ridge_predictions, alpha=.65, color="#0f766e", edgecolors="white", linewidth=.4)
        low = min(float(y_test.min()), float(np.min(ridge_predictions)))
        high = max(float(y_test.max()), float(np.max(ridge_predictions)))
        ax.plot([low, high], [low, high], color="#e76f51", linestyle="--", linewidth=2, label="Perfect prediction")
        ax.set_xlabel("Actual delivery time (minutes)")
        ax.set_ylabel("Predicted delivery time (minutes)")
        ax.legend(frameon=False)
        sns.despine()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown(
            '<div class="insight"><b>How to read:</b> Points closer to the diagonal '
            'represent predictions closer to the actual delivery time.</div>',
            unsafe_allow_html=True
        )

    train_r2 = saved_model.score(X_train, y_train)
    test_r2 = saved_model.score(X_test, y_test)
    st.markdown("#### Saved Ridge model: training vs testing")
    q1, q2, q3 = st.columns(3)
    q1.metric("Training R²", f"{train_r2:.4f}")
    q2.metric("Testing R²", f"{test_r2:.4f}")
    q3.metric("Absolute gap", f"{abs(train_r2-test_r2):.4f}")
    st.markdown(
        f'<div class="insight"><b>Conclusion:</b> Training and testing R² are '
        f'{train_r2:.3f} and {test_r2:.3f}. Their absolute gap is '
        f'{abs(train_r2-test_r2):.3f}. A small gap suggests similar performance on '
        f'the training and test splits; it is not, by itself, a complete proof that a model generalizes.</div>',
        unsafe_allow_html=True
    )

# =========================================================
# PREDICTION — no file upload required
# =========================================================
with prediction_tab:
    st.subheader("Predict delivery time for a new order")
    st.write("Enter the order details below. The saved Ridge model will estimate the delivery time.")

    left, right = st.columns(2)
    with left:
        distance = st.number_input("Delivery distance (km)", min_value=0.1, max_value=100.0, value=8.0, step=0.5)
        weather = st.selectbox("Weather condition", ["Clear", "Cloudy", "Foggy", "Rainy"])
        traffic = st.selectbox("Traffic level", ["High", "Medium", "Low"])
    with right:
        preparation = st.number_input("Food preparation time (minutes)", min_value=1, max_value=180, value=20, step=1)
        experience = st.number_input("Courier experience (years)", min_value=0.0, max_value=50.0, value=2.0, step=0.5)

    if st.button("✨ Estimate delivery time", type="primary", use_container_width=True):
        new_order = pd.DataFrame([{
            "Distance_km": distance,
            "Preparation_Time_min": preparation,
            "Courier_Experience_yrs": experience,
            "Weather": weather,
            "Traffic_Level": traffic
        }])
        new_encoded = pd.get_dummies(
            new_order, columns=["Weather", "Traffic_Level"],
            drop_first=True, dtype=int
        ).reindex(columns=model_columns, fill_value=0)

        try:
            estimate = float(saved_model.predict(new_encoded)[0])
            st.markdown("### Estimated delivery time")
            st.success(f"## {estimate:.1f} minutes")
            st.caption("This estimate is generated by the saved Ridge Regression model.")
            st.markdown(
                f'<div class="insight"><b>Order summary:</b> {distance:.1f} km • '
                f'{weather} weather • {traffic} traffic • {preparation} min preparation • '
                f'{experience:.1f} years courier experience.</div>',
                unsafe_allow_html=True
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

st.markdown("---")
st.caption("Food Delivery Time Prediction | Machine Learning • Streamlit • Scikit-learn")
